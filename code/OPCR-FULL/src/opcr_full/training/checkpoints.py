"""Full native policy synchronization and unlimited official-layout HF exports."""

import os
import shutil
import time
import uuid

from opcr_full.paths import dump, path, read, relative, sha


def should_save(step, interval=20, final=False):
    return step > 0 and (step % interval == 0 or final)


def atomic_tensor_file(values, target):
    from safetensors.torch import save_file
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        save_file({k: v.detach().cpu().contiguous() for k, v in values.items()}, str(temporary))
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        identity = sha(temporary)
        temporary.replace(target)
        return identity
    finally:
        temporary.unlink(missing_ok=True)


def save_full_policy(model, cfg, step, parent_hash):
    """All ranks gather once; one live FP32 front is used only for policy sync."""
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig

    started = time.monotonic()
    weights = path(cfg["run"]["weights_directory"], write=True)
    live = weights / "live"
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
        state = model.state_dict()
    receipt = [None]
    if dist.get_rank() == 0:
        target = live / "front.safetensors"
        if not state or any(not name.startswith("front.") for name in state):
            raise ValueError("Unexpected full-front state dictionary")
        identity = atomic_tensor_file(state, target)
        metadata = {
            "artifact_type": "full_front_policy", "file": target.name,
            "sha256": identity, "checkpoint": relative(target), "optimizer_step": step,
            "parent_policy_hash": parent_hash, "config_hash": cfg["config_hash"],
            "initial_checkpoint": cfg["model"]["initial_checkpoint"],
            "initial_sha256": cfg["model"]["checkpoint_sha256"],
            "reference_hash": cfg["model"]["checkpoint_sha256"],
            "full_trainable_parameters": cfg["model"]["trainable_parameters"],
            "lora": False, "precision": "float32", "optimizer_saved": False,
            "bytes": target.stat().st_size,
            "weights_persisted": should_save(step, cfg["training"]["save_every_updates"]),
        }
        dump(live / "checkpoint.json", metadata)
        del state
        if metadata["weights_persisted"]:
            metadata["hf_archive"] = archive_live(cfg)
        metadata["weight_sync_and_export_seconds"] = time.monotonic() - started
        receipt[0] = metadata
    else:
        del state
    dist.broadcast_object_list(receipt, src=0)
    return receipt[0]


def official_state(front_file, official_file):
    """Replace STT tensors in the official full STT+TTS state, retaining its keys."""
    from safetensors import safe_open
    values = {}
    with safe_open(front_file, framework="pt", device="cpu") as front, safe_open(
        official_file, framework="pt", device="cpu"
    ) as original:
        front_keys = set(front.keys())
        used = set()
        for key in original.keys():
            replacement = "front." + key[len("stt_model."):] if key.startswith("stt_model.") else None
            # The PPU-compatible frontend wraps NeMo's original preprocessor;
            # only these two persistent buffers acquire the extra namespace.
            if replacement in {
                "front.perception.preprocessor.featurizer.fb",
                "front.perception.preprocessor.featurizer.window",
            }:
                wrapped = replacement.replace("preprocessor.", "preprocessor.frontend.", 1)
                if wrapped in front_keys:
                    replacement = wrapped
            if replacement in front_keys:
                value = front.get_tensor(replacement)
                if list(value.shape) != original.get_slice(key).get_shape():
                    raise ValueError("Export tensor shape differs from official model: " + key)
                values[key] = value
                used.add(replacement)
            else:
                values[key] = original.get_tensor(key)
        if used != front_keys:
            raise ValueError("Export would omit trained front tensors: " + str(sorted(front_keys - used)[:5]))
    return values


def archive_live(cfg, final=False):
    """Official file names, complete STT+TTS keys, configuration and tokenizer."""
    weights = path(cfg["run"]["weights_directory"], write=True)
    live = weights / "live"
    metadata = read(live / "checkpoint.json")
    if sha(live / "front.safetensors") != metadata["sha256"]:
        raise ValueError("Live full policy failed its checksum")
    destination = weights / f"step_{metadata['optimizer_step']:06d}"
    if destination.exists():
        saved = read(destination / "checkpoint.json")
        if saved.get("front_policy_sha256") != metadata["sha256"]:
            raise FileExistsError("Refusing to overwrite another HF checkpoint")
        return relative(destination)
    temporary = weights / f".hf_{uuid.uuid4().hex}"
    temporary.mkdir(parents=True)
    source = path(cfg["model"]["export_source"])
    try:
        values = official_state(live / "front.safetensors", source / "model.safetensors")
        identity = atomic_tensor_file(values, temporary / "model.safetensors")
        keys = len(values)
        del values
        for name in ("config.json", "LICENSE", "README.md"):
            shutil.copyfile(source / name, temporary / name)
        shutil.copytree(source / "rnnt_tokenizer", temporary / "rnnt_tokenizer")
        dump(temporary / "checkpoint.json", {
            **metadata, "artifact_type": "official_voicechat_full_model", "file": "model.safetensors",
            "checkpoint": relative(destination / "model.safetensors"), "sha256": identity,
            "front_policy_sha256": metadata["sha256"], "full_model_keys": keys,
            "bytes": (temporary / "model.safetensors").stat().st_size,
            "tts_included": True, "tts_trained": False, "tts_source": relative(source),
            "format": "Official VoiceChat config.json + model.safetensors + rnnt_tokenizer; native NeMo loader",
            "final_epoch_weights": final,
        })
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return relative(destination)
