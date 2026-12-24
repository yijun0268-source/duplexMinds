"""Atomic, latest-only FSDP recovery under code/hf, including all rank shards."""

import errno
import os
import random
import shutil
import time
import uuid

from opcr_full.paths import dump, event, path, read, relative, sha


def latest_path(cfg):
    return path(cfg["run"]["state_directory"], write=True) / "latest.json"


def restartable_initial_run(cfg):
    file = path(cfg["run"]["directory"]) / "committed.json"
    if not file.exists():
        return False
    value = read(file)
    return (value.get("optimizer_step") == 0 and value.get("cursor") == 0
            and value.get("policy_hash") == cfg["model"]["checkpoint_sha256"]
            and not latest_path(cfg).exists()
            and not (path(cfg["run"]["weights_directory"]) / "live/front.safetensors").exists())


def capture_rng(device):
    import numpy as np
    import torch
    n = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device),
            "numpy": [n[0], n[1].tolist(), n[2], n[3], n[4]]}


def restore_rng(value, device):
    import numpy as np
    import torch
    random.setstate(value["python"])
    torch.set_rng_state(value["torch"])
    n = value["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.cuda.set_rng_state(value["cuda"], device)


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def schedule_state(cfg, step):
    return {"completed_updates": step, **{k: cfg["training"][k] for k in
            ("learning_rate", "warmup_updates", "scheduler_total_updates")}}


def durable_json(file, value):
    dump(file, value)
    with file.open("rb") as stream:
        os.fsync(stream.fileno())
    fd = os.open(file.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError as exc:
        if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP}:
            raise
        shutil.copyfile(source, destination)


def state_directory(cfg, pointer=None):
    root = latest_path(cfg).parent
    value = read(pointer or latest_path(cfg))
    directory = root / value["directory"]
    if directory.parent != root or not directory.name.startswith("state_") or directory.is_symlink():
        raise ValueError("Invalid recovery directory")
    manifest = read(directory / "manifest.json")
    from .config_transition import validate_resume_config
    validate_resume_config(cfg, manifest)
    if (manifest["data_sha256"] != cfg["data"]["sha256"]
            or manifest["shuffle_seed"] != cfg["data"]["shuffle_seed"]
            or manifest["world_size"] != cfg["training"]["world_size"]
            or manifest["initial_sha256"] != cfg["model"]["checkpoint_sha256"]
            or manifest["scheduler"] != schedule_state(cfg, manifest["optimizer_step"])
            or value["optimizer_step"] != manifest["optimizer_step"]
            or value["policy_hash"] != manifest["policy_hash"]
            or len(manifest["shards"]) != manifest["world_size"]):
        raise ValueError("Recovery configuration, data, schedule or rank count differs")
    return directory, manifest


def save_state(model, optimizer, cfg, checkpoint, sampler, device):
    """Each rank saves its local FP32 parameters, Adam, buffers and RNG."""
    import torch
    import torch.distributed as dist
    rank, world = dist.get_rank(), dist.get_world_size()
    root = latest_path(cfg).parent
    step = checkpoint["optimizer_step"]
    name = f"state_{step:06d}"
    staging, destination = root / ("." + name + ".staging"), root / name
    sampler = {**sampler, "optimizer_step": step, "policy_hash": checkpoint["sha256"],
               "checkpoint": checkpoint["checkpoint"], "config_hash": cfg["config_hash"]}
    root.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        if destination.exists():
            raise FileExistsError("A recovery state at this step already exists")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
    dist.barrier()
    value = {
        "schema_version": "opcr_full_fsdp_state_v1", "rank": rank, "world_size": world,
        "config_hash": cfg["config_hash"], "optimizer_step": step, "policy_hash": checkpoint["sha256"],
        "parameters": {k: p.detach().cpu().clone() for k, p in model.named_parameters()},
        "buffers": {k: b.detach().cpu().clone() for k, b in model.named_buffers()},
        "optimizer": cpu_tree(optimizer.state_dict()), "rng": capture_rng(device),
    }
    file = staging / f"rank_{rank}.pt"
    with file.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    del value
    durable_json(staging / f"rank_{rank}.json", {"rank": rank, "sha256": sha(file), "bytes": file.stat().st_size})
    dist.barrier()
    if rank == 0:
        previous = read(latest_path(cfg)) if latest_path(cfg).exists() else None
        # Immutable inode: future live policies are atomically replaced, not edited.
        link_or_copy(path(checkpoint["checkpoint"]), staging / "front.safetensors")
        manifest = {
            "schema_version": "opcr_full_fsdp_state_v1", "created_at": time.time(),
            "optimizer_step": step, "policy_hash": checkpoint["sha256"], "world_size": world,
            "config_hash": cfg["config_hash"], "data_sha256": cfg["data"]["sha256"],
            "shuffle_seed": cfg["data"]["shuffle_seed"], "initial_sha256": cfg["model"]["checkpoint_sha256"],
            "sampler": sampler, "scheduler": schedule_state(cfg, step), "checkpoint": checkpoint,
            "shards": [read(staging / f"rank_{i}.json") for i in range(world)],
        }
        durable_json(staging / "manifest.json", manifest)
        staging.rename(destination)
        summary = {"directory": name, "optimizer_step": step, "data_cursor": sampler["cursor"],
                   "policy_hash": checkpoint["sha256"], "path": relative(destination),
                   "optimizer_saved": True, "scheduler_saved": True, "rng_saved": True,
                   "retained_states": 1, "world_size": world, "time": time.time()}
        durable_json(latest_path(cfg), summary)
        if previous and previous["directory"] != name:
            old = root / previous["directory"]
            if old.parent != root or not old.name.startswith("state_") or old.is_symlink():
                raise ValueError("Unsafe previous recovery path")
            shutil.rmtree(old)
    dist.barrier()
    return read(latest_path(cfg))


def restore_tensors(model, saved):
    """Restore local FSDP shards; allow only the known nonpersistent PE cache to resize."""
    import torch
    resized = []
    with torch.no_grad():
        for kind in ("parameters", "buffers"):
            current = dict(getattr(model, "named_" + kind)())
            if current.keys() != saved[kind].keys():
                raise ValueError("FSDP parameter/buffer names changed")
            for name, value in current.items():
                source = saved[kind][name]
                if value.shape != source.shape:
                    parent_name, _, child = name.rpartition(".")
                    parent = model.get_submodule(parent_name)
                    known = (kind == "buffers" and name.endswith("front.perception.encoder.pos_enc.pe")
                             and child in parent._non_persistent_buffers_set
                             and value.ndim == source.ndim == 3
                             and value.shape[0] == source.shape[0] == 1
                             and value.shape[2] == source.shape[2])
                    if not known:
                        raise ValueError("FSDP shard layout changed: " + name)
                    setattr(parent, child, source.to(value.device, value.dtype).clone())
                    resized.append(name)
                else:
                    value.copy_(source.to(value.device, value.dtype))
    return resized


def restore_training_state(model, optimizer, cfg, pointer, device):
    import torch
    import torch.distributed as dist
    directory, manifest = state_directory(cfg, pointer)
    rank = dist.get_rank()
    file = directory / f"rank_{rank}.pt"
    if sha(file) != manifest["shards"][rank]["sha256"]:
        raise ValueError("Recovery shard checksum mismatch")
    saved = torch.load(file, map_location="cpu", weights_only=True)
    if (saved["rank"] != rank or saved["world_size"] != dist.get_world_size()
            or saved["config_hash"] != manifest["config_hash"]
            or saved["policy_hash"] != manifest["policy_hash"]
            or saved["optimizer_step"] != manifest["optimizer_step"]):
        raise ValueError("Recovery shard belongs to a different step or rank")
    resized = restore_tensors(model, saved)
    optimizer.load_state_dict(saved["optimizer"])
    restore_rng(saved["rng"], device)
    dump(path(cfg["run"]["directory"], write=True) / "resume_audit" / f"rank_{rank}.json", {
        "passed": True, "optimizer_step": manifest["optimizer_step"], "optimizer_states": len(optimizer.state),
        "rng_restored": True, "resized_buffers": resized, "policy_hash": manifest["policy_hash"],
        "source_config_hash": manifest["config_hash"], "target_config_hash": cfg["config_hash"],
    })
    del saved
    dist.barrier()
    return manifest


def resume_policy_metadata(cfg, manifest):
    """Bind the live view to this curriculum, retaining its producing config.

    The immutable recovery manifest and weight bytes are never rewritten.
    Sampling workers can keep their strict active-config identity check.
    """
    from .config_transition import validate_resume_config, transition_path
    transition = validate_resume_config(cfg, manifest)
    metadata = dict(manifest['checkpoint'])
    if transition is not None:
        metadata.update(
            source_checkpoint_config_hash=manifest['config_hash'],
            config_hash=cfg['config_hash'],
            config_transition=relative(transition_path(cfg, manifest['config_hash'])),
        )
    return metadata


def prepare_resume(cfg, session):
    directory, manifest = state_directory(cfg)
    if sha(directory / "front.safetensors") != manifest["policy_hash"]:
        raise ValueError("Recovery policy checksum mismatch")
    run = path(cfg["run"]["directory"], write=True)
    live = path(cfg["run"]["weights_directory"], write=True) / "live"
    live.mkdir(parents=True, exist_ok=True)
    temporary = live / f".restore_{uuid.uuid4().hex}.safetensors"
    link_or_copy(directory / "front.safetensors", temporary)
    temporary.replace(live / "front.safetensors")
    dump(live / "checkpoint.json", resume_policy_metadata(cfg, manifest))
    sampler = {**manifest["sampler"], "checkpoint": relative(live / "front.safetensors"),
               "config_hash": cfg["config_hash"]}
    for base, pattern, target in (
        (run / "updates", "update_*", run / "recovery_history" / session / "updates"),
        (live.parent, "step_*", live.parent / "interrupted" / session),
    ):
        for folder in sorted(base.glob(pattern)):
            if int(folder.name.split("_")[-1]) > sampler["optimizer_step"]:
                target.mkdir(parents=True, exist_ok=True)
                folder.rename(target / folder.name)
    dump(run / "committed.json", sampler)
    dump(run / "services" / session / "resume.json", {
        "training_state": relative(latest_path(cfg)), "optimizer_step": sampler["optimizer_step"],
        "policy_hash": sampler["policy_hash"],
        "source_config_hash": manifest["config_hash"], "target_config_hash": cfg["config_hash"],
    })
    event(run / "events.jsonl", "full_state_resume", step=sampler["optimizer_step"],
          message="Restored full front, sharded Adam, scheduler, per-rank RNG and sampler cursor")
    return sampler
