"""Validate algorithm, batch size and exclusive ownership of all sixteen GPUs."""

import math
import re
import yaml

from .paths import WORK, digest, path

DEFAULT = "code/OPCR-FULL/configs/train.yaml"


def validate(cfg):
    if cfg.get("schema_version") != "opcr_full_training_v1":
        raise ValueError("Unknown configuration schema")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", cfg["run"]["name"]):
        raise ValueError("Run name must be a safe directory name")
    algorithm = cfg["opcr"]
    if algorithm.get("backbrain_execution", "legacy_fixture") not in {"legacy_fixture", "reference_blind_v3"}:
        raise ValueError("Unknown backbrain execution mode")
    if algorithm.get("reward_version", "opcr_v1") not in {"opcr_v1", "verified_handoff_v2"}:
        raise ValueError("Unknown, unversioned reward definition")
    if algorithm["K"] != 4 or algorithm["G"] != 4:
        raise ValueError("This experiment requires K=4 and G=4")
    parameters = (algorithm["alpha"], algorithm["lambda_cost"])
    if parameters not in {(0.5, 0.1), (0.3, 0.3)}:
        raise ValueError("Use an approved reward parameter pair: (0.5, 0.1) or (0.3, 0.3)")
    if parameters == (0.3, 0.3) and algorithm.get("reward_version") != "verified_handoff_v2":
        raise ValueError("Balanced rewards require verified_handoff_v2")
    train = cfg["training"]
    if train["save_every_updates"] != 20 or not train["weights_only"]:
        raise ValueError("Save weights only, every twenty optimizer updates")
    if train["save_state_every_updates"] != 10 or train["retained_training_states"] != 1:
        raise ValueError("Save full training state every ten updates; retain only the latest")
    if train["microbatch"] != 1:
        raise ValueError("Native variable-length replay currently supports microbatch=1")
    batch = train["world_size"] * train["microbatch"] * train["gradient_accumulation_steps"]
    if batch != train["global_effective_trajectories"] or batch % algorithm["G"]:
        raise ValueError("Global batch must contain complete GRPO groups")
    if train["epochs"] != 1:
        raise ValueError("This experiment is one shuffled epoch")
    roles = {"trainer": 0, "policy": 0, "judge": 0, "reference": 0}
    for node in cfg["cluster"]["nodes"]:
        occupied = []
        for role, devices in node["devices"].items():
            if role not in roles or any(type(x) is not int or x not in range(8) for x in devices):
                raise ValueError("Invalid GPU role or GPU index")
            roles[role] += len(devices)
            occupied.extend(devices)
        if sorted(occupied) != list(range(8)):
            raise ValueError("Every node must assign each GPU exactly once")
    if roles != {"trainer": 8, "policy": 5, "judge": 2, "reference": 1}:
        raise ValueError("Expected 8 training / 5 policy / 2 judge / 1 reference GPUs")
    if train["world_size"] != roles["trainer"]:
        raise ValueError("Trainer rank count differs from GPU allocation")
    model = cfg["model"]
    if model["initial_checkpoint"] != model["reference_checkpoint"]:
        raise ValueError("Frozen KL reference must equal this run's immutable initial policy base")
    if "lora" in cfg or model.get("lora") is not False:
        raise ValueError("This package trains the full front, without adapters")
    if model.get("trainable_parameters") != 10089163648 or not model.get("freeze_tts"):
        raise ValueError("Train all 10,089,163,648 front parameters; retain the official TTS")
    if model.get("precision") != "fp32_compute_fp32_master":
        raise ValueError("Sampling and FSDP replay use the same FP32 policy")
    from opcr_full.models.distributions import temperatures
    temperatures(cfg["sampling"])
    grace = cfg["sampling"].get("eos_grace_frames", 0)
    if type(grace) is not int or not 0 <= grace <= 100:
        raise ValueError("EOS grace must be an integer number of frames in [0, 100]")
    if grace and cfg["sampling"]["silence_frames"] < grace:
        raise ValueError("Silence timeout must not bypass the EOS/function-channel grace")
    if cfg["sampling"].get("function_protocol", "unconstrained") not in {"unconstrained", "boundary_v1"}:
        raise ValueError("Unknown function channel protocol")
    if cfg["sampling"]["top_p"] != 1:
        raise ValueError("Native sampling/replay requires top_p=1")
    if not cfg["runtime"]["defer_verification"]:
        raise ValueError("This pipeline requires final verification outside the generation worker")
    if cfg["judge"]["backend"] != "transformers" or cfg["judge"]["thinking"]:
        raise ValueError("Use the validated batched Transformers judge with thinking disabled")
    if not 0 <= cfg["interaction_reward"]["auxiliary_advantage_limit"] <= 0.1:
        raise ValueError("Interaction advantage limit must be in [0, 0.1]")
    for key in ("learning_rate", "kl_beta", "clip_epsilon"):
        if not math.isfinite(train[key]) or train[key] < 0:
            raise ValueError(f"Invalid training parameter: {key}")
    for value in (cfg["run"]["directory"], cfg["run"]["weights_directory"], cfg["run"]["state_directory"]):
        path(value, write=True)
    if not path(cfg["run"]["weights_directory"]).is_relative_to(path("code/hf")):
        raise ValueError("Weights must be stored in code/hf")
    if not path(cfg["run"]["state_directory"]).is_relative_to(path("code/hf")):
        raise ValueError("Complete recovery states must also be stored in code/hf")
    return cfg


def load_config(filename=DEFAULT):
    cfg = validate(yaml.safe_load(path(filename).read_text()))
    cfg["config_hash"] = digest(cfg)
    return cfg


def source_hashes():
    from .paths import sha, ROOT

    files = sorted((WORK / "src").rglob("*.py"))
    files += sorted((WORK / "src/opcr_full/judging/prompt_templates").glob("*.md"))
    files += [
        ROOT / "DPO/prompt_v2.py",
        ROOT / "inference_voicechat/run_audio_inference.py",
        ROOT / "inference_voicechat/nemo_ppu_compat.py",
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}
