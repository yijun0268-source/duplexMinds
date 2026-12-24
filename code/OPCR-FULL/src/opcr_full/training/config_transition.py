"""Narrow, explicit compatibility for an interaction curriculum change on resume.

The source checkpoint stays immutable. Optimizer, schedule, reward coefficients,
data order and model layout must be identical. A receipt binds the exception to
one source policy and update; a generic 'ignore config hash' switch is not used.
"""
from copy import deepcopy

from opcr_full.paths import digest, path, read

OVERLAY_KEYS = frozenset({"overlay_assets_path", "overlay_assets_sha256", "overlay_version",
                          "overlay_fraction", "backchannel_fraction", "interruption_fraction"})


def without_hash(cfg):
    result = deepcopy(cfg)
    result.pop("config_hash", None)
    return result


def validate_overlay_only_change(source, target):
    old, new = without_hash(source), without_hash(target)
    for candidate in (old, new):
        for key in OVERLAY_KEYS:
            candidate["interaction_reward"].pop(key, None)
    if old != new:
        raise ValueError("Resume transition may change only the optional interaction library and coverage")
    settings = target["interaction_reward"]
    if not 0 < settings.get("overlay_fraction", 0) <= .20:
        raise ValueError("Revised interaction coverage must be positive and at most 20%")
    if abs(settings["backchannel_fraction"] + settings["interruption_fraction"]
           - settings["overlay_fraction"]) > 1e-9:
        raise ValueError("Interaction fractions do not sum to total coverage")


def transition_path(cfg, source_hash):
    return path(cfg["run"]["directory"]) / "config_transitions" / (
        source_hash + "_to_" + cfg["config_hash"] + ".json")


def validate_resume_config(cfg, manifest):
    if manifest["config_hash"] == cfg["config_hash"]:
        return None
    receipt = read(transition_path(cfg, manifest["config_hash"]))
    source = receipt["source_config"]
    if (receipt.get("schema_version") != "interaction_only_resume_v1"
            or receipt.get("target_config_hash") != cfg["config_hash"]
            or digest(without_hash(source)) != manifest["config_hash"]
            or receipt.get("source_config_hash") != manifest["config_hash"]
            or receipt.get("source_optimizer_step") != manifest["optimizer_step"]
            or receipt.get("source_policy_hash") != manifest["policy_hash"]):
        raise ValueError("Resume transition does not match this checkpoint and target configuration")
    validate_overlay_only_change(source, cfg)
    return receipt
