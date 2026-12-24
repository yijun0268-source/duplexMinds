"""Deterministic audio overlays attached to original tasks, never separate tasks."""

from copy import deepcopy
from functools import lru_cache

from opcr_full.paths import digest, read, sha


@lru_cache(maxsize=4)
def auxiliary_assets(filename="OPCR/data/interaction/turn_aux/assets.json", expected_sha=None):
    if expected_sha and sha(filename) != expected_sha:
        raise ValueError("Interaction library changed after configuration was pinned")
    return read(filename)


def overlap_for_task(task, config):
    if not config.get("enabled", False) or not config.get("original_task_overlays", False):
        return []
    filename = config.get("overlay_assets_path")
    if filename:
        assets = auxiliary_assets(filename, config.get("overlay_assets_sha256"))
        if assets.get("schema_version") != "opcr_interaction_assets_v2":
            raise ValueError("Unsupported interaction asset version")
        selected = assets["assignments"].get(task["id"])
        if not selected:
            return []
        variant = next(v for v in assets["variants"] if v["id"] == selected["variant_id"])
        if variant["kind"] != selected["kind"]:
            raise ValueError("Interaction assignment and variant disagree")
        return [{**deepcopy(variant), "variant_id": variant["id"],
                 "after_content_tokens": selected["after_content_tokens"],
                 "require_unfinished_content_before_injection": True}]
    # Keep historical configuration replayable; current training uses the
    # versioned random-sample library above.
    bucket = int(digest([231107, task["id"]])[:8], 16) % 100
    kind = "backchannel" if bucket < 20 else "interruption" if bucket < 40 else None
    return (
        [dict(deepcopy(auxiliary_assets()[kind]), kind=kind, after_content_tokens=10)]
        if kind
        else []
    )


def injection_ready(*, now, audio_end, content_frames, last_eos, threshold,
                    active=False, queued=False, awaiting_result_end=False):
    """Only perturb ongoing speech, never finished answers or tool observations."""
    return (not active and not queued and not awaiting_result_end and now >= audio_end
            and last_eos is None and len(content_frames) >= threshold
            and bool(content_frames) and 0 < now - content_frames[-1] <= 3)
