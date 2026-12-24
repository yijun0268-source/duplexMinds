"""Public entry points. Validation and planning never load a GPU model."""

import argparse
from collections import Counter
import importlib.metadata
import json

from .config import DEFAULT, load_config
from .paths import dump, path, sha


def validate_inputs(cfg, deep=False):
    from .data.loader import load_tasks
    from .rewards.world import needs_probe

    rows = load_tasks(cfg["data"]["train"], cfg["data"]["sha256"])
    if len(rows) != cfg["data"]["expected_turns"]:
        raise ValueError("Dataset row count differs from the manifest")
    checkpoint = path(cfg["model"]["initial_checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError("Configured immutable initial policy base is missing")
    if deep and sha(checkpoint) != cfg["model"]["checkpoint_sha256"]:
        raise ValueError("Configured immutable initial policy base hash mismatch")
    audio = {}
    for task in rows:
        for message in task["model_input"]["messages"]:
            if message.get("audio"):
                audio[message["audio"]["path"]] = message["audio"]
    missing = [name for name in audio if not path(name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} audio files")
    overlay_report = None
    settings = cfg["interaction_reward"]
    if settings.get("overlay_assets_path"):
        from .data.interaction_assets import auxiliary_assets
        assets = auxiliary_assets(settings["overlay_assets_path"], settings["overlay_assets_sha256"])
        if assets["data_sha256"] != cfg["data"]["sha256"]:
            raise ValueError("Interaction assignment covers a different training dataset")
        if not set(assets["assignments"]).issubset({r["id"] for r in rows}):
            raise ValueError("Interaction assignment contains unknown training tasks")
        ratio = len(assets["assignments"]) / len(rows)
        if not 0 < ratio <= .20 or abs(ratio - settings["overlay_fraction"]) > .001:
            raise ValueError("Interaction task coverage differs from the approved fraction")
        variants = {v["id"]: v for v in assets["variants"]}
        for selection in assets["assignments"].values():
            if variants[selection["variant_id"]]["kind"] != selection["kind"]:
                raise ValueError("Interaction kind and selected variant differ")
        for variant in variants.values():
            if sha(variant["audio"]["path"]) != variant["audio"]["sha256"]:
                raise ValueError("Interaction audio is missing or changed")
        overlay_report = {"selected_tasks": len(assets["assignments"]),
                          "fraction": ratio, "variants": len(variants), "counts": assets["counts"]}
    return {
        "passed": True,
        "training_launched": False,
        "tasks": len(rows),
        "probe_tasks": sum(needs_probe(r) for r in rows),
        "audio_files": len(audio),
        "by_type": dict(Counter(r["task_type"] for r in rows)),
        "protected_base_hash_verified": deep,
        "config_hash": cfg["config_hash"],
        "interaction_overlays": overlay_report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="Print the resource/algorithm plan; do not start workers")
    validate = commands.add_parser("validate", help="Validate training data and files on CPU")
    validate.add_argument("--deep", action="store_true", help="Also hash the protected SFT initialization")
    launch = commands.add_parser(
        "launch", help="Explicitly start both DLC nodes and one training epoch"
    )
    launch.add_argument(
        "--resume",
        action="store_true",
        help="Restore latest complete FSDP/Adam/scheduler/RNG/sampler checkpoint",
    )
    commands.add_parser("stop", help="Request stop after the current update commits")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "plan":
        result = {
            "algorithm": cfg["opcr"],
            "cluster": cfg["cluster"],
            "training": cfg["training"],
            "data": cfg["data"],
            "weights": cfg["run"]["weights_directory"],
            "training_launched": False,
        }
    elif args.command == "validate":
        result = validate_inputs(cfg, args.deep)
    elif args.command == "launch":
        validate_inputs(cfg, deep=True)
        from .runtime.cluster import launch

        result = launch(cfg, args.config, args.resume)
    else:
        stop = path(cfg["run"]["directory"], write=True) / "STOP"
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.touch()
        result = {"stop_requested": True, "scope": "after the current committed update"}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
