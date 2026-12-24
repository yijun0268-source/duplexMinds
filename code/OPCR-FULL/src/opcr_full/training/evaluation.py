"""A fixed development panel for paired before/after learning checks.

No development trajectory enters an optimizer request. Seeds, task identities,
input repairs and scoring stay fixed across checkpoints, except current-policy K.
"""

import json
from collections import defaultdict
import time

from opcr_full.data.loader import adapt
from opcr_full.paths import dump, path, sha, digest, read
from opcr_full.runtime.telemetry import summarize_groups


def evaluation_identity(cfg, state, sources=None):
    from opcr_full.config import source_hashes
    sources = source_hashes() if sources is None else sources
    critical = {k: v for k, v in sources.items() if any(part in k for part in (
        "/models/", "/rewards/", "/data/", "/judging/", "/rollout/environment.py",
        "/rollout/scoring.py", "/rollout/backbrain.py", "DPO/prompt_v2.py", "inference_voicechat/",
    ))}
    return {"policy_hash": state["policy_hash"], "config_hash": cfg["config_hash"],
            "data_sha256": cfg["evaluation"]["sha256"], "generation_sources_hash": digest(critical)}


def evaluate(cfg, collector, state, training_tasks, session, *, force=False):
    spec = cfg.get("evaluation", {})
    step = state["optimizer_step"]
    if not spec.get("enabled") or (not force and step not in spec["at_updates"]):
        return
    run = path(cfg["run"]["directory"], write=True)
    output = run / "evaluation" / f"step_{step:06d}"
    if sha(spec["data"]) != spec["sha256"]:
        raise ValueError("Fixed diagnostic panel changed")
    identity = evaluation_identity(cfg, state)
    identity_file = output / "identity.json"
    cached_file = output / "samples/groups.json"
    if identity_file.exists():
        if read(identity_file) != identity:
            raise ValueError("Cannot mix evaluation data, policy, configuration or generation code")
    elif cached_file.exists():
        raise ValueError("Existing evaluation lacks a verified generation identity")
    else:
        dump(identity_file, identity)
    if (output / "metrics.json").exists():
        return
    cached_groups = read(cached_file) if cached_file.exists() else []
    tasks = [adapt(json.loads(line), expected_split="diagnostic") for line in path(spec["data"]).open()]
    train_groups = {t["provenance"]["split_group"] for t in training_tasks}
    if train_groups & {t["provenance"]["split_group"] for t in tasks}:
        raise ValueError("Diagnostic panel shares sessions with this GRPO training set")
    dump(run / "status.json", {
        "stage": "evaluating", "time": time.time(), "optimizer_step": step,
        "data_seen": state["cursor"], "data_total": len(training_tasks), "session": session,
        "evaluation_tasks": len(tasks),
    })
    collector.prepare(state["checkpoint"], state["policy_hash"], prepare_reference=False)
    groups, records = collector.collect(tasks, output / "samples", "fixed_diagnostic",
                                        for_training=False, resume_groups=cached_groups)
    if records:
        raise RuntimeError("Evaluation unexpectedly produced optimizer records")
    types = defaultdict(list)
    for group in groups:
        types[group["task_type"]].append(group)
    metrics = summarize_groups(groups)
    by_type = {kind: summarize_groups(values) for kind, values in types.items()}
    weights = spec["type_weights"]
    # Missing/unresolved groups stay visible; no successful-only evaluation.
    weighted = {}
    if all(by_type.get(kind, {}).get("reward") is not None for kind in weights):
        for key in ("reward", "success_rate", "delegation_rate"):
            weighted[key] = sum(weights[kind] * by_type[kind][key] for kind in weights)
    metrics.update(
        optimizer_step=step, policy_hash=state["policy_hash"],
        data_sha256=spec["sha256"], by_type=by_type, weighted=weighted,
        scope="fixed_GRPO_development_panel_not_sealed_test", same_sampling_seeds=True,
        no_optimizer_trajectories=True, reward_version=cfg["opcr"].get("reward_version", "opcr_v1"),
        resolved_task_coverage=sum(len(g.get("free", [])) == 4 for g in groups) / len(tasks),
        unresolved_policy="No fabricated zero/one verdicts; means use resolved candidates, with coverage reported",
    )
    baseline = run / "evaluation/step_000000/samples/groups.json"
    if step and baseline.exists():
        from .comparison import paired_comparison
        metrics["paired_vs_initial"] = paired_comparison(json.loads(baseline.read_text()), groups, weights)
    dump(output / "metrics.json", metrics)
    for file in (output / "samples").rglob("*.pt"):
        file.unlink()
