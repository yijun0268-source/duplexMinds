"""Paired, task-stratified development comparisons with uncertainty."""

from collections import defaultdict
import random
from statistics import mean


def paired_comparison(before, after, weights, draws=2000):
    baseline = {g["task_id"]: g for g in before}
    pairs = defaultdict(list)
    for group in after:
        old = baseline.get(group["task_id"])
        if old is None or len(old.get("free", [])) != 4 or len(group.get("free", [])) != 4:
            continue
        row = {}
        for name, key in [("reward", "R_main"), ("success_rate", "S"), ("delegation_rate", "d")]:
            row[name] = mean(r[key] for r in group["free"]) - mean(r[key] for r in old["free"])
        pairs[group["task_type"]].append(row)
    counts = {kind: len(rows) for kind, rows in pairs.items()}
    if not all(pairs[kind] for kind in weights):
        return {"paired_tasks": sum(counts.values()), "counts": counts, "complete_type_coverage": False}
    rng = random.Random(1401)
    estimates = {name: sum(weights[k] * mean(v[name] for v in pairs[k]) for k in weights)
                 for name in ("reward", "success_rate", "delegation_rate")}
    boot = {name: [] for name in estimates}
    for _ in range(draws):
        sample = {k: rng.choices(pairs[k], k=len(pairs[k])) for k in weights}
        for name in estimates:
            boot[name].append(sum(weights[k] * mean(v[name] for v in sample[k]) for k in weights))
    intervals = {}
    for name, values in boot.items():
        values.sort()
        intervals[name] = [values[int(.025 * draws)], values[min(draws - 1, int(.975 * draws))]]
    return {"paired_tasks": sum(counts.values()), "counts": counts, "complete_type_coverage": True,
            "weighted_delta": estimates, "bootstrap_95_percent_interval": intervals,
            "method": "resample matched question groups within task types; fixed original type weights",
            "scope": "development evidence, not an independent final test"}
