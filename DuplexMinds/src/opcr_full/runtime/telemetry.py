"""Low-volume process and GPU telemetry for the read-only DSW dashboard."""

import csv
import subprocess
import time


def hardware():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return [
            {
                "index": int(r[0]),
                "name": r[1].strip(),
                "memory_total_mib": int(r[2]),
                "memory_used_mib": int(r[3]),
                "utilization": int(r[4]),
            }
            for r in csv.reader(result.stdout.splitlines())
        ]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def summarize_groups(groups):
    rows = [r for g in groups for r in g["free"]]

    def average(key):
        values = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return sum(values) / len(values) if values else None

    capabilities = {}
    for group in groups:
        value = capabilities.setdefault(group["task_type"], {"count": 0, "success": 0})
        value["count"] += len(group["free"])
        value["success"] += sum(r["S"] for r in group["free"])
    return {
        "time": time.time(),
        "groups": len(groups),
        "free_rollouts": len(rows),
        "probes": sum(len(g["probe"]) for g in groups),
        "reward": average("R_main"),
        "task_reward": average("R_task"),
        "capability_reward": average("R_capability"),
        "cost_reward": average("R_cost"),
        "interaction_reward": average("R_interaction"),
        "success_rate": average("S"),
        "delegation_rate": average("d"),
        "useful_handoff_rate": average("H"),
        "tool_name_reward": average("R_tool_name"),
        "tool_argument_reward": average("R_tool_args"),
        "usable_groups": sum(g["policy_gradient_usable"] for g in groups),
        "unresolved_groups": sum(bool(g.get("needs_review")) for g in groups),
        "no_progress_groups": sum(g.get("advantages", {}).get("exclusion_reason") == "no_positive_verified_progress"
                                  for g in groups),
        "by_type": capabilities,
    }
