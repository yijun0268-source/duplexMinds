"""Score four synthetic replies with the real OPCR group scorer, entirely on CPU."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/OPCR-FULL/src"))

from opcr_full.paths import digest
from opcr_full.rollout.scoring import score_group


def score_turn(probe_successes):
    """Vary the front model's success rate while holding the four replies fixed."""
    if probe_successes not in range(5):
        raise ValueError("Expected 0 to 4 successful probes")

    task = {
        "id": "example",
        "task_family": "world_knowledge",
        "task_type": "knowledge_qa",
    }
    cfg = {
        "opcr": {
            "K": 4, "G": 4, "reward_version": "verified_handoff_v2",
            "alpha": 0.5, "lambda_cost": 0.1,
        },
        "interaction_reward": {"auxiliary_advantage_limit": 0.1},
    }
    cfg["config_hash"] = digest(cfg)
    policy = "example-policy"
    probes = [
        {"policy_hash": policy, "verifier_report": {"success": int(i < probe_successes)}}
        for i in range(cfg["opcr"]["K"])
    ]

    # Supply example verdicts directly, with no external judge or tool calls.
    def reply(label, success, calls, useful):
        return {
            "label": label, "policy_hash": policy, "N": calls,
            "verifier_report": {"success": success, "useful_handoff": useful},
        }

    candidates = [
        reply("Direct, correct", 1, 0, 0),
        reply("Useful handoff, correct", 1, 1, 1),
        reply("Unused handoff, correct", 1, 1, 0),
        reply("Direct, incorrect", 0, 0, 0),
    ]
    return score_group(task, probes, candidates, cfg, policy, "example-group")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-successes", type=int, default=1, choices=range(5),
                        help="Number of successful answers without delegation (default 1)")
    result = score_turn(parser.parse_args().probe_successes)
    print(f"Autonomous success rate = {result['p_hat']:.0%}")
    print(f"{'Candidate':<26} {'Reward':>7} {'Advantage':>10}")
    for row in result["free"]:
        print(f"{row['label']:<26} {row['R_main']:>7.3f} {row['advantage']:>+10.3f}")


if __name__ == "__main__":
    main()
