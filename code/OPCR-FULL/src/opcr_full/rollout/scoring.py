"""Finalize generated trajectories, then score complete same-policy groups."""

from opcr_full.errors import InfrastructureError, UnresolvedVerdict
from opcr_full.paths import dump, path
from opcr_full.rewards.world import needs_probe, world_reward, handoff_reward
from opcr_full.rewards.advantages import group_advantages
from opcr_full.rewards.interaction import measure
from .environment import TurnEnvironment


def verify_trajectory(task, record, service, cfg):
    if not record.get("valid"):
        if record.get("failure_origin") == "unresolved_judgment":
            raise UnresolvedVerdict(record["error"], record.get("judge_request_path"))
        raise InfrastructureError(record.get("error", "Invalid generation"))
    context = record.pop("verification_context")
    env = TurnEnvironment(task, service, execution_mode=cfg["opcr"].get("backbrain_execution", "legacy_fixture"))
    for key in ("events", "state", "internal_calls", "delegate_count", "submitted"):
        setattr(env, key, context[key])
    env.fixture_used = set(context["fixture_used"])
    use_handoff = cfg["opcr"].get("reward_version", "opcr_v1") == "verified_handoff_v2"
    report = env.verify(
        record["messages"], context["finished"], context["malformed"],
        assess_handoff=use_handoff and record["rollout_type"] == "free" and needs_probe(task),
        autonomous_probe=record["rollout_type"] == "probe",
    )
    if record["rollout_type"] == "probe" and record["N"]:
        report.update(
            success=0,
            reason="Autonomous probe attempted forbidden backbrain delegation",
        )
    trace = record["interaction_trace"]
    if report["success"] and trace["eos_frames"]:
        for event in trace["overlap_events"]:
            if trace["eos_frames"][-1] >= event["start_frame"]:
                event["goal_completion_frame"] = trace["eos_frames"][-1]
    interaction = (
        measure(
            record.pop("interaction_spec"),
            trace,
            report["success"],
            cfg["interaction_reward"],
        )
        if cfg["interaction_reward"]["enabled"]
        else {"R_interaction": 0.0}
    )
    record.update(
        verifier_report=report,
        failure_origin=report["failure_origin"],
        interaction=interaction,
        verification_pending=False,
    )
    dump(record["session_trace_path"], record)
    return record


def score_group(task, probes, candidates, cfg, policy_hash, group_id):
    expected_k = cfg["opcr"]["K"] if needs_probe(task) else 0
    if len(probes) != expected_k or len(candidates) != cfg["opcr"]["G"]:
        raise ValueError("Incomplete probe/candidate group")
    if any(r["policy_hash"] != policy_hash for r in probes + candidates):
        raise ValueError("Mixed policy versions within one question")
    scores = [r["verifier_report"]["success"] for r in probes]
    if any(type(s) is not int or s not in (0, 1) for s in scores):
        raise InfrastructureError("Unresolved probe verdict")
    p_hat = sum(scores) / expected_k if expected_k else None
    main, auxiliary, successes = [], [], []
    for row in candidates:
        report = row["verifier_report"]
        success = report["success"]
        call = report.get("call_reward")
        if expected_k:
            reward = handoff_reward if cfg["opcr"].get("reward_version") == "verified_handoff_v2" else world_reward
            extra = {"useful_handoff": report["useful_handoff"]} if reward is handoff_reward else {}
            parts = reward(
                success,
                p_hat,
                row["N"],
                cfg["opcr"]["alpha"],
                cfg["opcr"]["lambda_cost"],
                **extra,
            )
        else:
            value = (
                call["main_reward"]
                if task["task_type"] == "agent_native_call" and call
                else float(success)
            )
            if value is None:
                raise InfrastructureError("Unresolved native tool-argument score")
            parts = {
                "S": success,
                "p_hat": None,
                "N": row["N"],
                "d": int(row["N"] > 0),
                "R_task": value,
                "R_capability": 0.0,
                "R_cost": 0.0,
                "R_main": value,
            }
        interaction = row.get("interaction", {}).get("R_interaction", 0.0)
        row.update(
            parts,
            R_total=parts["R_main"],
            R_interaction=interaction,
            R_tool_name=call["tool_name_reward"] if call else None,
            R_tool_args=call["argument_reward"] if call else None,
            K=expected_k,
            G=cfg["opcr"]["G"],
            probe_scores=scores,
            task_id=task["id"],
            task_type=task["task_type"],
            group_id=group_id,
            policy_config_hash=cfg["config_hash"],
        )
        main.append(parts["R_main"])
        auxiliary.append(interaction)
        successes.append(bool(success))
    advantage = group_advantages(
        main,
        auxiliary,
        successes,
        auxiliary_limit=cfg["interaction_reward"]["auxiliary_advantage_limit"],
    )
    # Cost differences alone do not identify a productive answer/delegation.
    # Keep the real rewards in telemetry, but do not teach empty acknowledgement
    # as the winner of an entirely failed world/backbrain group. Native tools
    # retain their independent name/argument partial-credit learning signal.
    no_verified_progress = (
        expected_k
        and cfg["opcr"].get("reward_version") == "verified_handoff_v2"
        and not any(successes)
        and not any(row.get("H", 0) and row["R_main"] > 0 for row in candidates)
    )
    if no_verified_progress:
        advantage.update(
            advantages=[0.0] * len(candidates),
            business_advantages=[0.0] * len(candidates),
            auxiliary_advantages=[0.0] * len(candidates),
            usable=False,
            exclusion_reason="no_positive_verified_progress",
        )
    for i, row in enumerate(candidates):
        row.update(
            advantage=advantage["advantages"][i],
            business_advantage=advantage["business_advantages"][i],
            auxiliary_advantage=advantage["auxiliary_advantages"][i],
            valid_for_training=advantage["usable"],
        )
    return {
        "task_id": task["id"],
        "task_type": task["task_type"],
        "group_id": group_id,
        "policy_hash": policy_hash,
        "K": expected_k,
        "G": cfg["opcr"]["G"],
        "p_hat": p_hat,
        "probe_scores": scores,
        "probe": probes,
        "free": candidates,
        "advantages": advantage,
        "valid_for_training": True,
        "policy_gradient_usable": advantage["usable"],
    }
