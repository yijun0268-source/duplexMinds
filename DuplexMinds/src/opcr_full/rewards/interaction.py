"""Observable text-frame interaction rewards, separate from the exact OPCR reward.

These are front-policy timing proxies; they do not measure synthesized speech.
"""

import math


def measure(spec, trace, task_success, config):
    if not spec:
        return {
            "available": False,
            "reason": "no_interaction_annotation",
            "R_interaction": 0.0,
        }
    if not trace:
        return {
            "available": False,
            "reason": "missing_frame_evidence",
            "R_interaction": 0.0,
        }
    if trace["frame_seconds"] != 0.08:
        raise ValueError("Interaction calibration expects 80 ms frames")
    end = trace["initial_user_end_frame"]
    start = trace.get("initial_user_start_frame", 0)
    bos = trace["bos_frames"]
    eos = trace["eos_frames"]
    content = trace["content_frames"]
    first = bos[0] if bos else None
    delta = first - end if first is not None else None
    window = config.get("response_window_frames", 13)
    early = any(start <= t < end for t in content)
    meaningful = first is not None and any(first <= t <= first + window for t in content)
    if spec.get("allow_tool_action_onset"):
        action = trace.get("function_start_frames", [])
        if action and (first is None or action[0] < first):
            first = action[0]
            delta = first - end
            meaningful = True
        early = early or any(start <= t < end for t in action)
    timely = delta is not None and 0 <= delta <= window and meaningful and not early
    if first is None or not meaningful or early or delta < 0:
        turn = -1.0
    elif delta <= window:
        turn = 1 - 0.5 * delta / window
    else:
        turn = -min(1.0, (delta - window) / window)
    timing = spec.get("measure_user_response_timing", True)
    parts = {"turn": turn} if timing else {}
    events = []
    for event in trace.get("overlap_events", []):
        kind = event["kind"]
        a = event["start_frame"]
        b = event["end_frame"]
        row = {"kind": kind, "start_frame": a, "end_frame": b, "eligible": True}
        if kind == "backchannel":
            completion = event.get("goal_completion_frame")
            if not event.get("continuation_required", False) or (
                completion is not None and completion < a + 3
            ):
                row.update(eligible=False, reason="no_verified_unfinished_content_at_injection")
                events.append(row)
                continue
            grace = config.get("backchannel_resume_window_frames", 6)
            deadline = min(b + grace, completion) if completion is not None else b + grace
            premature_stop = any(
                a <= t <= b + grace and (completion is None or t < completion) for t in eos
            )
            continuation = (completion is not None and completion <= b + grace) or sum(
                b <= t <= b + grace for t in content
            ) >= config.get("backchannel_min_continuation_tokens", 2)
            points = (
                [max((t for t in content if t < a), default=a)]
                + [t for t in content if a <= t <= deadline]
                + [deadline]
            )
            max_gap = max(y - x for x, y in zip(points, points[1:]))
            long_gap = max_gap > config.get("backchannel_max_content_gap_frames", 6)
            score = 1.0 if continuation and not premature_stop and not long_gap else -1.0
            row.update(
                score=score,
                premature_eos=premature_stop,
                continued=continuation,
                max_content_gap_frames=max_gap,
                excessive_gap=long_gap,
                false_stop=premature_stop or long_gap,
                goal_completion_frame=completion,
            )
        elif kind == "interruption":
            if (event.get("eligibility_measured_at_actual_audio_start") or event.get("eligibility_measured_before_injection")) and (
                not event.get("continuation_required")
                or event.get("goal_completion_frame", float("inf")) < a + 3
            ):
                row.update(
                    eligible=False,
                    reason="no_verified_continuing_speech_at_interruption",
                )
                events.append(row)
                continue
            deadline = config.get("interruption_stop_window_frames", 6)
            stop = next((t for t in eos if a <= t <= a + deadline), None)
            yielded = stop is not None and not any(stop < t < b for t in content)
            score = 1.0 if yielded else -1.0
            row.update(
                score=score,
                yielded=yielded,
                stop_delay_frames=stop - a if stop is not None else None,
            )
        else:
            raise ValueError("Unknown overlap annotation")
        events.append(row)
    for kind in ["backchannel", "interruption"]:
        values = [r["score"] for r in events if r["kind"] == kind and r["eligible"]]
        if values:
            parts[kind] = sum(values) / len(values)
    if timing and spec.get("pause_regions"):
        parts["pause"] = -1.0 if early else 1.0
    gated = {k: v if v < 0 else v * int(task_success) for k, v in parts.items()}
    weighted = {k: config.get(k + "_weight", 0.1) * v for k, v in gated.items()}
    bound = config.get("max_abs_auxiliary_reward", 0.3)
    total = max(-bound, min(bound, sum(weighted.values())))
    return {
        "available": True,
        "metric_scope": "text_channel_frames_not_audible_latency",
        "response_timing_available": timing,
        "frame_seconds": 0.08,
        "user_end_frame": end if timing else None,
        "first_bos_frame": bos[0] if bos else None,
        "first_response_action_frame": first if timing else None,
        "action_onset_includes_tools": bool(spec.get("allow_tool_action_onset")),
        "response_delay_frames": delta if timing else None,
        "response_delay_seconds": (delta * 0.08 if timing and delta is not None else None),
        "timely_response": timely if timing else None,
        "early_response": ((early or (delta is not None and delta < 0)) if timing else None),
        "missing_response": (first is None or not meaningful) if timing else None,
        "overlap_events": events,
        "scores_before_success_gate": parts,
        "weighted_components": weighted,
        "R_interaction": total,
    }
