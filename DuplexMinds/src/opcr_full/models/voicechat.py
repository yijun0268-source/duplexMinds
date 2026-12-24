"""Actual VoiceChat policy sampling and differentiable audio-conditioned replay.

Uses the existing DPO model and tokenizer, preserving the two native channels.
No task answer, simulator preference or verifier field is passed to the model.
"""

from collections import deque
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import sys
import time
from opcr_full.paths import ROOT, WORK, path, dump, sha, digest
from opcr_full.errors import InfrastructureError, UnresolvedVerdict
from opcr_full.rollout.protocol import parse_calls
from opcr_full.models.distributions import temperatures, logprobs, function_logprobs
from opcr_full.models.termination import eos_ready, overlap_fits


def load_front(checkpoint, device, report, precision="bf16_compute_fp32_master"):
    sys.path.insert(0, str(ROOT / "inference_voicechat"))
    from run_audio_inference import load_model

    front = load_model(device, report)
    if precision == "fp32_compute_fp32_master":
        enable_fp32_compute(front)
    restore(front, checkpoint)
    return front


def restore(front, checkpoint):
    import torch
    from safetensors import safe_open

    checkpoint = path(checkpoint)
    prefix = "stt_model." if checkpoint.name == "model.safetensors" else "front."
    with safe_open(checkpoint, framework="pt", device="cpu") as source, torch.no_grad():
        keys = set(source.keys())
        for name, p in front.named_parameters():
            value = source.get_tensor(prefix + name)
            if value.shape != p.shape:
                raise ValueError("Checkpoint tensor shape mismatch: " + name)
            p.copy_(value.to(p.device, p.dtype))
        for name, b in front.named_buffers():
            if prefix + name in keys:
                b.copy_(source.get_tensor(prefix + name).to(b.device, b.dtype))
    front.eval().requires_grad_(False)


def enable_fp32_compute(front):
    """Same modules and parameter names; FP32 compute for stable native replay."""
    if getattr(front, "opcr_fp32_compute", False):
        return front
    front.float()
    frontend = front.perception.preprocessor
    original = frontend.forward

    def forward(input_signal, length):
        features, lengths = original(input_signal, length)
        return (features.float(), lengths)

    frontend.forward = forward
    front.opcr_fp32_compute = True
    return front


def configure_fp32(front, checkpoint):
    enable_fp32_compute(front)
    restore(front, checkpoint)
    return front


def render(task, allowed):
    from opcr_full.models.history import render as render_turn

    return render_turn(task, allowed)


def waveform(message):
    import soundfile as sf
    import torch
    import torchaudio

    audio = message.get("audio")
    if not audio:
        raise InfrastructureError("User turn has no verified audio")
    p = path(audio["path"])
    try:
        if sha(p) != audio["sha256"]:
            raise InfrastructureError("Audio checksum mismatch")
        signal, sr = sf.read(p, dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as e:
        raise InfrastructureError("User audio could not be read: " + str(e)) from e
    signal = torch.from_numpy(signal.mean(axis=1).copy())
    if sr != 16000:
        signal = torchaudio.functional.resample(signal, sr, 16000)
    return signal


class VoiceChatPolicy:

    def __init__(self, front, checkpoint, config, device="cuda:0", identity=None, service=None):
        self.front = front
        self.config = config
        self.device = device
        self.checkpoint = str(checkpoint)
        self.identity = identity or sha(checkpoint)
        self.service = service

    def sample(self, task, allow_backbrain, seed, directory, greedy=False):
        import torch
        from transformers import DynamicCache

        directory = path(directory, write=True)
        directory.mkdir(parents=True, exist_ok=True)
        m = self.front
        text_temperature, function_temperature = temperatures(self.config["sampling"])
        m.eval()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        started = time.monotonic()
        if task.get("schema_version") != "grpo_turn_v1":
            raise ValueError("Only native turn-level data is supported")
        from opcr_full.rollout.environment import TurnEnvironment

        env = TurnEnvironment(task, self.service,
            count_invalid_tool_attempts=self.config["opcr"].get("count_invalid_tool_attempts", False),
            execution_mode=self.config["opcr"].get("backbrain_execution", "legacy_fixture"))
        from opcr_full.data.schema import model_view

        messages = deepcopy(model_view(task)["messages"])
        prompt_ids = (
            [m.text_bos_id]
            + m.tokenizer.text_to_ids(render(task, allow_backbrain))
            + [m.text_eos_id]
        )
        p = len(prompt_ids)
        frame = m.lm_frame_duration_s
        if p > self.config["sampling"].get("max_prompt_tokens", 100000):
            raise InfrastructureError(
                "Prompt exceeds declared context budget; history was not truncated"
            )
        audio_frames = math.ceil(self.config["sampling"]["max_seconds"] / frame)
        total = p + audio_frames
        from opcr_full.models.history import prepare, tool_text

        history = prepare(task, m, waveform, audio_frames)
        audio_frames = history["horizon_frames"]
        total = p + audio_frames
        wave = history["wave"]
        tool_input = history["tool_text"]
        context_length = p + history["frames"]
        audio_end = p + history["audio_end"]
        initial_audio_end = audio_end
        audio_events = [
            dict(e, start_frame=e["start_frame"] + p, end_frame=e["end_frame"] + p)
            for e in history["audio_events"]
        ]
        overlaps = deepcopy(task["user_simulator"].get("overlaps", []))
        from opcr_full.data.interaction_assets import overlap_for_task, injection_ready

        overlaps = overlap_for_task(task, self.config.get("interaction_reward", {}))
        if not allow_backbrain and not self.config["sampling"].get("probe_overlays", True):
            # Capability probes estimate knowledge of the original question;
            # a synthetic interruption is not evidence of missing knowledge.
            overlaps = []
        interaction_events = []
        skipped_overlaps = []
        bos_frames = []
        eos_frames = []
        content_frames = []
        function_start_frames = []
        pad = m.text_pad_id
        sotc, eotc, eotr = m._get_function_call_special_tokens()
        text = torch.full((total,), pad, dtype=torch.long, device=self.device)
        function = text.clone()
        masks = torch.zeros((2, total), dtype=torch.bool, device=self.device)
        function_states = torch.zeros(total, dtype=torch.uint8, device=self.device)
        function_protocol = self.config["sampling"].get("function_protocol", "unconstrained")
        logps = torch.zeros((2, total), dtype=torch.float32, device=self.device)
        text[p:context_length] = torch.tensor(history["text"], dtype=torch.long, device=self.device)
        function[p:context_length] = torch.tensor(
            history["function"], dtype=torch.long, device=self.device
        )
        queue = deque()
        active = False
        call_tokens = []
        spoken_tokens = []
        malformed = False
        awaiting_eotr = bool(tool_input)
        eotr_wait_frames = 0
        eotr_frames = []
        response_spans = []
        last_eos = None
        last_function = -1
        eos_grace = self.config["sampling"].get("eos_grace_frames", 0)
        if tool_input:
            queue.extend(m.tokenizer.text_to_ids(tool_input))
            response_spans.append({"start": context_length, "end": context_length + len(queue), "source": "visible_history"})
            audio_end = context_length + len(queue)
            initial_audio_end = audio_end
        silence = 0
        spoke = False
        finished = False
        tool_budget = 0
        cut = total

        def decoded():
            excluded = {pad, m.text_bos_id, m.text_eos_id}
            return m.tokenizer.ids_to_text([x for x in spoken_tokens if x not in excluded]).strip()

        def assistant(calls=None):
            nonlocal spoken_tokens
            value = {"role": "assistant", "content": decoded()}
            if calls:
                value["tool_calls"] = calls
            if value["content"] or calls:
                messages.append(value)
            spoken_tokens = []

        def encode():
            acoustic, _ = m.perception(
                input_signal=wave,
                input_signal_length=torch.tensor([wave.shape[1]], device=self.device),
            )
            return torch.cat(
                [
                    m.embed_tokens(torch.tensor([prompt_ids], device=self.device)),
                    acoustic,
                ],
                dim=1,
            )

        try:
            with (
                torch.no_grad(),
                torch.autocast(
                    "cuda",
                    dtype=torch.bfloat16,
                    enabled=not getattr(m, "opcr_fp32_compute", False),
                ),
            ):
                observations = encode()
                cache = DynamicCache(config=m.llm.config)
                prefix_y = torch.nn.functional.pad(
                    text[: context_length - 1], (1, 0), value=pad
                ).view(1, -1)
                prefix_f = torch.nn.functional.pad(
                    function[: context_length - 1], (1, 0), value=pad
                ).view(1, -1)
                inputs = m.fusion_module(
                    agent_text_embeds=m.embed_tokens(prefix_y),
                    user_audio_embeds=observations[:, :context_length],
                    function_embeds=m.embed_tokens(prefix_f),
                )
                cache = m.llm(
                    inputs_embeds=inputs,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                ).past_key_values
                for t in range(context_length, total):
                    if (
                        overlaps
                        and injection_ready(
                            now=t - p, audio_end=audio_end - p,
                            content_frames=[f for f in content_frames if f > last_function - p],
                            last_eos=last_eos, threshold=overlaps[0]["after_content_tokens"],
                            active=active, queued=bool(queue), awaiting_result_end=awaiting_eotr,
                        )
                    ):
                        event = overlaps.pop(0)
                        eligibility = None
                        if event.get("require_unfinished_content_before_injection"):
                            prefix = " ".join(
                                [m.get("content", "") for m in messages[env.history_count:]
                                 if m["role"] == "assistant"] + [decoded()]
                            )
                            eligibility = self.service.request(
                                "continuation", {"question": task["user_question"], "spoken_prefix": prefix}
                            )
                        if eligibility is not None and not eligibility["continuation_required"]:
                            skipped_overlaps.append({
                                "kind": event["kind"], "variant_id": event.get("variant_id"),
                                "frame": t - p, "reason": "content_already_complete_before_injection",
                                "continuation_evidence": eligibility["request_path"],
                            })
                        else:
                            signal = waveform(event)
                            lead = self.config.get("interaction_reward", {}).get(
                                "injection_lead_frames", 2
                            )
                            begin = (t - p + lead) * 1280
                            end = begin + len(signal)
                            reserve = max(eos_grace, self.config.get("interaction_reward", {}).get("response_window_frames", 13))
                            if not overlap_fits(begin, end, audio_frames * 1280, reserve):
                                skipped_overlaps.append({
                                    "kind": event["kind"], "frame": t - p,
                                    "reason": "insufficient_session_room_for_optional_audio_and_response",
                                    "audio_path": event["audio"]["path"],
                                })
                            else:
                                spoken = " ".join(
                                    [
                                        x.get("content", "")
                                        for x in messages[env.history_count :]
                                        if x["role"] == "assistant"
                                    ]
                                    + [decoded()]
                                )
                                remaining = sum(
                                    (
                                        not re.search(pattern, spoken, re.I)
                                        for pattern in task["verifier_spec"].get("answer_patterns", [])
                                    )
                                )
                                wave[0, begin:end] += signal
                                refreshed = encode()
                                prefix_error = float((refreshed[:, :t] - observations[:, :t]).abs().max())
                                if prefix_error > self.config.get("interaction_reward", {}).get(
                                    "max_prefix_observation_error", 1e-05
                                ):
                                    raise InfrastructureError(
                                        "Future overlap changed cached past acoustic observations: "
                                        + str(prefix_error)
                                    )
                                observations[:, t:] = refreshed[:, t:]
                                assistant()
                                messages.append(
                                    {
                                        "role": "user",
                                        "content": event["content"],
                                        "audio": event["audio"],
                                        "event_kind": event["kind"],
                                        "variant_id": event.get("variant_id"),
                                        "segments": event.get("segments", []),
                                    }
                                )
                                audio_end = p + math.ceil(end / 1280)
                                interaction_events.append(
                                    {
                                        "kind": event["kind"],
                                        "variant_id": event.get("variant_id"),
                                        "speaker_id": event.get("speaker_id"),
                                        "segments": event.get("segments", []),
                                        "eligibility_measured_before_injection": eligibility is not None,
                                        "eligibility_measured_at_frame": t - p if eligibility else None,
                                        "continuation_evidence": eligibility.get("request_path") if eligibility else None,
                                        "start_frame": t - p + lead,
                                        "end_frame": audio_end - p,
                                        "continuation_required": bool(eligibility["continuation_required"]) if eligibility else remaining > 0,
                                        "remaining_goal_count": remaining,
                                        "audio_path": event["audio"]["path"],
                                        "cached_past_observation_max_error": prefix_error,
                                    }
                                )
                                audio_events.append(
                                    {
                                        "path": event["audio"]["path"],
                                        "start_frame": t + lead,
                                        "end_frame": audio_end,
                                        "kind": event["kind"],
                                    }
                                )
                    for event in interaction_events:
                        if event["start_frame"] == t - p and not event.get("eligibility_measured_before_injection"):
                            evidence = self.service.request(
                                "continuation",
                                {
                                    "question": task["user_question"],
                                    "spoken_prefix": " ".join(
                                        [
                                            x.get("content", "")
                                            for x in messages[env.history_count :]
                                            if x["role"] == "assistant"
                                        ]
                                        + [decoded()]
                                    ),
                                },
                            )
                            event.update(
                                continuation_required=evidence["continuation_required"],
                                continuation_evidence=evidence["request_path"],
                                eligibility_measured_at_actual_audio_start=True,
                            )
                    fused = m.fusion_module(
                        agent_text_embeds=m.embed_tokens(text[t - 1 : t].view(1, 1)),
                        user_audio_embeds=observations[:, t : t + 1],
                        function_embeds=m.embed_tokens(function[t - 1 : t].view(1, 1)),
                    )
                    out = m.llm(
                        inputs_embeds=fused,
                        past_key_values=cache,
                        use_cache=True,
                        return_dict=True,
                    )
                    cache = out.past_key_values
                    hidden = out.last_hidden_state[:, -1]
                    if queue:
                        function[t] = queue.popleft()
                        last_function = t
                        silence = 0
                        continue
                    state = 2 if awaiting_eotr else 1 if active else 3 if env.world and env.call_attempts else 0
                    function_states[t] = state
                    f_logits = m.function_head(hidden)
                    f_lp = (function_logprobs(f_logits, function_temperature, state, pad, sotc, eotc, eotr)
                            if function_protocol == "boundary_v1" else logprobs(f_logits, function_temperature))
                    f = int(f_lp.argmax(-1)) if greedy else int(torch.multinomial(f_lp.exp(), 1))
                    function[t] = f
                    if f != pad:
                        last_function = t
                    masks[1, t] = True
                    logps[1, t] = f_lp[0, f]
                    forced = active or awaiting_eotr or f in (sotc, eotc, eotr)
                    if awaiting_eotr:
                        if f == eotr:
                            awaiting_eotr = False
                            eotr_wait_frames = 0
                            eotr_frames.append(t - p)
                        else:
                            eotr_wait_frames += 1
                            if eotr_wait_frames > 32:
                                malformed = True
                                cut = t + 1
                                break
                            continue
                    y = pad
                    if not forced:
                        y_lp = logprobs(m.lm_head(hidden), text_temperature)
                        y = (
                            int(y_lp.argmax(-1))
                            if greedy
                            else int(torch.multinomial(y_lp.exp(), 1))
                        )
                        text[t] = y
                        masks[0, t] = True
                        logps[0, t] = y_lp[0, y]
                        if y == m.text_bos_id:
                            bos_frames.append(t - p)
                            last_eos = None
                        if y == m.text_eos_id:
                            eos_frames.append(t - p)
                            if spoke:
                                last_eos = t
                        if y not in {pad, m.text_bos_id, m.text_eos_id}:
                            spoken_tokens.append(y)
                            last_eos = None
                            spoke = True
                            content_frames.append(t - p)
                    if f == sotc:
                        env.begin_call()
                        function_start_frames.append(t - p)
                        if active:
                            malformed = True
                        active = True
                        call_tokens = []
                    elif f == eotc and active:
                        active = False
                        raw = m.tokenizer.ids_to_text(call_tokens)
                        try:
                            calls = parse_calls(raw)
                        except (ValueError, TypeError):
                            calls = []
                            malformed = True
                            queue.extend(
                                m.tokenizer.text_to_ids(
                                    tool_text({"status": "error", "error": "Invalid tool call JSON"})
                                )
                            )
                            awaiting_eotr = True
                        if calls:
                            if env.world and len(calls) != 1:
                                # Reject the whole over-budget bundle before executing
                                # anything; ordinary Agent parallel calls stay allowed.
                                malformed = True
                                queue.extend(m.tokenizer.text_to_ids(tool_text({
                                    "status": "error", "error": "Only one knowledge delegation is allowed"})))
                                awaiting_eotr = True
                                continue
                            env.parsed_call_bundle()
                            session_calls = []
                            responses = []
                            for call in calls:
                                tool_budget += 1
                                cid = f"opcr_call_{tool_budget:04d}"
                                session_calls.append(
                                    {
                                        "id": cid,
                                        "type": "function",
                                        "function": {
                                            "name": call["name"],
                                            "arguments": json.dumps(
                                                call["arguments"], ensure_ascii=False
                                            ),
                                        },
                                    }
                                )
                                payload = env.invoke(call, allow_backbrain, visible_history=messages)
                                env.events[-1].update(
                                    frame=t,
                                    seconds=(t - p) * frame,
                                    source="front_policy",
                                )
                                responses.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": cid,
                                        "content": json.dumps(payload),
                                    }
                                )
                            assistant(session_calls)
                            if not env.closed_loop:
                                finished = True
                                cut = t + 1
                                break
                            messages.extend(responses)
                            if self.config["sampling"].get("require_post_tool_content", False):
                                # An acknowledgement before calling the tool cannot satisfy
                                # the subsequent answer's content/termination condition.
                                spoke = False
                                last_eos = None
                            payloads = [json.loads(r["content"]) for r in responses]
                            queue.extend(
                                m.tokenizer.text_to_ids(
                                    tool_text(payloads)
                                )
                            )
                            response_spans.append({"start": t + 1, "end": t + 1 + len(queue),
                                                   "source": "current_execution", "tool_call_ids": [r["tool_call_id"] for r in responses]})
                            awaiting_eotr = True
                        silence = 0
                    elif active and f != pad:
                        call_tokens.append(f)
                    end_of_turn = (eos_ready(
                        t, audio_end, last_eos, last_function, eos_grace,
                        active=active, queued=bool(queue), awaiting_result_end=awaiting_eotr,
                    ) if eos_grace else y == m.text_eos_id)
                    if (
                        not active
                        and (not queue)
                        and (t >= audio_end)
                        and end_of_turn
                        and spoke
                    ):
                        assistant()
                        finished = True
                        cut = t + 1
                        break
                    silence = (
                        silence + 1
                        if t >= audio_end
                        and y == pad
                        and (f == pad)
                        and (not active)
                        and (not queue)
                        else 0
                    )
                    if silence >= self.config["sampling"]["silence_frames"] and spoke:
                        assistant()
                        finished = True
                        cut = t + 1
                        break
                if decoded():
                    assistant()
            if active or queue or awaiting_eotr:
                malformed = True
            generated_seconds = time.monotonic() - started
            report = {
                "success": 0,
                "failure_origin": None,
                "verification_pending": True,
            }
            if report["success"] and eos_frames:
                for event in interaction_events:
                    if eos_frames[-1] >= event["start_frame"]:
                        event["goal_completion_frame"] = eos_frames[-1]
            interaction_trace = {
                "frame_seconds": frame,
                "initial_user_start_frame": history["frames"],
                "initial_user_end_frame": initial_audio_end - p,
                "bos_frames": bos_frames,
                "eos_frames": eos_frames,
                "content_frames": content_frames,
                "function_start_frames": function_start_frames,
                "overlap_events": interaction_events,
                "skipped_overlap_events": skipped_overlaps,
                "untriggered_overlap_count": len(overlaps),
            }
            from opcr_full.rewards.interaction import measure

            if masks[:, :context_length].any():
                raise RuntimeError("History or input leaked into policy loss")
            if task["task_type"] == "agent_native_call" and not task.get("v2_validate_closed_loop", False):
                # GT call correctness trains function actions, not unchecked
                # spoken claims of business completion before a tool return.
                masks[0, :] = False
            interaction_spec = task.get("interaction_spec")
            interaction_spec = {
                **(interaction_spec or {}),
                "allow_tool_action_onset": not bool(tool_input),
                "measure_user_response_timing": not bool(tool_input),
            }
            if tool_input and (
                not self.config.get("interaction_reward", {}).get(
                    "tool_result_reply_overlays", False
                )
            ):
                interaction_spec = None
            interaction = measure(
                interaction_spec,
                interaction_trace,
                report["success"],
                self.config.get("interaction_reward", {}),
            )
            saved = {
                "sampling": {"temperature": text_temperature, "function_temperature": function_temperature,
                             "function_protocol": function_protocol},
                "function_states": function_states[:cut].cpu(),
                "text": text[:cut].cpu(),
                "function": function[:cut].cpu(),
                "text_mask": masks[0, :cut].cpu(),
                "function_mask": masks[1, :cut].cpu(),
                "old_logprobs": logps[:, :cut].cpu(),
                "waveform": wave,
                "prompt_ids": torch.tensor(prompt_ids),
                "policy_hash": self.identity,
                "seed": seed,
                "audio_events": audio_events,
                "interaction_trace": interaction_trace,
                "current_action_start": context_length,
                "history_frames": history["frames"],
                "eotr_frames": eotr_frames,
                "tool_response_spans": response_spans,
                "protocol_version": self.config["sampling"].get("protocol_version", "opcr_full_v1"),
            }
            torch.save(saved, directory / "trajectory.pt")
            result = {
                "sampling": {"temperature": text_temperature, "function_temperature": function_temperature,
                             "function_protocol": function_protocol},
                "valid": True,
                "policy_hash": self.identity,
                "policy_checkpoint": self.checkpoint,
                "N": env.delegate_count,
                "data_schema": task.get("schema_version"),
                "task_family": task.get("task_family"),
                "source_session_id": task.get("session_id"),
                "split_group": task.get("provenance", {}).get("split_group"),
                "route": (
                    "delegate" if env.delegate_count else "native" if env.events else "local"
                ),
                "verifier_report": report,
                "failure_origin": report["failure_origin"],
                "tool_events": env.events,
                "backend_internal_calls": env.internal_calls,
                "tool_calls": [
                    c
                    for message in messages[env.history_count :]
                    for c in message.get("tool_calls", [])
                ],
                "environment_initial_state_hash": digest(env.initial),
                "environment_final_state_hash": digest(env.state),
                "environment_final_state": env.state,
                "messages": messages,
                "audio_events": audio_events,
                "seconds": generated_seconds,
                "judge_and_total_seconds": time.monotonic() - started,
                "action_tokens": int(masks[:, :cut].sum()),
                "interaction": interaction,
                "interaction_trace": interaction_trace,
                "history_frames": history["frames"],
                "current_action_start": context_length,
                "eotr_frames": eotr_frames,
                "tool_response_spans": response_spans,
                "protocol_version": self.config["sampling"].get("protocol_version", "opcr_full_v1"),
                "trajectory_path": str((directory / "trajectory.pt").relative_to(ROOT)),
                "session_trace_path": str((directory / "session.json").relative_to(ROOT)),
                "old_logprob_path": str((directory / "trajectory.pt").relative_to(ROOT))
                + "#old_logprobs",
            }
            result["verification_context"] = {
                "finished": finished,
                "malformed": malformed,
                "events": env.events,
                "state": env.state,
                "internal_calls": env.internal_calls,
                "delegate_count": env.delegate_count,
                "submitted": env.submitted,
                "fixture_used": sorted(env.fixture_used),
            }
            result["interaction_spec"] = interaction_spec
            dump(directory / "session.json", result)
            return result
        except InfrastructureError as e:
            result = {
                "valid": False,
                "policy_hash": self.identity,
                "error": str(e),
                "failure_origin": (
                    "unresolved_judgment"
                    if isinstance(e, UnresolvedVerdict)
                    else "environment_infrastructure_error"
                ),
                "judge_request_path": getattr(e, "evidence", None),
                "seconds": time.monotonic() - started,
            }
            dump(directory / "invalid.json", result)
            return result


def replay(front, record, device, gradient=False):
    """Replay policy actions; gradients include the audio encoder in full training."""
    import torch
    import torch.nn.functional as F

    front.eval()
    text_temperature, function_temperature = temperatures(record.get("sampling", {}))
    function_protocol = record.get("sampling", {}).get("function_protocol", "unconstrained")
    front.llm.train(gradient)
    y = record["text"].to(device)
    f = record["function"].to(device)
    n = y.numel()
    wave = record["waveform"]
    prompt = record["prompt_ids"].to(device).unsqueeze(0)
    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=not getattr(front, "opcr_fp32_compute", False),
    ):
        acoustic, _ = front.perception(
            input_signal=wave,
            input_signal_length=torch.tensor([wave.shape[-1]], device=device),
        )
        observations = torch.cat([front.embed_tokens(prompt), acoustic], dim=1)[:, :n]
        py = F.pad(y[:-1], (1, 0), value=front.text_pad_id).unsqueeze(0)
        pf = F.pad(f[:-1], (1, 0), value=front.text_pad_id).unsqueeze(0)
        inputs = front.fusion_module(
            agent_text_embeds=front.embed_tokens(py),
            user_audio_embeds=observations,
            function_embeds=front.embed_tokens(pf),
        )
        hidden = front.llm(
            inputs_embeds=inputs, use_cache=False, return_dict=True
        ).last_hidden_state[0]
        values = []
        for channel, (head, target, temperature) in enumerate([(front.lm_head, y, text_temperature), (front.function_head, f, function_temperature)]):
            chunks = []
            for start in range(0, n, 32):
                logits = head(hidden[start : start + 32]).float()
                if channel == 1 and function_protocol == "boundary_v1":
                    density = function_logprobs(
                        logits, temperature, record["function_states"][start:start + 32],
                        front.text_pad_id, *front._get_function_call_special_tokens(),
                    )
                else:
                    density = logprobs(logits, temperature)
                chunks.append(density.gather(-1, target[start : start + 32, None]).squeeze(-1))
            values.append(torch.cat(chunks))
    return torch.stack(values)
