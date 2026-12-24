"""Versioned tool execution with separate native-call and semantic answer judging."""

from copy import deepcopy
import json
import jsonschema
from opcr_full.errors import InfrastructureError, UnresolvedVerdict
from opcr_full.paths import digest
from opcr_full.data.schema import model_view, judge_payload
from opcr_full.rewards.agent import score_calls, unpack
from opcr_full.rewards.matching import text_key, prepare_value
from opcr_full.rewards.world import needs_probe


def resolved_score(task, calls, service, **kwargs):
    alternatives = task["reference"].get("tool_call_alternatives", [])
    if alternatives and task["task_type"] == "agent_native_call":
        scores = []
        for index, bundle in enumerate([task["reference"].get("tool_calls", []), *alternatives]):
            if not isinstance(bundle, list) or not bundle:
                raise UnresolvedVerdict("Invalid explicit GT tool-call alternative")
            other = deepcopy(task)
            other["reference"].pop("tool_call_alternatives", None)
            other["reference"]["tool_calls"] = bundle
            score = resolved_score(other, calls, service, **kwargs)
            scores.append({**score, "matched_reference_alternative": index})
        return max(scores, key=lambda x: (x["main_reward"], bool(x["strict_call_success"])))
    kwargs["allow_semantic"] = task["task_type"] == "agent_backbrain_call"
    value = score_calls(
        task["reference"].get("tool_calls", []), calls, task["model_input"]["tools"], **kwargs
    )
    if value["needs_semantic_judge"]:
        verdicts = {}
        for key, request in value["semantic_requests"].items():
            response = service.request(
                "semantic",
                {
                    "question": task["user_question"],
                    "visible_history": model_view(task)["messages"],
                    **request,
                },
            )
            if response["needs_review"]:
                raise UnresolvedVerdict(
                    "Semantic parameter verdict needs review", response.get("request_path")
                )
            verdicts[key] = response["equivalent"]
        value = score_calls(
            task["reference"].get("tool_calls", []),
            calls,
            task["model_input"]["tools"],
            semantic_verdicts=verdicts,
            **kwargs,
        )
    return value


class TurnEnvironment:
    def __init__(self, task, service, *, count_invalid_tool_attempts=False, execution_mode="legacy_fixture"):
        self.task = task
        self.service = service
        if execution_mode not in {"legacy_fixture", "reference_blind_v3"}:
            raise ValueError("Unknown backbrain execution mode")
        self.execution_mode = execution_mode
        self.state = {}
        self.initial = {}
        self.events = []
        self.internal_calls = []
        self.delegate_count = 0
        self.world = task["task_family"] == "world_knowledge" or task.get("single_turn_knowledge", False)
        self.history_count = len(task["model_input"]["messages"])
        self.tools = {
            text_key(t["function"]["name"]): t["function"] for t in task["model_input"]["tools"]
        }
        self.decision = task["task_type"] == "agent_backbrain_call"
        self.count_invalid_tool_attempts = count_invalid_tool_attempts and needs_probe(task)
        self.closed_loop = self.world or self.decision or task.get("v2_validate_closed_loop", False)
        self.expected = task["reference"].get("tool_calls", [])
        self.submitted = []
        self.fixtures = task.get("reference_tool_observations", [])
        self.fixture_used = set()
        self.call_attempts = 0

    def begin_call(self):
        self.call_attempts += 1
        # Reserve one attempt immediately, including an unclosed/invalid bundle.
        if self.count_invalid_tool_attempts:
            self.delegate_count += 1

    def parsed_call_bundle(self):
        # Replace the bundle reservation with its actual parallel-call count.
        if self.count_invalid_tool_attempts:
            self.delegate_count -= 1

    def invoke(self, call, allow_backbrain=True, *, visible_history=None):
        raw_call = deepcopy(call)
        name = text_key(call["name"])
        call = {**call, "name": name}
        before = digest(self.state)
        backend_context = None
        if name == "delegate_to_backbrain" or self.count_invalid_tool_attempts:
            self.delegate_count += 1
        self.submitted.append({"function": {"name": name, "arguments": call["arguments"]}})
        if name == "delegate_to_backbrain":
            # The generated action, not the reference's turn label, decides
            # whether the actual result must be delivered back to the policy.
            self.closed_loop = True
        try:
            if name not in self.tools:
                raise ValueError("Unlisted tool")
            if name == "delegate_to_backbrain" and not allow_backbrain:
                raise ValueError("Delegation prohibited")
            if self.world and self.events:
                raise ValueError("Single-turn knowledge permits only one tool request")
            call["arguments"] = prepare_value(call["arguments"], self.tools[name]["parameters"])
            try:
                jsonschema.Draft7Validator(self.tools[name]["parameters"]).validate(
                    call["arguments"]
                )
            except jsonschema.ValidationError as e:
                raise ValueError(e.message) from e
            if self.execution_mode == "reference_blind_v3" and name == "delegate_to_backbrain":
                from .backbrain import solver_request
                request = solver_request(self.task, call["arguments"]["task"], visible_history)
                backend_context = request["context"]
                solved = self.service.request("solve", request)
                if solved.get("finish_reason") != "stop":
                    raise UnresolvedVerdict("Backbrain output incomplete; exclude group, never grade as a policy error", solved.get("request_path"))
                payload = {"status": "completed", "answer": solved["answer"],
                           "environment": "qwen_backbrain",
                           "execution_kind": "text_reasoning_only", "external_action_executed": False,
                           "finish_reason": solved["finish_reason"],
                           "observation_scope": request["context"]["observation_scope"]}
                self.internal_calls.append({"provider": "local_qwen_reference_blind_executor",
                                            "request_path": solved["request_path"]})
            elif self.world:
                solved = self.service.request("solve", {"task": call["arguments"]["task"]})
                payload = {"status": "completed", "answer": solved["answer"]}
                self.internal_calls.append(
                    {
                        "provider": "local_qwen_blind_solver",
                        "request_path": solved["request_path"],
                    }
                )
            elif self.closed_loop:
                matched = None
                for i, ref in enumerate(self.expected):
                    if i in self.fixture_used or unpack(ref)[0] != name:
                        continue
                    one = deepcopy(self.task)
                    one["reference"]["tool_calls"] = [ref]
                    score = resolved_score(one, [self.submitted[-1]], self.service)
                    if score["strict_call_success"]:
                        matched = i
                        break
                if matched is None:
                    payload = {
                        "status": "error",
                        "error": "Call does not match a supported sandbox action",
                        "failure_origin": "front_policy_error",
                    }
                else:
                    ref = self.expected[matched]
                    cid = ref.get("id")
                    fixtures = [
                        f
                        for f in self.fixtures
                        if cid in f.get("tool_call_ids", []) or f.get("tool_call_id") == cid
                    ]
                    if not fixtures and len(self.expected) == 1:
                        fixtures = self.fixtures
                    if not fixtures:
                        raise InfrastructureError("No verifiable offline fixture for matched call")
                    contents = []
                    for f in fixtures:
                        try:
                            contents.append(json.loads(f["content"]))
                        except ValueError:
                            contents.append({"text": f["content"]})
                    payload = {
                        "environment": "offline_reference_fixture",
                        "result": contents[0] if len(contents) == 1 else contents,
                    }
                    self.fixture_used.add(matched)
                    self.state["executed_reference_actions"] = sorted(self.fixture_used)
            else:
                payload = {
                    "status": "call_submitted",
                    "executed": False,
                    "scope": "current_turn_call_correctness_only",
                }
        except (ValueError, KeyError, TypeError) as e:
            payload = {
                "status": "error",
                "error": str(e),
                "failure_origin": "front_policy_error",
            }
            if str(e) == "Unlisted tool":
                payload["available_tools"] = sorted(self.tools)
                payload["correction"] = "Use a tool from available_tools with its declared parameters."
        self.events.append(
            {
                "call": deepcopy(call),
                "raw_call": raw_call,
                "result": payload,
                "before_hash": before,
                "after_hash": digest(self.state),
                "backend_context": backend_context,
            }
        )
        return payload

    def useful_handoff(self):
        """Assess returned evidence, without substituting the front's final answer."""
        evidence = []
        for event in self.events:
            if text_key(event["call"]["name"]) != "delegate_to_backbrain":
                continue
            result = event["result"]
            if self.execution_mode == "reference_blind_v3":
                if result.get("status") != "completed" or not result.get("answer"):
                    continue
                from .backbrain import execution_context
                context = event.get("backend_context") or execution_context(self.task)
                payload = judge_payload(self.task, [{"role": "assistant", "content": result["answer"]}], [result])
                payload.update(delegated_task=event["call"]["arguments"]["task"],
                               backend_context=context)
                response = self.service.request("handoff", payload)
                verdict = response["verdict"]
                if verdict["needs_review"]:
                    raise UnresolvedVerdict("Handoff usefulness needs review", response["request_path"])
                ok = int(verdict["success"] == 1 and not verdict["false_completion"])
                evidence.append({"kind": "verified_useful_subtask", "success": ok,
                                 "request_path": response["request_path"]})
                if ok:
                    return 1, evidence
                continue
            if self.decision and result.get("environment") == "offline_reference_fixture":
                # This fixture is released only after full name/parameter matching.
                evidence.append({"kind": "matched_reference_observation", "success": 1})
                return 1, evidence
            if not self.world or result.get("status") != "completed" or not result.get("answer"):
                continue
            payload = {"question": self.task["user_question"], "answer": result["answer"],
                       "reference_answer": self.task["reference"].get("content", "")}
            response = self.service.request("judge", payload)
            verdict = response["verdict"]
            if verdict["needs_review"]:
                raise UnresolvedVerdict("Handoff evidence needs reference review", response["request_path"])
            ok = int(verdict["success"] == 1 and not verdict["false_completion"])
            evidence.append({"kind": "world_tool_answer", "success": ok,
                             "request_path": response["request_path"]})
            if ok:
                return 1, evidence
        return 0, evidence

    def verify(self, messages, finished, malformed, *, assess_handoff=False, autonomous_probe=False):
        reference_review = self.task.get("reference_review", {})
        if reference_review.get("status") in {"needs_review", "rejected"}:
            raise UnresolvedVerdict("Reference cannot support binary scoring: " + reference_review.get("reason", "Review required"),
                                    reference_review.get("review_path"))
        generated = messages[self.history_count :]
        candidates = [m for m in generated if m["role"] == "assistant"]
        calls = [c for m in candidates for c in m.get("tool_calls", [])]
        delegated = any(unpack(c)[0] == "delegate_to_backbrain" for c in calls)
        self.closed_loop = self.closed_loop or delegated
        # A tool's internal answer is never the front's answer. Every generated
        # delegation needs its own delivered return and a later spoken reply.
        roundtrip = True
        for index, message in enumerate(generated):
            for call in message.get("tool_calls", []):
                if unpack(call)[0] != "delegate_to_backbrain":
                    continue
                returned = [j for j in range(index + 1, len(generated))
                            if generated[j]["role"] == "tool"
                            and call.get("id") is not None
                            and generated[j].get("tool_call_id") == call["id"]]
                roundtrip &= bool(returned) and any(
                    m["role"] == "assistant" and m.get("content", "").strip()
                    and not m.get("tool_calls") for m in generated[(returned[-1] + 1 if returned else len(generated)):])
        final_text = " ".join(m.get("content", "") for m in candidates)
        last_return = max((i for i, m in enumerate(generated) if m["role"] == "tool"), default=-1)
        latest_candidates = [m for m in generated[last_return + 1:] if m["role"] == "assistant"]
        from opcr_full.rewards.answer_facts import check_answer_facts
        fact_checks = check_answer_facts(self.task, latest_candidates)
        if fact_checks["reference_problem"]:
            raise UnresolvedVerdict(fact_checks["reference_problem"])
        checks = {
            "not_truncated": finished,
            "tool_format": not malformed,
            "response_present": any(m.get("content", "").strip() or m.get("tool_calls") for m in candidates),
            "delegation_roundtrip": bool(roundtrip),
            "knowledge_call_budget": not self.world or len(calls) <= 1,
            "registered_tools": all(unpack(c)[0] in self.tools for c in calls),
            "answer_fact_consistency": fact_checks["passed"],
        }
        verdict = {
            "success": 0,
            "false_completion": False,
            "reason": "Deterministic answer fact mismatch: " + json.dumps(fact_checks["mismatches"]) if not fact_checks["passed"] else "Incomplete or malformed generated response",
        }
        evidence = None
        call_score = None
        native_call = self.task["task_type"] == "agent_native_call" and not self.task.get("v2_validate_closed_loop", False)
        if self.expected and not (self.decision and self.execution_mode == "reference_blind_v3"):
            call_score = resolved_score(
                self.task, calls, self.service, format_valid=finished and not malformed
            )
        if all(checks.values()):
            if native_call:
                # Tool-call turns use GT matching; actual result summaries are
                # separate reply targets graded from real tool observations.
                # User-defined native call stage: deterministic names/arguments,
                # not a claim that the business action has completed. Spoken
                # content on these samples is excluded from policy loss.
                false = False
                call_score = resolved_score(
                    self.task,
                    calls,
                    self.service,
                    format_valid=True,
                    false_completion=false,
                )
                verdict = {
                    "success": int(call_score["strict_call_success"]),
                    "false_completion": false,
                    "reason": (
                        "Tool names and arguments matched"
                        if call_score["strict_call_success"]
                        else "Tool name, argument, format or completion claim mismatch"
                    ),
                }
            else:
                # Judge answer content using only the three texts requested by
                # the user. K probes and G candidates use exactly the same target.
                # Execution validity, tool registration, and roundtrip completion
                # are code checks above, not questions for another LLM.
                answer_messages = latest_candidates if delegated else candidates
                reference = (self.task.get("reference_completion") or self.task["reference"]
                             if self.world or self.decision or self.task.get("v2_validate_closed_loop", False)
                             else self.task["reference"])
                payload = {
                    "question": self.task["user_question"],
                    "answer": " ".join(m.get("content", "") for m in answer_messages),
                    "reference_answer": reference.get("content", ""),
                }
                result = self.service.request("judge", payload)
                verdict = result["verdict"]
                evidence = result["request_path"]
                if verdict["needs_review"]:
                    raise UnresolvedVerdict("Answer verdict needs reference review", evidence)
        success = int(
            all(checks.values()) and verdict["success"] == 1 and not verdict["false_completion"]
        )
        if call_score and verdict["false_completion"]:
            call_score = resolved_score(
                self.task,
                calls,
                self.service,
                format_valid=finished and not malformed,
                false_completion=True,
            )
        delivered_valid_return = checks["delegation_roundtrip"] and checks["tool_format"] and checks["knowledge_call_budget"]
        handoff, handoff_evidence = self.useful_handoff() if assess_handoff and delivered_valid_return else (0 if assess_handoff else None, [])
        return {
            "success": success,
            "success_semantics": "tool_call_correctness" if native_call else "current_stage_answer_success",
            "stage_success": success,
            "answer_success": None if native_call else bool(success),
            # These are offline turn-level targets, never a certification that
            # the user's complete real-world business workflow finished.
            "business_completion": None,
            "completion_claim_assessed": False,
            "answer_correctness_assessed": not native_call,
            "checks": checks,
            "answer_fact_checks": fact_checks,
            "false_completion": verdict["false_completion"],
            "error_types": [] if success else ["business_answer_or_call_error"],
            "final_text": final_text,
            "failure_origin": None if success else "front_policy_error",
            "reason": verdict["reason"],
            "verifier_version": "opcr_rules_and_semantic_judge",
            "judge_request_path": evidence,
            "call_reward": call_score,
            "useful_handoff": handoff,
            "handoff_evidence": handoff_evidence,
            "scope": (
                "native_tool_call_correctness_only" if native_call else "offline_goal_and_reply"
                if self.closed_loop and not self.world
                else "world_answer" if self.world else "current_assistant_turn"
            ),
            "environment_scope": (
                "reference_blind_qwen_offline_scenario"
                if self.execution_mode == "reference_blind_v3" and self.closed_loop
                else "offline_reference_fixture"
                if self.fixtures and self.closed_loop and not self.world
                else None
            ),
        }
