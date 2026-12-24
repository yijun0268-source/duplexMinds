"""One resident VoiceChat replica per GPU, either current policy or fixed C0."""

import argparse
import time
import traceback

from opcr_full.config import load_config
from opcr_full.judging.client import JudgeClient
from opcr_full.paths import dump, path, relative
from opcr_full.runtime.rpc import pending, read, respond


def serve(cfg, directory, role, judge_queue):
    import torch
    from opcr_full.models.voicechat import load_front, restore, VoiceChatPolicy, replay
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    directory = path(directory, write=True)
    judge = JudgeClient(judge_queue, cfg["judge"]["request_timeout_seconds"])
    front = policy = identity = None
    dump(directory / "ready.json", {"role": role, "time": time.time()})
    while not (directory / "STOP").exists():
        requests = pending(directory)
        if not requests:
            time.sleep(0.05)
            continue
        request = requests[0]
        body = read(request)["body"]
        try:
            if body["kind"] == "prepare":
                expected = cfg["model"]["checkpoint_sha256"]
                if role == "reference" and (
                    body["policy_hash"] != expected
                    or path(body["checkpoint"]) != path(cfg["model"]["reference_checkpoint"])
                ):
                    raise ValueError("Reference identity must remain the immutable SFT initialization")
                if front is None:
                    front = load_front(path(cfg["model"]["initial_checkpoint"]), "cuda:0",
                                       directory / "load.json", cfg["model"]["precision"])
                    identity = expected
                if role == "policy":
                    if identity != body["policy_hash"]:
                        from opcr_full.paths import sha
                        metadata = read(path(body["checkpoint"]).parent / "checkpoint.json")
                        if (metadata["artifact_type"] != "full_front_policy"
                                or metadata["config_hash"] != cfg["config_hash"]
                                or metadata["initial_sha256"] != expected
                                or metadata["sha256"] != body["policy_hash"]
                                or sha(body["checkpoint"]) != body["policy_hash"]):
                            raise ValueError("Full sampling policy identity mismatch")
                        restore(front, body["checkpoint"])
                    policy = VoiceChatPolicy(
                        front,
                        body["checkpoint"],
                        cfg,
                        identity=body["policy_hash"],
                        service=judge,
                    )
                identity = body["policy_hash"]
                result = {"policy_hash": identity, "role": role}
            elif body["kind"] == "sample":
                if role != "policy" or identity != body["policy_hash"]:
                    raise ValueError("Sampling with an incorrect or unprepared policy version")
                result = policy.sample(
                    body["task"],
                    body["allow_backbrain"],
                    body["seed"],
                    path(body["directory"]),
                )
            elif body["kind"] == "reference":
                if role != "reference" or identity != cfg["model"]["checkpoint_sha256"]:
                    raise ValueError("Incorrect reference worker")
                trace = torch.load(
                    path(body["trajectory_path"]), map_location="cpu", weights_only=True
                )
                with torch.no_grad():
                    scores = replay(front, trace, "cuda:0").cpu()
                target = path(body["target"], write=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                torch.save(scores, target)
                result = {
                    "reference_logprob_path": relative(target),
                    "reference_hash": identity,
                }
            elif body["kind"] == "audit":
                if role != "policy" or identity != body["policy_hash"]:
                    raise ValueError("Likelihood audit requires the prepared current policy")
                from opcr_full.training.audit import likelihood_audit
                trace = torch.load(path(body["trajectory_path"]), map_location="cpu", weights_only=True)
                if trace["policy_hash"] != identity:
                    raise ValueError("Audit trace belongs to a different policy")
                with torch.no_grad():
                    current = replay(front, trace, "cuda:0").cpu()
                result = likelihood_audit(
                    current, trace["old_logprobs"],
                    torch.stack([trace["text_mask"], trace["function_mask"]]),
                    cfg["training"]["replay_max_mean_error"], cfg["training"]["replay_max_token_error"],
                )
            else:
                raise ValueError("Unknown policy request")
            respond(request, result)
        except Exception as exc:
            respond(request, error=f"{type(exc).__name__}: {exc}")
            dump(
                directory / "last_error.json",
                {"error": str(exc), "traceback": traceback.format_exc()},
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--queue", required=True)
    parser.add_argument("--role", choices=["policy", "reference"], required=True)
    parser.add_argument("--judge-queue", required=True)
    args = parser.parse_args()
    try:
        serve(load_config(args.config), args.queue, args.role, args.judge_queue)
    except BaseException as exc:
        dump(
            path(args.queue) / "failed.json",
            {"error": str(exc), "traceback": traceback.format_exc()},
        )
        raise


if __name__ == "__main__":
    main()
