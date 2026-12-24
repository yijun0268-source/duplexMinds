"""Two independent resident replicas drain a shared, atomically claimed queue."""

import argparse
import time
import traceback

from opcr_full.config import load_config
from opcr_full.paths import dump, path, read, relative
from opcr_full.runtime.rpc import pending, claim, respond
from .model import QwenBatchModel


def select_batch(candidates, encode, kind, limit, token_budget):
    """Bound padded batch tokens, not only the sum of unpadded input lengths."""
    rows = []
    for request in candidates:
        body = read(request)["body"]
        if body["kind"] != kind:
            continue
        try:
            ids = encode(kind, body["payload"])
        except (ValueError, TypeError) as exc:
            respond(request, error=str(exc))
            continue
        rows.append((len(ids), request, ids))
    rows.sort(key=lambda x: (x[0], str(x[1])))
    selected = []
    for length, request, ids in rows:
        if selected and length * (len(selected) + 1) > token_budget:
            break
        selected.append((request, ids))
        if len(selected) >= limit:
            break
    return selected


def serve(cfg, directory, worker):
    directory = path(directory, write=True)
    model = QwenBatchModel(cfg)
    status = directory / "workers" / worker / "status.json"
    dump(status, {"stage": "ready", "model": model.identity, "time": time.time()})
    last_solve = False
    while not (directory / "STOP").exists():
        available = [p for p in pending(directory) if not (p.parent / "claim").exists()]
        if not available:
            dump(status, {"stage": "idle", "time": time.time(), "model": model.identity})
            time.sleep(0.1)
            continue
        # Alternate a waiting solve batch with other work: short grading requests
        # cannot indefinitely block tool continuations, nor can solves starve grading.
        kinds = [read(p)["body"]["kind"] for p in available]
        kind = "solve" if "solve" in kinds and not last_solve else kinds[0]
        if last_solve and any(k != "solve" for k in kinds):
            kind = next(k for k in kinds if k != "solve")
        last_solve = kind == "solve"
        time.sleep(cfg["judge"]["batch_wait_ms"] / 1000)
        available = [p for p in pending(directory) if not (p.parent / "claim").exists()]
        size = cfg["judge"]["solve_batch_size"] if kind == "solve" else cfg["judge"]["batch_size"]
        selected = select_batch(
            available, model.encode, kind, size, cfg["judge"]["max_batch_tokens"]
        )
        owned = [(p, ids) for p, ids in selected if claim(p, worker)]
        if not owned:
            continue
        dump(
            status,
            {
                "stage": "generating",
                "kind": kind,
                "batch_size": len(owned),
                "time": time.time(),
            },
        )
        try:
            results = model.generate(kind, [ids for _, ids in owned])
            for (request, _), result in zip(owned, results):
                if "error" in result:
                    respond(
                        request,
                        result={"raw_output": result.get("raw_output"), "model": model.identity},
                        error=result["error"],
                        error_kind="unresolved_judgment",
                    )
                else:
                    result["result"]["request_path"] = relative(request)
                    result["result"]["queue_seconds"] = max(
                        0,
                        time.time() - read(request)["created"] - result["result"]["batch_seconds"],
                    )
                    respond(request, result["result"])
        except Exception as exc:
            for request, _ in owned:
                respond(request, error=f"Qwen batch failed: {type(exc).__name__}: {exc}")
            raise
    dump(status, {"stage": "stopped", "time": time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--queue", required=True)
    parser.add_argument("--worker", required=True)
    args = parser.parse_args()
    try:
        serve(load_config(args.config), args.queue, args.worker)
    except BaseException as exc:
        dump(
            path(args.queue) / "failed.json",
            {"error": str(exc), "traceback": traceback.format_exc()},
        )
        raise


if __name__ == "__main__":
    main()
