"""One shuffled epoch with complete groups and an update-boundary policy barrier."""

import random
import time

from opcr_full.config import source_hashes
from opcr_full.data.loader import load_tasks
from opcr_full.paths import dump, event, path, read, relative, sha
from opcr_full.rollout.collector import Collector
from opcr_full.runtime.layout import layout
from opcr_full.runtime.rpc import QueueClient
from opcr_full.runtime.telemetry import summarize_groups
from .checkpoints import archive_live
from .recovery import restartable_initial_run
from .evaluation import evaluate


def initial_state(cfg):
    return {
        "optimizer_step": 0,
        "cursor": 0,
        "batch_id": 0,
        "policy_hash": cfg["model"]["checkpoint_sha256"],
        "checkpoint": cfg["model"]["initial_checkpoint"],
        "config_hash": cfg["config_hash"],
    }


def run_epoch(cfg, session, resume=False):
    run = path(cfg["run"]["directory"], write=True)
    run.mkdir(parents=True, exist_ok=True)
    state_path = run / "committed.json"
    if state_path.exists() and not resume and not restartable_initial_run(cfg):
        raise FileExistsError(
            "Run exists; explicitly resume the latest full state or use a new run name"
        )
    state = read(state_path) if state_path.exists() else initial_state(cfg)
    if state["config_hash"] != cfg["config_hash"]:
        raise ValueError("A resume cannot change the algorithm, data or GPU layout")
    data = load_tasks(cfg["data"]["train"], cfg["data"]["sha256"])
    if len(data) != cfg["data"]["expected_turns"]:
        raise ValueError("Unexpected training data size")
    random.Random(cfg["data"]["shuffle_seed"]).shuffle(data)
    if state["cursor"] > len(data):
        raise ValueError("Invalid sampler cursor")
    if state["optimizer_step"] and sha(state["checkpoint"]) != state["policy_hash"]:
        # A crash after weights were published but before the cursor committed
        # requires explicit recovery; never silently repeat data or mix policies.
        raise ValueError(
            "Live weights differ from committed state; inspect the last update receipt before resuming"
        )
    dump(run / "config.json", cfg)
    dump(run / "source_hashes.json", source_hashes())
    dump(state_path, state)
    if resume:
        event(
            run / "events.jsonl",
            "resume",
            message="Resuming complete training state, including Adam and sampler cursor",
            step=state["optimizer_step"],
        )
    addresses = layout(cfg, session)
    collector = Collector(cfg, addresses["policies"], addresses["reference"], addresses["judge"])
    trainer = QueueClient(addresses["trainer"])
    target = cfg["training"]["global_effective_trajectories"]
    resume_receipt = read(addresses["root"] / "resume.json") if resume else None
    try:
        evaluate(cfg, collector, state, data, session)
        while state["cursor"] < len(data):
            if (run / "STOP").exists():
                break
            collector.prepare(state["checkpoint"], state["policy_hash"])
            cursor = state["cursor"]
            records, used_dirs = [], []
            all_groups = []
            collection_started = time.monotonic()
            while len(records) < target and cursor < len(data):
                count = min((target - len(records)) // cfg["opcr"]["G"], len(data) - cursor)
                batch_id = state["batch_id"]
                batch = run / "batches" / f"batch_{batch_id:06d}"
                # Session suffix keeps interrupted, uncommitted evidence intact.
                batch = batch / session
                dump(
                    run / "status.json",
                    {
                        "stage": "sampling",
                        "time": time.time(),
                        "optimizer_step": state["optimizer_step"],
                        "data_seen": cursor,
                        "data_total": len(data),
                        "pending_trajectories": len(records),
                        "target_trajectories": target,
                        "policy_hash": state["policy_hash"],
                        "session": session,
                    },
                )
                groups, batch_records = collector.collect(
                    data[cursor : cursor + count], batch, batch_id
                )
                cursor += count
                records.extend(batch_records)
                all_groups.extend(groups)
                used_dirs.append(batch)
                state["batch_id"] += 1
                dump(batch / "summary.json", summarize_groups(groups))
                event(
                    run / "events.jsonl",
                    "data_progress",
                    data_seen=cursor,
                    pending_trajectories=len(records),
                    step=state["optimizer_step"],
                )
            if not records:
                state["cursor"] = cursor
                dump(state_path, state)
                break
            step = state["optimizer_step"] + 1
            update = run / "updates" / f"update_{step:06d}"
            records_path = update / "records.json"
            dump(records_path, records)
            request = {
                "kind": "update",
                "directory": relative(update),
                "records": relative(records_path),
                "checkpoint": state["checkpoint"],
                "policy_hash": state["policy_hash"],
                "optimizer_step": step,
                "sampler_cursor": cursor,
                "sampler_state": {**state, "cursor": cursor},
                "config_hash": cfg["config_hash"],
                "resume_state": resume_receipt["training_state"] if resume_receipt else None,
            }
            dump(update / "request.json", request)
            dump(
                run / "status.json",
                {
                    "stage": "updating",
                    "time": time.time(),
                    "optimizer_step": step - 1,
                    "data_seen": cursor,
                    "data_total": len(data),
                    "session": session,
                },
            )
            result = trainer.request(request)
            if result.get("skipped"):
                # Finite numerical outliers are data exclusions, not successful
                # optimizer steps. Preserve receipts and continue with new data.
                dump(update / "skipped.json", result)
                destination = run / "quarantined_updates" / session / f"batch_{state['batch_id']:06d}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                update.rename(destination)
                state["cursor"] = cursor
                dump(state_path, state)
                event(
                    run / "events.jsonl", "replay_batch_skipped",
                    step=state["optimizer_step"], data_seen=cursor,
                    message="Skipped numerically invalid groups; optimizer and policy unchanged",
                )
                if cfg["runtime"]["delete_consumed_trajectories"]:
                    for directory in used_dirs:
                        for tensor in directory.rglob("*.pt"):
                            tensor.unlink()
                continue
            checkpoint = result["checkpoint"]
            metrics = {
                **result["metrics"],
                **summarize_groups(all_groups),
                "effective_groups": result["metrics"]["groups"],
                "sampled_groups": len(all_groups),
                "collection_seconds": time.monotonic()
                - collection_started
                - result["metrics"]["request_seconds"],
                "data_seen": cursor,
                "data_total": len(data),
            }
            dump(update / "metrics.json", metrics)
            state.update(
                optimizer_step=step,
                cursor=cursor,
                policy_hash=checkpoint["sha256"],
                checkpoint=checkpoint["checkpoint"],
            )
            dump(state_path, state)
            event(
                run / "events.jsonl",
                "optimizer_update",
                step=step,
                data_seen=cursor,
                message=f"Completed update {step}; {cursor}/{len(data)} turns visited",
            )
            if cfg["runtime"]["delete_consumed_trajectories"]:
                for directory in used_dirs:
                    for tensor in directory.rglob("*.pt"):
                        tensor.unlink()
            evaluate(cfg, collector, state, data, session)
        complete = state["cursor"] == len(data)
        if complete:
            evaluate(cfg, collector, state, data, session, force=True)
        if complete and state["optimizer_step"] and cfg["training"]["save_final_weights"]:
            archive_live(cfg, final=True)
        dump(
            run / "status.json",
            {
                "stage": "complete" if complete else "stopped",
                "time": time.time(),
                "optimizer_step": state["optimizer_step"],
                "data_seen": state["cursor"],
                "data_total": len(data),
                "session": session,
            },
        )
    except BaseException as exc:
        dump(
            run / "status.json",
            {
                "stage": "failed",
                "time": time.time(),
                "error": str(exc),
                "optimizer_step": state["optimizer_step"],
                "data_seen": state["cursor"],
                "data_total": len(data),
                "session": session,
            },
        )
        raise
    finally:
        collector.close()
