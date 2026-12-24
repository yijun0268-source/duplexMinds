"""Resident eight-rank full-parameter GRPO trainer with sharded Adam."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import math
import os
import time
import traceback

from opcr_full.config import load_config
from opcr_full.paths import dump, path, read
from opcr_full.runtime.rpc import respond


def validate_records(rows, cfg, identity):
    from opcr_full.models.distributions import temperatures
    if not rows or len(rows) > cfg["training"]["global_effective_trajectories"]:
        raise ValueError("Invalid effective batch size")
    groups = {}
    for row in rows:
        if temperatures(row.get("sampling", {})) != temperatures(cfg["sampling"]):
            raise ValueError("Sampling and replay distribution temperatures differ")
        if row.get("sampling", {}).get("function_protocol", "unconstrained") != cfg["sampling"].get("function_protocol", "unconstrained"):
            raise ValueError("Sampling and replay channel protocols differ")
        if (
            row["policy_hash"] != identity
            or row["policy_config_hash"] != cfg["config_hash"]
            or row["reference_hash"] != cfg["model"]["checkpoint_sha256"]
            or row["rollout_type"] != "free"
            or not row["valid_for_training"]
        ):
            raise ValueError("Only current-policy, verified free candidates enter GRPO")
        groups.setdefault(row["group_id"], []).append(row["rollout_index"])
    if any(sorted(indices) != list(range(cfg["opcr"]["G"])) for indices in groups.values()):
        raise ValueError("GRPO groups must be complete and contain no duplicate candidates")


def serve(cfg, directory):
    import torch
    import torch.distributed as dist
    from opcr_full.models.full import build, gradient_report
    from opcr_full.training.loss import loss
    from opcr_full.training.packing import pack
    from opcr_full.training.audit import likelihood_audit, select_verified_groups
    from opcr_full.training.checkpoints import save_full_policy
    from opcr_full.training.recovery import restore_training_state, save_state
    from opcr_full.data.schedule import learning_rate_factor
    from opcr_full.training.control import receive_request

    rank = int(os.environ["LOCAL_RANK"])
    device = f"cuda:{rank}"
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=cfg["training"].get("distributed_timeout_seconds", 3600)))
    world = dist.get_world_size()
    if world != cfg["training"]["world_size"]:
        raise ValueError("Trainer world size differs from the declared resource allocation")
    directory = path(directory, write=True)
    front = model = optimizer = None
    identity = None
    if rank == 0:
        dump(directory / "ready.json", {"ranks": world, "time": time.time()})
    while True:
        item = receive_request(directory, rank, dist)
        if item.get("stop"):
            break
        body = item["body"]
        update_dir = path(body["directory"], write=True)
        started = time.monotonic()
        fresh_optimizer = optimizer is None
        try:
            if front is None:
                model, front = build(cfg, device, update_dir / f"load_rank{rank}.json")
                parameters = list(model.parameters())
                optimizer = torch.optim.AdamW(parameters, lr=cfg["training"]["learning_rate"],
                                               weight_decay=cfg["training"]["weight_decay"], foreach=False)
                identity = cfg["model"]["checkpoint_sha256"]
                if body.get("resume_state"):
                    recovered = restore_training_state(model, optimizer, cfg, body["resume_state"], device)
                    identity = recovered["policy_hash"]
                    if recovered["optimizer_step"] != body["optimizer_step"] - 1:
                        raise ValueError("Restored Adam step differs from requested next update")
                    fresh_optimizer = False
            if identity != body["policy_hash"] or body["config_hash"] != cfg["config_hash"]:
                raise ValueError("Trainer policy/configuration version changed unexpectedly")
            rows = read(body["records"])
            validate_records(rows, cfg, identity)
            step = body["optimizer_step"]
            lr = cfg["training"]["learning_rate"] * learning_rate_factor(
                step - 1,
                cfg["training"]["warmup_updates"],
                cfg["training"]["scheduler_total_updates"],
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            reports = []
            compute_started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            # Check the entire candidate batch before any backward. This keeps
            # FSDP's accumulation schedule identical across ranks when a complete
            # G-candidate group is quarantined for a finite numerical outlier.
            audit_started = time.monotonic()
            audited_rows = len(rows)
            local_audits = []
            with torch.no_grad():
                for start in range(0, len(rows), world):
                    index = start + rank
                    row = rows[index] if index < len(rows) else rows[start]
                    record, _ = pack(row, front, device)
                    current = model(record)
                    mask = torch.stack([record["text_mask"], record["function_mask"]]).to(device)
                    audit = likelihood_audit(
                        current, record["old_logprobs"].to(device), mask,
                        cfg["training"]["replay_max_mean_error"],
                        cfg["training"]["replay_max_token_error"],
                    )
                    if index < len(rows):
                        local_audits.append({**audit, "row_index": index, "rank": rank})
            all_audits = [None] * world
            dist.all_gather_object(all_audits, local_audits)
            all_audits = sorted(
                (a for part in all_audits for a in part), key=lambda a: a["row_index"]
            )
            if rank == 0:
                dump(update_dir / "replay_audit.json", {
                    "policy_hash": identity, "optimizer_step": step,
                    "rows": [{**a, "group_id": rows[a["row_index"]]["group_id"],
                              "trajectory_path": rows[a["row_index"]]["trajectory_path"]}
                             for a in all_audits],
                })
            rows, rejected_groups = select_verified_groups(rows, all_audits)
            if not rows:
                if rank == 0:
                    respond(path(item["request"]), {
                        "skipped": True,
                        "reason": "All groups quarantined by replay audit; no optimizer update",
                        "audited_trajectories": audited_rows,
                        "replay_quarantined_group_ids": rejected_groups,
                    })
                dist.barrier()
                continue
            validate_records(rows, cfg, identity)
            audit_seconds = time.monotonic() - audit_started
            for start in range(0, len(rows), world):
                valid = start + rank < len(rows)
                row = rows[start + rank] if valid else rows[start]
                final_microbatch = start + world >= len(rows)
                with nullcontext():  # Reduce each microbatch; do not retain full unsharded gradients.
                    record, reference = pack(row, front, device)
                    current = model(record)
                    mask = torch.stack([record["text_mask"], record["function_mask"]]).to(device)
                    old = record["old_logprobs"].to(device)
                    audit = likelihood_audit(
                        current,
                        old,
                        mask,
                        cfg["training"]["replay_max_mean_error"],
                        cfg["training"]["replay_max_token_error"],
                    )
                    bad = torch.tensor(int(not audit["passed"]), device=device)
                    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
                    if bad.item():
                        dump(
                            update_dir / f"replay_failure_rank{rank}.json",
                            {
                                **audit,
                                "rank": rank,
                                "row_index": start + rank,
                                "trajectory_path": row["trajectory_path"],
                                "policy_hash": identity,
                                "optimizer_step": step,
                            },
                        )
                        raise RuntimeError("Sampling/replay likelihood audit failed")
                    objective, metrics = loss(
                        current,
                        old,
                        reference,
                        mask,
                        row["advantage"],
                        cfg["training"]["clip_epsilon"],
                        cfg["training"]["kl_beta"],
                    )
                    (objective * (world / len(rows) if valid else 0.0)).backward()
                    if valid:
                        reports.append(
                            {
                                **metrics,
                                "loss": float(objective.detach()),
                                "replay_mean_error": audit["mean_error"],
                                "replay_max_error": audit["max_error"],
                            }
                        )
            gradient = gradient_report(model, device)
            if not gradient["finite"] or not any(v > 0 for v in gradient["norms"].values()):
                raise RuntimeError("Invalid or empty full-model gradients")
            grad_norm = float(model.clip_grad_norm_(cfg["training"]["max_grad_norm"]))
            if not math.isfinite(grad_norm):
                raise RuntimeError("Nonfinite full-model global gradient norm")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            gathered = [None] * world
            dist.all_gather_object(gathered, reports)
            save_recovery = step % cfg["training"]["save_state_every_updates"] == 0
            full_checkpoint = save_full_policy(model, cfg, step, identity)
            recovery = save_state(model, optimizer, cfg, full_checkpoint, body["sampler_state"], device) if save_recovery else None
            checkpoint = [full_checkpoint]
            if rank == 0:
                all_reports = [r for rs in gathered for r in rs]
                metrics = {
                    "optimizer_step": step,
                    "trajectories": len(rows),
                    "groups": len(rows) // cfg["opcr"]["G"],
                    "audited_trajectories": audited_rows,
                    "replay_quarantined_groups": len(rejected_groups),
                    "replay_quarantined_trajectories": audited_rows - len(rows),
                    "replay_quarantined_group_ids": rejected_groups,
                    "replay_audit_seconds": audit_seconds,
                    "mean_loss": sum(r["loss"] for r in all_reports) / len(all_reports),
                    "mean_kl": sum(r["kl"] for r in all_reports) / len(all_reports),
                    "replay_mean_error": sum(r["replay_mean_error"] for r in all_reports)
                    / len(all_reports),
                    "replay_max_error": max(r["replay_max_error"] for r in all_reports),
                    "gradient_norm": grad_norm,
                    "gradient_components": gradient["norms"],
                    "full_trainable_parameters": cfg["model"]["trainable_parameters"],
                    "learning_rate": lr,
                    "update_seconds": time.monotonic() - compute_started,
                    "request_seconds": time.monotonic() - started,
                    "gradient_accumulation_steps": math.ceil(len(rows) / world),
                    "world_size": world,
                    "optimizer_reset": fresh_optimizer,
                    "gpu_peak_bytes": torch.cuda.max_memory_allocated(),
                    "weights_persisted": checkpoint[0]["weights_persisted"],
                    "training_state_saved": recovery,
                }
                dump(update_dir / "metrics.json", metrics)
                dump(update_dir / "checkpoint.json", checkpoint[0])
            dist.broadcast_object_list(checkpoint, src=0)
            identity = checkpoint[0]["sha256"]
            dist.barrier()
            if rank == 0:
                respond(
                    path(item["request"]),
                    {"checkpoint": checkpoint[0], "metrics": metrics},
                )
        except BaseException as exc:
            if rank == 0:
                respond(path(item["request"]), error=f"{type(exc).__name__}: {exc}")
            raise
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--queue", required=True)
    args = parser.parse_args()
    try:
        serve(load_config(args.config), args.queue)
    except BaseException as exc:
        dump(
            path(args.queue) / "failed.json",
            {"error": str(exc), "traceback": traceback.format_exc()},
        )
        raise


if __name__ == "__main__":
    main()
