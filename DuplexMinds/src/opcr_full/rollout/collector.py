"""Work-conserving actor pool; K and G share one immutable current LoRA snapshot."""

from concurrent.futures import ThreadPoolExecutor
import queue
import time

from opcr_full.errors import InfrastructureError, UnresolvedVerdict
from opcr_full.judging.client import JudgeClient
from opcr_full.paths import dump, path, relative, seed_for
from opcr_full.rewards.world import needs_probe
from opcr_full.runtime.rpc import QueueClient
from .scoring import score_group, verify_trajectory


class Collector:
    def __init__(self, cfg, policy_queues, reference_queue, judge_queue):
        self.cfg = cfg
        self.clients = [
            QueueClient(q, cfg["runtime"]["rpc_timeout_seconds"]) for q in policy_queues
        ]
        self.reference = QueueClient(reference_queue)
        self.judge = JudgeClient(judge_queue, cfg["judge"]["request_timeout_seconds"])
        self.available = queue.Queue()
        for client in self.clients:
            self.available.put(client)
        self.generators = ThreadPoolExecutor(
            max_workers=len(self.clients), thread_name_prefix="rollout"
        )
        self.verifiers = ThreadPoolExecutor(
            max_workers=cfg["runtime"]["verification_workers"],
            thread_name_prefix="verify",
        )
        self.references = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reference")
        self.current_hash = None
        self.reference_prepared = False

    def prepare(self, checkpoint, identity, *, prepare_reference=True):
        futures = [
            self.generators.submit(
                c.request,
                {"kind": "prepare", "checkpoint": checkpoint, "policy_hash": identity},
            )
            for c in self.clients
        ]
        for future in futures:
            future.result()
        if prepare_reference and not self.reference_prepared:
            self.reference.request(
                {
                    "kind": "prepare",
                    "checkpoint": self.cfg["model"]["reference_checkpoint"],
                    "policy_hash": self.cfg["model"]["checkpoint_sha256"],
                }
            )
            self.reference_prepared = True
        self.current_hash = identity

    def _generate(self, task, kind, index, retry, directory, identity, group_id):
        client = self.available.get()
        seed = seed_for(self.cfg["runtime"]["seed"], group_id, kind, index, retry)
        try:
            result = client.request(
                {
                    "kind": "sample",
                    "task": task,
                    "allow_backbrain": kind == "free",
                    "seed": seed,
                    "policy_hash": identity,
                    "directory": relative(directory / f"{kind}_{index}_{retry}"),
                }
            )
        finally:
            self.available.put(client)
        result.update(
            rollout_type=kind,
            rollout_index=index,
            seed=seed,
            task_id=task["id"],
            task_type=task["task_type"],
        )
        if result.get("policy_hash") != identity:
            raise InfrastructureError("Actor produced a trajectory under the wrong LoRA snapshot")
        return result

    def _verify(self, future, task, kind, index, directory, identity, group_id):
        retries = self.cfg["opcr"]["invalid_infrastructure_retry_limit"]
        for retry in range(retries + 1):
            try:
                return verify_trajectory(task, future.result(), self.judge, self.cfg)
            except UnresolvedVerdict:
                # Do not resample until the judge accepts an easier candidate.
                raise
            except InfrastructureError:
                if retry == retries:
                    raise
                future = self.generators.submit(
                    self._generate,
                    task,
                    kind,
                    index,
                    retry + 1,
                    directory,
                    identity,
                    group_id,
                )

    def _reference(self, row, target):
        result = self.reference.request(
            {
                "kind": "reference",
                "trajectory_path": row["trajectory_path"],
                "target": relative(target),
            }
        )
        return result

    def collect(self, tasks, directory, batch_id, *, for_training=True, resume_groups=None):
        if self.current_hash is None:
            raise RuntimeError("Prepare all current-policy actors before sampling")
        directory = path(directory, write=True)
        started = time.monotonic()
        groups = list(resume_groups or [])
        if groups and for_training:
            raise ValueError("Cached evaluation groups may never enter an optimizer batch")
        if len(groups) > len(tasks):
            raise ValueError("Cached evaluation exceeds its task list")
        for task, group in zip(tasks, groups):
            if (group["task_id"] != task["id"] or group["task_type"] != task["task_type"]
                    or group["policy_hash"] != self.current_hash
                    or group["group_id"] != f"{batch_id}:{task['id']}"):
                raise ValueError("Cached evaluation identities differ")
            if not group.get("needs_review") and (
                len(group["free"]) != self.cfg["opcr"]["G"]
                or any(r["policy_config_hash"] != self.cfg["config_hash"] for r in group["free"])
            ):
                raise ValueError("Cached evaluation is incomplete or uses another configuration")
        pending = []
        for index, task in enumerate(tasks):
            if index < len(groups):
                continue
            target = directory / f"group_{index:04d}"
            group_id = f"{batch_id}:{task['id']}"
            work = {"probe": [], "free": []}
            for kind, count in [
                ("probe", self.cfg["opcr"]["K"] if needs_probe(task) else 0),
                ("free", self.cfg["opcr"]["G"]),
            ]:
                for i in range(count):
                    generation = self.generators.submit(
                        self._generate,
                        task,
                        kind,
                        i,
                        0,
                        target,
                        self.current_hash,
                        group_id,
                    )
                    work[kind].append(
                        self.verifiers.submit(
                            self._verify,
                            generation,
                            task,
                            kind,
                            i,
                            target,
                            self.current_hash,
                            group_id,
                        )
                    )
            pending.append((task, group_id, work))
        references = []
        # Preserve the shuffled data order, not completion order; faster tasks
        # must not displace longer tasks from the effective training batch.
        for task, group_id, work in pending:
            resolved, issues = {"probe": [], "free": []}, []
            # Drain all K/G jobs even if one verdict is unusable, preserving the
            # same-policy barrier and never forming a partial or cherry-picked group.
            for kind, futures in work.items():
                for index, future in enumerate(futures):
                    try:
                        resolved[kind].append(future.result())
                    except UnresolvedVerdict as exc:
                        issues.append(
                            {
                                "kind": kind,
                                "index": index,
                                "error": str(exc),
                                "judge_request_path": exc.evidence,
                            }
                        )
            if issues:
                group = {
                    "task_id": task["id"],
                    "task_type": task["task_type"],
                    "group_id": group_id,
                    "policy_hash": self.current_hash,
                    "K": len(work["probe"]),
                    "G": len(work["free"]),
                    "p_hat": None,
                    "probe": [],
                    "free": [],
                    "discarded_trajectories": resolved,
                    "needs_review": issues,
                    "valid_for_training": False,
                    "policy_gradient_usable": False,
                }
            else:
                group = score_group(
                    task, resolved["probe"], resolved["free"], self.cfg, self.current_hash, group_id
                )
            groups.append(group)
            if for_training and group["policy_gradient_usable"]:
                for row in group["free"]:
                    target = directory / "reference" / f"{len(references):05d}.pt"
                    references.append((row, self.references.submit(self._reference, row, target)))
            dump(directory / "groups.json", groups)
            dump(
                directory / "status.json",
                {
                    "stage": "collecting",
                    "completed_groups": len(groups),
                    "total_groups": len(tasks),
                    "time": time.time(),
                },
            )
        for row, future in references:
            row.update(future.result())
        records = [r for g in groups if g["policy_gradient_usable"] for r in g["free"]] if for_training else []
        dump(directory / "groups.json", groups)
        dump(
            directory / "needs_review.json",
            [
                {"task_id": g["task_id"], "task_type": g["task_type"], "issues": g["needs_review"]}
                for g in groups
                if g.get("needs_review")
            ],
        )
        dump(directory / "records.json", records)
        dump(
            directory / "status.json",
            {
                "stage": "complete",
                "groups": len(groups),
                "records": len(records),
                "seconds": time.monotonic() - started,
            },
        )
        return groups, records

    def close(self):
        self.verifiers.shutdown(wait=True, cancel_futures=True)
        self.generators.shutdown(wait=True, cancel_futures=True)
        self.references.shutdown(wait=True, cancel_futures=True)
