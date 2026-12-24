"""Own only this launch's processes and GPUs; all worker models stay resident."""

import argparse
import os
import signal
import socket
import subprocess
import sys
import threading
import time

from opcr_full.config import load_config
from opcr_full.paths import ROOT, WORK, dump, path, read, relative
from .layout import layout
from .telemetry import hardware


def worker_environment(devices):
    temporary, cache = WORK / "tmp", WORK / "cache"
    temporary.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(map(str, devices)),
        PYTHONPATH=os.pathsep.join([str(WORK / "src"), str(ROOT / "code/OPCR/.deps")]),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        TMPDIR=str(temporary),
        XDG_CACHE_HOME=str(cache),
        HF_HOME=str(cache / "huggingface"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
    )


def run_node(cfg, config_path, node_name, session, resume=False):
    # Resolve control-plane dependencies before loading any expensive model.
    from opcr_full.training.loop import run_epoch

    node = next(n for n in cfg["cluster"]["nodes"] if n["name"] == node_name)
    if socket.gethostname() != node["hostname"]:
        raise RuntimeError("Node hostname differs from the explicitly configured DLC")
    gpus = hardware()
    if len(gpus) != 8 or any(g["memory_used_mib"] > 100 for g in gpus):
        raise RuntimeError(
            "Assigned node must have eight available GPUs before starting this launch"
        )
    addresses = layout(cfg, session)
    root = addresses["root"]
    stop = threading.Event()
    children, logs = [], []

    def spawn(module, arguments, devices, log_path, trainer=False):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("a")
        logs.append(stream)
        command = [sys.executable, "-B", "-u"]
        if trainer:
            command += [
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nnodes=1",
                f"--nproc_per_node={len(devices)}",
                "--module",
                module,
            ]
        else:
            command += ["-m", module]
        process = subprocess.Popen(
            command + arguments,
            cwd=ROOT,
            env=worker_environment(devices),
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        children.append(process)
        return process

    def heartbeat():
        while not stop.is_set():
            dump(
                root / node_name / "heartbeat.json",
                {
                    "host": socket.gethostname(),
                    "time": time.time(),
                    "pid": os.getpid(),
                    "stage": "running",
                    "gpus": hardware(),
                    "children": [{"pid": p.pid, "exit_code": p.poll()} for p in children],
                },
            )
            if stop.is_set():
                return
            if any(p.poll() is not None for p in children):
                dump(
                    root / "failed.json",
                    {"error": f"Worker exited on {node_name}", "time": time.time()},
                )
                os.kill(os.getpid(), signal.SIGTERM)
                return
            stop.wait(cfg["runtime"]["heartbeat_seconds"])

    def terminate(signum, frame):
        raise KeyboardInterrupt("Owned OPCR node stopped")

    signal.signal(signal.SIGTERM, terminate)
    thread = None
    try:
        for role, assignments in addresses["nodes"][node_name].items():
            for gpu, directory in assignments:
                common = ["--config", config_path, "--queue", relative(directory)]
                if role == "judge":
                    worker = f"{node_name}_{gpu}"
                    spawn(
                        "opcr_full.judging.service",
                        common + ["--worker", worker],
                        [gpu],
                        root / node_name / f"judge_{gpu}.log",
                    )
                elif role == "trainer":
                    spawn(
                        "opcr_full.training.trainer",
                        common,
                        gpu,
                        directory / "worker.log",
                        trainer=True,
                    )
                else:
                    spawn(
                        "opcr_full.rollout.worker",
                        common
                        + [
                            "--role",
                            role,
                            "--judge-queue",
                            relative(addresses["judge"]),
                        ],
                        [gpu],
                        directory / "worker.log",
                    )
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        if node_name == "train":
            deadline = time.monotonic() + cfg["runtime"].get("worker_ready_timeout_seconds", 1800)
            while True:
                judge_ready = list((addresses["judge"] / "workers").glob("*/status.json"))
                ready = all(
                    (q / "ready.json").exists()
                    for q in [
                        *addresses["policies"],
                        addresses["reference"],
                        addresses["trainer"],
                    ]
                )
                if ready and len(judge_ready) == 2:
                    break
                if (root / "failed.json").exists() or time.monotonic() > deadline:
                    raise RuntimeError("Cluster workers did not become ready")
                time.sleep(1)
            from opcr_full.training.loop import run_epoch

            run_epoch(cfg, session, resume)
            dump(root / "complete.json", {"time": time.time()})
        else:
            while not (root / "complete.json").exists() and not (root / "failed.json").exists():
                time.sleep(1)
    except BaseException as exc:
        dump(
            root / "failed.json",
            {"error": str(exc), "node": node_name, "time": time.time()},
        )
        status_path = path(cfg["run"]["directory"]) / "status.json"
        status = read(status_path) if status_path.exists() else {}
        if status.get("session") == session:
            dump(status_path, {**status, "stage": "failed", "time": time.time(), "error": str(exc)})
        raise
    finally:
        stop.set()
        # A heartbeat already in flight can observe children exiting during
        # intentional cleanup. A second SIGTERM must not interrupt that cleanup.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
        if thread:
            thread.join(timeout=12)
        for stream in logs:
            stream.close()
        dump(
            root / node_name / "heartbeat.json",
            {"stage": "stopped", "host": socket.gethostname(), "time": time.time()},
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    try:
        run_node(cfg, args.config, args.node, args.session, args.resume)
    except BaseException as exc:
        root = layout(cfg, args.session)["root"]
        if not (root / "failed.json").exists():
            dump(root / "failed.json", {"error": str(exc), "node": args.node, "time": time.time()})
        status_path = path(cfg["run"]["directory"]) / "status.json"
        status = read(status_path) if status_path.exists() else {}
        if status.get("session") == args.session:
            dump(status_path, {**status, "stage": "failed", "time": time.time(), "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
