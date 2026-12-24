"""Low-cost DSW liveness checks; no model calls, samples or reward analysis."""

import argparse
import asyncio
import fcntl
import json
import os
import shlex
import time

from opcr_full.config import load_config
from opcr_full.paths import append, dump, path, read


def classify(status, heartbeats, failed=False, previous=None, now=None, interval=7200):
    now = time.time() if now is None else now
    result = {
        "checked_at": now,
        "session": status.get("session"),
        "optimizer_step": status.get("optimizer_step", 0),
        "data_seen": status.get("data_seen", 0),
        "stage": status.get("stage", "unknown"),
        "interval_seconds": interval,
        "next_check_at": now + interval,
        "model_calls": 0,
    }

    def finish(state, reason):
        return {**result, "state": state, "reason": reason}

    if status.get("stage") == "complete" and not failed:
        result["next_check_at"] = None
        return finish("complete", "训练已正常完成；结束定时检查")
    if failed or status.get("stage") in {"failed", "stopped"}:
        return finish("interrupted", "训练已停止或报告异常")
    if status.get("stage") not in {"starting", "sampling", "updating", "evaluating"}:
        return finish("unknown", "未读到当前训练运行状态")
    if len(heartbeats) != 2:
        if status.get("stage") == "starting" and now - status.get("time", 0) < 120:
            return finish("starting", "正在启动两个训练节点")
        return finish("interrupted", "缺少节点心跳")
    if any(h.get("stage") != "running" or not -30 <= now - h.get("time", 0) < 120 for h in heartbeats):
        return finish("interrupted", "节点已退出或心跳过期")
    if any(c.get("exit_code") is not None for h in heartbeats for c in h.get("children", [])):
        return finish("interrupted", "训练子进程已退出")
    if previous and previous.get("session") == result["session"]:
        unchanged = all(previous.get(k) == result[k] for k in ("optimizer_step", "data_seen"))
        if unchanged and now - previous["checked_at"] >= interval * .9:
            return finish("stalled", "两次检查间未见更新或数据进度，需检查是否卡住")
    return finish("running", "两个节点及其子进程仍在运行")


def check(cfg, previous=None, interval=7200):
    run = path(cfg["run"]["directory"])
    try:
        launch, status = read(run / "launch.json"), read(run / "status.json")
        if launch["session"] != status.get("session"):
            raise ValueError("Launch and status session differ")
        session = run / "services" / launch["session"]
        heartbeats = []
        for node in ("train", "inference"):
            heartbeat = session / node / "heartbeat.json"
            if heartbeat.exists():
                heartbeats.append(read(heartbeat))
        return classify(status, heartbeats, (session / "failed.json").exists(), previous, interval=interval)
    except (OSError, ValueError, KeyError) as exc:
        now = time.time()
        return {
            "state": "unknown", "reason": f"无法确认训练状态：{type(exc).__name__}",
            "checked_at": now, "next_check_at": now + interval,
            "interval_seconds": interval, "model_calls": 0,
        }


def confirm_on_dlc(cfg, previous=None, interval=7200):
    """Confirm apparent interruptions against the writers, bypassing mount cache."""
    from opcr_full.paths import ROOT
    from opcr_full.runtime.cluster import launch_remote

    remote_root = str(ROOT).replace("/mnt/workspace/", "/cpfs_intern/")
    observations = {}
    for node in cfg["cluster"]["nodes"]:
        script = (
            "import pathlib,json; "
            f"r=pathlib.Path({remote_root!r})/{cfg['run']['directory']!r}; "
            "s=json.loads((r/'launch.json').read_text())['session']; "
            "d=r/'services'/s; "
            f"h=json.loads((d/{node['name']!r}/'heartbeat.json').read_text()); "
            "h={k:h.get(k) for k in ('stage','time','children')}; "
            "v=json.loads((r/'status.json').read_text()); "
            "v={k:v.get(k) for k in ('stage','time','session','optimizer_step','data_seen')}; "
            "print('OPCR_LAUNCH_JSON '+json.dumps({'session':s,'heartbeat':h,'status':v,"
            "'failed':(d/'failed.json').exists()}),flush=True)"
        )
        observations[node["name"]] = asyncio.run(
            launch_remote(node["job_id"], "python -c " + shlex.quote(script))
        )
    train, inference = observations["train"], observations["inference"]
    if train["session"] != inference["session"]:
        raise ValueError("Nodes disagree on the current session")
    result = classify(
        train["status"], [train["heartbeat"], inference["heartbeat"]],
        train["failed"] or inference["failed"], previous, interval=interval,
    )
    result["verification_source"] = "direct_dlc"
    return result


def watch(cfg, interval=7200, once=False):
    directory = path(cfg["run"]["directory"], write=True) / "healthcheck"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "watcher.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        dump(directory / "process.json", {
            "pid": os.getpid(), "started_at": time.time(),
            "interval_seconds": interval, "host_role": "DSW", "model_calls": 0,
        })
        previous = read(directory / "latest.json") if (directory / "latest.json").exists() else None
        while True:
            result = check(cfg, previous, interval)
            # Shared-mount metadata may be briefly stale. Recheck an apparent
            # interruption once before recording it; do not inspect GPU logs.
            if not once and result["state"] in {"unknown", "interrupted", "stalled"}:
                time.sleep(15)
                result = check(cfg, previous, interval)
                if result["state"] in {"unknown", "interrupted", "stalled"}:
                    try:
                        result = confirm_on_dlc(cfg, previous, interval)
                    except Exception:
                        result.update(state="unknown", reason="共享状态异常且无法直接确认 DLC，需检查连接")
            dump(directory / "latest.json", result)
            append(directory / "checks.jsonl", result)
            print(result["state"] + ": " + result["reason"], flush=True)
            if once or result["state"] == "complete":
                return result
            previous = result
            time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="code/OPCR-FULL/configs/train.yaml")
    parser.add_argument("--interval", type=int, default=7200)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval < 7200:
        parser.error("This monitor checks no more often than every two hours")
    cfg = load_config(args.config)
    if args.once:
        print(json.dumps(check(cfg, interval=args.interval), ensure_ascii=False))
    else:
        watch(cfg, args.interval)


if __name__ == "__main__":
    main()
