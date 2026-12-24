"""Explicit DLC launch through the user's existing Aliyun CLI identity.

No credentials are read, persisted or printed by this module. Commands and file
paths are encoded as data before they cross the web terminal's shell boundary.
"""

import asyncio
import base64
import json
import re
import shlex
import subprocess
import time
import uuid

from opcr_full.paths import ROOT, dump, path, relative


def api_once(action, *arguments):
    result = subprocess.run(
        [
            "aliyun",
            "pai-dlc",
            action,
            *arguments,
            "--region",
            "cn-wulanchabu-acdr-1",
            "--endpoint",
            "pai-dlc.cn-wulanchabu-acdr-1.aliyuncs.com",
            "--connect-timeout",
            "5",
            "--read-timeout",
            "15",
            "--retry-count",
            "0",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(f"Aliyun {action} failed; inspect CLI connectivity/permissions locally")
    return json.loads(result.stdout)


def api(action, *arguments):
    # These discovery calls do not start GPU processes. Retrying them is safe;
    # never blindly repeat the remote process-launch command itself.
    attempts = 3 if action in {"GetJob", "GetWebTerminal"} else 1
    for attempt in range(attempts):
        try:
            return api_once(action, *arguments)
        except (RuntimeError, subprocess.TimeoutExpired):
            if attempt + 1 == attempts:
                raise
            time.sleep(attempt + 1)


async def launch_remote(job_id, command):
    import websockets

    info = api("GetJob", "--JobId", job_id)
    pod = info["Pods"][0]
    url = api(
        "GetWebTerminal",
        "--JobId",
        job_id,
        "--PodId",
        pod["PodId"],
        "--PodUid",
        pod["PodUid"],
        "--IsShared",
        "true",
    )["WebTerminalUrl"]
    async with websockets.connect(url, open_timeout=15, max_size=1024 * 1024) as ws:
        await ws.send(
            json.dumps({"operation": "stdin", "data": command + "\n", "rows": 40, "cols": 180})
        )
        collected = ""
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            # A multiline command may produce dozens of terminal echo frames
            # before its receipt. Frame count is not a launch-failure signal.
            try:
                message = json.loads(await asyncio.wait_for(
                    ws.recv(), timeout=min(10, max(.01, deadline - time.monotonic()))
                ))
            except asyncio.TimeoutError:
                continue
            collected += message.get("data", "")
            # Web terminals can prefix stdout with a bare CR and ANSI control
            # sequences. The echoed command contains no JSON after this marker.
            match = re.search(r"OPCR_LAUNCH_JSON (\{[^\r\n]+\})", collected)
            if match:
                return json.loads(match.group(1))
    raise RuntimeError("DLC launch acknowledgement was not received")


def launch(cfg, config_path, resume=False):
    from opcr_full.validation.acceptance import assert_training_gate
    assert_training_gate(cfg)
    from opcr_full.training.recovery import latest_path, prepare_resume, restartable_initial_run

    run = path(cfg["run"]["directory"], write=True)
    if (
        ((run / "committed.json").exists() or latest_path(cfg).exists())
        and not resume
        and not restartable_initial_run(cfg)
    ):
        raise FileExistsError(
            "Run already exists; choose a new name or explicitly resume the latest full state"
        )
    if resume and not latest_path(cfg).exists():
        raise FileNotFoundError(
            "No full training state exists yet; the first is saved at update 10"
        )
    # Never overwrite a live policy while another launch still owns the run.
    for heartbeat in run.glob("services/*/*/heartbeat.json"):
        value = json.loads(heartbeat.read_text())
        if value.get("stage") == "running" and time.time() - value["time"] < 120:
            raise RuntimeError("An OPCR node is still active; wait for owned workers to exit")
    session = uuid.uuid4().hex[:12]
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    restored = prepare_resume(cfg, session) if resume else {}
    dump(
        run / "status.json",
        {
            "stage": "starting",
            "time": time.time(),
            "optimizer_step": restored.get("optimizer_step", 0),
            "data_seen": restored.get("cursor", 0),
            "session": session,
            "data_total": cfg["data"]["expected_turns"],
        },
    )
    remote_root = str(ROOT).replace("/mnt/workspace/", "/cpfs_intern/")
    receipts = []
    for node in reversed(cfg["cluster"]["nodes"]):
        arguments = [
            "-B",
            "-u",
            "-m",
            "opcr_full.runtime.node",
            "--config",
            config_path,
            "--node",
            node["name"],
            "--session",
            session,
        ]
        if resume:
            arguments.append("--resume")
        payload = {
            "root": remote_root,
            "python": cfg["runtime"]["python"],
            "arguments": arguments,
            "log": f"{cfg['run']['directory']}/services/{session}/{node['name']}/node.log",
        }
        encoded = base64.b64encode(json.dumps(payload).encode()).decode()
        script = (
            "import base64,json,os,pathlib,subprocess; "
            f"d=json.loads(base64.b64decode('{encoded}')); "
            "root=pathlib.Path(d['root']); log=root/d['log']; log.parent.mkdir(parents=True,exist_ok=True); "
            "env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(root/'code/OPCR-FULL/src'),str(root/'code/OPCR/.deps')]),PYTHONDONTWRITEBYTECODE='1'); "
            "p=subprocess.Popen([str(root/d['python']),*d['arguments']],cwd=root,env=env,"
            "stdin=subprocess.DEVNULL,stdout=log.open('a'),stderr=subprocess.STDOUT,start_new_session=True); "
            "print('OPCR_LAUNCH_JSON '+json.dumps({'pid':p.pid,'log':str(log)}),flush=True)"
        )
        try:
            result = asyncio.run(launch_remote(node["job_id"], "python -c " + shlex.quote(script)))
        except BaseException:
            dump(
                run / "services" / session / "failed.json",
                {"error": "Cluster launch incomplete"},
            )
            raise
        receipts.append({"node": node["name"], **result})
    result = {
        "session": session,
        "nodes": receipts,
        "config_hash": cfg["config_hash"],
        "resume_full_training_state": resume,
    }
    dump(run / "launch.json", result)
    return result
