#!/usr/bin/env python3
"""Start and verify the existing local ComfyUI service without opening it to the LAN."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import psutil

from runtime_config import COMFY_PYTHON, COMFY_ROOT as ROOT, COMFY_USER_DIRECTORY, TOOL_HOME
PYTHON = COMFY_PYTHON

PID_FILE = TOOL_HOME / "comfy-server.pid"


def stats() -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:8188/system_stats", timeout=4) as response:
        return json.load(response)


def start() -> None:
    try:
        current = stats()
        print(json.dumps({"ok": True, "already_running": True, "version": current["system"]["comfyui_version"]}, ensure_ascii=False))
        return
    except Exception:
        pass
    TOOL_HOME.mkdir(parents=True, exist_ok=True)
    command = [
        str(PYTHON), str(ROOT / "main.py"), "--listen", "127.0.0.1", "--port", "8188",
        "--disable-auto-launch", "--extra-model-paths-config", str(ROOT / "extra_model_paths.yaml"),
        "--user-directory", str(COMFY_USER_DIRECTORY),
        "--output-directory", str(TOOL_HOME / "comfy-output"), "--temp-directory", str(TOOL_HOME / "comfy-temp"),
        "--offline", "--disable-manager-ui", "--disable-partner-nodes",
    ]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
    with (TOOL_HOME / "comfy-server.log").open("ab") as stdout, (TOOL_HOME / "comfy-server-error.log").open("ab") as stderr:
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, creationflags=flags, close_fds=True)
    PID_FILE.write_text(str(process.pid), encoding="ascii")
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError(f"ComfyUI exited with code {process.returncode}; inspect comfy-server-error.log")
        try:
            current = stats()
            print(json.dumps({"ok": True, "pid": process.pid, "version": current["system"]["comfyui_version"], "device": current["devices"][0]["name"]}, ensure_ascii=False))
            return
        except Exception:
            time.sleep(2)
    raise TimeoutError("ComfyUI did not become ready within 240 seconds")


def stop() -> None:
    if not PID_FILE.exists():
        print(json.dumps({"ok": True, "message": "No task-owned ComfyUI PID file; existing service left untouched"}, ensure_ascii=False))
        return
    pid = int(PID_FILE.read_text(encoding="ascii").strip())
    try:
        process = psutil.Process(pid)
        executable = Path(process.exe()).resolve()
        if executable != PYTHON.resolve():
            raise RuntimeError("PID does not belong to the expected ComfyUI Python; refusing to stop it")
        process.terminate()
        process.wait(timeout=20)
    except psutil.NoSuchProcess:
        pass
    finally:
        PID_FILE.unlink(missing_ok=True)
    print(json.dumps({"ok": True, "stopped_pid": pid}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "status", "stop"])
    args = parser.parse_args()
    if args.action == "start":
        start()
    elif args.action == "stop":
        stop()
    else:
        print(json.dumps(stats(), ensure_ascii=False, indent=2))
