#!/usr/bin/env python3
"""Start and verify the local ComfyUI service bound to 127.0.0.1 only (cross-platform)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import psutil

from runtime_config import COMFY_PYTHON, COMFY_ROOT, COMFY_USER_DIRECTORY, TOOL_HOME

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
    if not (COMFY_ROOT / "main.py").is_file():
        raise RuntimeError(f"ComfyUI main.py not found in {COMFY_ROOT}; set comfyui_root in local config or PHOTO_COMFYUI_ROOT")
    if not COMFY_PYTHON.is_file():
        raise RuntimeError(f"ComfyUI Python not found: {COMFY_PYTHON}; set comfyui_python in local config or PHOTO_COMFYUI_PYTHON")
    TOOL_HOME.mkdir(parents=True, exist_ok=True)
    command = [
        str(COMFY_PYTHON), str(COMFY_ROOT / "main.py"), "--listen", "127.0.0.1", "--port", "8188",
        "--disable-auto-launch",
        "--output-directory", str(TOOL_HOME / "comfy-output"), "--temp-directory", str(TOOL_HOME / "comfy-temp"),
        "--offline", "--disable-manager-ui", "--disable-partner-nodes",
    ]
    extra_paths = COMFY_ROOT / "extra_model_paths.yaml"
    if extra_paths.is_file():
        command.extend(["--extra-model-paths-config", str(extra_paths)])
    if COMFY_USER_DIRECTORY:
        command.extend(["--user-directory", str(COMFY_USER_DIRECTORY)])

    popen_kwargs: dict = {"cwd": str(COMFY_ROOT), "stdin": subprocess.DEVNULL, "close_fds": True}
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
        popen_kwargs["creationflags"] = flags
    else:
        popen_kwargs["start_new_session"] = True
    with (TOOL_HOME / "comfy-server.log").open("ab") as stdout, (TOOL_HOME / "comfy-server-error.log").open("ab") as stderr:
        popen_kwargs["stdout"] = stdout
        popen_kwargs["stderr"] = stderr
        process = subprocess.Popen(command, **popen_kwargs)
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
        if executable != COMFY_PYTHON.resolve():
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
