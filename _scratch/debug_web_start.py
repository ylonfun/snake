"""调试：网页服务为什么「刚启动就退出（代码 0）」，以及父进程退出后它是否还活着。

用法：python _scratch/debug_web_start.py [python.exe | pythonw.exe]
只启动一个服务，不做清理，方便在下一步从别的进程里观察。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
exe = ROOT / ".venv" / "Scripts" / (sys.argv[1] if len(sys.argv) > 1 else "python.exe")
env = dict(os.environ)
log_path = ROOT / "logs" / "catmouse_web_debug.log"
log = open(log_path, "w", encoding="utf-8")
process = subprocess.Popen(
    [str(exe), "-m", "snake3d.webapp", "--port", "8000", "--no-browser"],
    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
    env=env, creationflags=subprocess.DETACHED_PROCESS,
)
print("launcher pid", process.pid, "env PYTHONPATH has shim:", "nowmi_shim" in env.get("PYTHONPATH", ""), flush=True)
for step in range(24):
    time.sleep(0.5)
    code = process.poll()
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=1) as response:
            print(f"{step}: health {response.read()[:60]!r} poll={code}", flush=True)
            break
    except OSError as error:
        print(f"{step}: not ready ({type(error).__name__}) poll={code}", flush=True)
    if code is not None:
        break
log.close()
print("--- log ---")
print(log_path.read_text(encoding="utf-8", errors="replace")[-1500:])
print("launcher exit code now:", process.poll())
