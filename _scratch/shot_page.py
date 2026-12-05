"""临时工具：用无头 Chrome（独立临时配置目录）打开一个网址，等待后截图，并收集控制台报错。

走 DevTools 协议（websockets 已在 .venv 里）。不碰用户正在使用的浏览器配置。

用法（项目根目录）：
    .venv\\Scripts\\python.exe _scratch\\shot_page.py <url> <输出前缀> --profile <临时目录>
        [--wait 6] [--gap 8] [--width 1400] [--height 900] [--port 9333]
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
STATE_JS = """JSON.stringify({
  title: document.title,
  ready: document.readyState,
  canvases: [...document.querySelectorAll('canvas')].map(c => [c.width, c.height]),
  webgl2: (() => { try { return !!document.createElement('canvas').getContext('webgl2'); } catch (e) { return String(e); } })(),
  text: document.body.innerText.replace(/\\s+/g, ' ').slice(0, 700)
})"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("prefix")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--wait", type=float, default=6.0)
    parser.add_argument("--gap", type=float, default=8.0)
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--port", type=int, default=9333)
    args = parser.parse_args()

    process = subprocess.Popen(
        [
            CHROME, "--headless=new", "--no-first-run", "--no-default-browser-check",
            "--enable-unsafe-swiftshader", "--autoplay-policy=no-user-gesture-required",
            f"--remote-debugging-port={args.port}", f"--user-data-dir={args.profile}",
            f"--window-size={args.width},{args.height}", "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        targets = None
        deadline = time.time() + 25
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/json", timeout=2) as response:
                    targets = json.load(response)
                if any(target.get("type") == "page" for target in targets):
                    break
            except Exception:
                pass
            time.sleep(0.3)
        page = next(target for target in targets if target.get("type") == "page")
        with connect(page["webSocketDebuggerUrl"], open_timeout=20, max_size=80_000_000) as socket:
            counter = 0
            problems: list[str] = []

            def call(method: str, params: dict | None = None) -> dict:
                nonlocal counter
                counter += 1
                socket.send(json.dumps({"id": counter, "method": method, "params": params or {}}))
                while True:
                    message = json.loads(socket.recv(timeout=90))
                    if message.get("id") == counter:
                        if "error" in message:
                            raise RuntimeError(message["error"])
                        return message.get("result", {})

            def note(message: dict) -> None:
                method = message.get("method")
                params = message.get("params") or {}
                if method == "Runtime.exceptionThrown":
                    details = params["exceptionDetails"]
                    problems.append("EXCEPTION " + str(details.get("text")) + " "
                                    + str((details.get("exception") or {}).get("description"))[:300])
                elif method == "Runtime.consoleAPICalled" and params.get("type") in ("error", "warning"):
                    problems.append(f"CONSOLE.{params['type']} " + " ".join(
                        str(item.get("value", item.get("description")))[:200] for item in params.get("args", [])))
                elif method == "Log.entryAdded" and params["entry"].get("level") == "error":
                    problems.append("LOG " + params["entry"].get("text", "")[:300] + " "
                                    + str(params["entry"].get("url", ""))[:120])

            def pump(seconds: float) -> None:
                end = time.time() + seconds
                while True:
                    remaining = end - time.time()
                    if remaining <= 0:
                        return
                    try:
                        message = json.loads(socket.recv(timeout=remaining))
                    except TimeoutError:
                        return
                    note(message)

            def snapshot(tag: str) -> None:
                state = call("Runtime.evaluate", {"expression": STATE_JS, "returnByValue": True})
                print(f"[{tag}] " + str(state.get("result", {}).get("value")), flush=True)
                shot = call("Page.captureScreenshot", {"format": "png"})
                target = Path(f"{args.prefix}_{tag}.png")
                target.write_bytes(base64.b64decode(shot["data"]))
                print(f"[{tag}] saved {target} ({target.stat().st_size} bytes)", flush=True)

            call("Page.enable")
            call("Runtime.enable")
            call("Log.enable")
            call("Emulation.setDeviceMetricsOverride",
                 {"width": args.width, "height": args.height, "deviceScaleFactor": 1, "mobile": False})
            started = time.time()
            call("Page.navigate", {"url": args.url})
            pump(args.wait)
            snapshot("a")
            pump(args.gap)
            snapshot("b")
            print(f"elapsed {time.time() - started:.1f}s", flush=True)
            print(f"problems: {len(problems)}", flush=True)
            for line in problems[:12]:
                print("  " + line, flush=True)
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except Exception:
            process.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
