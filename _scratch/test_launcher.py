"""无头测试一键启动菜单（launcher_catmouse.py）。

不开真实窗口、不开真实浏览器、不开真实控制台：
    菜单     用 SDL dummy 画出来存图（正常 / WMI 卡死 两种状态）
    卡死态   每个入口都要给出明确说法，且不拉起任何进程
    正常态   网页服务真起一次（子进程里浏览器被禁用）；俯视演示无头跑；控制台入口只看拼出的命令
    收尾     用 kill_tree 结束本次拉起的进程，确认解释器子进程也一起没了
运行：python _scratch/test_launcher.py
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import launcher_catmouse as L  # noqa: E402
import pygame as pg  # noqa: E402

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(("PASS " if condition else "FAIL ") + label + (f"  [{detail}]" if detail else ""))
    if not condition:
        failures.append(label)


opened: list[str] = []
L.webbrowser.open = lambda url, *a, **k: opened.append(url) or True

alerts: list[str] = []
answer = {"value": True}
L.alert = lambda message, **k: alerts.append(message) or answer["value"]

started_files: list[str] = []
L.os.startfile = lambda path, *a, **k: started_files.append(str(path))

real_child_env = L.child_env
L.child_env = lambda: {**real_child_env(), "SDL_VIDEODRIVER": "dummy"}  # 俯视演示不弹真实窗口

# 只跟踪、只结束本次拉起的进程，不按映像名杀：机器上可能有别人在用的 pythonw。
real_popen = subprocess.Popen
spawned: list[subprocess.Popen] = []


class Recording(real_popen):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        spawned.append(self)


console_calls: list[tuple[str, object, object]] = []
fake_process = type("Process", (), {"pid": os.getpid()})()  # 本进程的 PID：创建时间是真的


def capture_console(args, **kwargs):
    console_calls.append((args, kwargs.get("cwd"), kwargs.get("creationflags")))
    return fake_process


def use_real_processes() -> None:
    L.subprocess.Popen = Recording


def use_capture_only() -> None:
    L.subprocess.Popen = capture_console


def no_status(text: str) -> None:
    pass


# ---------- 菜单画出来 ----------
pg.init()
screen = pg.display.set_mode((L.MENU_W, L.MENU_H))
ready_text = L.training_status()
ready = (ready_text, L.T.GREEN if ready_text.startswith("已训练") else L.T.AMBER)
print("training_status:", ready_text)
L._WMI_OK = True
L.draw(screen, -1, "", ready)
pg.image.save(screen, ROOT / "_scratch" / "menu_idle.png")
L.draw(screen, 2, "正在启动 3D 网页演示（已等 12 秒，最多等 90 秒）…", ready)
pg.image.save(screen, ROOT / "_scratch" / "menu_busy.png")
L._WMI_OK = False
L.draw(screen, 1, "", ready)
pg.image.save(screen, ROOT / "_scratch" / "menu_wmi.png")
check("点 (10,10) 不在任何卡片上", L.card_at((10, 10)) == -1)
check("点 (270,185) 是第 1 张卡片", L.card_at((270, 185)) == 0)
check("点 (270,700) 在卡片下方", L.card_at((270, 700)) == -1)

# ---------- WMI 卡死态 ----------
L._WMI_OK = False
use_capture_only()
answer["value"] = False
results = [button["action"](no_status) for button in L.BUTTONS]
print("WMI 卡死、每个确认都选「否」时各入口的返回：")
for button, result in zip(L.BUTTONS, results):
    print(f"  {button['title']} -> {result!r}")
check("卡死态：网页演示给出 WMI 说明", (results[0] or "").startswith(L.WMI_BLOCK))
check("卡死态：俯视演示给出 WMI 说明", (results[1] or "").startswith(L.WMI_BLOCK))
check("卡死态：4 个控制台入口各问一次、都选否 → 一个都不开", len(alerts) == 4 and console_calls == [], f"alerts={len(alerts)} consoles={len(console_calls)}")
check("卡死态：说明文档照常打开", started_files == [str(ROOT / "README.md")])
check("卡死态：没有任何进程被拉起", spawned == [], f"spawned={len(spawned)}")
check("卡死态：没有留下训练锁", not L.TRAIN_LOCK.is_file())

answer["value"] = True
L.BUTTONS[2]["action"](no_status)
check("卡死态：选「是」后照常开控制台", len(console_calls) == 1 and console_calls[0][0].startswith('cmd /k "title 猫抓老鼠 训练中：猫鼠共进化 && "'), str(console_calls[-1][0])[:80])
L.TRAIN_LOCK.unlink(missing_ok=True)
print("训练命令行:", console_calls[-1][0])

# ---------- 正常态：控制台入口的命令行 ----------
L._WMI_OK = True
alerts.clear()
console_calls.clear()
for index in (3, 4, 5):
    check(f"入口「{L.BUTTONS[index]['title']}」不报错", L.BUTTONS[index]["action"](no_status) is None)
commands = [call[0] for call in console_calls]
for command in commands:
    print("控制台命令:", command)
expected_python = L.python_executable(gui=False)
check("训练：先跑训练，跑完留一行提示", commands[0].endswith(f'"{expected_python}" -m snake3d.evolve && echo. && echo 训练结束：结果已写入 artifacts 目录，可以关掉本窗口。"'))
check("评测：先评测 300 局（并行）再刷新看板", commands[1].endswith(f'"{expected_python}" -m snake3d.eval_pursuit --games 300 && "{expected_python}" -m snake3d.report"'))
check("自检：snake3d.selftest", commands[2].endswith(f'"{expected_python}" -m snake3d.selftest"'))
check("控制台都在项目根目录打开、各用新窗口", all(call[1] == ROOT and call[2] == subprocess.CREATE_NEW_CONSOLE for call in console_calls))
lock_text = L.TRAIN_LOCK.read_text(encoding="utf-8") if L.TRAIN_LOCK.is_file() else ""
check("训练锁记下 PID / 创建时间 / 名称", lock_text.startswith(f"{os.getpid()} ") and lock_text.strip().endswith("只训练猫"), lock_text.strip())
alerts.clear()
L.BUTTONS[2]["action"](no_status)
check("已有训练时第二个训练被拦下", len(alerts) == 1 and "已经有一个训练在跑：只训练猫" in alerts[0] and len(console_calls) == 3)
L.TRAIN_LOCK.unlink(missing_ok=True)

# ---------- 正常态：网页服务真起一次 ----------
use_real_processes()
statuses: list[str] = []
error = L.start_web_demo(statuses.append)
check("网页服务启动成功", error is None, str(error))
check("就绪后打开浏览器", opened == ["http://127.0.0.1:8000"], str(opened))
check("等待期间刷新过状态（窗口不会未响应）", 1 <= len(statuses) <= 400, f"{len(statuses)} 次")
with urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=2) as response:
    check("/api/health 返回 ok", b"ok" in response.read(200))
opened.clear()
statuses.clear()
check("已在跑时再点一次：复用、不报错", L.start_web_demo(statuses.append) is None and opened == ["http://127.0.0.1:8000"], str(opened))
check("复用已有服务时不再拉起新进程", len(spawned) == 1, f"spawned={len(spawned)}")

# ---------- 正常态：俯视演示（无头） ----------
error = L.start_top_down_demo(no_status)
check("俯视演示启动后保持运行", error is None and len(spawned) == 2, f"{error} spawned={len(spawned)}")

# ---------- kill_tree：连解释器子进程一起结束 ----------
trees = {}
for process in spawned:
    trees[process.pid] = [process.pid, *L._descendants(process.pid, L.process_creation_time(process.pid))]
print("进程树:", trees)
check("每个 .venv 启动器下面都有一个解释器子进程", all(len(pids) == 2 for pids in trees.values()), str(trees))
for process in spawned:
    L.kill_tree(process, L.process_creation_time(process.pid))
time.sleep(0.8)
alive = [pid for pids in trees.values() for pid in pids if L.process_creation_time(pid) is not None]
check("kill_tree 之后启动器和解释器都不在了", alive == [], f"alive={alive}")
with socket.socket() as probe:
    check("端口 8000 已释放", probe.connect_ex(("127.0.0.1", 8000)) != 0)

L.subprocess.Popen = real_popen
print("menu log:", L.log_tail(L.MENU_LOG, 200) if L.MENU_LOG.is_file() else "(空)")
print("RESULT:", "ALL PASS" if not failures else f"{len(failures)} FAILED -> {failures}")
