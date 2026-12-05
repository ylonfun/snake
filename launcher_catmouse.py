"""猫抓老鼠 3D 一键启动菜单（需求 R5）：3D 线的统一入口。

双击项目根目录的「猫抓老鼠.lnk」打开本菜单。快捷方式由「创建快捷方式.bat」生成或修复，
目标只指向项目内的 .venv，不写桌面、不写开始菜单。

本文件只依赖 pygame 和 theme.py，不 import snake3d：3D 线本身出了问题时，菜单照样能弹出来报错。

    3D 网页演示       浏览器里的 3D 画面（snake3d.webapp），可自己开猫、换老鼠
    俯视实时演示      pygame 俯视图（demo_pursuit.py）
    训练 ×2           新开一个控制台窗口跑 snake3d.coevolve / snake3d.evolve
    评测 + 看板       snake3d.eval_pursuit --games 300（并行，约 3 分钟）→ snake3d.report
    自检              snake3d.selftest
    说明文档          README.md

直接运行：.venv\\Scripts\\pythonw.exe launcher_catmouse.py
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from datetime import datetime
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

import pygame as pg

import theme as T

ROOT = Path(__file__).resolve().parent
VENV_SCRIPTS = ROOT / ".venv" / "Scripts"
LOG_DIR = ROOT / "logs"
MENU_LOG = LOG_DIR / "catmouse_menu.log"
WEB_LOG = LOG_DIR / "catmouse_web.log"
DEMO_LOG = LOG_DIR / "catmouse_demo.log"
TRAIN_LOCK = LOG_DIR / "catmouse_train.lock"
WEB_FIRST_PORT, WEB_LAST_PORT = 8000, 8009
WEB_READY_TIMEOUT = 90.0
DEMO_START_GRACE = 6.0

MENU_W, MENU_H = 540, 736
CARD_W, CARD_H, CARD_GAP = 464, 66, 8
FIRST_CARD_Y = 178

# 启动时探一次 WMI；卡死时每个入口都启动不了，要直接说出来，而不是让人对着空窗口等。
_WMI_OK = True
WMI_BLOCK = "系统的 WMI 服务没有响应，3D 线启动时会卡在 import mujoco，窗口空白、没有任何输出。"

class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
_kernel32.GetProcessTimes.restype = wintypes.BOOL
_kernel32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
_kernel32.GetExitCodeProcess.restype = wintypes.BOOL
_kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
_kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
_kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
_kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
_kernel32.Process32FirstW.restype = wintypes.BOOL
_kernel32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
_kernel32.Process32NextW.restype = wintypes.BOOL
_kernel32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
_kernel32.TerminateProcess.restype = wintypes.BOOL
_kernel32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_TERMINATE = 0x0001
_TH32CS_SNAPPROCESS = 0x2


# ---------- 小工具 ----------

def log(message: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    try:
        LOG_DIR.mkdir(exist_ok=True)
        with MENU_LOG.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


def alert(message: str, *, confirm: bool = False, title: str = "猫抓老鼠 3D") -> bool:
    """弹一个系统对话框。pythonw 没有控制台，出错只能靠它。

    confirm=True 时是「是 / 否」两个按钮，返回是否点了「是」；否则只有一个「确定」。
    """
    flags = 0x1000 | (0x124 if confirm else 0x10)  # 置顶 + 是/否(默认否)+问号 或 叉号
    return ctypes.windll.user32.MessageBoxW(0, message, title, flags) == 6


def python_executable(gui: bool) -> str:
    """子进程用哪个解释器：优先项目内的 .venv（快捷方式就是指向它），没有再用当前这个。"""
    candidate = VENV_SCRIPTS / ("pythonw.exe" if gui else "python.exe")
    return str(candidate) if candidate.is_file() else sys.executable


def child_env() -> dict[str, str]:
    # 输出被重定向进日志文件时也按 UTF-8 写，免得中文变乱码。
    return {**os.environ, "PYTHONIOENCODING": "utf-8"}


def log_tail(path: Path, characters: int = 500) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()[-characters:]
    except OSError:
        return "（没有日志）"


def system_info_responds(timeout: float = 2.0) -> bool:
    """platform.system() 在 Windows 上要问 WMI 服务，而 import mujoco 内部会调它。

    WMI 一旦卡死，3D 线的每个入口都会无声无息地停在启动那一刻（窗口空白、没有任何输出）。
    所以先用一个带超时的线程探一下，把这种情况直接告诉使用者。
    """
    answered: list[str] = []
    worker = threading.Thread(target=lambda: answered.append(platform.system()), daemon=True)
    worker.start()
    worker.join(timeout)
    return bool(answered)


def process_creation_time(pid: int) -> int | None:
    """还在运行的进程的创建时间（FILETIME）；进程已经退出或不存在就返回 None。"""
    handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not _kernel32.GetProcessTimes(handle, *(ctypes.byref(item) for item in times)):
            return None
        exit_code = wintypes.DWORD()
        # 已经退出、只是还被别的程序握着句柄的进程，也算不在：问它的退出码即可分辨。
        if not _kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)) or exit_code.value != 259:
            return None
        created = times[0]
        return (created.dwHighDateTime << 32) | created.dwLowDateTime
    finally:
        _kernel32.CloseHandle(handle)


def _descendants(root: int, root_created: int | None) -> list[int]:
    """root 的全部子孙。用系统快照按父进程号找，不经过 WMI。

    进程号会被系统回收再用，所以只认创建时间不早于 root 的进程：真正的子孙一定比 root 晚启动。
    """
    children: dict[int, list[int]] = {}
    snapshot = _kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if snapshot in (None, ctypes.c_void_p(-1).value):
        return []
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(entry)
        more = _kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            children.setdefault(entry.th32ParentProcessID, []).append(entry.th32ProcessID)
            more = _kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        _kernel32.CloseHandle(snapshot)
    found, stack = [], [root]
    while stack:
        for child in children.get(stack.pop(), ()):
            created = process_creation_time(child)
            if created is None or (root_created is not None and created < root_created):
                continue  # 已经退出，或者这个父进程号现在是别的程序的
            found.append(child)
            stack.append(child)
    return found


def _terminate(pid: int) -> None:
    handle = _kernel32.OpenProcess(_PROCESS_TERMINATE, False, pid)
    if not handle:
        return
    try:
        _kernel32.TerminateProcess(handle, 1)
    finally:
        _kernel32.CloseHandle(handle)


def kill_tree(process: subprocess.Popen, created: int | None) -> None:
    """结束启动出来的进程，连同它的子进程，先子后父。

    不用 taskkill /T：它要先问 WMI，WMI 卡死时会跟着一起卡死。
    .venv 里的 pythonw.exe 只是个启动器，真正的解释器是它的子进程，所以必须连子进程一起结束。
    created 是启动当时记下的创建时间：这个进程号现在已经归别的程序了，就不动它。
    """
    for pid in _descendants(process.pid, created):
        _terminate(pid)
    if created is None or process_creation_time(process.pid) == created:
        _terminate(process.pid)


def training_status() -> str:
    """当前身体模型下「演示真能加载」的训练产物。

    目录名与 snake3d.evolve 的默认产物目录同源：紧凑猫用 *_catmodel_v2，
    旧的链式产物（evolution_catmouse / coevolution_catmouse）身体对不上，不算数。
    """
    from snake3d.evolve import COEVOLUTION_RUN_DIR, DEFAULT_RUN_DIR, default_mouse_genome

    parts = []
    if (ROOT / COEVOLUTION_RUN_DIR / "cat_best_genome.npz").is_file():
        parts.append("共进化猫 + 学习型鼠" if default_mouse_genome() else "共进化猫")
    elif default_mouse_genome() is not None:
        parts.append("学习型鼠")
    if (ROOT / DEFAULT_RUN_DIR / "best_genome.npz").is_file():
        parts.append("进化猫")
    return "已训练：" + "、".join(parts) if parts else "还没训练过：演示里先用内置追捕本能"


# ---------- 各入口 ----------

def _web_service_answering(port: int) -> bool:
    """这个端口上跑的是不是本项目的网页服务（而不是别的程序）。"""
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/health", timeout=1.0
        ) as response:
            return b"ok" in response.read(200)
    except (OSError, ValueError):
        return False


def start_web_demo(status) -> str | None:
    """启动网页服务并打开浏览器。成功返回 None，失败返回给使用者看的原因。"""
    port = None
    for candidate in range(WEB_FIRST_PORT, WEB_LAST_PORT + 1):
        if _web_service_answering(candidate):
            webbrowser.open(f"http://127.0.0.1:{candidate}")  # 已经在跑：再开一个标签页
            return None
        with socket.socket() as probe:
            busy = probe.connect_ex(("127.0.0.1", candidate)) == 0
        if not busy:
            port = candidate
            break
    if port is None:
        return f"{WEB_FIRST_PORT}–{WEB_LAST_PORT} 端口都被别的程序占着，网页演示起不来。"

    url = f"http://127.0.0.1:{port}"
    if not _WMI_OK:
        return WMI_BLOCK + "\n\n所以网页演示现在起不来。"
    status(f"正在启动 3D 网页演示（端口 {port}）…")
    LOG_DIR.mkdir(exist_ok=True)
    with WEB_LOG.open("a", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            [python_executable(gui=True), "-m", "snake3d.webapp",
             "--port", str(port), "--no-browser"],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log_file,
            stderr=subprocess.STDOUT, env=child_env(),
            creationflags=subprocess.DETACHED_PROCESS,
        )
    created = process_creation_time(process.pid)
    deadline = time.monotonic() + WEB_READY_TIMEOUT
    started = time.monotonic()
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return (
                f"网页服务刚启动就退出了（代码 {process.returncode}）。日志末尾：\n\n"
                f"{log_tail(WEB_LOG)}"
            )
        if _web_service_answering(port):
            webbrowser.open(url)
            return None
        status(
            f"正在启动 3D 网页演示（已等 {time.monotonic() - started:.0f} 秒，"
            f"最多等 {WEB_READY_TIMEOUT:.0f} 秒）…"
        )
        time.sleep(0.25)
    kill_tree(process, created)
    return f"网页服务 {WEB_READY_TIMEOUT:.0f} 秒内没有就绪，已经把它停掉。日志：\n{WEB_LOG}"


def start_top_down_demo(status) -> str | None:
    if not _WMI_OK:
        return WMI_BLOCK + "\n\n所以俯视演示现在打不开。"
    status("正在打开俯视演示…")
    LOG_DIR.mkdir(exist_ok=True)
    with DEMO_LOG.open("a", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            [python_executable(gui=True), str(ROOT / "demo_pursuit.py")],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log_file,
            stderr=subprocess.STDOUT, env=child_env(),
            creationflags=subprocess.DETACHED_PROCESS,
        )
    # 正常情况下窗口会一直开着。启动后的几秒内就退出，说明导入或建模失败了。
    try:
        process.wait(timeout=DEMO_START_GRACE)
    except subprocess.TimeoutExpired:
        return None
    return f"俯视演示启动失败（代码 {process.returncode}）。日志末尾：\n\n{log_tail(DEMO_LOG)}"


def run_in_console(title: str, *commands: str) -> subprocess.Popen | None:
    """新开一个控制台窗口依次跑几条 `python <command>`，跑完不关窗口，方便看输出。

    整条命令外面多包一层引号：cmd 会剥掉首尾各一个引号，剩下的正好是要执行的内容。
    WMI 卡死时窗口里会一直没有任何输出，所以先问一句；使用者选择不打开时返回 None。
    """
    if not _WMI_OK and not alert(WMI_BLOCK + "\n\n仍然要打开这个窗口吗？", confirm=True):
        return None
    joined = " && ".join(f'"{python_executable(gui=False)}" {command}' for command in commands)
    return subprocess.Popen(
        f'cmd /k "title {title} && {joined}"',
        cwd=ROOT, env=child_env(), creationflags=subprocess.CREATE_NEW_CONSOLE,
    )


def start_training(title: str, *commands: str) -> str | None:
    """新开控制台跑训练。同一时间只允许一个：两个一起跑会互相覆盖 artifacts 下的结果。"""
    running = None
    try:
        pid_text, created_text, name = TRAIN_LOCK.read_text(encoding="utf-8").split(maxsplit=2)
        if process_creation_time(int(pid_text)) == int(created_text):
            running = name.strip()
    except (OSError, ValueError):
        pass  # 没有锁文件或锁文件损坏：都当作没有训练在跑
    if running:
        log(f"没启动「{title}」：已有训练在跑（{running}）")
        alert(
            f"已经有一个训练在跑：{running}。\n\n"
            "两个训练同时跑会互相覆盖 artifacts 下的结果文件。\n"
            "等那个窗口里的训练结束，把窗口关掉，再来开新的。"
        )
        return None
    # 训练跑完后在窗口里留一行提示再停住（cmd /k 不关窗口），方便看清是结束了还是卡住了。
    done = " && echo. && echo 训练结束：结果已写入 artifacts 目录，可以关掉本窗口。"
    process = run_in_console(f"猫抓老鼠 训练中：{title}", *(command + done for command in commands))
    if process is None:
        return None
    # 锁里记 PID + 进程创建时间：PID 会被系统回收再用，只看 PID 会误判。
    created = process_creation_time(process.pid)
    try:
        TRAIN_LOCK.write_text(f"{process.pid} {created or 0} {title}\n", encoding="utf-8")
    except OSError:
        pass
    return None


def open_readme(status) -> str | None:
    os.startfile(ROOT / "README.md")
    return None


def run_selftest(status) -> str | None:
    run_in_console("猫抓老鼠 自检", "-m snake3d.selftest")
    return None


def run_evaluation(status) -> str | None:
    # 300 局：单组标准误约 ±3 个百分点（100 局是 ±5，分不出 9 个百分点的差距）。
    run_in_console(
        "猫抓老鼠 评测 300 局",
        "-m snake3d.eval_pursuit --games 300",
        "-m snake3d.report",
    )
    return None


BUTTONS = [
    {"title": "3D 网页演示", "sub": "浏览器里的 3D 画面，可自己开猫，M 键换老鼠",
     "icon": "dpad", "tint": T.TEAL, "tint_dark": T.TEAL_DARK, "action": start_web_demo},
    {"title": "俯视实时演示", "sub": "小窗口俯视图，看得见双方的视野扇形和鼠道",
     "icon": "target", "tint": T.BLUE, "tint_dark": (28, 70, 140),
     "action": start_top_down_demo},
    {"title": "训练：猫鼠共进化", "sub": "约 15 分钟，新窗口显示进度，结果自动用于演示",
     "icon": "network", "tint": T.PURPLE, "tint_dark": (88, 55, 170),
     "action": lambda status: start_training("猫鼠共进化", "-m snake3d.coevolve")},
    {"title": "训练：只训练猫", "sub": "约 7 分钟 CMA-ES，对手是脚本鼠，结束后自动重评选冠军",
     "icon": "network", "tint": T.CYAN, "tint_dark": T.CYAN_DARK,
     "action": lambda status: start_training("只训练猫", "-m snake3d.evolve")},
    {"title": "评测 300 局并刷新看板", "sub": "约 3 分钟，更新胜率表和改动历史里的当前状态",
     "icon": "trophy", "tint": T.AMBER, "tint_dark": (150, 95, 10), "action": run_evaluation},
    {"title": "运行自检", "sub": "约 10 秒，检查回合规则、视角、巢穴和地图",
     "icon": "globe", "tint": T.GREEN, "tint_dark": T.GREEN_DARK, "action": run_selftest},
    {"title": "说明文档", "sub": "README.md：规则、目录结构、常用命令",
     "icon": "path", "tint": T.TEXT_FAINT, "tint_dark": (70, 80, 108), "action": open_readme},
]

_ICONS = {
    "dpad": T.draw_dpad_icon,
    "target": T.draw_target_icon,
    "network": T.draw_network_icon,
    "trophy": T.draw_trophy_icon,
    "globe": T.draw_globe_icon,
    "path": T.draw_path_icon,
}


# ---------- 菜单 ----------

def card_at(position) -> int:
    for index in range(len(BUTTONS)):
        top = FIRST_CARD_Y + index * (CARD_H + CARD_GAP)
        if (MENU_W - CARD_W) // 2 <= position[0] < (MENU_W + CARD_W) // 2 and top <= position[1] < top + CARD_H:
            return index
    return -1


def draw(screen, hover: int, status: str, ready: tuple[str, tuple[int, int, int]]) -> None:
    # 等子进程的那几秒钟也要处理系统消息，否则窗口会被系统标成「未响应」。
    pg.event.pump()
    T.vertical_gradient(screen, T.BG_TOP, T.BG_BOTTOM)
    T.radial_glow(screen, (60, 120), 190, T.GLOW_TEAL, 55)
    T.radial_glow(screen, (MENU_W - 50, 360), 220, T.GLOW_BLUE, 50)

    logo = pg.Rect(38, 40, 52, 52)
    T.card(screen, logo, T.TEAL_DARK, 14, T.TEAL, 1)
    T.draw_target_icon(screen, logo.centerx, logo.centery, 28, T.TEXT)
    screen.blit(T.font(30, bold=True).render("猫抓老鼠 3D", True, T.TEXT), (104, 42))
    screen.blit(
        T.font(14).render("MuJoCo 场景 · 扇形视角 · 猫鼠共进化", True, T.TEXT_DIM), (106, 82)
    )

    # 左上角有光晕，绿字直接画上去看不清，垫一块深色底。
    ready_surface = T.font(14).render(ready[0], True, ready[1])
    pill = pg.Rect(36, 112, ready_surface.get_width() + 22, 26)
    T.card(screen, pill, (18, 21, 31), 13, T.BORDER_SOFT, 1)
    screen.blit(ready_surface, (47, 118))
    if status:
        screen.blit(T.font(14).render(status, True, T.CYAN), (40, 144))
    elif not _WMI_OK:
        screen.blit(
            T.font(14, bold=True).render("WMI 没响应：演示、训练都启动不了，重启电脑后恢复", True, T.AMBER_BRIGHT),
            (40, 142),
        )

    x0 = (MENU_W - CARD_W) // 2
    for index, button in enumerate(BUTTONS):
        rect = pg.Rect(x0, FIRST_CARD_Y + index * (CARD_H + CARD_GAP), CARD_W, CARD_H)
        active = index == hover
        T.card(screen, rect,
               T.SURFACE_HOVER if active else T.SURFACE,
               16, button["tint"] if active else T.BORDER_SOFT, 2 if active else 1)
        icon_x, icon_y = rect.x + 44, rect.centery
        pg.draw.circle(screen, button["tint_dark"], (icon_x, icon_y), 24)
        if active:
            pg.draw.circle(screen, button["tint"], (icon_x, icon_y), 24, 2)
        _ICONS[button["icon"]](screen, icon_x, icon_y, 23)
        screen.blit(T.font(20, bold=True).render(button["title"], True, T.TEXT), (rect.x + 84, rect.y + 11))
        screen.blit(T.font(13).render(button["sub"], True, T.TEXT_DIM), (rect.x + 84, rect.y + 38))

    tip = T.font(13).render("↑↓ 或鼠标选择 · 回车 / 点击运行 · Esc 退出", True, T.TEXT_FAINT)
    screen.blit(tip, tip.get_rect(center=(MENU_W // 2, MENU_H - 24)))
    pg.display.flip()


def main() -> int:
    global _WMI_OK
    _WMI_OK = system_info_responds()
    if not _WMI_OK:
        keep_going = alert(WMI_BLOCK + "\n\n重启电脑即可恢复。\n\n仍然要打开菜单吗？", confirm=True)
        if not keep_going:
            return 0

    pg.init()
    screen = pg.display.set_mode((MENU_W, MENU_H))
    pg.display.set_caption("猫抓老鼠 3D · 启动菜单")
    clock = pg.time.Clock()
    hover = -1
    ready_text = training_status()
    ready = (ready_text, T.GREEN if ready_text.startswith("已训练") else T.AMBER)

    def activate(index: int) -> None:
        draw(screen, index, "", ready)
        try:
            error = BUTTONS[index]["action"](lambda text: draw(screen, index, text, ready))
        except Exception:  # noqa: BLE001 - 任何一个入口崩了都要弹出来，不能让菜单无声退出
            log(traceback.format_exc())
            error = traceback.format_exc()[-600:]
        if error:
            log(f"{BUTTONS[index]['title']}：{error}")
            alert(error)

    while True:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return 0
            if event.type == pg.MOUSEMOTION:
                hover = card_at(event.pos)
            elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1 and hover >= 0:
                activate(hover)
            elif event.type == pg.KEYDOWN:
                if event.key in (pg.K_ESCAPE, pg.K_q):
                    return 0
                elif event.key in (pg.K_UP, pg.K_w):
                    hover = (hover - 1) % len(BUTTONS)
                elif event.key in (pg.K_DOWN, pg.K_s):
                    hover = (hover + 1) % len(BUTTONS)
                elif event.key in (pg.K_RETURN, pg.K_KP_ENTER, pg.K_SPACE) and hover >= 0:
                    activate(hover)
        draw(screen, hover, "", ready)
        clock.tick(30)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        details = traceback.format_exc()
        log(details)
        pg.quit()
        alert(f"启动菜单出了错：\n\n{details[-600:]}")
        raise SystemExit(1) from None
