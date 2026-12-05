"""网页端无头冒烟测试：不起浏览器，起真实服务后走 WebSocket 协议。

覆盖：快照结构（紧凑猫 1 节 + 猫头位置、巢穴围墙 16 段、head_yaw、回合规则字段）、
AI 模式跑完一局、回合结束停留后自动开下一局、手动模式、复位、HTTP 接口。

用法（项目根目录）：
    $env:SDL_VIDEODRIVER="dummy"; .venv\\Scripts\\python.exe _scratch\\smoke_web.py
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402
from websockets.sync.client import connect  # noqa: E402

import snake3d.webapp as webapp  # noqa: E402

# 测试里把「胜负画面停留时间」缩短，不然每局结束都要等 3 秒。
webapp.ROUND_END_HOLD_SECONDS = 0.3

results: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    results.append((name, bool(condition), detail))
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")


def act(ws, turn: float = 0.0, speed: float = 1.0) -> dict:
    ws.send(json.dumps({"type": "action", "turn": turn, "speed": speed}))
    return json.loads(ws.recv())


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=10) as response:
        return response.read().decode("utf-8")


def main() -> int:
    # 鼠基因用 _scratch 里冒烟训练留下的那份：数值没意义，但格式是真的，
    # 而且不依赖 artifacts 下的正式训练是否已经跑完。
    mouse_genome = ROOT / "_scratch" / "coevolve_smoke" / "mouse_best_genome.npz"
    app = webapp.create_app(
        prey_type="mouse",
        policy_mode="instinct",
        control_mode="ai",
        mouse="learned",
        mouse_genome_path=mouse_genome,
    )
    # 没有鼠基因时不能抛异常：回退到脚本鼠。
    webapp.create_app(
        prey_type="mouse", policy_mode="instinct", mouse="learned",
        mouse_genome_path=ROOT / "_scratch" / "no_such_mouse.npz",
    )
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    check("服务启动", server.started)

    try:
        with connect(f"ws://127.0.0.1:{port}/ws", open_timeout=20) as ws:
            first = json.loads(ws.recv())
            text = json.dumps(first, ensure_ascii=False)
            check("快照可 JSON 序列化", len(text) > 1000, f"({len(text)} 字符)")
            check("快照含 cat 且不含 snake 键", "cat" in first and "snake" not in first)
            check("默认是紧凑猫：1 节、body_model=cat",
                  len(first["cat"]) == 1 and first["config"]["body_model"] == "cat",
                  f"(节数 {len(first['cat'])}，body_model={first['config'].get('body_model')})")
            head, centre = first.get("head"), first["cat"][0]["position"]
            head_gap = (
                ((head[0] - centre[0]) ** 2 + (head[1] - centre[1]) ** 2) ** 0.5
                if isinstance(head, list) else -1.0
            )
            check("快照含猫头位置，且在身体中心前方半个身长（0.35 m）",
                  abs(head_gap - 0.35) < 1e-6, f"(距身体中心 {head_gap:.3f} m)")
            names = [item["name"] for item in first["obstacles"]]
            nest_walls = [name for name in names if name.startswith("nest_wall_")]
            check("巢穴围墙 16 段", len(nest_walls) == 16, f"(实际 {len(nest_walls)})")
            check(
                "地形障碍 8 个",
                sum(name.startswith("obstacle_") for name in names) == 8,
            )
            check("外围墙 4 面", sum(name.startswith("wall_") for name in names) == 4)
            check(
                "巢穴围墙带朝向（旋转盒子）",
                any(
                    abs(item["quaternion"][3]) > 0.05
                    for item in first["obstacles"]
                    if item["name"].startswith("nest_wall_")
                ),
            )
            check("head_yaw 是有限数", isinstance(first["head_yaw"], float))
            config = first["config"]
            check(
                "回合规则字段齐全",
                config["episode_step_limit"] == 240
                and config["prep_steps"] == 96
                and config["fov_deg"] == 120.0
                and config["view_range"] == 8.0
                and abs(config["dt"] - 0.1) < 1e-9,
                json.dumps(
                    {
                        key: config[key]
                        for key in (
                            "episode_step_limit",
                            "prep_steps",
                            "fov_deg",
                            "view_range",
                            "cat_speed",
                            "mouse_speed",
                        )
                    },
                    ensure_ascii=False,
                ),
            )
            check(
                "鼠的视角参数已下发",
                config["mouse_fov_deg"] == 270.0 and config["mouse_view_range"] == 6.0,
                json.dumps(
                    {"mouse_fov_deg": config["mouse_fov_deg"],
                     "mouse_view_range": config["mouse_view_range"]}
                ),
            )
            prey = first["prey"]
            check(
                "快照含鼠的朝向与「看得见猫」",
                isinstance(prey["heading"], float) and isinstance(prey["sees_cat"], bool),
                f"(heading={prey.get('heading'):.3f} sees_cat={prey.get('sees_cat')})",
            )
            mouse_policy = first["mouse_policy"]
            check(
                "启动即用学习型鼠（命令行指定且鼠基因可用）",
                mouse_policy["mode"] == "learned" and mouse_policy["available"] is True,
                json.dumps(mouse_policy, ensure_ascii=False),
            )
            # 切到脚本鼠：本局重开。
            ws.send(json.dumps({"type": "mouse", "mouse": "script"}))
            state = json.loads(ws.recv())
            check(
                "切到脚本鼠并重开一局",
                state["mouse_policy"]["mode"] == "script" and state["info"]["steps"] == 0,
            )
            ws.send(json.dumps({"type": "mouse", "mouse": "bogus"}))
            error = json.loads(ws.recv())
            check("非法的鼠策略名被拒绝", error.get("type") == "error")
            ws.send(json.dumps({"type": "mouse", "mouse": "learned"}))
            state = json.loads(ws.recv())
            check("切回学习型鼠", state["mouse_policy"]["mode"] == "learned")
            # 学习型鼠模式下推进一步：鼠确实在动（不再走内置状态机）。
            before = state["prey"]["position"]
            state = act(ws)
            moved = sum(
                (state["prey"]["position"][axis] - before[axis]) ** 2 for axis in range(2)
            ) ** 0.5
            check("学习型鼠模式下鼠在动", moved > 1e-6, f"(一步位移 {moved:.4f} m)")
            ws.send(json.dumps({"type": "mouse", "mouse": "script"}))
            state = json.loads(ws.recv())
            check(
                "再切回脚本鼠",
                state["mouse_policy"]["mode"] == "script" and state["info"]["steps"] == 0,
            )
            nest = first["prey"]["nest"]
            check(
                "巢穴信息含形状与围墙",
                nest["shape"] == "circle"
                and nest["radius"] == 0.8
                and nest["wall_height"] == 0.6,
            )
            check(
                "策略信息已回填",
                first["policy"]["available"] is True
                and first["control_mode"] == "ai",
            )

            # AI 模式：最多换 5 个种子，跑到「出现过看得见老鼠并且抓到」的一局为止。
            # 要换种子是因为本能猫有四成左右的局全程看不见鼠（见 _scratch/probe_visibility.py），
            # 固定一个种子的话这条断言会随环境细节的变化而时灵时不灵。
            outcome = None
            end_state = None
            visible_seen = False
            for attempt in range(5):
                ws.send(json.dumps({"type": "reset", "seed": 5000 + attempt}))
                json.loads(ws.recv())
                outcome = None
                visible_seen = False
                for _ in range(400):
                    state = act(ws)
                    visible_seen = visible_seen or bool(state["info"]["prey_visible"])
                    if state["terminated"]:
                        outcome = state["info"]["outcome"]
                        end_state = state
                        break
                if visible_seen and outcome == "cat":
                    break
            check(
                "AI 模式一局能跑完", outcome in ("cat", "mouse"),
                f"(结果 {outcome}，种子 5000+{attempt})",
            )
            check(
                "结束时 phase/outcome 一致",
                end_state is not None
                and end_state["info"]["phase"] == "hunt"
                and end_state["info"]["steps"] <= 240,
            )
            check("AI 模式下出现过「看得见老鼠」并且抓到", visible_seen and outcome == "cat")

            # 回合结束后的停留期内：重复发同一帧，不推进。
            held = act(ws)
            check(
                "停留期内画面不推进",
                held["info"]["steps"] == end_state["info"]["steps"]
                and held["terminated"],
            )
            time.sleep(0.5)
            # 停留期过后：下一帧应是新的一局（steps=0，未结束）。
            restarted = None
            for _ in range(6):
                state = act(ws)
                if not state["terminated"]:
                    restarted = state
                    break
            check("停留期后自动开下一局", restarted is not None)
            check(
                "新一局从准备阶段开始",
                restarted is not None
                and restarted["info"]["phase"] == "prep"
                and restarted["info"]["outcome"] is None,
            )

            # 手动模式。
            ws.send(json.dumps({"type": "mode", "mode": "manual"}))
            state = json.loads(ws.recv())
            check("切到手动模式", state.get("control_mode") == "manual")
            before = state["info"]["steps"]
            state = act(ws, turn=0.5, speed=1.0)
            check("手动模式步数推进", state["info"]["steps"] == before + 1)
            ws.send(json.dumps({"type": "action", "turn": 9.0, "speed": 1.0}))
            error = json.loads(ws.recv())
            check("越界动作被拒绝", error.get("type") == "error")
            ws.send(json.dumps({"type": "reset", "seed": 123}))
            state = json.loads(ws.recv())
            check("复位到新局", state["info"]["steps"] == 0 and not state["terminated"])

        base = f"http://127.0.0.1:{port}"
        check("健康检查", json.loads(fetch(f"{base}/api/health")) == {"status": "ok"})
        page = fetch(f"{base}/")
        check(
            "首页含新的 HUD 元素",
            'id="score-cat"' in page
            and 'id="prey-visible"' in page
            and 'id="captures"' not in page,
        )
        check(
            "首页含鼠视角与换鼠按钮",
            'id="prey-sees-cat"' in page
            and 'id="mouse-button"' in page
            and 'href="/dashboard"' in page,
        )
        import re

        app_script = fetch(f"{base}/static/app.js")
        dashboard_script = fetch(f"{base}/static/dashboard.js")
        scene = fetch(f"{base}/static/scene.js")
        page_ids = set(re.findall(r'id="([^"]+)"', page))
        app_ids = set(re.findall(r'requiredElement\("([^"]+)"\)', app_script))
        dashboard_ids = set(re.findall(r'requiredElement\("([^"]+)"\)', dashboard_script))
        missing = sorted((app_ids | dashboard_ids) - page_ids)
        check("app.js / dashboard.js 引用的元素首页都有", not missing, f"(缺 {missing})")
        check(
            "scene.js 已接猫、鼠两个扇形视野与巢穴墙",
            "_syncFov" in scene and "_syncMouseView" in scene and "nestWallMaterial" in scene,
        )
        check(
            "快捷键 P / R / M / Tab 已接线",
            all(token in app_script for token in ('"KeyP"', '"KeyR"', '"KeyM"', '"Tab"')),
        )
        check(
            "训练曲线按 0–100% 绝对刻度画",
            "normalize(" not in dashboard_script and "mouse_survival_vs_instinct" in dashboard_script,
        )
    finally:
        server.should_exit = True
        thread.join(timeout=10)

    failed = [name for name, ok, _ in results if not ok]
    print("\n" + ("ALL PASS" if not failed else f"FAILED: {failed}"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
