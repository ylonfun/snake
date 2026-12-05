from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
import webbrowser

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from .coevolve import LinearMouse, load_mouse_genome
from .config import CatMouseConfig, observation_dim
from .env import CatMouseEnv
from .evolve import (
    CatPolicy,
    _instinct_genome,
    default_mouse_genome,
    load_genome_policy,
    resolve_default_genome,
)
from .web_state import scene_snapshot


WEB_DIRECTORY = Path(__file__).resolve().parent / "web"
LOGGER = logging.getLogger(__name__)
# 回合结束后把胜负画面停留这么多秒，再自动开下一局（演示不用守着点复位）。
ROUND_END_HOLD_SECONDS = 3.0


def create_app(
    prey_type: str = "mouse",
    genome_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
    control_mode: str = "ai",
    policy_mode: str = "genome",
    mouse: str = "script",
    mouse_genome_path: str | Path | None = None,
) -> FastAPI:
    """猫基因、训练曲线、鼠基因不给路径时自动找。猫基因按对手挑：对手是脚本鼠
    （默认）用只训猫的进化，对手是学习型鼠用共进化猫，两只都练过才有的挑；
    鼠基因只有共进化目录下才有（`snake3d.coevolve` 训练得到）。"""
    if control_mode not in ("ai", "manual"):
        raise ValueError(f"unknown control mode: {control_mode!r}")
    if policy_mode not in ("genome", "instinct"):
        raise ValueError(f"unknown policy mode: {policy_mode!r}")
    if mouse not in ("script", "learned"):
        raise ValueError(f"unknown mouse policy: {mouse!r}")

    resolved = None
    if genome_path is None or metrics_path is None:
        resolved = resolve_default_genome(mouse)
    genome_path = Path(
        genome_path if genome_path is not None
        else (resolved[0] if resolved else "best_genome.npz")
    )
    metrics_path = Path(
        metrics_path if metrics_path is not None
        else (resolved[1] if resolved else "evolution_metrics.json")
    )

    policy = {
        "name": genome_path.name,
        "available": False,
        "error": None,
        "note": None,
    }
    policy_config = CatMouseConfig(prey_type=prey_type)
    cat_policy: CatPolicy | None = None
    if policy_mode == "instinct":
        cat_policy = CatPolicy(
            *_instinct_genome(observation_dim(policy_config)), policy_config
        )
        policy["name"] = "内置追捕本能（手写规则）"
        policy["available"] = True
        policy["note"] = "看得见老鼠就转向追，看不见就满舵扫视；没有学习成分"
    else:
        try:
            cat_policy = load_genome_policy(genome_path, policy_config)
            policy["available"] = True
            label = "共进化猫" if genome_path.parent.name.startswith("coevolution") else "进化猫"
            if cat_policy.memory_dim:
                label += "·记忆"
            if cat_policy.patrol:
                label += "·巡游搜索"
            policy["name"] = f"{label}（{genome_path.name}）"
            policy["note"] = (
                "看不见鼠时巡游搜索（转一圈后绕大圈），看见后用训练权重追击"
                if cat_policy.patrol
                else "训练权重：回合制规则下进化得到"
            )
        except Exception as exc:
            # 没有可用 checkpoint 时也要能演示：回退到手写的追捕本能策略。
            policy["error"] = str(exc)
            policy["name"] = "内置追捕本能（手写规则）"
            policy["note"] = f"策略文件不可用，已回退到内置本能：{exc}"
            cat_policy = CatPolicy(
                *_instinct_genome(observation_dim(policy_config)), policy_config
            )
            policy["available"] = True
            LOGGER.warning(
                "AI checkpoint unusable (%s); using built-in pursuit instinct", exc
            )

    # 老鼠：默认是环境内置的脚本鼠；共进化训练出鼠基因后，可以切到学习型鼠。
    mouse_policy: dict[str, object] = {
        "available": False,
        "name": "脚本鼠（内置状态机）",
        "error": None,
    }
    learned_mouse: LinearMouse | None = None
    mouse_file = (
        Path(mouse_genome_path)
        if mouse_genome_path is not None
        else default_mouse_genome()
    )
    if mouse_file is not None and mouse_file.is_file():
        try:
            learned_mouse = load_mouse_genome(mouse_file)
            mouse_policy["available"] = True
            mouse_policy["name"] = f"学习型鼠（{mouse_file.parent.name}）"
        except Exception as exc:
            mouse_policy["error"] = str(exc)
            LOGGER.warning(
                "learned mouse genome unusable (%s); using scripted mouse", exc
            )

    metrics_file_path = Path(metrics_path)
    app = FastAPI(title="猫抓老鼠 3D 网页演示")
    app.mount(
        "/static",
        StaticFiles(directory=WEB_DIRECTORY, check_dir=False),
        name="static",
    )

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIRECTORY / "index.html")

    @app.get("/dashboard")
    async def dashboard() -> FileResponse:
        path = Path(__file__).resolve().parent.parent / "artifacts" / "pursuit_dashboard.html"
        if not path.exists():
            raise HTTPException(
                status_code=404,
                detail="dashboard not generated; run `python -m snake3d.report` first",
            )
        return FileResponse(path)

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/evolution")
    async def evolution_metrics() -> dict[str, object]:
        try:
            with metrics_file_path.open("r", encoding="utf-8") as metrics_file:
                metrics = json.load(metrics_file)
                updated_at = os.fstat(metrics_file.fileno()).st_mtime
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail="evolution metrics not found"
            ) from exc
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            raise HTTPException(
                status_code=503, detail="invalid evolution metrics"
            ) from exc

        if (
            not isinstance(metrics, dict)
            or not isinstance(metrics.get("generations"), list)
            or any(not isinstance(record, dict) for record in metrics["generations"])
        ):
            raise HTTPException(status_code=503, detail="invalid evolution metrics")

        generations = metrics["generations"]
        return {
            **metrics,
            "generation_count": len(generations),
            "latest": generations[-1] if generations else None,
            "updated_at": updated_at,
            "updated_recently": time.time() - updated_at <= 30,
        }

    @app.websocket("/ws")
    async def websocket_session(websocket: WebSocket) -> None:
        await websocket.accept()
        env = CatMouseEnv(CatMouseConfig(prey_type=prey_type))
        session_control_mode = control_mode
        session_mouse_mode = "learned" if (mouse == "learned" and learned_mouse) else "script"
        latest_observation = None
        last_snapshot = None
        round_ended_at: float | None = None

        def make_snapshot(info, mode: str, **kwargs):
            snapshot = scene_snapshot(env, info=info, **kwargs)
            snapshot["control_mode"] = mode
            snapshot["policy"] = policy
            snapshot["mouse_policy"] = {**mouse_policy, "mode": session_mouse_mode}
            return snapshot

        def step_env(action):
            """推进一步。学习型鼠模式下，老鼠的期望速度由训练出的鼠基因给出。"""
            mouse_action = (
                learned_mouse.act(env) if session_mouse_mode == "learned" else None
            )
            return env.step(action, mouse_action)

        def start_round(seed: int | None = None) -> None:
            nonlocal latest_observation, last_snapshot, round_ended_at
            latest_observation, info = env.reset(seed=seed, randomize_spawn=True)
            cat_policy.reset()  # 带记忆的猫：新的一局从零开始记
            last_snapshot = make_snapshot(info, session_control_mode)
            round_ended_at = None

        def round_finished() -> bool:
            return bool(last_snapshot["terminated"] or last_snapshot["truncated"])

        try:
            start_round()
            await websocket.send_json(last_snapshot)

            while True:
                try:
                    message = await websocket.receive_json()
                except WebSocketDisconnect:
                    # 客户端正常关闭页面：安静退出（finally 里关环境），不当异常打日志。
                    return
                except (json.JSONDecodeError, UnicodeDecodeError):
                    await websocket.send_json(
                        {"type": "error", "message": "消息必须是有效的 JSON"}
                    )
                    continue

                if not isinstance(message, dict):
                    await websocket.send_json(
                        {"type": "error", "message": "消息必须是 JSON 对象"}
                    )
                    continue

                message_type = message.get("type")
                if message_type == "mode":
                    requested_mode = message.get("mode")
                    if requested_mode not in ("ai", "manual"):
                        await websocket.send_json(
                            {"type": "error", "message": "mode 必须是 ai 或 manual"}
                        )
                        continue
                    if requested_mode == "ai" and not policy["available"]:
                        await websocket.send_json(
                            {"type": "error", "message": "policy unavailable"}
                        )
                        continue
                    session_control_mode = requested_mode
                    last_snapshot["control_mode"] = session_control_mode
                    await websocket.send_json(last_snapshot)
                    continue

                if message_type == "reset":
                    seed = message.get("seed")
                    if seed is not None and (
                        not isinstance(seed, int) or isinstance(seed, bool)
                    ):
                        await websocket.send_json(
                            {
                                "type": "error",
                                "message": "seed 必须是整数或 null",
                            }
                        )
                        continue
                    try:
                        start_round(seed)
                    except ValueError as exc:
                        await websocket.send_json(
                            {"type": "error", "message": str(exc)}
                        )
                        continue
                    await websocket.send_json(last_snapshot)
                    continue

                if message_type == "mouse":
                    requested_mouse = message.get("mouse")
                    if requested_mouse not in ("script", "learned"):
                        await websocket.send_json(
                            {"type": "error", "message": "mouse 必须是 script 或 learned"}
                        )
                        continue
                    if requested_mouse == "learned" and learned_mouse is None:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "message": "学习型鼠不可用：还没有训练出鼠基因"
                                + (
                                    f"（{mouse_policy['error']}）"
                                    if mouse_policy["error"]
                                    else ""
                                ),
                            }
                        )
                        continue
                    session_mouse_mode = requested_mouse
                    start_round()  # 换了老鼠，这一局重开才公平
                    await websocket.send_json(last_snapshot)
                    continue

                if message_type != "action":
                    await websocket.send_json(
                        {"type": "error", "message": "未知消息类型"}
                    )
                    continue

                if round_finished():
                    # 回合结束：胜负画面停几秒，然后自动开新一局（随机出生点）。
                    now = time.monotonic()
                    if round_ended_at is None:
                        round_ended_at = now
                    elif now - round_ended_at >= ROUND_END_HOLD_SECONDS:
                        start_round()
                        await websocket.send_json(last_snapshot)
                        continue
                    await websocket.send_json(last_snapshot)
                    continue

                if session_control_mode == "ai":
                    try:
                        action = cat_policy.act(latest_observation)
                        observation, reward, terminated, truncated, info = step_env(action)
                        snapshot = make_snapshot(
                            info,
                            session_control_mode,
                            reward=reward,
                            terminated=terminated,
                            truncated=truncated,
                        )
                    except Exception as exc:
                        await websocket.send_json(
                            {"type": "error", "message": f"AI 动作失败: {exc}"}
                        )
                        continue
                    latest_observation = observation
                    last_snapshot = snapshot
                    await websocket.send_json(last_snapshot)
                    continue

                turn = message.get("turn")
                speed = message.get("speed")
                numeric_values = (turn, speed)
                if any(
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    for value in numeric_values
                ):
                    await websocket.send_json(
                        {"type": "error", "message": "动作格式无效"}
                    )
                    continue

                turn = float(turn)
                speed = float(speed)
                if not -1.0 <= turn <= 1.0 or not 0.0 <= speed <= 1.0:
                    await websocket.send_json(
                        {"type": "error", "message": "动作超出允许范围"}
                    )
                    continue

                latest_observation, reward, terminated, truncated, info = step_env(
                    [turn, speed]
                )
                last_snapshot = make_snapshot(
                    info,
                    session_control_mode,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                )
                await websocket.send_json(last_snapshot)
        finally:
            env.close()

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="启动猫抓老鼠 3D 本地网页服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--prey-type", choices=("apple", "mouse"), default="mouse")
    parser.add_argument("--genome", default=None,
                        help="猫基因文件；不给则自动找（对手是脚本鼠用进化猫，是学习型鼠用共进化猫）")
    parser.add_argument("--metrics", default=None,
                        help="训练曲线 JSON；不给则取猫基因同目录下的")
    parser.add_argument("--mouse", choices=("script", "learned"), default="script",
                        help="script=脚本鼠（默认）；learned=共进化训练出的学习型鼠")
    parser.add_argument("--mouse-genome", default=None,
                        help="鼠基因文件；不给则自动找共进化目录下的")
    parser.add_argument("--control-mode", choices=("ai", "manual"), default="ai")
    parser.add_argument(
        "--policy",
        choices=("genome", "instinct"),
        default="genome",
        help="genome=训练权重（没有就自动回退到本能）；instinct=内置追捕本能（手写规则）",
    )
    args = parser.parse_args(argv)

    browser_timer = None
    if not args.no_browser:
        url = f"http://{args.host}:{args.port}"
        browser_timer = threading.Timer(1.0, webbrowser.open, args=(url,))
        browser_timer.daemon = True
        browser_timer.start()

    try:
        uvicorn.run(
            create_app(
                prey_type=args.prey_type,
                genome_path=args.genome,
                metrics_path=args.metrics,
                control_mode=args.control_mode,
                policy_mode=args.policy,
                mouse=args.mouse,
                mouse_genome_path=args.mouse_genome,
            ),
            host=args.host,
            port=args.port,
        )
    finally:
        if browser_timer is not None:
            browser_timer.cancel()


if __name__ == "__main__":
    main()