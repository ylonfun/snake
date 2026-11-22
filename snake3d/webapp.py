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

from .config import Snake3DConfig, observation_dim
from .env import Snake3DEnv
from .evolve import _instinct_genome, _policy_action, load_genome
from .web_state import scene_snapshot


WEB_DIRECTORY = Path(__file__).resolve().parent / "web"
LOGGER = logging.getLogger(__name__)


def create_app(
    prey_type: str = "mouse",
    genome_path: str | Path = "artifacts/evolution_mouse_spine/best_genome.npz",
    metrics_path: str | Path = "artifacts/evolution_mouse_spine/evolution_metrics.json",
    control_mode: str = "ai",
    policy_mode: str = "genome",
) -> FastAPI:
    if control_mode not in ("ai", "manual"):
        raise ValueError(f"unknown control mode: {control_mode!r}")
    if policy_mode not in ("genome", "instinct"):
        raise ValueError(f"unknown policy mode: {policy_mode!r}")

    policy = {
        "name": Path(genome_path).name,
        "available": False,
        "error": None,
        "note": None,
    }
    policy_weights = None
    policy_bias = None
    if policy_mode == "instinct":
        policy_weights, policy_bias = _instinct_genome(
            observation_dim(Snake3DConfig(prey_type=prey_type))
        )
        policy["name"] = "内置追食本能（解析构造）"
        policy["available"] = True
        policy["note"] = "未加载训练权重；10 局实测首次捕获 185.9 步，快于当前进化基因的 200.3 步"
    else:
        try:
            policy_weights, policy_bias = load_genome(
                genome_path, Snake3DConfig(prey_type=prey_type)
            )
            policy["available"] = True
            policy["note"] = "训练权重；10 局实测首次捕获 200.3 步"
        except Exception as exc:
            # 没有可用 checkpoint 时也要能演示追鼠：回退到解析构造的追食本能策略。
            policy["error"] = str(exc)
            policy["name"] = "内置追食本能（解析构造）"
            policy["note"] = f"策略文件不可用，已回退到内置本能：{exc}"
            policy_weights, policy_bias = _instinct_genome(
                observation_dim(Snake3DConfig(prey_type=prey_type))
            )
            policy["available"] = True
            LOGGER.warning(
                "AI checkpoint unusable (%s); using built-in pursuit instinct", exc
            )
    policy_weights.setflags(write=False)
    policy_bias.setflags(write=False)

    metrics_file_path = Path(metrics_path)
    app = FastAPI(title="Snake3D Web")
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
        env = Snake3DEnv(Snake3DConfig(prey_type=prey_type))
        session_control_mode = control_mode

        def make_snapshot(info, mode: str, **kwargs):
            snapshot = scene_snapshot(env, info=info, **kwargs)
            snapshot["control_mode"] = mode
            snapshot["policy"] = policy
            return snapshot

        try:
            latest_observation, info = env.reset(randomize_spawn=True)
            last_snapshot = make_snapshot(info, session_control_mode)
            await websocket.send_json(last_snapshot)

            while True:
                try:
                    message = await websocket.receive_json()
                except WebSocketDisconnect:
                    raise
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
                        latest_observation, info = env.reset(
                            seed=seed, randomize_spawn=True
                        )
                    except ValueError as exc:
                        await websocket.send_json(
                            {"type": "error", "message": str(exc)}
                        )
                        continue
                    last_snapshot = make_snapshot(info, session_control_mode)
                    await websocket.send_json(last_snapshot)
                    continue

                if message_type != "action":
                    await websocket.send_json(
                        {"type": "error", "message": "未知消息类型"}
                    )
                    continue

                if session_control_mode == "ai":
                    if last_snapshot["terminated"] or last_snapshot["truncated"]:
                        await websocket.send_json(last_snapshot)
                        continue
                    try:
                        action = _policy_action(
                            policy_weights,
                            policy_bias,
                            latest_observation,
                            env.config,
                        )
                        observation, reward, terminated, truncated, info = env.step(
                            action
                        )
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

                if last_snapshot["terminated"] or last_snapshot["truncated"]:
                    await websocket.send_json(last_snapshot)
                    continue

                latest_observation, reward, terminated, truncated, info = env.step(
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
    parser = argparse.ArgumentParser(description="启动 Snake3D 本地网页服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--prey-type", choices=("apple", "mouse"), default="mouse")
    parser.add_argument(
        "--genome", default="artifacts/evolution_mouse_spine/best_genome.npz"
    )
    parser.add_argument(
        "--metrics", default="artifacts/evolution_mouse_spine/evolution_metrics.json"
    )
    parser.add_argument("--control-mode", choices=("ai", "manual"), default="ai")
    parser.add_argument(
        "--policy",
        choices=("genome", "instinct"),
        default="genome",
        help="genome=训练权重（默认）；instinct=内置解析本能（10 局实测 185.9 步，更快）",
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
            ),
            host=args.host,
            port=args.port,
        )
    finally:
        if browser_timer is not None:
            browser_timer.cancel()