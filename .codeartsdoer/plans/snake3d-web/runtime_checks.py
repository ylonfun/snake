#!/usr/bin/env python3
"""Dynamic Snake3D web contract checks against an already running local service."""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import copy
import inspect
import json
import os
import sys
import traceback
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
HTTP_BASE = os.environ.get("SNAKE3D_WEB_URL", "http://127.0.0.1:8000").rstrip("/")
WS_URL = HTTP_BASE.replace("http", "ws", 1) + "/ws"
PASSED = 0
FAILED = 0


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check(contract: str, clause: str, function) -> None:
    global PASSED, FAILED
    try:
        function()
    except Exception as exc:
        FAILED += 1
        print(f"CHECK {contract} {clause}: FAIL — {type(exc).__name__}: {exc}".replace("\n", " "))
        traceback.print_exc()
    else:
        PASSED += 1
        print(f"CHECK {contract} {clause}: PASS")


async def check_async(contract: str, clause: str, function) -> None:
    global PASSED, FAILED
    try:
        await function()
    except Exception as exc:
        FAILED += 1
        print(f"CHECK {contract} {clause}: FAIL — {type(exc).__name__}: {exc}".replace("\n", " "))
        traceback.print_exc()
    else:
        PASSED += 1
        print(f"CHECK {contract} {clause}: PASS")


def validate_state(state: dict) -> None:
    require(set(state) == {"type", "reward", "terminated", "truncated", "config", "snake", "prey", "zones", "obstacles", "info"}, "top-level payload keys differ from C-SNAPSHOT@1")
    require(state["type"] == "state", "type must be state")
    require(type(state["reward"]) is float, "reward must be native float")
    require(type(state["terminated"]) is bool and type(state["truncated"]) is bool, "termination flags must be native bool")
    require(set(state["config"]) >= {"n_segments", "arena_half_size", "segment_length", "segment_radius"}, "config fields are incomplete")
    require(isinstance(state["snake"], list) and state["snake"], "snake must be a non-empty list")
    for index, segment in enumerate(state["snake"]):
        require(segment["name"] == f"segment_{index}", "snake must be ordered head to tail")
        require(len(segment["position"]) == 3 and len(segment["quaternion"]) == 4, "segment vector sizes are invalid")
    require(len(state["prey"]["position"]) == 3 and type(state["prey"]["radius"]) is float, "prey payload is invalid")
    require({zone["kind"] for zone in state["zones"]} == {"hazard", "reward", "rest"}, "zones must contain hazard/reward/rest")
    for obstacle in state["obstacles"]:
        require(obstacle["type"] in {"box", "cylinder"}, "unknown obstacle type")
        require(len(obstacle["position"]) == 3 and len(obstacle["size"]) == 3 and len(obstacle["quaternion"]) == 4, "obstacle vector sizes are invalid")
    json.dumps(state, allow_nan=False)


async def receive_json(websocket) -> dict:
    raw = await asyncio.wait_for(websocket.recv(), timeout=15)
    message = json.loads(raw)
    require(isinstance(message, dict), "server message must be a JSON object")
    return message


async def send_json(websocket, message: dict) -> None:
    await websocket.send(json.dumps(message))


def assert_error(message: dict) -> None:
    require(message.get("type") == "error" and isinstance(message.get("message"), str), "invalid error payload")


def snapshot_signature(scene_snapshot) -> None:
    parameters = inspect.signature(scene_snapshot).parameters
    require(list(parameters) == ["env", "info", "reward", "terminated", "truncated"], "scene_snapshot parameter list differs from contract")
    require(parameters["info"].kind is inspect.Parameter.KEYWORD_ONLY, "info must be keyword-only")
    for name, default in (("reward", 0.0), ("terminated", False), ("truncated", False)):
        require(parameters[name].kind is inspect.Parameter.KEYWORD_ONLY and parameters[name].default == default, f"invalid default/kind for {name}")


def snapshot_payload_and_purity(mujoco, np, PREY_BODY_NAME, Snake3DEnv, scene_snapshot) -> None:
    env = Snake3DEnv()
    try:
        _, info = env.reset(seed=17)
        original_info = copy.deepcopy(info)
        qpos = env.data.qpos.copy()
        qvel = env.data.qvel.copy()
        first = scene_snapshot(env, info=info)
        second = scene_snapshot(env, info=info)
        validate_state(first)
        require(first == second, "repeated serialization must be identical")
        require(info == original_info, "serialization mutated info")
        require(np.array_equal(env.data.qpos, qpos) and np.array_equal(env.data.qvel, qvel), "serialization advanced or changed physics")
        require(first["info"] == original_info, "info was not preserved")
        require(first["config"]["n_segments"] == env.config.n_segments, "n_segments mismatch")
        require(len(first["snake"]) == env.config.n_segments, "snake length mismatch")
        for item in first["snake"]:
            body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, item["name"])
            require(body_id >= 0, f"unknown body {item['name']}")
            require(np.allclose(item["position"], env.data.xpos[body_id]), f"position mismatch for {item['name']}")
            require(np.allclose(item["quaternion"], env.data.xquat[body_id]), f"wxyz quaternion mismatch for {item['name']}")
        prey_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, PREY_BODY_NAME)
        require(np.allclose(first["prey"]["position"], env.data.xpos[prey_id]), "prey position mismatch")
        require(first["prey"]["radius"] == env.config.prey_radius, "prey radius mismatch")
        expected_obstacles = set()
        for geom_id in range(env.model.ngeom):
            name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            if name.startswith(("wall_", "obstacle_")):
                expected_obstacles.add(name)
        actual_obstacles = {item["name"]: item for item in first["obstacles"]}
        require(set(actual_obstacles) == expected_obstacles, "wall_*/obstacle_* coverage mismatch")
        for geom_id in range(env.model.ngeom):
            name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            if name not in expected_obstacles:
                continue
            item = actual_obstacles[name]
            expected_type = "box" if env.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX else "cylinder"
            require(item["type"] == expected_type, f"geom type mismatch for {name}")
            require(np.allclose(item["size"], env.model.geom_size[geom_id]), f"geom size mismatch for {name}")
            require(np.allclose(item["position"], env.data.geom_xpos[geom_id]), f"geom position mismatch for {name}")
            require(np.allclose(item["quaternion"], env.data.geom_xquat[geom_id]), f"geom quaternion mismatch for {name}")
    finally:
        env.close()


def http_routes() -> None:
    with urlopen(HTTP_BASE + "/api/health", timeout=5) as response:
        require(response.status == 200 and json.load(response) == {"status": "ok"}, "health endpoint mismatch")
    with urlopen(HTTP_BASE + "/", timeout=5) as response:
        require(response.status == 200 and 'id="scene-container"' in response.read().decode("utf-8"), "index endpoint mismatch")
    with urlopen(HTTP_BASE + "/static/app.js", timeout=5) as response:
        require(response.status == 200, "static app.js is unavailable")


async def websocket_protocol(websockets) -> None:
    async with websockets.connect(WS_URL) as websocket:
        initial = await receive_json(websocket)
        validate_state(initial)
        require(initial["info"]["steps"] == 0, "initial reset must have zero steps")
        await send_json(websocket, {"type": "action", "turn": 0.25, "speed": 0.5, "rest": False})
        stepped = await receive_json(websocket)
        validate_state(stepped)
        require(stepped["info"]["steps"] == 1, "one action must execute exactly one step")
        await websocket.send("{not-json")
        assert_error(await receive_json(websocket))
        for message in (
            {"type": "unknown"},
            {"type": "action", "turn": 2, "speed": 0.5, "rest": False},
            {"type": "action", "turn": 0, "speed": -0.1, "rest": False},
            {"type": "action", "turn": 0, "speed": 0.5, "rest": "yes"},
        ):
            await send_json(websocket, message)
            assert_error(await receive_json(websocket))
        await websocket.send('{"type":"action","turn":NaN,"speed":0.5,"rest":false}')
        assert_error(await receive_json(websocket))
        await send_json(websocket, {"type": "action", "turn": 0, "speed": 0, "rest": True})
        require((await receive_json(websocket))["info"]["steps"] == 2, "invalid messages must not advance the environment")
        await send_json(websocket, {"type": "reset", "seed": 9})
        reset = await receive_json(websocket)
        validate_state(reset)
        require(reset["info"]["steps"] == 0 and reset["info"]["captures"] == 0, "reset did not clear episode counters")
        require(reset["info"]["health"] == 1.0 and reset["info"]["energy"] == 1.0 and reset["info"]["fatigue"] == 0.0, "reset did not restore physiology")
        await send_json(websocket, {"type": "action", "turn": 0, "speed": 0, "rest": True})
        require((await receive_json(websocket))["info"]["steps"] == 1, "action after reset failed")
        await send_json(websocket, {"type": "reset"})
        require((await receive_json(websocket))["info"]["steps"] == 0, "reset without seed failed")


async def independent_connections(websockets) -> None:
    async with AsyncExitStack() as stack:
        first = await stack.enter_async_context(websockets.connect(WS_URL))
        second = await stack.enter_async_context(websockets.connect(WS_URL))
        require((await receive_json(first))["info"]["steps"] == 0, "first connection did not reset")
        require((await receive_json(second))["info"]["steps"] == 0, "second connection did not reset")
        await send_json(first, {"type": "action", "turn": 0, "speed": 0, "rest": True})
        require((await receive_json(first))["info"]["steps"] == 1, "first connection action failed")
        await send_json(second, {"type": "action", "turn": 0, "speed": 0, "rest": True})
        require((await receive_json(second))["info"]["steps"] == 1, "connections share environment state")
        await send_json(first, {"type": "reset"})
        require((await receive_json(first))["info"]["steps"] == 0, "first connection reset failed")
        await send_json(second, {"type": "action", "turn": 0, "speed": 0, "rest": True})
        require((await receive_json(second))["info"]["steps"] == 2, "first reset affected second connection")


async def done_action_replays_last_snapshot(websockets, max_episode_steps: int) -> None:
    async with websockets.connect(WS_URL) as websocket:
        await receive_json(websocket)
        action = {"type": "action", "turn": 0, "speed": 0, "rest": True}
        done = None
        for _ in range(max_episode_steps + 1):
            await send_json(websocket, action)
            state = await receive_json(websocket)
            if state["terminated"] or state["truncated"]:
                done = state
                break
        require(done is not None, f"episode did not finish within {max_episode_steps + 1} actions")
        await send_json(websocket, action)
        require(await receive_json(websocket) == done, "action after done must resend the unchanged last snapshot")


async def async_main() -> int:
    try:
        import mujoco
        import numpy as np
        import websockets
        from snake3d.config import PREY_BODY_NAME, Snake3DConfig
        from snake3d.env import Snake3DEnv
        from snake3d.web_state import scene_snapshot
        from snake3d.webapp import main as entry_main
    except Exception as exc:
        print(f"DYNAMIC: FAILURE — imports failed: {type(exc).__name__}: {exc}")
        return 1

    check("C-SNAPSHOT@1", "signature", lambda: snapshot_signature(scene_snapshot))
    check("C-SNAPSHOT@1", "payload-and-purity", lambda: snapshot_payload_and_purity(mujoco, np, PREY_BODY_NAME, Snake3DEnv, scene_snapshot))
    check("C-WS@1", "http-routes", http_routes)
    await check_async("C-WS@1", "websocket-protocol", lambda: websocket_protocol(websockets))
    await check_async("C-WS@1", "independent-connections", lambda: independent_connections(websockets))
    await check_async("C-WS@1", "done-action-replays-last-snapshot", lambda: done_action_replays_last_snapshot(websockets, Snake3DConfig().max_episode_steps))

    def entry_signature() -> None:
        parameters = inspect.signature(entry_main).parameters
        require(list(parameters) == ["argv"], "main must accept argv")
        require(parameters["argv"].default is None, "argv must default to None")

    check("C-ENTRY@1", "main-signature", entry_signature)
    print(f"DYNAMIC SUMMARY: {PASSED} passed, {FAILED} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))