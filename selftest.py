"""项目一键自检：确认依赖、存档与核心算法在当前机器上可用。

用法（在项目根目录，或任意目录直接调用本文件）：
    python selftest.py

退出码 0 = 全部通过，1 = 存在失败项。自动启用 SDL 无头模式，
不需要图形界面；只读，不会写入或覆盖任何训练存档。
"""
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

RESULTS = []


def check(name, fn):
    try:
        detail = fn()
    except Exception as exc:
        RESULTS.append((False, name, f"{type(exc).__name__}: {exc}"))
    else:
        RESULTS.append((True, name, detail or ""))


def check_deps():
    import numpy
    import pygame
    return f"numpy {numpy.__version__} / pygame {pygame.version.ver}"


def check_compile():
    import py_compile
    files = [f for f in sorted(os.listdir(ROOT)) if f.endswith(".py")]
    for name in files:
        py_compile.compile(os.path.join(ROOT, name), doraise=True)
    return f"{len(files)} 个根目录脚本编译通过"


def check_cycles():
    from path_game import (global_cycle, validate_cycle,
                           validate_partial_cycle)
    sizes = [(10, 10), (11, 11), (12, 12), (14, 14), (15, 15)]
    summary = []
    for w, h in sizes:
        cycle, excluded = global_cycle(w, h)
        if excluded is None:
            validate_cycle(cycle, w, h)
        else:
            validate_partial_cycle(cycle, w, h, excluded)
        summary.append(f"{w}x{h}={len(cycle)}")
    return "5 种尺寸回路合法：" + " / ".join(summary)


def check_hamilton():
    from settings import DIRECTIONS, COLS, ROWS
    from path_game import HamiltonSnake
    board = [(x, y) for x in range(COLS) for y in range(ROWS)]
    rnd = random.Random(0)
    snake = HamiltonSnake(rnd.choice(board),
                          DIRECTIONS[rnd.randint(0, 3)],
                          COLS, ROWS, use_shortcuts=True)

    def next_food():
        free = [p for p in board if p not in set(snake.body)]
        return rnd.choice(free) if free else None

    apple = next_food()
    while not snake.dead and apple is not None:
        if snake.move(apple):
            apple = next_food()
    full = COLS * ROWS - 1
    assert snake.score == full and not snake.dead, (
        f"期望 {full} 分且 0 死亡，实际 {snake.score} 分、dead={snake.dead}")
    return f"一局吃满 {snake.score} 分 / {snake.steps} 步 / 0 死亡"


def check_env():
    from rl_env import SnakeEnv
    for mode, dim in (("local", 42), ("full", 300), ("grid", 600)):
        env = SnakeEnv(state_mode=mode)
        state = env.reset(0)
        assert state.size == dim, f"{mode} 维度 {state.size} != {dim}"
        snap = env.clone_state()
        env.step(0)
        env.restore_state(snap)
        assert env.body == snap["body"], f"{mode} 快照恢复不一致"
    return "local 42 / full 300 / grid 6ch 及快照恢复一致"


def check_ckpts():
    paths = [
        os.path.join("genes", "record", "genes"),
        os.path.join("dqn_ckpt", "final.npz"),
        os.path.join("cnn_ckpt", "best.npz"),
        os.path.join("dreamer_ckpt", "latest.npz"),
        "world_frozen.npz",
    ]
    missing = [p for p in paths if not os.path.exists(p)]
    assert not missing, f"缺少存档: {missing}"
    return f"{len(paths)} 个关键存档齐全"


def check_launcher():
    import pygame as pg
    pg.init()
    import launcher
    assert len(launcher.BUTTONS) == 8, "菜单模式数量异常"
    surf = pg.display.set_mode((launcher.MENU_W, launcher.MENU_H))
    launcher.draw_menu(surf, -1)
    pg.display.flip()
    stats = launcher._load_stage_stats()
    pg.event.post(pg.event.Event(pg.QUIT))
    assert launcher._choose(surf, stats) == "quit", "世界模型总览渲染失败"
    pg.display.quit()
    return (f"启动器 8 个模式 + 菜单/世界模型总览渲染正常"
            f"（阶段数据 {len(stats)} 条）")


def main():
    started = time.perf_counter()
    for name, fn in (
        ("依赖版本", check_deps),
        ("代码编译", check_compile),
        ("回路构造", check_cycles),
        ("哈密顿满分局", check_hamilton),
        ("RL 环境", check_env),
        ("模型存档", check_ckpts),
        ("启动器", check_launcher),
    ):
        check(name, fn)

    print("=" * 58)
    print("贪吃蛇项目自检")
    print("=" * 58)
    for ok, name, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<12s} {detail}")
    passed = sum(1 for ok, _, _ in RESULTS if ok)
    print("-" * 58)
    print(f"{passed}/{len(RESULTS)} 项通过，耗时 {time.perf_counter() - started:.1f}s")
    if passed != len(RESULTS):
        print("提示：依赖缺失时执行 pip install -r requirements.txt")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
