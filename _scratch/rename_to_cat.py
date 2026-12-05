"""一次性改名脚本：3D 线的「蛇」统一改为「猫」（CHANGES §32）。

只处理 3D 线（snake3d/ 及其前端）与 demo_pursuit.py、两个草稿探针；
包名 snake3d、入口脚本名 run_snake3d*.py、2D 贪吃蛇线一律不动。
替换规则全部是精确 token，运行后逐文件打印替换次数，便于审查。
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

TARGETS = sorted(
    list((ROOT / "snake3d").glob("*.py"))
    + list((ROOT / "snake3d" / "web").glob("*.js"))
    + list((ROOT / "snake3d" / "web").glob("*.html"))
    + list((ROOT / "snake3d" / "web").glob("*.css"))
    + [ROOT / "demo_pursuit.py", ROOT / "_scratch" / "mpc_probe.py",
       ROOT / "_scratch" / "probe_gap.py"]
)

# 顺序有意义：先换长的、具体的 token，再换短的。
RULES: list[tuple[str, str]] = [
    # ---- Python 标识符 ----
    ("Snake3DConfig", "CatMouseConfig"),
    ("Snake3DEnv", "CatMouseEnv"),
    ("Snake3DViewer", "CatMouseViewer"),
    ("SnakeWorldModel", "CatWorldModel"),
    ("_snake_geoms", "_cat_geoms"),
    ("snake_head", "cat_head"),
    ("snake_distance", "cat_distance"),
    ('model="snake3d"', 'model="catmouse3d"'),
    # web_state.py 的快照键
    ("        snake = []", "        cat = []"),
    ("        snake.append(", "        cat.append("),
    ('"snake": snake', '"cat": cat'),
    # ---- 前端 ----
    ("SnakeScene", "CatScene"),
    ("snakeGroup", "catGroup"),
    ("snakeMeshes", "catMeshes"),
    ("_syncSnake", "_syncCat"),
    ("this.state?.snake?.[0]", "this.state?.cat?.[0]"),
    ("state.snake", "state.cat"),
    # ---- 中文文案（角色）----
    ("蛇形机器人追捕环境", "多节身体猫的追捕环境"),
    ("蛇身各节之间的接触", "猫身各节之间的接触"),
    ("把蛇头随机放到", "把猫头随机放到"),
    ("越小代表蛇越快控制好身体", "越小代表猫越快控制好身体"),
    ("而蛇实际只有", "而猫身实际只有"),
    ("蛇和老鼠的出生位置", "猫和老鼠的出生位置"),
    ("随机蛇头位置", "随机猫头位置"),
    ("蛇身逐节检查", "猫身逐节检查"),
    ("从「链条」到「蛇」", "从「链条」到「猫身」"),
    ("蛇体控制（人工模式）", "猫身控制（人工模式）"),
    ("Snake3D MuJoCo 追捕环境的实时三维网页视图", "猫抓老鼠 3D（MuJoCo）环境的实时三维网页视图"),
    ("<title>Snake3D · 三维追捕观察台</title>", "<title>猫抓老鼠 3D · 对战观察台</title>"),
    ("<h1>Snake3D <span>追捕观察台</span></h1>", "<h1>猫抓老鼠 3D <span>对战观察台</span></h1>"),
    ("Snake3D 追鼠实验看板", "猫抓老鼠 3D 实验看板"),
    ("启动 Snake3D 本地网页服务", "启动猫抓老鼠 3D 本地网页服务"),
    # ---- 兜底：其余 Snake3D 字样（标题、docstring、FastAPI title 等）----
    ("Snake3D", "CatMouse3D"),
]

RESIDUAL = re.compile(r"[Ss]nake(?!3d)|蛇")


def main() -> int:
    total = 0
    leftovers: list[str] = []
    for path in TARGETS:
        if not path.exists():
            continue
        original = path.read_text(encoding="utf-8")
        text = original
        count = 0
        for old, new in RULES:
            hits = text.count(old)
            if hits:
                count += hits
                text = text.replace(old, new)
        if text != original:
            path.write_text(text, encoding="utf-8", newline="\n")
        rel = path.relative_to(ROOT).as_posix()
        print(f"{count:4d}  {rel}")
        total += count
        for number, line in enumerate(text.splitlines(), start=1):
            if RESIDUAL.search(line):
                leftovers.append(f"{rel}:{number}: {line.strip()[:110]}")
    print(f"\n替换总数: {total}")
    if leftovers:
        print(f"\n仍含 snake/蛇 的行（共 {len(leftovers)} 行，需人工判断）:")
        print("\n".join(leftovers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
