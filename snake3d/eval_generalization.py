"""速度泛化评测（需求 R2）：同一批猫在不同速度下各跑同样多的局，看谁的成绩掉得少。

比较几只猫，对手都是同一只脚本鼠：
    内置追捕本能            手写规则，没有训练过
    进化猫（线性）           artifacts/evolution_catmodel_v2（每局在 1.4–1.8 / 0.5–0.7 里随机抽）
    进化猫（记忆 + 搜索项）  artifacts/evolution_catmodel_v2_mem_vis（没训练过的文件自动跳过）
    共进化猫                artifacts/coevolution_catmodel_v2（没训练过的文件自动跳过）

速度档取训练区间里的四个点，从易到难：1.8 / 0.5、标称 1.8 / 0.7、1.6 / 0.6、1.4 / 0.7。
猫速是猫的速度上限，鼠速是老鼠的逃跑速度（米/秒）。所有格子用同一组种子，
出生位置一一对应，所以同一行可以左右比（换速度掉多少），同一列可以上下比（谁更稳）。

用法（项目根目录）：
    .venv\\Scripts\\python.exe -m snake3d.eval_generalization --games 60

结果写到 artifacts/catmouse_generalization.json，由 snake3d.report 画进看板。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from snake3d.config import CatMouseConfig, observation_dim
from snake3d.env import CatMouseEnv
from snake3d.evolve import CatPolicy, _instinct_genome, genome_uses_patrol, load_genome_policy

# (名称, 猫的速度上限, 鼠的逃跑速度)，从易到难。
SETTINGS: tuple[tuple[str, float, float], ...] = (
    ("快猫慢鼠 1.8 / 0.5", 1.8, 0.5),
    ("标称 1.8 / 0.7", 1.8, 0.7),
    ("中间 1.6 / 0.6", 1.6, 0.6),
    ("慢猫快鼠 1.4 / 0.7", 1.4, 0.7),
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def cat_rows() -> list[tuple[str, str, Path | None, bool]]:
    """(名称, 出处, 基因文件, 是否巡游搜索)。基因文件为 None 表示内置本能；没训练过的文件不列进来。

    只列当前身体模型（紧凑猫 cat_r2）下能加载的基因；旧链式产物身体对不上，不列。
    基因文件是否巡游搜索由文件里的 search 字段决定（旧基因没有这个字段 = 否）。
    """
    rows: list[tuple[str, str, Path | None, bool]] = [
        ("内置追捕本能", "手写规则，没有训练", None, False),
        ("巡游搜索·本能追击", "看不见鼠时巡游搜索脚本，看见后本能追击", None, True),
    ]
    for name, source, relative in (
        (
            "进化猫（CMA + 巡游搜索）",
            "紧凑猫，随机速度 1.4–1.8 / 0.5–0.7，CMA-ES 30 代，基因只管追击",
            "artifacts/evolution_catmodel_v2/best_genome.npz",
        ),
        (
            "进化猫（记忆 + 搜索项）",
            "紧凑猫，加 9 维漏积分器记忆和适应度里的可见性搜索项，CMA-ES 60 代",
            "artifacts/evolution_catmodel_v2_mem_vis/best_genome.npz",
        ),
        (
            "进化猫（线性，旧 ES）",
            "紧凑猫，随机速度 1.4–1.8 / 0.5–0.7，精英 + 高斯变异 30 代（负结果）",
            "artifacts/evolution_catmodel_v2_es/best_genome.npz",
        ),
        (
            "共进化猫",
            "对学习型鼠和脚本鼠，练 20 代",
            "artifacts/coevolution_catmodel_v2/cat_best_genome.npz",
        ),
    ):
        path = _PROJECT_ROOT / relative
        if path.is_file():
            rows.append((name, source, path, genome_uses_patrol(path)))
    return rows


def _config(cat_speed: float, mouse_speed: float) -> CatMouseConfig:
    return CatMouseConfig(
        prey_type="mouse", max_episode_steps=240, max_speed=cat_speed, mouse_flee_speed=mouse_speed
    )


def _run_cell(task: tuple[float, float, str | None, bool, int, int]) -> int:
    """跑一个格子（一只猫 × 一个速度档），返回抓到的局数。"""
    cat_speed, mouse_speed, genome_path, patrol, games, seed = task
    config = _config(cat_speed, mouse_speed)
    if genome_path is None:
        weights, bias = _instinct_genome(observation_dim(config))
        policy = CatPolicy(weights, bias, config, patrol=patrol)
    else:
        policy = load_genome_policy(genome_path, config)  # 按文件里的 search / search_plan 装配
    env = CatMouseEnv(config)
    wins = 0
    try:
        for episode in range(games):
            obs, _ = env.reset(seed=seed + episode)
            policy.reset()
            while True:
                obs, _reward, terminated, truncated, info = env.step(policy.act(obs))
                if terminated or truncated:
                    break
            wins += int(info["captures"] > 0)
    finally:
        env.close()
    return wins


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="不同速度下的胜率（泛化评测）")
    parser.add_argument("--games", type=int, default=60, help="每个格子的局数")
    parser.add_argument("--seed", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("artifacts/catmouse_generalization.json"))
    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error("--games must be positive")

    rows_spec = cat_rows()
    tasks = [
        (cat_speed, mouse_speed, None if path is None else str(path), patrol, args.games, args.seed)
        for _label, cat_speed, mouse_speed in SETTINGS
        for _name, _source, path, patrol in rows_spec
    ]
    started = time.perf_counter()
    # 一个格子一个任务，并行跑。内存注意：每个工作进程约 50 MB（BLAS 已限成单线程）。
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        wins = list(pool.map(_run_cell, tasks))

    width = len(rows_spec)
    rows = [
        {
            "name": name,
            "source": source,
            "patrol": patrol,
            "win_rates": [wins[index * width + column] / args.games for index in range(len(SETTINGS))],
        }
        for column, (name, source, _path, patrol) in enumerate(rows_spec)
    ]
    report = {
        "games": args.games,
        "seed": args.seed,
        "settings": [
            {"label": label, "cat_speed": cat_speed, "mouse_speed": mouse_speed}
            for label, cat_speed, mouse_speed in SETTINGS
        ],
        "rows": rows,
        "note": (
            "对手都是同一只脚本鼠；速度是 猫的速度上限 / 鼠的逃跑速度，单位米/秒，"
            "从易到难排列。同一列用同一组出生位置，所以左右可以比换速度后掉多少，"
            f"上下可以比哪只猫更稳。每格的标准误最大约 ±{100 * 0.5 / args.games ** 0.5:.0f} 个百分点"
            "（胜率在 50% 附近时），差距不到它的两倍时别下结论。"
        ),
    }

    print(f"{'猫的策略':<24s}" + "".join(f"{label:>20s}" for label, _c, _m in SETTINGS))
    for row in rows:
        print(f"{row['name']:<24s}" + "".join(f"{rate:>19.0%} " for rate in row["win_rates"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n已写入 {args.out}（用时 {time.perf_counter() - started:.0f} 秒）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
