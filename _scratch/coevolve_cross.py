"""共进化产物的交叉评测（MuJoCo 实跑）：产品进化猫（巡游）/ 共进化猫 分别对两个学习鼠。

用法（项目根）：
    python _scratch/coevolve_cross.py --games 300 --seed 2000 --workers 12 --out _scratch/coevolve_cross.json

只读基因文件，不写产品目录。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from snake3d.coevolve import load_mouse_genome  # noqa: E402
from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.eval_pursuit import _genome_act_fn, _run_policy  # noqa: E402
from snake3d.evolve import genome_uses_patrol, load_genome  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
_ROW = None  # 由 worker initializer 设置：(cat_name, cat_path, mouse_name, mouse_path, games, seed)


def _init(row) -> None:
    global _ROW
    _ROW = row


def _run(index: int) -> dict:
    cat_name, cat_path, mouse_name, mouse_path, games, seed = _ROW[index]
    config = CatMouseConfig(prey_type="mouse")
    weights, bias = load_genome(cat_path, config)
    act = _genome_act_fn(weights, bias, config, genome_uses_patrol(cat_path))
    mouse = load_mouse_genome(mouse_path)
    result = _run_policy(config, act, games, seed, mouse)
    return {
        "cat": cat_name,
        "mouse": mouse_name,
        "win_rate": result["win_rate"],
        "wins": result["wins"],
        "games": result["games"],
        "mean_win_steps": result["mean_capture_steps"],
        "mean_collisions": result["mean_collisions"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", type=Path, default=Path("_scratch/coevolve_cross.json"))
    args = parser.parse_args()
    cats = {
        "进化猫·巡游(evolution_catmodel_v2)": ROOT / "artifacts/evolution_catmodel_v2/best_genome.npz",
        "共进化猫·巡游(coevolve_cma40)": ROOT / "_scratch/coevolve_cma40/cat_best_genome.npz",
        "共进化猫(coevolve_es40_gene)": ROOT / "_scratch/coevolve_es40_gene/cat_best_genome.npz",
    }
    mice = {
        "学习鼠(coevolve_cma40)": ROOT / "_scratch/coevolve_cma40/mouse_best_genome.npz",
        "学习鼠(coevolve_es40_gene)": ROOT / "_scratch/coevolve_es40_gene/mouse_best_genome.npz",
    }
    rows = [
        (cat_name, str(cat_path), mouse_name, str(mouse_path), args.games, args.seed)
        for cat_name, cat_path in cats.items()
        for mouse_name, mouse_path in mice.items()
    ]

    started = time.perf_counter()
    with mp.get_context("spawn").Pool(min(args.workers, len(rows)), _init, (rows,)) as pool:
        results = []
        for record in pool.imap(_run, range(len(rows))):
            results.append(record)
            print(
                f"{record['cat']} vs {record['mouse']}：胜率 {record['win_rate']:.1%}"
                f"（{record['wins']}/{record['games']}），赢局 {record['mean_win_steps']} 步，"
                f"碰撞 {record['mean_collisions']}，已用时 {time.perf_counter() - started:.0f} 秒",
                flush=True,
            )
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
