"""追击段「卡住就侧转」实验（诊断脚本，不改产品代码）。

包装产品 CatPolicy（巡游 + 进化基因）：看见鼠期间，若猫速度 < 0.25 m/s 连续 ≥ `stuck` 步，
接下来 `burst` 步改为「朝净空大侧满舵、速度 0.6」，然后交还控制权。
对照：同一策略不带该规则。各 300 局，分别对脚本鼠和学习型鼠（--mouse-genome）。
用法：
    python _scratch/unstick_exp.py --games 300 --workers 4 --genome artifacts/evolution_catmodel_v2/best_genome.npz --mouse-genome _scratch/coevolve_cma40/mouse_best_genome.npz
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snake3d.coevolve import load_mouse_genome  # noqa: E402
from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.eval_pursuit import _run_policy  # noqa: E402
from snake3d.evolve import load_genome_policy  # noqa: E402


class UnstickCat:
    def __init__(self, inner, stuck: int, burst: int, speed: float = 0.6):
        self.inner = inner
        self.stuck = stuck
        self.burst = burst
        self.speed = speed
        self.run = 0
        self.left = 0
        self.stuck_steps = 0
        self.bursts = 0

    def reset(self) -> None:
        self.inner.reset()
        self.run = 0
        self.left = 0
        self.stuck_steps = 0
        self.bursts = 0

    def __call__(self, obs, env):
        visible = float(obs[18]) >= 0.5
        speed = float(np.hypot((float(obs[4]) - 0.5) * 3.6, (float(obs[5]) - 0.5) * 3.6))
        if self.left > 0:
            self.left -= 1
            return self.action
        if visible and speed < 0.25:
            self.run += 1
            self.stuck_steps += 1
            if self.run >= self.stuck:
                self.left = self.burst
                self.run = 0
                self.bursts += 1
                left_clear = 4.0 * min(float(obs[14]), float(obs[15]))
                right_clear = 4.0 * min(float(obs[16]), float(obs[17]))
                self.action = np.array([1.0 if left_clear >= right_clear else -1.0, self.speed], dtype=np.float32)
                return self.action
        else:
            self.run = 0
        return self.inner.act(obs)


def _one(task):
    label, seed_base, games, genome, mouse_path, stuck, burst = task
    config = CatMouseConfig(prey_type="mouse")
    inner = load_genome_policy(genome, config)
    # 对照（0,0）也包一层，但阈值取无穷大 → 永不触发，走的是同一调用路径
    policy = UnstickCat(inner, stuck if stuck > 0 else 10**9, burst)
    mouse = load_mouse_genome(mouse_path) if mouse_path else None
    result = _run_policy(config, policy, games, seed_base, mouse)
    return {
        "label": label,
        "win_rate": result["win_rate"],
        "wins": result["wins"],
        "games": result["games"],
        "mean_win_steps": result["mean_capture_steps"],
        "mean_collisions": result["mean_collisions"],
        "mean_visible": result["mean_visible_ratio"],
        "bursts_per_game": getattr(policy, "bursts", 0) / games,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--genome", type=Path, default=Path("artifacts/evolution_catmodel_v2/best_genome.npz"))
    parser.add_argument("--mouse-genome", type=Path, default=None)
    parser.add_argument("--rules", default="0,0;8,12;6,10;10,16",
                        help="stuck,burst 的候选，分号分隔；0,0 = 不加规则（对照）")
    parser.add_argument("--out", type=Path, default=Path("_scratch/unstick_exp.json"))
    args = parser.parse_args()
    rules = [tuple(int(v) for v in r.split(",")) for r in args.rules.split(";")]
    mice = [("脚本鼠", None)]
    if args.mouse_genome:
        mice.append((f"学习鼠:{args.mouse_genome.parent.name}", str(args.mouse_genome)))
    tasks = []
    for mouse_label, mouse_path in mice:
        for stuck, burst in rules:
            label = f"{mouse_label} stuck={stuck} burst={burst}"
            tasks.append((label, args.seed, args.games, str(args.genome), mouse_path, stuck, burst))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, tasks))
    for r in results:
        print(
            f"{r['label']:40s} 胜率 {r['win_rate']:.3f}（{r['wins']}/{r['games']}） "
            f"赢局步数 {r['mean_win_steps'] and round(r['mean_win_steps'], 1)} 碰撞 {r['mean_collisions']:.1f} "
            f"可见占比 {r['mean_visible']:.2f} 侧转次数/局 {r['bursts_per_game']:.2f}",
            flush=True,
        )
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
