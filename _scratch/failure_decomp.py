"""败局分解（诊断脚本，不改产品代码）：猫为什么没抓到？

对每种策略跑 N 局（同 eval_pursuit 的种子口径：seed + 局号），逐局记录追捕阶段里
    visible_steps   看得见鼠的步数        hunt_steps   追捕阶段总步数
    min_dist        追到最近时的距离      final_dist   结束时距离
    nest_frac       鼠待在巢里的步数占比  prey_state   鼠的状态计数
    first_visible   第一次看见鼠是在追捕阶段的第几步（没看见 = None）
然后把没抓到的局归类：
    A 从未看见      visible_steps == 0
    B 看见过又丢了  看见过，但最后 20% 的步数一次都没看见
    C 一直看得见却追不到  最后 20% 的步数里看得见，最近也没贴近（min_dist > 1.0 m）
    D 鼠在巢里      结束时鼠在巢内（猫进不去）
    E 其他
用法：python _scratch/failure_decomp.py --games 300 --workers 8
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snake3d.config import CatMouseConfig, observation_dim  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.eval_pursuit import oracle_action  # noqa: E402
from snake3d.evolve import CatPolicy, _instinct_genome  # noqa: E402


def _one(task):
    kind, seed, genome = task
    config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
    env = CatMouseEnv(config)
    try:
        if kind == "oracle":
            act = lambda obs, env=env: oracle_action(obs, config.n_segments)
            reset = None
        elif kind == "instinct":
            policy = CatPolicy(*_instinct_genome(observation_dim(config)), config)
            act, reset = (lambda obs, p=policy: p.act(obs)), policy.reset
        else:
            policy = CatPolicy(*genome, config)
            act, reset = (lambda obs, p=policy: p.act(obs)), policy.reset
        obs, info = env.reset(seed=seed)
        if reset is not None:
            reset()
        hunt_steps = visible_steps = nest_steps = 0
        visible_flags: list[int] = []
        dists: list[float] = []
        first_visible = None
        states: Counter[str] = Counter()
        while True:
            obs, _r, terminated, truncated, info = env.step(act(obs))
            if info["phase"] == "hunt":
                hunt_steps += 1
                v = int(bool(info["prey_visible"]))
                visible_steps += v
                visible_flags.append(v)
                nest_steps += int(bool(info["prey_in_nest"]))
                dists.append(float(info["distance_to_prey"]))
                if v and first_visible is None:
                    first_visible = hunt_steps
                states[str(info["prey_state"])] += 1
            if terminated or truncated:
                break
        captured = int(info["captures"]) > 0
        tail = max(1, hunt_steps // 5)
        tail_visible = sum(visible_flags[-tail:])
        min_dist = float(min(dists)) if dists else float("nan")
        if captured:
            cls = "WIN"
        elif visible_steps == 0:
            cls = "A_never_saw"
        elif bool(info["prey_in_nest"]):
            cls = "D_in_nest"
        elif tail_visible == 0:
            cls = "B_lost_track"
        elif min_dist > 1.0:
            cls = "C_could_not_reach"
        else:
            cls = "E_other"
        return {
            "seed": seed,
            "captured": captured,
            "class": cls,
            "hunt_steps": hunt_steps,
            "visible_steps": visible_steps,
            "first_visible": first_visible,
            "min_dist": min_dist,
            "final_dist": float(info["distance_to_prey"]),
            "nest_frac": nest_steps / max(1, hunt_steps),
            "collisions": int(info["collisions"]),
            "prey_state": dict(states),
            "cat_speed": float(env.config.max_speed),
            "mouse_speed": float(env.config.mouse_flee_speed),
        }
    finally:
        env.close()


def summarize(rows: list[dict], label: str) -> dict:
    n = len(rows)
    lost = [r for r in rows if not r["captured"]]
    won = [r for r in rows if r["captured"]]
    classes = Counter(r["class"] for r in lost)
    out = {
        "label": label,
        "games": n,
        "win_rate": len(won) / n,
        "loss_total": len(lost),
        "loss_classes": {k: {"count": v, "share_of_losses": v / max(1, len(lost)),
                             "share_of_games": v / n} for k, v in sorted(classes.items())},
        "never_saw_share": sum(1 for r in rows if r["visible_steps"] == 0) / n,
        "visible_ratio_mean": float(np.mean([r["visible_steps"] / max(1, r["hunt_steps"]) for r in rows])),
        "visible_ratio_wins": float(np.mean([r["visible_steps"] / max(1, r["hunt_steps"]) for r in won])) if won else None,
        "visible_ratio_losses": float(np.mean([r["visible_steps"] / max(1, r["hunt_steps"]) for r in lost])) if lost else None,
        "first_visible_median_wins": float(np.median([r["first_visible"] for r in won if r["first_visible"] is not None])) if won and any(r["first_visible"] is not None for r in won) else None,
        "first_visible_median_losses": float(np.median([r["first_visible"] for r in lost if r["first_visible"] is not None])) if lost and any(r["first_visible"] is not None for r in lost) else None,
        "nest_frac_mean": float(np.mean([r["nest_frac"] for r in rows])),
        "collisions_mean": float(np.mean([r["collisions"] for r in rows])),
        "min_dist_median_losses": float(np.median([r["min_dist"] for r in lost])) if lost else None,
        "final_dist_median_losses": float(np.median([r["final_dist"] for r in lost])) if lost else None,
    }
    # 按速度档拆：慢猫快鼠是不是输得多
    bins = {}
    for r in rows:
        key = f"{r['cat_speed']:.1f}/{r['mouse_speed']:.1f}"
        b = bins.setdefault(key, [0, 0])
        b[0] += 1
        b[1] += int(r["captured"])
    out["by_speed"] = {k: {"games": v[0], "win_rate": v[1] / v[0]} for k, v in sorted(bins.items())}
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--genome", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, default=Path("_scratch/failure_decomp.json"))
    args = parser.parse_args()
    seeds = [args.seed + i for i in range(args.games)]
    targets: list[tuple[str, str, object]] = [("oracle", "解析追击", None), ("instinct", "内置本能", None)]
    for path in args.genome:
        with np.load(path, allow_pickle=False) as g:
            targets.append(("genome", path.parent.name + "/" + path.name, (np.array(g["weights"]), np.array(g["bias"]))))
    tasks = [(kind, seed, genome) for kind, _label, genome in targets for seed in seeds]
    summaries = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, tasks))
    per = len(seeds)
    for index, (_kind, label, _genome) in enumerate(targets):
        chunk = results[index * per:(index + 1) * per]
        s = summarize(chunk, label)
        summaries.append(s)
        print(f"== {label}: 胜率 {s['win_rate']:.3f}（{sum(r['captured'] for r in chunk)}/{per}）  "
              f"从未看见 {s['never_saw_share']:.2f}  可见占比 {s['visible_ratio_mean']:.2f}  "
              f"鼠在巢占比 {s['nest_frac_mean']:.2f}  碰撞 {s['collisions_mean']:.1f}")
        for k, v in s["loss_classes"].items():
            print(f"     {k:20s} {v['count']:4d} 局  占败局 {v['share_of_losses']:.2f}  占总局 {v['share_of_games']:.2f}")
        print(f"     可见占比：赢局 {s['visible_ratio_wins']}  败局 {s['visible_ratio_losses']}")
        print(f"     首次看见（中位步数）：赢局 {s['first_visible_median_wins']}  败局 {s['first_visible_median_losses']}")
        print(f"     败局最近距离（中位） {s['min_dist_median_losses']}  结束距离 {s['final_dist_median_losses']}")
        print(f"     按速度档：{ {k: (v['games'], round(v['win_rate'], 2)) for k, v in s['by_speed'].items()} }")
    args.out.write_text(json.dumps(summaries, ensure_ascii=False, indent=1), encoding="utf-8")
    print("写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
