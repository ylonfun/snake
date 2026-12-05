"""按局混合 / 随机化搜索计划：用产品引擎实测「混合策略」能不能当保底（诊断脚本，不改产品）。

第 44 节的结论是「任何纯计划在四只鼠上最低 ≤ 38.3%，50/50 混合的期望保底 62.5%」，
但混合一直是算出来的期望值，没实跑。本脚本把「每局抽一个计划」真正跑出来：

  1) ``--plan A --plan B --weights 0.5 --weights 0.5 --scheme iid``：每局按权重抽一个计划；
  2) ``--scheme alternate``：奇偶局交替；``--scheme block``：前半 A、后半 B（对照，说明
     「混合的好处不是简单平均，而是每局都有一半机会拿到克对手的那套」）；
  3) ``--random-y LO HI``：每局把 ``navif 0 {y}`` 的 y 在区间里均匀抽（连续随机化，对手
     无法针对单一深度）。

随机源一律 ``np.random.default_rng([seed, episode])``，所以同一 (seed, episode) 在任何
进程数下抽出同一个计划，评测可复现（这是第 44 节留下的「计划引擎没有随机源」缺口）。

用法（项目根目录）：
  python _scratch/plan_mix_eval.py --games 300 --workers 12 \
      --plan "spin 6.283; steer auto" --plan "spin 6.283; navif 0 -7; spin 6.283; steer auto" \
      --weights 0.5 --weights 0.5 --scheme iid --names 混合5050 --out _scratch/plan_mix_scripted.json
  再加 ``--mouse-genome <npz>`` 换对手；``--cat-speed/--mouse-speed`` 换速度档。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.coevolve import load_mouse_genome  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.evolve import CatPolicy, load_genome  # noqa: E402

RANDOM_Y_TEMPLATE = "spin 6.283; navif 0 {y:.2f}; spin 6.283; steer auto"


def _pick(spec: dict, episode: int, seed: int) -> str:
    """按方案抽这一局用哪个计划；随机源只取决于 (seed, episode)。"""
    scheme = spec["scheme"]
    plans = spec["plans"]
    if spec.get("random_y") is not None:
        low, high = spec["random_y"]
        rng = np.random.default_rng([seed, episode])
        y = float(rng.uniform(low, high))
        return RANDOM_Y_TEMPLATE.format(y=y)
    if len(plans) == 1:
        return plans[0]
    if scheme == "alternate":
        return plans[episode % len(plans)]
    if scheme == "block":
        return plans[0] if episode < spec["games"] // 2 else plans[1 % len(plans)]
    rng = np.random.default_rng([seed, episode])
    weights = np.asarray(spec["weights"], dtype=float)
    weights = weights / weights.sum()
    return plans[int(rng.choice(len(plans), p=weights))]


def _one(task):
    """跑一段连续的对局（同一进程里复用 env 与基因，省掉每局的 MuJoCo 编译开销）。"""
    spec, seed, first_index, count, mouse_path, cat_speed, mouse_speed, genome_path = task
    config = CatMouseConfig(
        prey_type="mouse",
        max_episode_steps=240,
        **({"max_speed": cat_speed} if cat_speed else {}),
        **({"mouse_flee_speed": mouse_speed} if mouse_speed else {}),
    )
    env = CatMouseEnv(config)
    weights, bias = load_genome(genome_path, config)
    mouse = load_mouse_genome(mouse_path) if mouse_path else None
    rows = []
    try:
        for game_index in range(first_index, first_index + count):
            plan = _pick(spec, game_index, seed)
            policy = CatPolicy(weights, bias, config, patrol=True, plan=plan)
            obs, info = env.reset(seed=seed + game_index)
            policy.reset()
            hunt_steps = visible_steps = 0
            first_visible = None
            while True:
                obs, _r, terminated, truncated, info = env.step(
                    policy.act(obs),
                    mouse_action=mouse.act(env) if mouse is not None else None,
                )
                if info["phase"] == "hunt":
                    hunt_steps += 1
                    if bool(info["prey_visible"]):
                        visible_steps += 1
                        if first_visible is None:
                            first_visible = hunt_steps
                if terminated or truncated:
                    break
            captured = int(info["captures"]) > 0
            prey = env._prey_position()
            rows.append({
                "plan": plan,
                "captured": captured,
                "visible_steps": visible_steps,
                "first_visible": first_visible,
                "hunt_steps": hunt_steps,
                "capture_steps": int(info["steps"]),
                "collisions": int(info["collisions"]),
                "replans": int(policy.search.replans) if policy.search is not None else 0,
                "seen_hunt": bool(policy.search.seen_hunt) if policy.search is not None else False,
                "mouse_xy": (round(float(prey[0]), 2), round(float(prey[1]), 2)),
                "mouse_quadrant": (int(prey[0] > 0), int(prey[1] > 0)),
            })
    finally:
        env.close()
    return rows


def _quadrant_name(q) -> str:
    return ("右" if q[0] else "左") + ("上" if q[1] else "下")


def _summarise(name: str, chunk: list[dict], spec: dict) -> dict:
    n = len(chunk)
    wins = sum(r["captured"] for r in chunk)
    never = sum(1 for r in chunk if r["visible_steps"] == 0)
    seen_first = [r["first_visible"] for r in chunk if r["first_visible"] is not None]
    quadrants: dict[str, int] = {}
    for r in chunk:
        if not r["captured"]:
            key = _quadrant_name(r["mouse_quadrant"])
            quadrants[key] = quadrants.get(key, 0) + 1
    clusters: dict[str, int] = {}
    for r in chunk:
        if r["visible_steps"] == 0:
            mx, my = r["mouse_xy"]
            key = f"({math.floor(mx / 1.6) * 1.6:+.0f},{math.floor(my / 1.6) * 1.6:+.0f})"
            clusters[key] = clusters.get(key, 0) + 1
    clusters = dict(sorted(clusters.items(), key=lambda kv: -kv[1])[:6])
    # 按抽到的计划分组，看每套计划自己那一半的胜率：混合的收益必须两边都还在
    split: dict[str, dict] = {}
    for r in chunk:
        key = r["plan"]
        if spec.get("random_y") is not None:
            depth = key.split("navif 0 ")[-1].split(";")[0]
            key = f"navif 深度 {round(float(depth))} m"
        row = split.setdefault(key, {"games": 0, "wins": 0})
        row["games"] += 1
        row["wins"] += int(r["captured"])
    split = {k: {"games": v["games"], "win_rate": v["wins"] / max(1, v["games"])}
             for k, v in split.items()}
    return {
        "name": name,
        "scheme": spec["scheme"],
        "plans": spec["plans"],
        "weights": spec["weights"],
        "random_y": spec.get("random_y"),
        "games": n,
        "wins": wins,
        "win_rate": wins / max(1, n),
        "never_saw": never / max(1, n),
        "saw_but_lost": sum(1 for r in chunk if r["visible_steps"] > 0 and not r["captured"]) / max(1, n),
        "first_visible_median_seen": float(np.median(seen_first)) if seen_first else None,
        "mean_win_steps": float(np.mean([r["capture_steps"] for r in chunk if r["captured"]])) if wins else None,
        "collisions_mean": float(np.mean([r["collisions"] for r in chunk])),
        "replans_mean": float(np.mean([r["replans"] for r in chunk])),
        "by_plan": split,
        "mouse_quadrant_when_lost": quadrants,
        "never_seen_clusters_1p6m": clusters,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--plan", action="append", required=True)
    parser.add_argument("--weights", action="append", type=float, default=[])
    parser.add_argument("--scheme", choices=("iid", "alternate", "block"), default="iid")
    parser.add_argument("--random-y", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"))
    parser.add_argument("--names", action="append", default=[])
    parser.add_argument("--genome", type=Path, default=Path("artifacts/evolution_catmodel_v2/best_genome.npz"))
    parser.add_argument("--mouse-genome", type=Path, default=None)
    parser.add_argument("--cat-speed", type=float, default=None)
    parser.add_argument("--mouse-speed", type=float, default=None)
    parser.add_argument("--out", type=Path, default=Path("_scratch/plan_mix_eval.json"))
    args = parser.parse_args()

    plans = args.plan
    weights = args.weights or [1.0] * len(plans)
    if len(weights) != len(plans):
        parser.error("--weights 的个数必须与 --plan 相同")
    name = args.names[0] if args.names else (
        f"mix-{args.scheme}" if len(plans) > 1 else plans[0]
    )
    spec = {
        "scheme": args.scheme,
        "plans": plans,
        "weights": weights,
        "random_y": args.random_y,
        "games": args.games,
    }
    seeds = [(args.seed + i, i) for i in range(args.games)]
    mouse_arg = str(args.mouse_genome) if args.mouse_genome else None
    # 每个工作进程跑一段连续对局：env 与基因只建一次（每局重建 MuJoCo 场景会慢十倍）
    chunks = max(1, min(args.workers, args.games))
    per_chunk = math.ceil(args.games / chunks)
    tasks = []
    for start in range(0, args.games, per_chunk):
        count = min(per_chunk, args.games - start)
        tasks.append((spec, args.seed, start, count, mouse_arg,
                      args.cat_speed, args.mouse_speed, str(args.genome)))
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        results = [row for chunk in pool.map(_one, tasks) for row in chunk]
    results.sort(key=lambda r: (r["plan"], r["capture_steps"]))
    row = _summarise(name, results, spec)
    print(
        f"{name[:30]:30s} 胜率 {row['win_rate']:.3f}（{row['wins']}/{row['games']}） "
        f"从未看见 {row['never_saw']:.2f} 见过又丢 {row['saw_but_lost']:.2f} "
        f"首见中位 {None if row['first_visible_median_seen'] is None else round(row['first_visible_median_seen'], 1)} "
        f"赢局步数 {None if row['mean_win_steps'] is None else round(row['mean_win_steps'], 1)} "
        f"碰撞 {row['collisions_mean']:.1f} 重规划 {row['replans_mean']:.2f}"
    )
    for plan, stats in row["by_plan"].items():
        print(f"    └ {plan[:58]:58s} {stats['win_rate']:.3f}（{stats['games']} 局）")
    out = args.out
    if out.exists():
        try:
            previous = json.loads(out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = []
        if isinstance(previous, list) and previous and previous[0].get("games") == row["games"]:
            previous = [r for r in previous if r.get("name") != name]
        row_list = previous + [row] if isinstance(previous, list) else [row]
    else:
        row_list = [row]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row_list, ensure_ascii=False, indent=1), encoding="utf-8")
    print("写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
