"""「从未看见鼠」的局丢在哪（诊断脚本，不改产品代码）。

对每种策略跑 N 局（同 eval_pursuit 的种子口径：seed + 局号），逐局记录追捕阶段里每一步的
    距离、是否在视距内（≤ 8 m）、是否在张角内（≤ 60°）、视线是否被掩体挡住
然后把「全程没看见鼠」的局按「最接近的那一步」归类：
    never_in_range        整局鼠离猫头都超过视距（几何上够不着）
    in_range_never_wedge  有过视距内，但从未进过张角
    wedge_blocked         进过「视距内 + 张角内」，但视线被掩体挡住
同时记录：鼠出生点、追捕阶段开始时鼠的位置、最接近那一步鼠与猫的位置、
猫在这局里「原地转」占的步数比例、赢局/败局的首次看见步数。
用法：python _scratch/never_seen_diag.py --games 300 --workers 12 --genome artifacts/evolution_catmodel_v2/best_genome.npz
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snake3d.config import CatMouseConfig, observation_dim  # noqa: E402
from snake3d.coevolve import load_mouse_genome  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.evolve import PATROL_SPIN_TURNS, CatPolicy, _instinct_genome, load_genome_policy  # noqa: E402
from snake3d.geometry import segment_blocked  # noqa: E402


def _one(task):
    kind, seed, genome_path, mouse_path = task
    config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
    env = CatMouseEnv(config)
    mouse = load_mouse_genome(mouse_path) if mouse_path else None  # 学习型鼠（可选）
    try:
        if kind == "instinct":
            policy = CatPolicy(*_instinct_genome(observation_dim(config)), config)
        elif kind == "patrol_instinct":
            policy = CatPolicy(*_instinct_genome(observation_dim(config)), config, patrol=True)
        elif kind == "plan":
            # genome_path 里放的是 patrol_v2 的动作序列，搜索单独拿出来看（诊断用）
            from patrol_v2 import PlanCat  # noqa: E402  （同目录）
            policy = PlanCat(genome_path, config)
        else:
            policy = load_genome_policy(genome_path, config)
        obs, info = env.reset(seed=seed)
        policy.reset()
        spawn = env._prey_position().copy()
        hunt_start_prey = None
        hunt_steps = visible_steps = spin_steps = nest_steps = 0
        first_visible = last_visible = None
        dists: list[float] = []
        visible_flags: list[int] = []
        states: Counter[str] = Counter()
        in_range_any = in_wedge_any = False
        best = None  # (dist, prey_xy, cat_xy, in_range, in_wedge, blocked, step)
        while True:
            obs, _r, terminated, truncated, info = env.step(
                policy.act(obs), mouse_action=mouse.act(env) if mouse is not None else None
            )
            if info["phase"] == "hunt":
                if hunt_start_prey is None:
                    hunt_start_prey = env._prey_position().copy()
                hunt_steps += 1
                head = env._head_position()
                yaw = float(env.data.qpos[env._root_yaw])
                prey = env._prey_position()
                delta = prey - head
                d = float(np.linalg.norm(delta))
                bearing = math.atan2(float(delta[1]), float(delta[0])) - yaw
                bearing = (bearing + math.pi) % (2.0 * math.pi) - math.pi
                in_range = d <= config.view_range
                in_wedge = abs(bearing) <= config.half_fov
                blocked = segment_blocked(
                    env.obstacles, (float(head[0]), float(head[1])), (float(prey[0]), float(prey[1]))
                )
                in_range_any |= in_range
                in_wedge_any |= (in_range and in_wedge)
                dists.append(d)
                if best is None or d < best[0]:
                    cat_xy = env._root_position()
                    best = (d, (float(prey[0]), float(prey[1])), (float(cat_xy[0]), float(cat_xy[1])),
                            in_range, in_wedge, blocked, hunt_steps)
                v = int(bool(info["prey_visible"]))
                visible_flags.append(v)
                visible_steps += v
                last_visible = hunt_steps if v else last_visible
                nest_steps += int(bool(info["prey_in_nest"]))
                states[str(info["prey_state"])] += 1
                if v and first_visible is None:
                    first_visible = hunt_steps
                turn_acc = getattr(policy, "_turn_acc", 0.0)
                spin_steps += int(getattr(policy, "patrol", False) and not v and turn_acc < PATROL_SPIN_TURNS * 2.0 * math.pi - 0.2)
            if terminated or truncated:
                break
        captured = int(info["captures"]) > 0
        if visible_steps == 0:
            if not in_range_any:
                cls = "never_in_range"
            elif not in_wedge_any:
                cls = "in_range_never_wedge"
            else:
                cls = "wedge_blocked"
        else:
            cls = "WIN" if captured else "saw_but_lost"
        return {
            "seed": seed,
            "kind": kind,
            "captured": captured,
            "class": cls,
            "visible_steps": visible_steps,
            "first_visible": first_visible,
            "hunt_steps": hunt_steps,
            "spin_frac": spin_steps / max(1, hunt_steps),
            "spawn": [float(spawn[0]), float(spawn[1])],
            "hunt_start_prey": [float(hunt_start_prey[0]), float(hunt_start_prey[1])] if hunt_start_prey is not None else None,
            "min_dist": best[0],
            "min_prey": best[1],
            "min_cat": best[2],
            "min_step": best[6],
            "min_in_range": best[3],
            "min_in_wedge": best[4],
            "min_blocked": best[5],
            "collisions": int(info["collisions"]),
            # 「看见过却没抓到」用：可见期间的最近距离、最后一次看见在第几步、鼠状态计数、巢内步数
            "min_dist_visible": min(d for d, v in zip(dists, visible_flags) if v) if any(visible_flags) else None,
            "last_visible": last_visible,
            "nest_steps": nest_steps,
            "prey_states": dict(states),
            "final_prey": [float(env._prey_position()[0]), float(env._prey_position()[1])],
            "final_in_nest": bool(info["prey_in_nest"]),
        }
    finally:
        env.close()


def _bins(values, edges):
    out = Counter()
    for v in values:
        for lo, hi in zip(edges[:-1], edges[1:]):
            if lo <= v < hi:
                out[f"{lo:g}-{hi:g}"] += 1
                break
        else:
            out[f">={edges[-1]:g}"] += 1
    return dict(out)


def summarize(rows: list[dict], label: str) -> dict:
    n = len(rows)
    never = [r for r in rows if r["class"] in ("never_in_range", "in_range_never_wedge", "wedge_blocked")]
    seen = [r for r in rows if r not in never]
    lost = [r for r in rows if r["class"] == "saw_but_lost"]
    classes = Counter(r["class"] for r in rows)
    tail_lost = sum(1 for r in lost if (r["hunt_steps"] - (r["last_visible"] or 0)) > max(1, r["hunt_steps"] // 5))
    nest_end = sum(1 for r in lost if r["final_in_nest"])
    near = sum(1 for r in lost if r["min_dist_visible"] is not None and r["min_dist_visible"] <= 1.0)
    state_tot: Counter[str] = Counter()
    for r in lost:
        state_tot.update(r["prey_states"])
    state_sum = sum(state_tot.values()) or 1
    out = {
        "label": label,
        "games": n,
        "win_rate": sum(r["captured"] for r in rows) / n,
        "never_saw": len(never),
        "never_saw_share": len(never) / n,
        "classes": dict(classes),
        "saw_but_lost": {
            "count": len(lost),
            "tail_lost_track": tail_lost,
            "ended_in_nest": nest_end,
            "got_within_1m": near,
            "min_dist_visible_median": float(np.median([r["min_dist_visible"] for r in lost])) if lost else None,
            "visible_steps_median": float(np.median([r["visible_steps"] for r in lost])) if lost else None,
            "first_visible_median": float(np.median([r["first_visible"] for r in lost])) if lost else None,
            "last_visible_median": float(np.median([r["last_visible"] for r in lost])) if lost else None,
            "prey_state_share": {k: v / state_sum for k, v in sorted(state_tot.items())},
            "final_prey_radius_bins": _bins([math.hypot(*r["final_prey"]) for r in lost], (0, 2, 4, 6, 7, 9)) if lost else {},
        },
        "never_min_dist_median": float(np.median([r["min_dist"] for r in never])) if never else None,
        "never_spin_frac_mean": float(np.mean([r["spin_frac"] for r in never])) if never else None,
        "never_min_step_median": float(np.median([r["min_step"] for r in never])) if never else None,
        "never_hunt_start_radius": _bins([math.hypot(*r["hunt_start_prey"]) for r in never], (0, 2, 4, 6, 7, 9)) if never else {},
        "seen_hunt_start_radius": _bins([math.hypot(*r["hunt_start_prey"]) for r in seen], (0, 2, 4, 6, 7, 9)) if seen else {},
        "never_min_prey_radius": _bins([math.hypot(*r["min_prey"]) for r in never], (0, 2, 4, 6, 7, 9)) if never else {},
        "never_min_prey_quadrant": dict(Counter(f"{int(r['min_prey'][0] >= 0)}{int(r['min_prey'][1] >= 0)}" for r in never)) if never else {},
        "never_min_in_range": int(sum(r["min_in_range"] for r in never)),
        "never_min_in_wedge": int(sum(r["min_in_wedge"] for r in never)),
        "first_visible_median_seen": float(np.median([r["first_visible"] for r in seen])) if seen else None,
        "collisions_mean": float(np.mean([r["collisions"] for r in rows])),
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--genome", type=Path, action="append", default=[])
    parser.add_argument("--mouse-genome", type=Path, default=None,
                        help="可选：用学习型鼠代替脚本鼠（共进化训练出的鼠基因）")
    parser.add_argument("--plan", action="append", default=[],
                        help="可选：patrol_v2 的动作序列，按搜索脚本而不是基因来跑")
    parser.add_argument("--out", type=Path, default=Path("_scratch/never_seen_diag.json"))
    args = parser.parse_args()
    seeds = [args.seed + i for i in range(args.games)]
    mouse_arg = str(args.mouse_genome) if args.mouse_genome else None
    suffix = f"[学习鼠:{args.mouse_genome.parent.name}]" if args.mouse_genome else ""
    targets: list[tuple[str, str, str | None]] = [
        ("instinct", "本能" + suffix, None),
        ("patrol_instinct", "巡游·本能" + suffix, None),
    ]
    for path in args.genome:
        targets.append(("genome", "进化猫·巡游(" + path.parent.name + ")" + suffix, str(path)))
    for plan in args.plan:
        targets.append(("plan", "计划[" + plan + "]" + suffix, plan))
    tasks = [(kind, seed, genome, mouse_arg) for kind, _label, genome in targets for seed in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, tasks))
    per = len(seeds)
    summaries = []
    all_rows = {}
    for index, (_kind, label, _genome) in enumerate(targets):
        chunk = results[index * per:(index + 1) * per]
        s = summarize(chunk, label)
        summaries.append(s)
        all_rows[label] = chunk
        print(f"== {label}: 胜率 {s['win_rate']:.3f}  从未看见 {s['never_saw']}/{per}（{s['never_saw_share']:.2f}）  碰撞 {s['collisions_mean']:.1f}")
        print(f"     分类：{s['classes']}")
        if s["never_saw"]:
            print(f"     从未看见的局：最近距离中位 {s['never_min_dist_median']:.2f} m；最近时仍在视距内 {s['never_min_in_range']} 局、在张角内 {s['never_min_in_wedge']} 局；"
                  f"最近发生在第 {s['never_min_step_median']:.0f} 步（中位）；原地转占比 {s['never_spin_frac_mean']:.2f}")
            print(f"     追捕开始时鼠的半径：从未看见 {s['never_hunt_start_radius']}  看见过 {s['seen_hunt_start_radius']}")
            print(f"     最近时鼠的半径 {s['never_min_prey_radius']}  象限(x≥0,y≥0) {s['never_min_prey_quadrant']}")
        print(f"     看见过的局：首次看见步数中位 {s['first_visible_median_seen']}")
        sl = s["saw_but_lost"]
        if sl["count"]:
            print(f"     看见过却没抓到 {sl['count']} 局：最后 20% 时间都跟丢 {sl['tail_lost_track']} 局；结束时鼠在巢里 {sl['ended_in_nest']} 局；"
                  f"曾贴近到 1 m 内 {sl['got_within_1m']} 局；可见期间最近距离中位 {sl['min_dist_visible_median']:.2f} m；"
                  f"可见步数中位 {sl['visible_steps_median']:.0f}；首见 {sl['first_visible_median']:.0f} 步、末见 {sl['last_visible_median']:.0f} 步")
            print(f"        这些局里鼠的状态占比 { {k: round(v, 2) for k, v in sl['prey_state_share'].items()} }；结束时鼠的半径 {sl['final_prey_radius_bins']}")
    args.out.write_text(json.dumps({"summaries": summaries, "rows": all_rows}, ensure_ascii=False), encoding="utf-8")
    print("写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
