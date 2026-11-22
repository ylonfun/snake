"""全局拓扑 + 抄近路的路径效率评测。

核心问题：哈密顿回路常被当成"必须逐格绕的固定路"，但它的真正价值是提供一个
**安全不变量**——只要身体沿回路索引单调前进，尾→身→头 顺序就不会乱，
数学上保证不死。在这个约束内可以跳到回路更靠前的格子（抄近路），
轨迹看起来完全不像绕圈。本脚本量化这件事。

对比：
  - 纯回路 use_shortcuts=False
  - 拓扑捷径（不同 cutoff：身体占比达到该值后停用捷径、纯走回路求稳）
  - 10/11/12/14/15 五种尺寸（用 global_cycle，奇数尺寸去掉一个角格）

指标：均分、平均步数、每苹果步数、死亡局数、捷径步占比（动作不是回路下一格的比例）。
输出：topology_shortcuts_report.json
"""
import argparse
import json
import os
import platform
import random
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from settings import DIRECTIONS
from path_game import HamiltonSnake, global_cycle


def one_game(size, seed, cycle, use_shortcuts, cutoff):
    rnd = random.Random(seed)
    head = rnd.choice(cycle)
    direction = DIRECTIONS[rnd.randint(0, 3)]
    sn = HamiltonSnake(head, direction, size, size, cycle=cycle,
                       use_shortcuts=use_shortcuts, cutoff=cutoff)

    def next_food():
        # 只在回路覆盖的格子里放苹果（去角回路的 excluded 格不放）
        free = [p for p in cycle if p not in set(sn.body)]
        return rnd.choice(free) if free else None

    food = next_food()
    shortcuts = 0
    while not sn.dead and food is not None:
        prev = sn.body[0]
        has_eat = sn.move(food)
        if sn.dead:
            break
        new_head = sn.body[0]
        normal = sn.cycle[(sn.index[prev] + 1) % sn.n]
        if new_head != normal:
            shortcuts += 1
        if has_eat:
            food = next_food()
            if food is None:
                break
    return {"score": sn.score, "steps": sn.steps, "dead": sn.dead,
            "shortcut_steps": shortcuts}


def summarize(results, label):
    n = len(results)
    scores = [r["score"] for r in results]
    steps = [r["steps"] for r in results]
    total_steps = sum(steps)
    total_score = sum(scores)
    return {
        "label": label,
        "games": n,
        "mean_score": round(sum(scores) / n, 1),
        "mean_steps": round(sum(steps) / n),
        "steps_per_apple": round(total_steps / max(1, total_score), 1),
        "death_games": sum(1 for r in results if r["dead"]),
        "shortcut_ratio": round(
            sum(r["shortcut_steps"] for r in results) / max(1, total_steps), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--out", default="topology_shortcuts_report.json")
    args = ap.parse_args()

    cycle10, _ = global_cycle(10, 10)
    print("=" * 78)
    print("全局拓扑 + 抄近路：路径效率评测（10×10，30 局）")
    print("=" * 78)
    scan = [("纯回路(逐格绕)", False, 0.55)]
    for c in (0.30, 0.45, 0.55, 0.65, 0.75, 1.00):
        scan.append((f"拓扑捷径 cutoff={c:.2f}", True, c))

    rows = []
    for label, shortcuts, cutoff in scan:
        res = [one_game(10, seed, cycle10, shortcuts, cutoff)
               for seed in range(args.games)]
        stat = summarize(res, label)
        rows.append(stat)
        print(f"  {label:<26s} 均分={stat['mean_score']:5.1f} "
              f"步数={stat['mean_steps']:5.0f} "
              f"每苹果={stat['steps_per_apple']:5.1f} "
              f"死亡={stat['death_games']}/{stat['games']} "
              f"捷径步占比={stat['shortcut_ratio']:.1%}")

    print("-" * 78)
    print("多尺寸泛化（global_cycle，3 局/配置）")
    sizes = []
    for w in (10, 11, 12, 14, 15):
        cycle, excluded = global_cycle(w, w)
        for label, shortcuts in (("纯回路", False), ("拓扑捷径", True)):
            res = [one_game(w, 8000 + w + seed, cycle, shortcuts, 0.55)
                   for seed in range(3)]
            stat = summarize(res, f"{w}x{w} {label}")
            stat["excluded"] = excluded
            stat["cycle_len"] = len(cycle)
            sizes.append(stat)
            print(f"  {w}x{w} {label:<8s} 均分={stat['mean_score']:5.1f} "
                  f"每苹果={stat['steps_per_apple']:5.1f} "
                  f"死亡={stat['death_games']}/3 "
                  f"捷径步占比={stat['shortcut_ratio']:.1%}")

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "definition": {
            "safety": "沿回路索引单调前进 => 尾-身-头顺序不乱 => 数学上保证不死",
            "shortcut": "跳到回路更靠前的格子；只要求回路弧内不含身体",
            "cutoff": "身体占比达到该值后停用捷径、纯走回路求稳",
            "shortcut_ratio": "实际动作不是回路下一格的步数占比",
        },
        "food_rule": "苹果只在回路覆盖的格子生成；去角回路的 excluded 格不放",
        "scan_10x10": rows,
        "sizes": sizes,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("-" * 78)
    print(f"报告已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
