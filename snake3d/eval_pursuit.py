"""猫抓老鼠统一评测（回合制）：一局 240 步，抓到 = 猫胜，到时没抓到 = 鼠胜。

主指标是「猫的胜率」，其次是「赢局用了多少步」——同样赢，越快说明猫越会控制身体。
对比三种基线：解析追击（只用观测，看得见才追）、内置追捕本能、随机动作；
artifacts 下有训练过的基因时（只训猫的进化、猫鼠共进化）一并评，对手都是同一只脚本鼠，
所以这些胜率可以直接互相对比。

默认每个策略独占一个进程并行跑。策略之间本来就没有共享状态（各建各的环境、
都从同一个种子起跑），所以并行与串行（``--workers 1``）的结果逐位相同。

用法（项目根目录）：
    .venv\\Scripts\\python.exe -m snake3d.eval_pursuit --games 100
    .venv\\Scripts\\python.exe -m snake3d.eval_pursuit --games 300 --workers 1   # 串行
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from snake3d.coevolve import LinearMouse, load_mouse_genome
from snake3d.config import CatMouseConfig, observation_dim, stage_overrides
from snake3d.diagnose_stage0 import oracle_action
from snake3d.env import CatMouseEnv
from snake3d.evolve import (
    CatPolicy,
    _instinct_genome,
    config_kwargs,
    default_genome_candidates,
    default_mouse_genome,
    genome_search_plan,
    genome_uses_patrol,
    load_genome,
    rule_summary,
)

Policy = tuple[str, object, "LinearMouse | None"]  # (行名, 猫策略, 鼠策略)


def _genome_act_fn(
    weights: np.ndarray, bias: np.ndarray, config: CatMouseConfig, patrol: bool = False,
    plan: str | None = None,
):
    """把基因包成 eval 用的策略：可调用 (obs, env)，并带 reset()（带记忆的基因每局清零）。

    ``patrol`` = 看不见鼠时按 ``plan`` 搜索（None = 默认巡游），基因只管看见后的追击。
    """
    policy = CatPolicy(weights, bias, config, patrol=patrol, plan=plan)

    def act(obs, env):
        return policy.act(obs)

    act.reset = policy.reset
    return act


def _instinct_policy(obs_dim: int, config: CatMouseConfig, patrol: bool = False):
    return _genome_act_fn(*_instinct_genome(obs_dim), config, patrol)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="猫抓老鼠统一评测（回合制）")
    parser.add_argument("--prey-type", choices=("apple", "mouse"), default="mouse")
    parser.add_argument("--stage", choices=("stage0", "full"), default="full")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--max-episode-steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--genome", type=Path, default=None, help="可选：待评的猫基因")
    parser.add_argument(
        "--search-plan", default=None,
        help="覆盖 --genome 基因里的搜索计划（多套用 || 分隔、按局交替，测「按局混合」用）",
    )
    parser.add_argument(
        "--mouse-genome", type=Path, default=None,
        help="可选：待评的鼠基因（用内置本能猫去抓它，看它能活多少局）",
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/catmouse_report.json"))
    parser.add_argument("--map", default="catmouse_v1")
    parser.add_argument("--cat-speed", type=float, default=None)
    parser.add_argument("--cat-speed-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"))
    parser.add_argument("--mouse-speed-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"))
    parser.add_argument(
        "--workers", type=int, default=0,
        help="并行进程数（每个策略一个进程）；0 = 自动，1 = 串行",
    )
    return parser


def _run_policy(
    config: CatMouseConfig,
    act_fn,
    games: int,
    seed: int,
    mouse: LinearMouse | None = None,
) -> dict:
    """跑 `games` 局。`mouse` 给了就用学习型鼠，否则用环境内置的脚本鼠。"""
    env = CatMouseEnv(config)
    captures, first_steps, all_capture_steps, collisions = [], [], [], []
    rewards, lengths, visible_ratios, outcomes = [], [], [], []
    win_steps: list[int] = []
    try:
        for episode in range(games):
            obs, info = env.reset(seed=seed + episode)
            reset = getattr(act_fn, "reset", None)
            if reset is not None:
                reset()  # 带记忆的猫：新的一局，记忆从 0 开始
            total_reward, visible, steps = 0.0, 0, 0
            while True:
                action = act_fn(obs, env)
                mouse_action = mouse.act(env) if mouse is not None else None
                obs, reward, terminated, truncated, info = env.step(action, mouse_action)
                total_reward += float(reward)
                visible += int(bool(info["prey_visible"]))
                steps += 1
                if terminated or truncated:
                    break
            capture_steps = list(info["capture_steps"])
            captures.append(int(info["captures"]))
            first_steps.append(capture_steps[0] if capture_steps else int(info["steps"]))
            if capture_steps:
                win_steps.append(int(capture_steps[0]))
            all_capture_steps.extend(capture_steps)
            collisions.append(int(info["collisions"]))
            rewards.append(total_reward)
            lengths.append(steps)
            visible_ratios.append(visible / max(1, steps))
            outcomes.append(info["outcome"])
    finally:
        env.close()

    n = max(1, games)
    wins = sum(c > 0 for c in captures)
    return {
        "games": games,
        "wins": int(wins),
        # 回合制下「抓到过」等价于「这一局猫胜」，所以胜率 = 成功率。
        "win_rate": float(wins / n),
        "success_rate": float(wins / n),
        "mean_captures": float(sum(captures) / n),
        "total_captures": int(sum(captures)),
        # 没抓到的局按整局步数计入：这个数越小，说明赢的局赢得越快。
        "mean_first_capture_steps": float(sum(first_steps) / n),
        "mean_win_steps": (
            float(sum(win_steps) / len(win_steps)) if win_steps else None
        ),
        "mean_capture_steps": (
            float(sum(all_capture_steps) / len(all_capture_steps))
            if all_capture_steps
            else None
        ),
        "mean_steps": float(sum(lengths) / n),
        "mean_reward": float(sum(rewards) / n),
        "mean_collisions": float(sum(collisions) / n),
        "mean_visible_ratio": float(sum(visible_ratios) / n),
        "captures": captures,
        "first_capture_steps": first_steps,
        "outcomes": outcomes,
    }


def _build_policies(args: argparse.Namespace, config: CatMouseConfig, obs_dim: int) -> list[Policy]:
    """要评的每一行：(行名, 猫策略, 鼠策略)。鼠策略 None = 脚本鼠。

    只依赖命令行参数与磁盘上的基因文件，所以在哪个进程里重建都是同一批策略。
    """
    instinct = _instinct_policy(obs_dim, config)
    random_rng = np.random.default_rng(args.seed)
    policies: list[Policy] = [
        ("解析追击(看得见才追)", lambda obs, env: oracle_action(obs, config.n_segments), None),
        ("内置追捕本能", instinct, None),
        (
            "随机动作",
            lambda obs, env: random_rng.uniform(-1.0, 1.0, 2).astype(np.float32),
            None,
        ),
    ]
    if config.prey_type == "mouse":
        # 设计基线：看不见鼠时用巡游搜索脚本，看见后仍是本能追击（训练猫的下限参照）
        policies.insert(2, ("巡游搜索·本能追击", _instinct_policy(obs_dim, config, patrol=True), None))
    coevolution_cat = None
    if config.prey_type == "mouse":
        # 已有的训练基因一并评：只训猫的进化、猫鼠共进化。
        for genome, _ in default_genome_candidates():
            specified = args.genome is not None and genome.resolve() == args.genome.resolve()
            if specified or not genome.is_file():
                continue  # 命令行指定的基因下面单独列一行
            try:
                weights, bias = load_genome(genome, config)
            except ValueError as exc:
                print(f"跳过不兼容的旧候选基因 {genome}: {exc}", flush=True)
                continue
            act = _genome_act_fn(weights, bias, config, genome_uses_patrol(genome), genome_search_plan(genome))
            if genome.parent.name.startswith("coevolution"):
                label, coevolution_cat = "共进化猫", act
            else:
                label = "进化猫·记忆" if weights.shape[1] > obs_dim + 3 else "进化猫"
                if genome_uses_patrol(genome):
                    label += "·巡游"
            policies.append((f"{label}({genome.parent.name})", act, None))
    if args.genome is not None:
        weights, bias = load_genome(args.genome, config)
        plan = args.search_plan or genome_search_plan(args.genome)
        label = f"指定猫基因({args.genome.parent.name}/{args.genome.name})"
        if args.search_plan:
            label += "·自定义计划"
        policies.append(
            (
                label,
                _genome_act_fn(weights, bias, config, genome_uses_patrol(args.genome), plan),
                None,
            )
        )
    mouse_genome = args.mouse_genome or (
        default_mouse_genome() if config.prey_type == "mouse" else None
    )
    if mouse_genome is not None and mouse_genome.is_file():
        # 学习型鼠有多能活：让固定的内置本能猫去抓它（猫的胜率 = 1 − 鼠的存活率）。
        learned = load_mouse_genome(mouse_genome)
        policies.append(
            (f"本能猫对学习鼠({mouse_genome.parent.name})", instinct, learned)
        )
        if coevolution_cat is not None:
            # 参考：共进化里互搏的双方直接对上。这条不是进步指标（双方胜率此消彼长），
            # 只用来看它们互相适应到了什么程度。
            policies.append(
                (f"共进化猫对学习鼠({mouse_genome.parent.name})", coevolution_cat, learned)
            )
    return policies


def _evaluate_policy(task: tuple[argparse.Namespace, CatMouseConfig, int]) -> tuple[int, dict]:
    """在工作进程里跑一个策略（并行用）：按序号重建策略，不跨进程传函数对象。"""
    args, config, index = task
    name, act_fn, mouse = _build_policies(args, config, observation_dim(config))[index]
    return index, _run_policy(config, act_fn, args.games, args.seed, mouse)


def _run_all(
    args: argparse.Namespace, config: CatMouseConfig, policies: list[Policy]
) -> dict[str, dict]:
    """把每个策略都跑完，按 `policies` 的顺序返回。跑完一个就报一行进度。"""
    names = [name for name, _, _ in policies]
    count = len(policies)
    workers = args.workers if args.workers > 0 else min(count, os.cpu_count() or 1, 8)
    started = time.perf_counter()
    results: dict[str, dict] = {}
    pending = set(range(count))

    def announce(index: int) -> None:
        result = results[names[index]]
        print(
            f"  [{count - len(pending)}/{count}] {names[index]}：胜率 "
            f"{result['win_rate']:.1%}（{result['wins']}/{result['games']}），"
            f"已用时 {time.perf_counter() - started:.0f} 秒",
            flush=True,
        )

    if workers > 1 and count > 1:
        processes = min(workers, count)
        # 每个策略一个进程。spawn：工作进程重新导入本包，和训练脚本的做法一致。
        with mp.get_context("spawn").Pool(processes=processes) as pool:
            handles = [
                pool.apply_async(_evaluate_policy, ((args, config, index),))
                for index in range(count)
            ]
            next_heartbeat = started + 20.0
            while pending:
                for index in sorted(pending):
                    if handles[index].ready():
                        # 工作进程里出了异常，这里会原样抛出（.get() 会重放异常）。
                        _, results[names[index]] = handles[index].get()
                        pending.discard(index)
                        announce(index)
                if not pending:
                    break
                now = time.perf_counter()
                if now >= next_heartbeat:
                    print(
                        f"  还在跑：{len(pending)} 个策略未完成，已用时 {now - started:.0f} 秒",
                        flush=True,
                    )
                    next_heartbeat = now + 20.0
                time.sleep(0.25)
        mode = f"并行 {processes} 个进程"
    else:
        for index, (_, act_fn, mouse) in enumerate(policies):
            results[names[index]] = _run_policy(config, act_fn, args.games, args.seed, mouse)
            pending.discard(index)
            announce(index)
        mode = "串行"

    print(
        f"共 {count} 个策略 × {args.games} 局，{mode}，"
        f"用时 {time.perf_counter() - started:.0f} 秒\n",
        flush=True,
    )
    return {name: results[name] for name in names}


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.games < 1 or args.max_episode_steps < 1:
        parser.error("--games and --max-episode-steps must be positive")
    if args.workers < 0:
        parser.error("--workers must be >= 0 (0 = auto, 1 = serial)")

    try:
        config = CatMouseConfig(
            **stage_overrides(args.stage),
            prey_type=args.prey_type,
            max_episode_steps=args.max_episode_steps,
            **config_kwargs(args),
        )
    except ValueError as exc:
        parser.error(str(exc))

    # 先在主进程里建一遍：行名、基因不兼容之类的错误在这里就报出来，不用等工作进程。
    policies = _build_policies(args, config, observation_dim(config))
    results = _run_all(args, config, policies)
    report = {
        "prey_type": args.prey_type,
        "stage": args.stage,
        "seed": args.seed,
        "rules": rule_summary(config),
        "observation_dim": observation_dim(config),
        "action_dim": 2,
        "policies": results,
    }

    print(
        f"{'策略':<40s} {'胜率':>6s} {'赢局均步':>9s} {'均步(含输)':>10s} "
        f"{'看见老鼠占比':>12s} {'碰撞':>6s}"
    )
    print("-" * 92)
    for name, r in results.items():
        win_steps = f"{r['mean_win_steps']:.1f}" if r["mean_win_steps"] is not None else "--"
        print(
            f"{name:<40s} {r['win_rate']:>6.2f} {win_steps:>9s} {r['mean_first_capture_steps']:>10.1f} "
            f"{r['mean_visible_ratio']:>12.2f} {r['mean_collisions']:>6.1f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n报告已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
