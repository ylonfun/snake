"""猫鼠双智能体共进化（R4）：两个线性策略种群按代轮流进化、互为对手。

做法（借 OpenAI 捉迷藏的回合结构，不借代码）：
  - 猫、鼠各一个线性策略种群；鼠的算子与 evolve.py 旧版相同（精英保留 + 高斯变异 + 随机移民），
    猫默认改为 CMA-ES（均值从内置本能出发，2026-12-04 起，与 evolve.py 的只训猫一致；
    `--optimizer es` 可退回旧算子）；
  - **轮流冻结**：偶数代只进化猫、奇数代只进化鼠；评估期间对手池整代不动；
  - **对手池很小**：对方当代精英 + 小名人堂 + 脚本基线（池子一大，元博弈规模几何增长）；
  - **进步只看固定基线**：猫对「脚本鼠」的胜率（并列时比谁抓得快）、
    鼠对「内置本能猫」的存活率（并列时比谁离猫远）。互搏胜率天然此消彼长，
    不能当进步指标，只作参考。
  - **交付的基因是固定基线上的全局最优**，不是最后一代的当代最好（当代最好只看了十几局）。

鼠的策略与猫同构：线性 + tanh，输出世界系期望速度；限速、撞墙滑移、巢穴门控
仍由环境统一完成，所以脚本鼠和学习型鼠走的是同一条物理路径。

用法（项目根目录）：
    .venv\\Scripts\\python.exe -m snake3d.coevolve                  # 默认 20 代，12 进程约 2–3 分钟
    .venv\\Scripts\\python.exe -m snake3d.coevolve --fixed-speed     # 关闭速度随机化
    .venv\\Scripts\\python.exe -m snake3d.coevolve --generations 6 --workers 3   # 冒烟
    .venv\\Scripts\\python.exe -m snake3d.coevolve --optimizer es  # 猫也用旧的精英 + 高斯变异

速度参数与 snake3d.evolve 相同：默认每局在猫 1.4–1.8、鼠 0.5–0.7 米/秒里各抽一个
（速度域随机化，R2）；区间上界不能超过配置里的速度上限（猫 1.8、鼠 0.7）。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

from snake3d.config import CatMouseConfig, observation_dim, stage_overrides
from snake3d.env import CatMouseEnv
from snake3d.evolve import (
    CMAES,
    COEVOLUTION_RUN_DIR,
    CatPolicy,
    DEFAULT_CAT_SPEED_RANGE,
    DEFAULT_MOUSE_SPEED_RANGE,
    DEFAULT_SEARCH_PLAN,
    FEATURE_VERSION,
    _atomic_savez,
    _atomic_write_json,
    _initial_population,
    _instinct_genome,
    _next_population,
    _pack_genome,
    _random_genome,
    _unpack_genome,
    parse_search_plan,
    body_revision,
    config_kwargs,
    resolve_speed_ranges,
    rule_summary,
)
from snake3d.geometry import nearest_ray_hit

MOUSE_FEATURE_VERSION = "mouse_world_v1"
_MOUSE_PROBE_RANGE = 2.0  # 鼠探测净空的距离（米）：近处有墙就绕
_MOUSE_RAYS = 8

Genome = tuple[np.ndarray, np.ndarray]

_WORKER_ENV: CatMouseEnv | None = None
# 进程池里的猫要不要带巡游搜索（由 --search 决定，经 initializer 传进来）及其计划（--cat-plan）。
_COEVOLVE_PATROL = False
_COEVOLVE_PLAN: str | None = None


def mouse_feature_dim() -> int:
    """学习型鼠的观测维度（见 mouse_features）。"""
    return 3 + 1 + 2 + 2 + _MOUSE_RAYS + 4 + 1


def mouse_features(env: CatMouseEnv) -> np.ndarray:
    """学习型鼠的观测（世界系；巢是固定地标，所以不需要转到自己朝向的坐标系）。

    0-2  猫头的相对位置 x, y（÷ 鼠的视距）与距离 —— 看不见时全 0
    3    看得见猫（1/0）
    4-5  巢穴相对位置 x, y（÷ 场地半宽）
    6-7  自己的位置 x, y（÷ 场地半宽）
    8-15 世界系 8 个方向的净空（÷ 2 米；只算地形障碍与外墙，鼠能穿过巢穴围墙）
    16   现在能进巢（不在离巢冷却期）
    17   正在巢里
    18   巢内已停留时间 ÷ 上限（快满 = 要被赶出去了）
    19   冷却剩余时间 ÷ 上限
    20   本局逃跑速度 ÷ 默认逃跑速度（域随机化时每局不同）
    """
    config = env.config
    mouse = env._prey_position()
    head = env._head_position()
    visible = env._cat_visible_from(mouse, env._prey_heading)
    values: list[float] = []
    if visible:
        offset = (head - mouse) / config.mouse_view_range
        values += [
            float(offset[0]),
            float(offset[1]),
            float(np.linalg.norm(head - mouse)) / config.mouse_view_range,
        ]
    else:
        values += [0.0, 0.0, 0.0]
    values.append(1.0 if visible else 0.0)

    arena = config.arena_half_size
    nest = np.asarray(config.mouse_nest_center, dtype=np.float64)
    values += [(float(nest[0]) - float(mouse[0])) / arena, (float(nest[1]) - float(mouse[1])) / arena]
    values += [float(mouse[0]) / arena, float(mouse[1]) / arena]

    origin = (float(mouse[0]), float(mouse[1]))
    limit = arena - config.prey_radius
    for index in range(_MOUSE_RAYS):
        angle = 2.0 * math.pi * index / _MOUSE_RAYS
        direction = (math.cos(angle), math.sin(angle))
        clearance = nearest_ray_hit(env.obstacles, origin, direction, _MOUSE_PROBE_RANGE)
        for axis in range(2):
            delta = direction[axis]
            if abs(delta) < 1e-9:
                continue
            boundary = limit if delta > 0.0 else -limit
            clearance = min(clearance, (boundary - origin[axis]) / delta)
        values.append(float(np.clip(clearance / _MOUSE_PROBE_RANGE, 0.0, 1.0)))

    values.append(0.0 if env._nest_locked else 1.0)
    values.append(1.0 if env._prey_in_nest else 0.0)
    values.append(float(np.clip(env._nest_stay / config.nest_max_stay, 0.0, 1.0)))
    values.append(
        float(np.clip(env._nest_cooldown() / config.nest_min_outside, 0.0, 1.0))
    )
    values.append(float(env._mouse_flee_speed / config.mouse_flee_speed))
    return np.asarray(values, dtype=np.float64)


def _mouse_policy_action(
    weights: np.ndarray, bias: np.ndarray, features: np.ndarray, flee_speed: float
) -> np.ndarray:
    """线性策略 → 世界系期望速度（米/秒）。

    tanh 限制每一个分量，再把合成速度压到逃跑速度以内：脚本鼠最快也是这个速度，
    学习型鼠不该因为「两个分量同时饱和」拿到 √2 倍的速度。
    """
    velocity = np.tanh(weights @ features + bias) * float(flee_speed)
    norm = float(np.linalg.norm(velocity))
    return velocity * (float(flee_speed) / norm) if norm > float(flee_speed) else velocity


class LinearMouse:
    """训练好的老鼠策略：`act(env)` 返回这一步的期望速度（米/秒，世界系）。"""

    def __init__(self, weights: np.ndarray, bias: np.ndarray) -> None:
        self.weights = np.array(weights, dtype=np.float64, copy=True)
        self.bias = np.array(bias, dtype=np.float64, copy=True)

    def act(self, env: CatMouseEnv) -> np.ndarray:
        return _mouse_policy_action(
            self.weights, self.bias, mouse_features(env), env._mouse_flee_speed
        )


def load_mouse_genome(path: str | Path) -> LinearMouse:
    with np.load(path, allow_pickle=False) as genome:
        version = str(genome["feature_version"].item())
        if version != MOUSE_FEATURE_VERSION:
            raise ValueError("incompatible mouse genome feature version")
        feature_dim = int(genome["feature_dim"].item())
        weights = np.array(genome["weights"], dtype=np.float64, copy=True)
        bias = np.array(genome["bias"], dtype=np.float64, copy=True)
    if weights.shape != (2, feature_dim) or bias.shape != (2,):
        raise ValueError("incompatible mouse genome parameter shapes")
    if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(bias)):
        raise ValueError("mouse genome parameters must be finite")
    return LinearMouse(weights, bias)


def _mouse_instinct_genome(rng: np.random.Generator | None = None) -> Genome:
    """解析构造的「鼠本能」：看得见猫就背对着它跑，平时朝巢穴走，并偏向空旷处。

    三条规则都是世界系里的线性项，所以能直接写进线性策略：
      背离猫（权重 −6）+ 朝巢穴（权重 1.2）+ 沿「净空加权的 8 方向」找开阔地（权重 1）。
    """
    weights = np.zeros((2, mouse_feature_dim()), dtype=np.float64)
    weights[0, 0] = -6.0
    weights[1, 1] = -6.0
    weights[0, 4] = 1.2
    weights[1, 5] = 1.2
    for index in range(_MOUSE_RAYS):
        angle = 2.0 * math.pi * index / _MOUSE_RAYS
        weights[0, 8 + index] = math.cos(angle)
        weights[1, 8 + index] = math.sin(angle)
    bias = np.zeros(2, dtype=np.float64)
    if rng is not None:
        weights = weights + rng.normal(0.0, 0.05, weights.shape)
        bias = bias + rng.normal(0.0, 0.05, bias.shape)
    return weights, bias


def _initial_mouse_population(
    rng: np.random.Generator, population_size: int, instinct_fraction: float
) -> list[Genome]:
    instinct_count = int(population_size * instinct_fraction)
    feature_dim = mouse_feature_dim()
    population = [
        _mouse_instinct_genome(rng) for _ in range(instinct_count)
    ]
    population += [_random_genome(rng, feature_dim) for _ in range(population_size - instinct_count)]
    return population


def _play(env: CatMouseEnv, cat: Genome, mouse: Genome | None, seed: int) -> dict[str, float]:
    """跑一局。`mouse=None` 表示脚本鼠（环境内置状态机）。

    返回猫、鼠各自的适应度与原始统计量。两个适应度都是「以胜负为主」：
      猫 = 20×抓到 + 0.02×(追捕开始距离 − 结束距离) − 0.005×步数 − 0.05×碰撞
      鼠 = 20×活到时限 + 10×(活过追捕阶段的比例) + 2×(追捕阶段与猫的最近距离 ÷ 3 米，封顶 1)
    鼠的最后一项是为了在「都活下来了」的个体之间还能分高下：对内置本能猫，
    一只像样的鼠十局能活十局，只看存活率的话并列第一，选谁全凭运气。
    """
    config = env.config
    observation, info = env.reset(seed=seed)
    cat_policy = CatPolicy(cat[0], cat[1], config, patrol=_COEVOLVE_PATROL, plan=_COEVOLVE_PLAN)  # 每局新建：带记忆的基因状态从 0 开始
    limit = int(info["episode_step_limit"])
    prep = int(info["prep_steps"])
    previous_distance = float(info["distance_to_prey"])
    hunt_start_distance = previous_distance
    clearance = math.inf
    started = info["phase"] == "hunt"
    while True:
        cat_action = cat_policy.act(observation)
        mouse_action = (
            None
            if mouse is None
            else _mouse_policy_action(
                mouse[0], mouse[1], mouse_features(env), env._mouse_flee_speed
            )
        )
        observation, _, terminated, truncated, info = env.step(cat_action, mouse_action)
        if not started and info["phase"] == "hunt":
            started = True
            hunt_start_distance = previous_distance
        previous_distance = float(info["distance_to_prey"])
        if started:
            clearance = min(clearance, previous_distance)
        if terminated or truncated:
            break

    captures = int(info["captures"])
    steps = int(info["steps"])
    collisions = int(info["collisions"])
    capture_steps = list(info["capture_steps"])
    final_distance = 0.0 if captures else previous_distance
    cat_fitness = (
        20.0 * captures
        + 0.02 * (hunt_start_distance - final_distance)
        - 0.005 * steps
        - 0.05 * collisions
    )
    hunt_steps = max(1, limit - prep)
    if captures:
        survived = 0
        hunt_fraction = float(
            np.clip((int(capture_steps[0]) - prep) / hunt_steps, 0.0, 1.0)
        )
    else:
        survived = 1
        hunt_fraction = 1.0
    if not math.isfinite(clearance):
        clearance = previous_distance  # 整局都在准备阶段的极端情况
    if not math.isfinite(cat_fitness):
        raise RuntimeError(f"non-finite cat fitness for seed {seed}")
    return {
        "cat_fitness": float(cat_fitness),
        "mouse_fitness": float(
            20.0 * survived
            + 10.0 * hunt_fraction
            + 2.0 * np.clip(clearance / config.mouse_alert_distance, 0.0, 1.0)
        ),
        "captures": captures,
        "steps": steps,
        "first_capture": int(capture_steps[0]) if capture_steps else steps,
        "collisions": collisions,
        "survived": survived,
        "hunt_fraction": hunt_fraction,
        "clearance": float(clearance),
    }


def _initialize_worker(config: CatMouseConfig, patrol: bool = False, plan: str | None = None) -> None:
    global _WORKER_ENV, _COEVOLVE_PATROL, _COEVOLVE_PLAN
    _WORKER_ENV = CatMouseEnv(config)
    _COEVOLVE_PATROL = bool(patrol)
    _COEVOLVE_PLAN = plan


def _run_matches(task: tuple[Genome, Genome | None, list[int]]) -> list[dict[str, float]]:
    if _WORKER_ENV is None:
        raise RuntimeError("worker environment has not been initialized")
    cat, mouse, seeds = task
    return [_play(_WORKER_ENV, cat, mouse, seed) for seed in seeds]


def _flatten(
    results: list[list[dict[str, float]]], opponents: int, key: str
) -> np.ndarray:
    """按「个体 × 对手」的展平顺序还原成每个个体的平均适应度。"""
    per_individual = [
        [episode[key] for match in results[index * opponents:(index + 1) * opponents] for episode in match]
        for index in range(len(results) // opponents)
    ]
    return np.asarray([np.mean(values) for values in per_individual], dtype=np.float64)


def _top(population: list[Genome], fitness: np.ndarray, count: int) -> list[Genome]:
    order = np.argsort(-fitness, kind="stable")[: max(0, count)]
    return [(population[index][0].copy(), population[index][1].copy()) for index in order]


def _summarise(match: list[dict[str, float]]) -> dict[str, float | None]:
    """把一组对局的原始统计量汇总成猫视角的指标（`pool.apply` 返回的是单组对局）。

    没有赢局时「赢局均步」没有定义，记 None（JSON 里是 null），不写 NaN。
    """
    episodes = match
    wins = [int(episode["captures"] > 0) for episode in episodes]
    win_steps = [episode["first_capture"] for episode in episodes if episode["captures"] > 0]
    return {
        "win_rate": float(np.mean(wins)),
        "mean_steps": float(np.mean(win_steps)) if win_steps else None,
        "mean_collisions": float(np.mean([episode["collisions"] for episode in episodes])),
        "mean_fitness": float(np.mean([episode["cat_fitness"] for episode in episodes])),
        "mouse_fitness": float(np.mean([episode["mouse_fitness"] for episode in episodes])),
        # 追捕阶段猫头离鼠最近的距离（米）的平均：鼠活得越「从容」越大。
        "mean_clearance": float(np.mean([episode["clearance"] for episode in episodes])),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="full", choices=("stage0", "full"))
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--elite", type=int, default=6)
    parser.add_argument("--episodes-per-match", type=int, default=3)
    # 固定基线每代量多少局。2026-12-04 从 10 提到 40：10 局时 0.8 的 95% 区间是 0.49–0.94，
    # 入选（冠军按这条线全局最优）基本靠抽签；40 局只多花约 1/4 时间，区间收窄到约 ±0.13。
    parser.add_argument("--eval-episodes", type=int, default=40)
    parser.add_argument("--opponent-elite", type=int, default=2,
                        help="对手池里取对方当代最好的几个")
    parser.add_argument("--hall-size", type=int, default=2, help="名人堂保留几个历史最佳")
    parser.add_argument("--hall-every", type=int, default=4,
                        help="本方每进化几轮往名人堂放一个当时的最佳")
    parser.add_argument("--mutation-std", type=float, default=0.15)
    parser.add_argument("--random-immigrants", type=int, default=4)
    parser.add_argument("--instinct-fraction", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episode-steps", type=int, default=240)
    parser.add_argument(
        "--save-dir", type=Path, default=COEVOLUTION_RUN_DIR
    )
    parser.add_argument("--map", default="catmouse_v1")
    parser.add_argument("--cat-speed", type=float, default=None)
    parser.add_argument("--cat-speed-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"),
                        help=f"猫速的每局采样区间；默认 {DEFAULT_CAT_SPEED_RANGE[0]}–"
                             f"{DEFAULT_CAT_SPEED_RANGE[1]}")
    parser.add_argument("--mouse-speed-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"),
                        help=f"老鼠逃跑速度的每局采样区间；默认 "
                             f"{DEFAULT_MOUSE_SPEED_RANGE[0]}–{DEFAULT_MOUSE_SPEED_RANGE[1]}")
    parser.add_argument("--fixed-speed", action="store_true",
                        help="关闭速度随机化：每局都用固定的猫 1.8 / 鼠 0.7 米/秒")
    # 猫这边的两个开关，与 snake3d.evolve 的 2026-12-04 默认一致（鼠仍是精英 + 高斯变异）：
    parser.add_argument("--search", choices=("patrol", "gene"), default="patrol",
                        help="猫看不见鼠时怎么搜：patrol = 巡游搜索脚本（只训猫的默认，300 局比基因搜索高 15 个百分点）；"
                             "gene = 完全由基因决定")
    parser.add_argument("--optimizer", choices=("cma", "es"), default="cma",
                        help="猫种群的算子：cma = CMA-ES（均值从内置本能出发，population/elite/"
                             "mutation-std/random-immigrants/instinct-fraction 对猫不再起作用）；"
                             "es = 精英 + 高斯变异（原做法，对鼠始终是这个）")
    parser.add_argument("--cma-lambda", type=int, default=24, help="CMA-ES 每代的猫候选数")
    parser.add_argument("--cma-sigma", type=float, default=0.1, help="CMA-ES 初始步长")
    parser.add_argument("--cat-plan", default=None,
                        help="猫的搜索计划（--search patrol 时生效），语法见 evolve.DEFAULT_SEARCH_PLAN；"
                             "默认在场心转一圈再绕大圈；计划随猫基因存进 npz")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.cat_plan:
        if args.search != "patrol":
            parser.error("--cat-plan only applies to --search patrol")
        try:
            parse_search_plan(args.cat_plan)
        except ValueError as exc:
            parser.error(f"--cat-plan: {exc}")
    resolve_speed_ranges(args)
    if args.population < 8:
        parser.error("--population must be at least 8")
    if args.elite < 1 or args.elite >= args.population:
        parser.error("--elite must be at least 1 and smaller than --population")
    if args.generations < 1 or args.workers < 1 or args.max_episode_steps < 1:
        parser.error("--generations, --workers and --max-episode-steps must be at least 1")
    for name in ("episodes_per_match", "eval_episodes", "hall_size", "hall_every"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.opponent_elite < 1 or args.opponent_elite > args.elite:
        parser.error("--opponent-elite must be between 1 and --elite")
    if not math.isfinite(args.mutation_std) or args.mutation_std < 0.0:
        parser.error("--mutation-std must be a finite non-negative number")
    if args.random_immigrants < 0:
        parser.error("--random-immigrants must be non-negative")
    if not 0.0 <= args.instinct_fraction <= 1.0:
        parser.error("--instinct-fraction must be between 0 and 1")
    if args.cma_lambda < 4 or args.cma_lambda > args.population * 4:
        parser.error("--cma-lambda must be between 4 and 4 x --population")
    if args.opponent_elite > args.cma_lambda:
        parser.error("--opponent-elite must not exceed --cma-lambda")
    if not math.isfinite(args.cma_sigma) or args.cma_sigma <= 0.0:
        parser.error("--cma-sigma must be a finite positive number")

    try:
        config = CatMouseConfig(
            **stage_overrides(args.stage),
            prey_type="mouse",
            max_episode_steps=args.max_episode_steps,
            **config_kwargs(args),
        )
    except ValueError as exc:
        parser.error(str(exc))
    obs_dim = observation_dim(config)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    cats = _initial_population(rng, args.population, obs_dim, args.instinct_fraction)
    # CMA-ES 模式下上面这个种群只是占位（第 0 代就换成 ask() 的候选）；ES 模式才是起点。
    cat_cma: CMAES | None = None
    mice = _initial_mouse_population(rng, args.population, args.instinct_fraction)
    cat_fitness = np.zeros(args.population)
    mouse_fitness = np.zeros(args.population)
    cat_hall: list[Genome] = []
    mouse_hall: list[Genome] = []
    # 上一轮评估时留下的精英快照。必须存「副本」而不是存下标：种群评估完就换成了
    # 下一代，按下标去新种群里取会取错个体。
    cat_elites: list[Genome] = []
    mouse_elites: list[Genome] = []
    # 固定基线：内置本能猫永不进化，脚本鼠是环境内置状态机（用 None 表示）。
    instinct_cat = _instinct_genome(obs_dim)
    if args.optimizer == "cma":
        cat_cma = CMAES(_pack_genome(*instinct_cat), args.cma_sigma, args.cma_lambda, rng)
    # 固定评测种子：每一代都用同一批开局，进步曲线才可比。
    eval_seeds = [args.seed + 900000 + episode for episode in range(args.eval_episodes)]
    records: list[dict[str, float | int | str]] = []
    best_cat: Genome = cats[0]
    best_mouse: Genome = mice[0]
    # 本方各被评估了几轮（名人堂按「本方第几轮」放快照），以及上一轮的最佳。
    cat_round = mouse_round = 0
    cat_previous: Genome | None = None
    mouse_previous: Genome | None = None
    # 最终交付的基因按固定基线挑全局最优，不取最后一轮的当代最好（当代最好只看了十几局）。
    # 猫：对脚本鼠胜率高者胜，相同则赢局平均步数少者胜；鼠：对本能猫存活率高者胜，
    # 相同则适应度高者胜；都相同留更早的一代。key = (排序键, 代号, 基因)。
    cat_champion: tuple[tuple[float, float], int, Genome] | None = None
    mouse_champion: tuple[tuple[float, float], int, Genome] | None = None

    def save_cat(champion: tuple[tuple[float, float], int, Genome], rate: float) -> None:
        _atomic_savez(
            args.save_dir / "cat_best_genome.npz",
            weights=champion[2][0],
            bias=champion[2][1],
            feature_version=FEATURE_VERSION,
            feature_dim=obs_dim + 3,
            obs_dim=obs_dim,
            n_segments=config.n_segments,
            body_model=config.body_model,
            body_revision=body_revision(config),
            stage=args.stage,
            prey_type="mouse",
            search=args.search,
            search_plan=args.cat_plan or "",
            generation=champion[1],
            best_fitness=float(np.max(cat_fitness)),
            baseline_win_rate=rate,
        )

    def save_mouse(champion: tuple[tuple[float, float], int, Genome], rate: float) -> None:
        _atomic_savez(
            args.save_dir / "mouse_best_genome.npz",
            weights=champion[2][0],
            bias=champion[2][1],
            feature_version=MOUSE_FEATURE_VERSION,
            feature_dim=mouse_feature_dim(),
            generation=champion[1],
            best_fitness=float(np.max(mouse_fitness)),
            baseline_survival_rate=rate,
        )

    context = mp.get_context("spawn")
    with context.Pool(
        processes=args.workers,
        initializer=_initialize_worker,
        initargs=(config, args.search == "patrol", args.cat_plan),
    ) as pool:
        for generation in range(args.generations):
            evolve_cats = generation % 2 == 0
            train_seeds = [
                args.seed + generation * 100000 + episode
                for episode in range(args.episodes_per_match)
            ]
            if evolve_cats:
                if cat_cma is not None:
                    # 猫的候选来自 CMA-ES 的分布，评估完按名次 tell 回去（顺序必须与 tasks 一致）。
                    cats = [
                        _unpack_genome(theta, obs_dim + 3)
                        for theta in cat_cma.ask()
                    ]
                # 对手池（整代冻结）：鼠的当代精英 + 名人堂 + 脚本鼠。
                # 第 0 代鼠还没被评估过，池里只有脚本鼠。
                opponents: list[Genome | None] = mouse_elites + mouse_hall + [None]
                tasks = [(cat, mouse, train_seeds) for cat in cats for mouse in opponents]
                matches = pool.map(_run_matches, tasks)
                cat_fitness = _flatten(matches, len(opponents), "cat_fitness")
                if cat_cma is not None:
                    cat_cma.tell(cat_fitness)
                cat_elites = _top(cats, cat_fitness, args.opponent_elite)
                best_cat = cat_elites[0]
                side = "cat"
                best_fitness = float(np.max(cat_fitness))
                mean_fitness = float(np.mean(cat_fitness))
                cat_round += 1
            else:
                opponents = cat_elites + cat_hall + [instinct_cat]
                tasks = [(cat, mouse, train_seeds) for mouse in mice for cat in opponents]
                matches = pool.map(_run_matches, tasks)
                mouse_fitness = _flatten(matches, len(opponents), "mouse_fitness")
                mouse_elites = _top(mice, mouse_fitness, args.opponent_elite)
                best_mouse = mouse_elites[0]
                side = "mouse"
                best_fitness = float(np.max(mouse_fitness))
                mean_fitness = float(np.mean(mouse_fitness))
                mouse_round += 1

            # 固定基线（每代都量；这两条曲线才是「进步」的证据）。三个评测并行跑。
            cat_vs_scripted, mouse_vs_instinct, head_to_head = pool.map(
                _run_matches,
                [
                    (best_cat, None, eval_seeds),
                    (instinct_cat, best_mouse, eval_seeds),
                    (best_cat, best_mouse, eval_seeds),
                ],
            )
            scripted = _summarise(cat_vs_scripted)
            instinct = _summarise(mouse_vs_instinct)
            duel = _summarise(head_to_head)
            survival = 1.0 - instinct["win_rate"]

            # 名人堂：本方每进化 hall_every 轮放一个快照，取的是「上一轮」的最佳——
            # 最新一轮的最佳已经在当代精英里，再放一份只是重复评估。只保留最近的几个。
            if evolve_cats:
                if cat_round % args.hall_every == 0 and cat_previous is not None:
                    cat_hall = (cat_hall + [cat_previous])[-args.hall_size:]
                cat_previous = (best_cat[0].copy(), best_cat[1].copy())
                key = (
                    scripted["win_rate"],
                    -(scripted["mean_steps"] if scripted["mean_steps"] is not None else math.inf),
                )
                if cat_champion is None or key > cat_champion[0]:
                    cat_champion = (
                        key,
                        generation,
                        (best_cat[0].copy(), best_cat[1].copy()),
                    )
                    save_cat(cat_champion, scripted["win_rate"])
            else:
                if mouse_round % args.hall_every == 0 and mouse_previous is not None:
                    mouse_hall = (mouse_hall + [mouse_previous])[-args.hall_size:]
                mouse_previous = (best_mouse[0].copy(), best_mouse[1].copy())
                key = (survival, float(instinct["mouse_fitness"]))
                if mouse_champion is None or key > mouse_champion[0]:
                    mouse_champion = (
                        key,
                        generation,
                        (best_mouse[0].copy(), best_mouse[1].copy()),
                    )
                    save_mouse(mouse_champion, survival)

            record: dict[str, float | int | str] = {
                "generation": generation,
                "side": side,
                "best_fitness": best_fitness,
                "mean_fitness": mean_fitness,
                # 固定基线
                "cat_win_vs_scripted": scripted["win_rate"],
                "cat_mean_win_steps_vs_scripted": scripted["mean_steps"],
                "mouse_survival_vs_instinct": survival,
                "mouse_mean_clearance_vs_instinct": instinct["mean_clearance"],
                # 参考：互搏（此消彼长，不代表进步）
                "cat_win_vs_best_mouse": duel["win_rate"],
                "cat_mean_collisions_vs_scripted": scripted["mean_collisions"],
                # 与 evolve.py 的看板字段同名，方便同一个仪表盘直接读。
                "eval_success_rate": scripted["win_rate"],
                "eval_mean_captures": scripted["win_rate"],
                "eval_mean_first_capture_steps": scripted["mean_steps"],
                "eval_mean_collisions": scripted["mean_collisions"],
            }
            records.append(record)
            _atomic_write_json(
                args.save_dir / "coevolution_metrics.json",
                {
                    "stage": args.stage,
                    "prey_type": "mouse",
                    "seed": args.seed,
                    "rules": {
                        **rule_summary(config),
                        "population": args.population,
                        "opponent_pool": args.opponent_elite + args.hall_size + 1,
                        "cat_search": args.search,
                        "cat_search_plan": args.cat_plan or (DEFAULT_SEARCH_PLAN if args.search == "patrol" else None),
                        "cat_optimizer": args.optimizer,
                        "cat_lambda": args.cma_lambda if args.optimizer == "cma" else args.population,
                        "eval_episodes": args.eval_episodes,
                    },
                    # 最终交付的两个基因是哪一代的（固定基线上的全局最优）。
                    "selected": {
                        "cat_generation": cat_champion[1] if cat_champion else None,
                        "cat_win_vs_scripted": cat_champion[0][0] if cat_champion else None,
                        "mouse_generation": (
                            mouse_champion[1] if mouse_champion else None
                        ),
                        "mouse_survival_vs_instinct": (
                            mouse_champion[0][0] if mouse_champion else None
                        ),
                    },
                    "generations": records,
                },
            )
            print(
                f"generation={generation} 进化={'猫' if evolve_cats else '鼠'} "
                f"best_fitness={best_fitness:.3f} | "
                f"猫胜率(对脚本鼠)={scripted['win_rate']:.2f} "
                f"鼠存活率(对本能猫)={survival:.2f} "
                f"互搏猫胜率={duel['win_rate']:.2f} | "
                f"入选={cat_champion[1] if cat_champion else '-'}/"
                f"{mouse_champion[1] if mouse_champion else '-'}",
                flush=True,
            )

            if evolve_cats:
                if cat_cma is None:
                    cats = _next_population(
                        rng, cats, cat_fitness, args.elite, args.mutation_std,
                        args.random_immigrants,
                    )
            else:
                mice = _next_population(
                    rng, mice, mouse_fitness, args.elite, args.mutation_std,
                    args.random_immigrants,
                )

    if mouse_champion is None:
        # 只跑了 1 代（猫没轮到鼠）：上一轮训练留下的鼠基因已经不对应当前规则参数，删掉免得被演示误用。
        (args.save_dir / "mouse_best_genome.npz").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
