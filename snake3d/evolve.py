"""只训练猫：用进化算法优化线性策略，让它去抓环境内置的脚本鼠（对手不变）。

默认优化器是 CMA-ES（2026-12-04 起；``--optimizer es`` 切回原来的精英 + 高斯变异）。
两种优化器都从内置本能出发。猫鼠共进化在 ``snake3d.coevolve``（两边都学：猫 2026-12-04 起同样默认
CMA-ES + 巡游搜索，鼠仍是精英 + 高斯变异）。
本模块里的种群算子、基因存取、速度参数处理两边共用。

用法（项目根目录）：
    .venv\\Scripts\\python.exe -m snake3d.evolve                     # 默认 30 代 CMA-ES，约 7 分钟
    .venv\\Scripts\\python.exe -m snake3d.evolve --memory --search-reward visibility   # 带记忆 + 搜索项
    .venv\\Scripts\\python.exe -m snake3d.evolve --generations 3 --cma-lambda 8 --workers 4   # 冒烟

默认做**速度域随机化**：每局开始时猫速在 1.4–1.8、鼠速在 0.5–0.7 米/秒里各抽一个，
让策略学会「对速度不敏感」，而不是背死某一组速度（需求 R2）。演示和评测默认仍用
固定速度（猫 1.8、鼠 0.7），这样不同策略的胜率才能互相对比。

训练结束后对归档候选做两阶段重评选冠军（``--no-reeval`` 关闭）：训练内每候选只跑
几局，按训练内评估的最高代直接选会选中「运气好」的一代（赢家诅咒）。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import tempfile

import numpy as np

from snake3d.config import CatMouseConfig, observation_dim, stage_overrides
from snake3d.env import CatMouseEnv
from snake3d.model import MAPS
from snake3d.nav import NavMap, PathFollower


_WORKER_ENV: CatMouseEnv | None = None
_SEARCH_MODE = "none"
_SEARCH_WEIGHT = 0.0
FEATURE_VERSION = "bearing_v1"
# 带记忆的基因：特征向量末尾再追加漏积分器状态（见 CatPolicy）。
MEMORY_FEATURE_VERSION = "bearing_v1_mem"
# 记忆的来源：特征向量末尾 4 个 = 可见标志 + 鼠的横向/纵向方位 + 距离。
# 对它们做两个时间尺度的低通：s ← (1−α)·s + α·x，α = dt/τ。τ ≈ 2 s 和 5 s
# （追捕阶段总共 14.4 s：前者管「跟丢后接着追」，后者管「这片刚搜过」）。
MEMORY_SOURCES = (-4, -3, -2, -1)
MEMORY_ALPHAS = (0.05, 0.02)
# 第 9 个记忆是「多久没看见鼠了」：对 (1 − 可见标志) 做 τ ≈ 4 s 的低通，看见时输入 0、
# 状态衰减。它给线性策略一个计时器：转了一会儿还没看见就该往外走（2026-12-04 的巡游
# 基线：原地转 54.7%，转一圈再沿轴扫 58.3%，差别就在「什么时候停止原地转」）。
TIMER_ALPHA = 0.025
MEMORY_DIM = len(MEMORY_SOURCES) * len(MEMORY_ALPHAS) + 1
# 巡游搜索（2026-12-04，手写巡游基线里唯一明显超过本能的一族：300 局 64.7%–69.7%，
# 本能 47%–54%）：看不见鼠时，先在原地转 PATROL_SPIN_TURNS 圈（120° 视野 × 8 m 视距
# 一圈扫完场心 8 m 半径的圆，约 3.5 s），再以等舵 PATROL_TURN 全速绕大圈（角速度
# 0.72 rad/s，1.8 m/s 档半径 2.5 m），前方净空不足 PATROL_AVOID_FRONT 时朝净空大的一侧让路。
# 看见鼠后交给基因。基因学不出这个形状（线性策略没有「累计转角」这个量），所以做成
# 策略对象的一个选项；训练时 --search patrol，基因只负责看见后的追击。
# 巡游 = 默认搜索计划 DEFAULT_SEARCH_PLAN（下面的「搜索计划」注释）。
PATROL_TURN = 0.40
PATROL_SPIN_TURNS = 1.0
PATROL_AVOID_FRONT = 1.2
# 搜索计划（2026-12-04）：巡游脚本改写成「动作序列」，看不见鼠时按序列执行，看见后交给基因。
#   spin θ     原地转 θ 弧度（正 = 左转），按累计转角判定；视场 120° 所以差 0.2 rad 就算转完
#   nav x y    栅格 A* 规划后沿路点走到 (x, y) 0.5 m 内（snake3d.nav）
#   steer c    等舵 c 全速，前方净空不足时让路；序列走完后一直保持最后一段。
#              steer auto = 等舵随速度缩放（0.4 × 实际速度 / 1.8），绕圈半径不随速度档变
#              （固定 0.4 在 1.4 m/s 档半径从 2.5 m 缩到 1.9 m，撞圆柱：300 局碰撞 22 次/局，
#              auto 1.5 次/局、胜率 61.3% → 69.0%）
#   hold T     保持上一动作 T 秒
#   条件段（2026-12-04 第 44 节）：用猫自己「见没见过鼠」这一个信息分支
#   navif x y  条件块从这里开始到计划末尾，只在追捕阶段从未见过鼠时执行；
#              见过鼠（哪怕后来追丢）就整块跳过，直接落到计划最后一段（巡游）。
#              用法：spin 6.283; navif 0 -5; spin 6.283; steer auto —— 场心转一圈什么都没看见，
#              说明鼠不在场心 8 m 内，再去下半场扫；场心转一圈就看见的局和默认计划完全一样。
#   navlast    去鼠最后一次被看见的位置（追丢后的「回原地找」）；没见过鼠就跳过。
# 默认计划 = 原来的巡游（原地转一圈 → 等舵全速；auto 让等舵在 1.8 m/s 档就是 0.4）。
# --search-plan 换计划，计划随基因存进 npz（旧 npz 没有该字段 = 默认计划）。
DEFAULT_SEARCH_PLAN = "spin 6.283; steer auto"
SPIN_TOLERANCE = 0.2
STEER_MIN, STEER_MAX = 0.2, 0.6  # auto 等舵的限幅
_PATROL = False
_SEARCH_PLAN: str | None = None  # worker 里的搜索计划（None = 默认计划）
_MOUSE = None  # 训练对手：学习型鼠（--mouse-genome），None = 脚本鼠
_INSTINCT_MUTATION_STD = 0.05
# 训练默认的速度采样区间（米/秒）。上界就是配置里的速度上限（猫 1.8、鼠 0.7）：
# CatMouseConfig 要求区间落在上限以内，并且猫的下界高于鼠的上界（每局猫都比鼠快）。
DEFAULT_CAT_SPEED_RANGE = (1.4, 1.8)
DEFAULT_MOUSE_SPEED_RANGE = (0.5, 0.7)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="full", choices=("stage0", "full"))
    parser.add_argument("--prey-type", choices=("apple", "mouse"), default="mouse")
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--elite", type=int, default=8)
    parser.add_argument("--episodes-per-genome", type=int, default=8,
                        help="每个候选跑多少局算训练适应度。局数太少分不出好坏："
                             "8 局时单个候选的抓到率标准误约 ±17 个百分点")
    parser.add_argument("--workers", type=int, default=8)
    # 回合长度（步，0.1 s/步）。回合制下一局最多这么长：抓到即胜，到时未抓即负。
    parser.add_argument("--max-episode-steps", type=int, default=240)
    parser.add_argument("--mutation-std", type=float, default=0.15)
    parser.add_argument("--random-immigrants", type=int, default=8)
    parser.add_argument("--instinct-fraction", type=float, default=0.25)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--collect-episodes", type=int, default=20)
    # 前几名多局重评（压「入选代赢家诅咒」）：每代按训练适应度归档前几名，训练结束后
    # 对归档候选两阶段重评，按重评结果选冠军；旧规则（训练内 10 局评估的最优代）
    # 选出的「朴素冠军」另存一份做对照。
    parser.add_argument("--archive-top", type=int, default=2,
                        help="每代按训练适应度归档前几名，供训练结束后重评")
    parser.add_argument("--reeval-episodes", type=int, default=20,
                        help="重评第一阶段：每个归档候选跑多少局")
    parser.add_argument("--reeval-finalists", type=int, default=8,
                        help="第一阶段胜率前几名进入第二阶段")
    parser.add_argument("--reeval-final-episodes", type=int, default=100,
                        help="重评第二阶段：每个入围者跑多少局")
    parser.add_argument("--no-reeval", action="store_true",
                        help="关闭重评，按旧规则只用训练内评估局选冠军")
    # 让猫学会搜索的两个开关（2026-12-04 起的实验，见 history/猫抓老鼠-阶段2调研.md）：
    parser.add_argument("--memory", action="store_true",
                        help="带记忆的线性策略：特征后追加 9 维状态（可见标志 + 鼠方位 + 距离"
                             "的两组漏积分器 τ≈2 s / 5 s，加一个「多久没看见」计时器 τ≈4 s）")
    parser.add_argument("--search-reward", choices=("none", "visibility", "coverage"),
                        default="none",
                        help="训练适应度里的搜索项（环境奖励仍是 ±1）：visibility = 追捕阶段"
                             "看得见鼠的步数占比；coverage = 新走过的 1 m 格子占比")
    parser.add_argument("--search-weight", type=float, default=10.0,
                        help="搜索项的满分（全程可见 / 走遍全场时的加分）；抓到一局是 20 分")
    parser.add_argument("--search", choices=("patrol", "gene"), default="patrol",
                        help="看不见鼠时怎么搜：patrol = 巡游搜索脚本（原地转一圈后绕大圈，"
                             "带让路），基因只管看见后的追击，2026-12-04 起默认；"
                             "gene = 完全由基因决定（线性基因在 300 局里最多 58%）")
    parser.add_argument("--search-plan", default=None,
                        help="巡游搜索的动作序列（--search patrol 时生效），语法见 DEFAULT_SEARCH_PLAN："
                             "\"spin 6.283; steer auto\"（默认，场心转一圈再绕大圈，等舵随速度缩放）、"
                             "\"spin 6.283; nav 0 -5; spin 6.283; steer 0.4\"（场心转一圈后走到下半场再转一圈）；"
                             "计划随基因存进 npz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mouse-genome", type=Path, default=None,
                        help="可选：训练对手换成学习型鼠（共进化训练出的 mouse_best_genome.npz）；"
                             "默认对脚本鼠训练。只对 --prey-type mouse 有意义")
    parser.add_argument("--optimizer", choices=("es", "cma"), default="cma",
                        help="es = 精英 + 高斯变异（原算法，population/elite/mutation-std/"
                             "random-immigrants/instinct-fraction 只对它有效）；"
                             "cma = CMA-ES（步长自适应、协方差自适应），2026-12-04 起默认")
    parser.add_argument("--cma-lambda", type=int, default=24, help="CMA-ES 每代的候选数")
    parser.add_argument("--cma-sigma", type=float, default=0.1,
                        help="CMA-ES 初始步长（权重坐标）。0.2 太大（4 代内均值掉到 −1.5）；"
                             "0.03 偏小；100 代实测 0.1 > 0.03（58.3% vs 54.7%，300 局）")
    parser.add_argument("--save-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--progress-shaping", type=float, default=0.0)
    # 速度可调 + 域随机化（R2）：每局在区间内采样，逼策略泛化到不同速度。
    parser.add_argument("--map", default="catmouse_v1", choices=sorted(MAPS))
    parser.add_argument("--cat-speed", type=float, default=None,
                        help="猫的速度上限（米/秒）；默认用配置里的 1.8")
    parser.add_argument("--cat-speed-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"),
                        help=f"猫速的每局采样区间（上界不超过猫的速度上限）；"
                             f"默认 {DEFAULT_CAT_SPEED_RANGE[0]}–{DEFAULT_CAT_SPEED_RANGE[1]}")
    parser.add_argument("--mouse-speed-range", type=float, nargs=2, default=None,
                        metavar=("LOW", "HIGH"),
                        help=f"老鼠逃跑速度的每局采样区间；"
                             f"默认 {DEFAULT_MOUSE_SPEED_RANGE[0]}–{DEFAULT_MOUSE_SPEED_RANGE[1]}")
    parser.add_argument("--fixed-speed", action="store_true",
                        help="关闭速度随机化：每局都用固定的猫 1.8 / 鼠 0.7 米/秒")
    return parser


def resolve_speed_ranges(args: argparse.Namespace) -> None:
    """训练入口用：没显式指定速度时，默认打开速度域随机化（就地改写 args）。

    - ``--fixed-speed``：固定速度；
    - 只给了 ``--cat-speed``、没给 ``--cat-speed-range``：按这个固定速度训练
      （用户点名了一个速度，就不该再被随机掉）；
    - 其余情况：没给的区间补成默认区间。
    """
    fixed = getattr(args, "fixed_speed", False) or (
        getattr(args, "cat_speed", None) is not None
        and getattr(args, "cat_speed_range", None) is None
    )
    if fixed:
        args.cat_speed_range = None
        args.mouse_speed_range = None
        return
    if getattr(args, "cat_speed_range", None) is None:
        args.cat_speed_range = DEFAULT_CAT_SPEED_RANGE
    if getattr(args, "mouse_speed_range", None) is None:
        args.mouse_speed_range = DEFAULT_MOUSE_SPEED_RANGE


def config_kwargs(args: argparse.Namespace) -> dict[str, object]:
    """把命令行里的速度/地图参数整理成 CatMouseConfig 的关键字参数。"""
    extra: dict[str, object] = {"map_name": args.map}
    if getattr(args, "cat_speed", None) is not None:
        extra["max_speed"] = float(args.cat_speed)
    if getattr(args, "cat_speed_range", None):
        extra["cat_speed_range"] = tuple(float(value) for value in args.cat_speed_range)
    if getattr(args, "mouse_speed_range", None):
        extra["mouse_speed_range"] = tuple(
            float(value) for value in args.mouse_speed_range
        )
    return extra


def rule_summary(config: CatMouseConfig) -> dict[str, object]:
    """把影响成绩可比性的规则参数记进报告，避免拿不同口径的数字互相对比。"""
    return {
        "map": config.map_name,
        "episode_steps": config.max_episode_steps,
        "prep_steps": int(round(config.max_episode_steps * config.prep_fraction)),
        "fov_deg": config.fov_deg,
        "view_range": config.view_range,
        "mouse_fov_deg": config.mouse_fov_deg,
        "mouse_view_range": config.mouse_view_range,
        "mouse_threat_memory": config.mouse_threat_memory,
        "mouse_alert_distance": config.mouse_alert_distance,
        "mouse_flee_speed": config.mouse_flee_speed,
        "cat_speed": config.max_speed,
        "cat_speed_range": config.cat_speed_range,
        "mouse_speed_range": config.mouse_speed_range,
        "prey_radius": config.prey_radius,
        "capture_distance": config.capture_distance,
        "nest_shape": config.nest_shape,
        "nest_max_stay": config.nest_max_stay,
        "nest_min_outside": config.nest_min_outside,
        "observation_dim": observation_dim(config),
    }


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.search == "patrol" and args.search_plan:
        try:
            parse_search_plan(args.search_plan)
        except ValueError as exc:
            parser.error(f"--search-plan: {exc}")
    if args.search == "gene" and args.search_plan:
        parser.error("--search-plan only applies to --search patrol")
    if args.optimizer == "es":
        if args.population < 4:
            parser.error("--population must be at least 4")
        if args.elite < 1 or args.elite >= args.population:
            parser.error("--elite must be at least 1 and smaller than --population")
        if not math.isfinite(args.mutation_std) or args.mutation_std < 0.0:
            parser.error("--mutation-std must be a finite non-negative number")
        if args.random_immigrants < 0:
            parser.error("--random-immigrants must be non-negative")
        if (
            not math.isfinite(args.instinct_fraction)
            or args.instinct_fraction < 0.0
            or args.instinct_fraction > 1.0
        ):
            parser.error("--instinct-fraction must be between 0 and 1")
    if args.generations < 1:
        parser.error("--generations must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.max_episode_steps < 1:
        parser.error("--max-episode-steps must be at least 1")
    for name in ("episodes_per_genome", "eval_episodes", "collect_episodes",
                 "archive_top", "reeval_episodes", "reeval_finalists",
                 "reeval_final_episodes"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if not math.isfinite(args.search_weight) or args.search_weight < 0.0:
        parser.error("--search-weight must be a finite non-negative number")
    if args.cma_lambda < 4:
        parser.error("--cma-lambda must be at least 4")
    if not math.isfinite(args.cma_sigma) or args.cma_sigma <= 0.0:
        parser.error("--cma-sigma must be a finite positive number")


def _prey_delta(observation: np.ndarray, config: CatMouseConfig) -> np.ndarray:
    prey_index = 6 + 2 * (config.n_segments - 1)
    return (observation[prey_index : prey_index + 2] - 0.5) * (
        4.0 * config.arena_half_size
    )


def _prey_distance(observation: np.ndarray, config: CatMouseConfig) -> float:
    return float(np.linalg.norm(_prey_delta(observation, config)))


def _policy_features(observation: np.ndarray, config: CatMouseConfig) -> np.ndarray:
    observation = np.asarray(observation, dtype=np.float64)
    dx, dy = _prey_delta(observation, config)
    sin_yaw = 2.0 * float(observation[2]) - 1.0
    cos_yaw = 2.0 * float(observation[3]) - 1.0
    forward = cos_yaw * dx + sin_yaw * dy
    lateral = cos_yaw * dy - sin_yaw * dx
    distance = math.hypot(float(dx), float(dy))
    denominator = distance + 1e-8
    bearing = np.asarray(
        [
            lateral / denominator,
            forward / denominator,
            distance / (2.0 * config.arena_half_size),
        ],
        dtype=np.float64,
    )
    return np.concatenate((observation, bearing))


def _policy_action(
    weights: np.ndarray,
    bias: np.ndarray,
    observation: np.ndarray,
    config: CatMouseConfig,
) -> np.ndarray:
    """无记忆的线性策略（基因只有 weights/bias，特征 = 观测 + 3 个方位特征）。

    带记忆的基因特征更多，必须用 ``CatPolicy``（它每局 reset）；这里对不上就报错，
    免得记忆特征被悄悄当成 0 来用。
    """
    expected = observation_dim(config) + 3
    if weights.shape[1] != expected:
        raise ValueError(
            f"stateless policy needs {expected} features, genome has {weights.shape[1]}; use CatPolicy"
        )
    raw = weights @ _policy_features(observation, config) + bias
    speed = 1.0 / (1.0 + np.exp(-np.clip(raw[1], -60.0, 60.0)))
    return np.asarray([np.tanh(raw[0]), speed], dtype=np.float32)


def parse_search_plan(text: str) -> list[tuple[float, ...]]:
    """把搜索计划文本解析成动作序列；语法见 DEFAULT_SEARCH_PLAN。"""
    actions: list[tuple[float, ...]] = []
    for token in text.split(";"):
        parts = token.split()
        if not parts:
            continue
        kind = parts[0]
        if kind == "steer" and parts[1:] == ["auto"]:
            actions.append(("steer", math.nan))
            continue
        values = tuple(float(value) for value in parts[1:])
        expected = {"spin": 1, "nav": 2, "navif": 2, "navlast": 0, "steer": 1, "hold": 1,
                    "prep": 0}.get(kind)
        if expected is None or len(values) != expected:
            raise ValueError(f"bad search plan step {token!r} in {text!r}")
        actions.append((kind, *values))  # type: ignore[arg-type]
    if not actions:
        raise ValueError("search plan is empty")
    return actions


class SearchPlan:
    """看不见鼠时的动作序列执行器：``act(obs)`` 出动作，每局开始时 ``reset()``。

    看见鼠的那一刻由 ``CatPolicy`` 切到基因；追丢后回到序列时位置已被追击带偏，
    ``nav`` 段会从当前位置重新规划。
    """

    def __init__(self, text: str, config: CatMouseConfig) -> None:
        self.text = text
        self.actions = parse_search_plan(text)
        # 条件块：从 navif 到计划末尾，只在追捕阶段从未见过鼠时执行
        self.block_start = next(
            (i for i, step in enumerate(self.actions) if step[0] == "navif"), None
        )
        self.config = config
        limit = config.max_episode_steps
        self.prep_steps = int(round(limit * config.prep_fraction)) if limit > 0 else 0
        # ``prep`` 标记（2026-12-05）：准备阶段的目击也记下位置（`last_seen`），
        # 但**不算**「见过鼠」——条件块该搜还是要搜。准备阶段猫被冻结、只按计划自转，
        # 这 5.76 s 里扫到的鼠是「开场最后一次位置」，对 `navlast` 有用；若把它当成
        # 「已经见过、不用搜了」，实测反而害了下半场的鼠（见 CHANGES 第 46 节）。
        self.count_prep = any(step[0] == "prep" for step in self.actions)
        self._nav: NavMap | None = None
        self.follower: PathFollower | None = None
        self.reset()

    def reset(self) -> None:
        self.index = 0
        self.prev_yaw: float | None = None
        self.phase_turn = 0.0
        self.last_turn = PATROL_TURN
        self.last_speed = 1.0
        self.hold_steps = 0
        self.spin_started = False
        self.nav_active = False
        self.nav_target: tuple[float, float] | None = None
        self.visible_last = False
        self.replans = 0
        # 「见没见过鼠」：clock 由 CatPolicy 每步 +1（含准备阶段），seen_hunt / last_seen 只记追捕阶段
        self.clock = 0
        self.seen_hunt = False
        self.last_seen: tuple[float, float] | None = None
        if self.follower is not None:
            self.follower.waypoints = []
            self.follower.index = 0

    @staticmethod
    def _wrap(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def _nav_map(self) -> NavMap:
        if self._nav is None:
            self._nav = NavMap.from_config(self.config)
            self.follower = PathFollower(self._nav)
        return self._nav

    def _nav_plan(self, x: float, y: float, target: tuple[float, float]) -> None:
        assert self.follower is not None
        self.nav_target = (float(target[0]), float(target[1]))
        self.follower.plan((x, y), self.nav_target)
        self.nav_active = True
        self.replans += 1

    def _yield(self, front: float, left: float, right: float) -> np.ndarray | None:
        """前方净空不足时朝净空大的一侧让路（与原巡游相同）。"""
        if front < PATROL_AVOID_FRONT:
            return np.asarray([1.0 if left >= right else -1.0, 0.6], dtype=np.float32)
        return None

    def _cruise(self, observation: np.ndarray, front: float, left: float, right: float) -> np.ndarray:
        """序列走完（或 hold 中）的默认动作：等舵全速；auto 等舵按当前速度缩放，半径保持 2.5 m。"""
        turn = self.last_turn
        if math.isnan(turn):
            speed = math.hypot(float(observation[4]) - 0.5, float(observation[5]) - 0.5)
            turn = float(np.clip(PATROL_TURN * 2.0 * speed, STEER_MIN, STEER_MAX))
        yield_action = self._yield(front, left, right)
        if yield_action is not None:
            return yield_action
        return np.asarray([turn, self.last_speed], dtype=np.float32)

    def act(self, observation: np.ndarray) -> np.ndarray:
        x = (float(observation[0]) - 0.5) * 2.0 * self.config.arena_half_size
        y = (float(observation[1]) - 0.5) * 2.0 * self.config.arena_half_size
        yaw = math.atan2(2.0 * float(observation[2]) - 1.0, 2.0 * float(observation[3]) - 1.0)
        front = 4.0 * min(float(observation[12]), float(observation[13]))
        left = 4.0 * min(float(observation[14]), float(observation[15]))
        right = 4.0 * min(float(observation[16]), float(observation[17]))
        if self.prev_yaw is not None:
            self.phase_turn += abs(self._wrap(yaw - self.prev_yaw))
        self.prev_yaw = yaw
        if self.visible_last:
            # 追丢回到搜索：导航中的路要从当前位置重算
            self.visible_last = False
            if self.nav_active and self.follower is not None and self.nav_target is not None:
                self._nav_plan(x, y, self.nav_target)
        while self.index < len(self.actions):
            step = self.actions[self.index]
            kind = step[0]
            if self.block_start is not None and self.index >= self.block_start and self.seen_hunt:
                # 见过鼠了（哪怕后来追丢）：条件块里剩下的段都不走，直接落到最后一段（巡游）
                self.nav_active = False
                self.spin_started = False
                self.index = len(self.actions) - 1
                step = self.actions[self.index]
                kind = step[0]
            if kind == "spin":
                target = float(step[1])
                if not self.spin_started:
                    self.phase_turn = 0.0  # 不把前面导航期间累加的转角算进来
                    self.spin_started = True
                if self.phase_turn < abs(target) - SPIN_TOLERANCE:
                    return np.asarray([1.0 if target >= 0.0 else -1.0, 0.0], dtype=np.float32)
                self.spin_started = False
                self.index += 1
                continue
            if kind in ("nav", "navif", "navlast"):
                if not self.nav_active:
                    if kind == "navlast":
                        if self.last_seen is None:
                            self.index += 1
                            continue
                        self._nav_map()
                        self._nav_plan(x, y, self.last_seen)
                    else:
                        self._nav_map()
                        self._nav_plan(x, y, (float(step[1]), float(step[2])))
                assert self.follower is not None and self.nav_target is not None
                if (math.hypot(self.nav_target[0] - x, self.nav_target[1] - y) <= 0.5
                        or not self.follower.active):
                    self.nav_active = False
                    self.index += 1
                    continue
                if self.follower.stall_steps > 25:
                    self._nav_plan(x, y, self.nav_target)
                    if not self.follower.active:
                        self.nav_active = False
                        self.index += 1
                        continue
                turn, speed, arrived = self.follower.step(x, y, yaw)
                if arrived:
                    self.nav_active = False
                    self.index += 1
                    continue
                if speed > 0.0 and front < 0.9:
                    return np.asarray([1.0 if left >= right else -1.0, 0.6], dtype=np.float32)
                return np.asarray([turn, speed], dtype=np.float32)
            if kind == "steer":
                self.last_turn, self.last_speed = float(step[1]), 1.0
                self.index += 1
                break
            if kind == "prep":
                # 只是标记（让准备阶段的目击算数），本身不产生动作
                self.index += 1
                continue
            if kind == "hold":
                if self.hold_steps < int(round(float(step[1]) / self.config.dt)):
                    self.hold_steps += 1
                    return self._cruise(observation, front, left, right)
                self.hold_steps = 0
                self.index += 1
                continue
            raise ValueError(kind)
        return self._cruise(observation, front, left, right)


class CatPolicy:
    """猫的策略对象：``act(obs)`` 出动作，每局开始时 ``reset()``。

    两种基因共用一个类：
      线性    weights 形状 (2, 观测维 + 3)，无状态；
      带记忆  weights 形状 (2, 观测维 + 3 + 9)，多出的 9 列作用在漏积分器状态上
              （可见标志 + 鼠方位 + 距离，各做 τ≈2 s / 5 s 两个时间尺度的低通，
              加一个「多久没看见」计时器）。
    记忆特征让「看不见鼠时鼠方位为 0」变成「方位按时间常数衰减」：把线性策略里
    对实时方位的权重原样搬到记忆列上，就是「跟丢后继续朝最后看见的方向追一会儿」。
    状态每局从 0 开始，所以同一局里的历史只影响这一局。
    ``patrol`` = 看不见鼠时按 ``plan``（默认 DEFAULT_SEARCH_PLAN）搜索，看见后用基因。
    """

    def __init__(
        self,
        weights: np.ndarray,
        bias: np.ndarray,
        config: CatMouseConfig,
        patrol: bool = False,
        plan: str | None = None,
    ) -> None:
        base = observation_dim(config) + 3
        memory = int(weights.shape[1]) - base
        if memory not in (0, MEMORY_DIM):
            raise ValueError(
                f"genome has {weights.shape[1]} features; expected {base} (linear) "
                f"or {base + MEMORY_DIM} (with memory)"
            )
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = np.asarray(bias, dtype=np.float64)
        self.config = config
        self.memory_dim = memory
        self.state = np.zeros(memory, dtype=np.float64)
        self.patrol = bool(patrol)
        # 计划循环（2026-12-05）：``plan`` 里用 ``||`` 分隔多套计划时，每局 reset 换下一套，
        # 用于「按局混合」的稳健策略（单套计划对某类对手必胜、对另一类必败，交替能把
        # 最差情况从 33.7% 抬到 64.3%，见 CHANGES 第 46 节）。不用随机源，评测可复现。
        self.plan_texts = (
            [part.strip() for part in plan.split("||") if part.strip()] if plan else []
        )
        self.plan_cycle = len(self.plan_texts) > 1
        self._game_index = 0
        self.search = (
            SearchPlan(self.plan_texts[0] if self.plan_cycle
                       else (plan or DEFAULT_SEARCH_PLAN), config) if patrol else None
        )

    def reset(self) -> None:
        self.state[:] = 0.0
        if self.search is not None:
            if self.plan_cycle:
                # 每局换下一套计划：300 局正好各 150 局（按局交替，不用随机源）
                self._game_index += 1
                text = self.plan_texts[self._game_index % len(self.plan_texts)]
                if text != self.search.text:
                    self.search = SearchPlan(text, self.config)
            self.search.reset()

    def act(self, observation: np.ndarray) -> np.ndarray:
        if self.search is not None:
            search = self.search
            search.clock += 1
            if float(observation[18]) < 0.5:
                return search.act(observation)
            search.visible_last = True
            # clock 在 env.step 之前 +1，所以手里的观测来自第 clock-1 步；环境判定
            # 「第 s 步还在准备阶段」是 s <= prep_steps，这里等价于 clock > prep_steps + 1
            # （计划里带 ``prep`` 标记时，准备阶段的目击也记下位置，但不算「见过鼠」）
            in_hunt = search.clock > search.prep_steps + 1
            if in_hunt or search.count_prep:
                # 鼠的绝对位置由观测反算
                # （头位置尺度 = 场半径，鼠位移尺度 = 2 × 场半径）
                arena = search.config.arena_half_size
                search.last_seen = (
                    (float(observation[0]) - 0.5) * 2.0 * arena
                    + (float(observation[6]) - 0.5) * 4.0 * arena,
                    (float(observation[1]) - 0.5) * 2.0 * arena
                    + (float(observation[7]) - 0.5) * 4.0 * arena,
                )
                if in_hunt:
                    # 只把追捕阶段的目击算作「见过鼠」：条件块 navif 靠这个决定搜不搜
                    search.seen_hunt = True
        features = _policy_features(observation, self.config)
        if self.memory_dim:
            sources = features[list(MEMORY_SOURCES)]
            width = len(MEMORY_SOURCES)
            for block, alpha in enumerate(MEMORY_ALPHAS):
                section = slice(block * width, (block + 1) * width)
                self.state[section] = (1.0 - alpha) * self.state[section] + alpha * sources
            # 计时器：没看见鼠时输入 1，看见时输入 0；状态从 0 起往上爬
            timer = self.state[-1]
            self.state[-1] = (1.0 - TIMER_ALPHA) * timer + TIMER_ALPHA * (1.0 - sources[0])
            features = np.concatenate((features, self.state))
        raw = self.weights @ features + self.bias
        speed = 1.0 / (1.0 + np.exp(-np.clip(raw[1], -60.0, 60.0)))
        return np.asarray([np.tanh(raw[0]), speed], dtype=np.float32)


def _run_episode(
    env: CatMouseEnv,
    weights: np.ndarray,
    bias: np.ndarray,
    seed: int,
    search_mode: str = "none",
    search_weight: float = 0.0,
    patrol: bool = False,
    mouse: object | None = None,
    plan: str | None = None,
) -> tuple[float, int, int, int]:
    """返回 (适应度, 胜负, 首次捕获步数, 碰撞次数)；没抓到时首次捕获记为整局步数。

    适应度用环境的真实距离（info），不用观测里的距离——猫有扇形视角，
    看不见老鼠时观测里的距离是 0。距离从「追捕阶段开始」量到回合结束，
    准备阶段老鼠自己跑开的距离不算在猫头上。

    ``search_mode`` 是只加在训练适应度上的「搜索项」（环境奖励仍是 ±1，不动 R4）：
      visibility  追捕阶段里「看得见鼠」的步数占比——对应 OpenAI 捉迷藏里搜索者
                  每一步都因「看见」得分的设计；
      coverage    追捕阶段猫头新走过的 1 m×1 m 格子数 / 全场格子数——量的是有没有在
                  系统地扫场地，而不是贴着墙来回蹭。
    抓到一局 20 分；搜索项的权重 ``search_weight`` 是「整个追捕阶段全程可见 / 走遍
    全场」时的满分。``patrol`` = 看不见鼠时按 ``plan`` 搜索脚本（None = 默认计划，见 CatPolicy）。
    ``mouse`` 给了就用学习型鼠（``--mouse-genome``，2026-12-04）代替脚本鼠当对手。
    """
    policy = CatPolicy(weights, bias, env.config, patrol=patrol, plan=plan)
    observation, info = env.reset(seed=seed)
    previous_distance = float(info["distance_to_prey"])
    hunt_start_distance = previous_distance
    started = False
    hunt_steps = visible_steps = 0
    cells: set[tuple[int, int]] = set()
    cell = 1.0

    while True:
        action = policy.act(observation)
        observation, _, terminated, truncated, info = env.step(
            action, mouse_action=mouse.act(env) if mouse is not None else None
        )
        if info["phase"] == "hunt":
            hunt_steps += 1
            visible_steps += int(bool(info["prey_visible"]))
            if search_mode == "coverage":
                head = env._head_position()
                cells.add((int(math.floor(head[0] / cell)), int(math.floor(head[1] / cell))))
        if not started and info["phase"] == "hunt":
            started = True
            hunt_start_distance = previous_distance
        previous_distance = float(info["distance_to_prey"])
        if terminated or truncated:
            break

    captures = int(info["captures"])
    steps = int(info["steps"])
    capture_steps = list(info["capture_steps"])
    first_capture = int(capture_steps[0]) if capture_steps else steps
    collisions = int(info["collisions"])
    final_distance = 0.0 if captures else previous_distance
    # 胜负为主，时间 + 碰撞为辅：同样赢，快且不撞墙的个体必须更优。
    fitness = (
        20.0 * captures
        + 0.02 * (hunt_start_distance - final_distance)
        - 0.005 * steps
        - 0.05 * collisions
    )
    if search_weight > 0.0 and hunt_steps > 0:
        if search_mode == "visibility":
            fitness += search_weight * visible_steps / hunt_steps
        elif search_mode == "coverage":
            total_cells = (2.0 * env.config.arena_half_size / cell) ** 2
            fitness += search_weight * len(cells) / total_cells
    if not math.isfinite(fitness):
        raise RuntimeError(f"non-finite fitness for seed {seed}")
    return float(fitness), captures, first_capture, collisions


def _initialize_worker(
    config: CatMouseConfig,
    search_mode: str = "none",
    search_weight: float = 0.0,
    patrol: bool = False,
    mouse_genome: str | None = None,
    search_plan: str | None = None,
) -> None:
    global _WORKER_ENV, _SEARCH_MODE, _SEARCH_WEIGHT, _PATROL, _MOUSE, _SEARCH_PLAN
    _WORKER_ENV = CatMouseEnv(config)
    _SEARCH_MODE = search_mode
    _SEARCH_WEIGHT = search_weight
    _PATROL = patrol
    _SEARCH_PLAN = search_plan
    if mouse_genome:
        # 延迟导入：coevolve 本身从本模块导入，模块级互导会循环
        from snake3d.coevolve import load_mouse_genome

        _MOUSE = load_mouse_genome(mouse_genome)
    else:
        _MOUSE = None


def _evaluate_genome(
    task: tuple[np.ndarray, np.ndarray, list[int]],
) -> list[tuple[float, int, int, int]]:
    if _WORKER_ENV is None:
        raise RuntimeError("worker environment has not been initialized")
    weights, bias, seeds = task
    return [
        _run_episode(
            _WORKER_ENV, weights, bias, seed, _SEARCH_MODE, _SEARCH_WEIGHT, _PATROL, _MOUSE,
            _SEARCH_PLAN,
        )
        for seed in seeds
    ]


def _random_genome(
    rng: np.random.Generator, feature_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    return (
        rng.normal(0.0, 0.5, size=(2, feature_dim)),
        rng.normal(0.0, 0.5, size=2),
    )


def _instinct_genome(
    obs_dim: int, memory: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """解析构造的「追捕本能」：看得见老鼠就转向追 + 全速前进；看不见就满舵转向扫视。

    观测最后一位是「老鼠是否可见」。转向 = tanh(4·横向方位 + 1.5·(1 − 可见))，
    所以看得见时偏置被抵消、纯追击；看不见时持续转向，用扇形视野扫场地。
    回合制规则下（标称速度 1.8 / 0.7、种子 2000–2299）300 局：对脚本鼠胜率 0.42，随机动作 0.01。
    它的上限卡在「找」而不是「追」：另有 200 局探针里约 42% 的局猫从头到尾没看见老鼠，
    这些局必然抓不到——看不见时它只会匀速扫视，不会搜索。数字见 artifacts/pursuit_dashboard.html。

    ``memory=True`` 时基因多出 9 列记忆特征：把对实时方位的权重原样搬到记忆列上，
    等于「跟丢后朝最后看见的方向追一会儿（τ≈2 s / 5 s 各一份）」，扫视偏置随
    「刚才还看得见」的记忆慢慢回来——本能 + 一点惯性，作为种群的起点。第 9 列
    （计时器）的权重留 0：本能的搜索本来就是匀速转圈，不打算教它什么时候停。
    """
    width = len(MEMORY_SOURCES)
    extra = MEMORY_DIM if memory else 0
    weights = np.zeros((2, obs_dim + 3 + extra), dtype=np.float64)
    bias = np.asarray([1.5, 2.0], dtype=np.float64)
    weights[0, obs_dim] = 4.0  # bearing 的横向分量 → 转向
    weights[0, obs_dim - 1] = -1.5  # 可见标志：看得见时关掉扫视偏置
    if memory:
        for block in range(len(MEMORY_ALPHAS)):
            base = obs_dim + 3 + block * width
            weights[0, base] = -1.5  # 可见标志的记忆：衰减得越少，扫视偏置越小
            weights[0, base + 1] = 4.0  # 横向方位的记忆 → 继续朝最后看见的方向追
    return weights, bias


def _initial_population(
    rng: np.random.Generator,
    population_size: int,
    obs_dim: int,
    instinct_fraction: float,
    memory: bool = False,
) -> list[tuple[np.ndarray, np.ndarray]]:
    instinct_count = int(population_size * instinct_fraction)
    base_weights, base_bias = _instinct_genome(obs_dim, memory)
    population: list[tuple[np.ndarray, np.ndarray]] = []
    for index in range(population_size):
        if index < instinct_count:
            population.append(
                (
                    base_weights
                    + rng.normal(0.0, _INSTINCT_MUTATION_STD, base_weights.shape),
                    base_bias
                    + rng.normal(0.0, _INSTINCT_MUTATION_STD, base_bias.shape),
                )
            )
        else:
            population.append(_random_genome(rng, obs_dim + 3 + (MEMORY_DIM if memory else 0)))
    return population


def load_genome(
    path: str | Path, config: CatMouseConfig | None = None
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as genome:
        required = {"weights", "bias", "obs_dim", "n_segments", "feature_version", "feature_dim"}
        missing = sorted(required.difference(genome.files))
        if missing:
            raise ValueError(f"incompatible genome; missing fields: {', '.join(missing)}")
        version = str(genome["feature_version"].item())
        if version not in (FEATURE_VERSION, MEMORY_FEATURE_VERSION):
            raise ValueError("incompatible genome feature version")
        if config is not None and "body_model" in genome.files:
            saved_body_model = str(genome["body_model"].item())
            if saved_body_model != config.body_model:
                raise ValueError(
                    "genome is incompatible with the environment configuration: "
                    f"genome body_model={saved_body_model!r}, "
                    f"expected {config.body_model!r}"
                )
        obs_dim = int(genome["obs_dim"].item())
        feature_dim = int(genome["feature_dim"].item())
        expected_features = obs_dim + 3 + (MEMORY_DIM if version == MEMORY_FEATURE_VERSION else 0)
        if obs_dim < 1 or feature_dim != expected_features:
            raise ValueError("incompatible genome feature dimensions")
        if config is not None and (
            obs_dim != observation_dim(config)
            or int(genome["n_segments"].item()) != config.n_segments
        ):
            raise ValueError(
                "genome is incompatible with the environment configuration: "
                f"genome obs_dim={obs_dim}, expected {observation_dim(config)}. "
                "Genomes saved before 2026-11-24 used the old 32-dim all-seeing "
                "observation and the 0.44 m mouse; re-run "
                "`python -m snake3d.evolve` to regenerate it."
            )
        saved_revision = (
            str(genome["body_revision"].item()) if "body_revision" in genome.files else None
        )
        if config is not None and config.body_model == "cat" and saved_revision != CAT_BODY_REVISION:
            # 没有标签的紧凑猫基因是 2026-11-25 的 cat_r1 产物（转向增益 2、原点在身体
            # 中心），物理对不上，不能再用。
            raise ValueError(
                "genome was trained on a different body physics "
                f"(body_revision={saved_revision!r}, expected {CAT_BODY_REVISION!r}); "
                "re-run `python -m snake3d.evolve`"
            )
        weights = np.array(genome["weights"], dtype=np.float64, copy=True)
        bias = np.array(genome["bias"], dtype=np.float64, copy=True)
    if weights.shape != (2, feature_dim) or bias.shape != (2,):
        raise ValueError(
            "incompatible genome parameter shapes: expected 2 actions "
            "[turn, speed]. Old genomes carry a third 'rest' action; regenerate "
            "with `python -m snake3d.evolve`."
        )
    if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(bias)):
        raise ValueError("genome parameters must be finite")
    return weights, bias


def genome_uses_patrol(path: str | Path) -> bool:
    """基因文件是不是「看不见鼠时用巡游搜索」训出来的（没有 search 字段的旧基因 = 否）。"""
    with np.load(path, allow_pickle=False) as genome:
        if "search" not in genome.files:
            return False
        return str(genome["search"].item()) == "patrol"


def genome_search_plan(path: str | Path) -> str | None:
    """基因文件里记录的搜索计划（没有 search_plan 字段 = 训练时用默认计划，返回 None）。"""
    with np.load(path, allow_pickle=False) as genome:
        if "search_plan" not in genome.files:
            return None
        value = genome["search_plan"]
    text = str(value) if getattr(value, "shape", ()) == () else ""
    return text or None


def load_genome_policy(path: str | Path, config: CatMouseConfig) -> CatPolicy:
    """按基因文件里的 search / search_plan 字段装好策略对象：演示、评测加载训练产物都用这个。"""
    weights, bias = load_genome(path, config)
    return CatPolicy(
        weights, bias, config, patrol=genome_uses_patrol(path), plan=genome_search_plan(path)
    )


DEFAULT_RUN_DIR = Path("artifacts/evolution_catmodel_v2")
LEGACY_RUN_DIR = Path("artifacts/evolution_catmouse")
COEVOLUTION_RUN_DIR = Path("artifacts/coevolution_catmodel_v2")
LEGACY_COEVOLUTION_RUN_DIR = Path("artifacts/coevolution_catmouse")
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 基因文件里的「身体物理版本」：环境里猫的动力学变了，旧基因就不该再被当成
# 「训练好的猫」加载。与规则参数（速度、视野、回合长度）分开记，因为那些已经由
# 配置校验覆盖，而下面这些是写死在 MJCF 里的物理量：
#   chain_r1  链式（8 节 × 0.42 m），2026-11-22 起未变；
#   cat_r2    紧凑猫，2026-12-04 起：惯性按胶囊几何算、转向增益 20、
#             捕获/视野/雷达原点在猫头（根节点前移半个身长）。
# 没有这个字段的紧凑猫基因来自 2026-11-25 的 cat_r1（转向增益 2、原点在身体中心，
# 顶墙转不开，300 局胜率 17.7%），对不上就拒绝加载。
CHAIN_BODY_REVISION = "chain_r1"
CAT_BODY_REVISION = "cat_r2"


def body_revision(config: CatMouseConfig) -> str:
    """当前配置对应的身体物理版本号（写进基因、加载时校验）。"""
    return CAT_BODY_REVISION if config.body_model == "cat" else CHAIN_BODY_REVISION


def default_genome_candidates(mouse: str = "script") -> list[tuple[Path, Path]]:
    """演示与评测默认加载的猫基因（连同同目录的训练曲线），按优先级排列。

    排序看对手是谁（实测见看板）：对手是脚本鼠时，只训猫的进化更强——
    它就是对着脚本鼠练出来的，共进化猫对脚本鼠并不比内置本能强；
    对手是学习型鼠时，共进化猫排在前面（它是在「学习型鼠 + 脚本鼠」的对手池里练出来的）。
    路径按项目根解析（绝对路径），所以从哪个目录启动演示都能找到。
    2026-11-25 的 evolution_catmodel_v1（转向增益 2 的旧物理）不在候选里：身体对不上。
    """
    coevolution = (
        _PROJECT_ROOT / COEVOLUTION_RUN_DIR / "cat_best_genome.npz",
        _PROJECT_ROOT / COEVOLUTION_RUN_DIR / "coevolution_metrics.json",
    )
    legacy_coevolution = (
        _PROJECT_ROOT / LEGACY_COEVOLUTION_RUN_DIR / "cat_best_genome.npz",
        _PROJECT_ROOT / LEGACY_COEVOLUTION_RUN_DIR / "coevolution_metrics.json",
    )
    evolution = (
        _PROJECT_ROOT / DEFAULT_RUN_DIR / "best_genome.npz",
        _PROJECT_ROOT / DEFAULT_RUN_DIR / "evolution_metrics.json",
    )
    legacy_evolution = (
        _PROJECT_ROOT / LEGACY_RUN_DIR / "best_genome.npz",
        _PROJECT_ROOT / LEGACY_RUN_DIR / "evolution_metrics.json",
    )
    if mouse == "learned":
        return [coevolution, legacy_coevolution, evolution, legacy_evolution]
    return [evolution, legacy_evolution, coevolution, legacy_coevolution]


def resolve_default_genome(mouse: str = "script") -> tuple[Path, Path] | None:
    """第一个存在的 (猫基因, 训练曲线)；都没有时返回 None（调用方回退到本能）。"""
    for genome, metrics in default_genome_candidates(mouse):
        if genome.is_file():
            return genome, metrics
    return None


def default_mouse_genome() -> Path | None:
    """共进化训练出来的鼠基因；没训练过时返回 None（用脚本鼠）。"""
    path = _PROJECT_ROOT / COEVOLUTION_RUN_DIR / "mouse_best_genome.npz"
    return path if path.is_file() else None


def _next_population(
    rng: np.random.Generator,
    population: list[tuple[np.ndarray, np.ndarray]],
    fitness: np.ndarray,
    elite_count: int,
    mutation_std: float,
    random_immigrants: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    elite_indices = np.argsort(-fitness, kind="stable")[:elite_count]
    elites = [
        (population[index][0].copy(), population[index][1].copy())
        for index in elite_indices
    ]
    next_population = list(elites)
    remaining = len(population) - elite_count
    immigrant_count = min(random_immigrants, remaining)
    mutant_count = remaining - immigrant_count

    for _ in range(mutant_count):
        parent_weights, parent_bias = elites[int(rng.integers(len(elites)))]
        next_population.append(
            (
                parent_weights + rng.normal(0.0, mutation_std, parent_weights.shape),
                parent_bias + rng.normal(0.0, mutation_std, parent_bias.shape),
            )
        )

    feature_dim = population[0][0].shape[1]
    for _ in range(immigrant_count):
        next_population.append(_random_genome(rng, feature_dim))
    return next_population


class CMAES:
    """CMA-ES（Hansen 的 (μ/μ_w, λ) 版本，含步长自适应与协方差更新）。

    为什么需要它：原来的「精英 + 高斯变异」用固定标准差 0.15 扰动全部权重，而每局
    胜负是伯努利的——4 局平均后适应度几乎是台阶状的，排序基本靠运气，30 代下来
    种群只是在手写本能附近随机游走（2026-12-04 的 v2 训练实测：300 局评测 52.7%，
    本能 53.7%，在 ±2.9 个百分点的标准误之内）。CMA-ES 两件事正对这个病：
      1. 步长 σ 自己调：连续几代都在进步就放大，都在退步就缩小，不再靠人拍 0.15；
      2. 协方差 C 记住「哪个方向改了有用」，把变异集中到有效方向上；
    再加上按名次（而不是按分差）加权，对噪声的尺度不敏感。
    参数向量 θ = [weights 展平, bias]；均值 m 从内置本能出发（随机起点在这个任务上
    几乎全是 0 分，没有梯度可循）。
    """

    def __init__(
        self,
        mean: np.ndarray,
        sigma: float,
        lam: int,
        rng: np.random.Generator,
    ) -> None:
        self.n = int(mean.size)
        self.lam = int(lam)
        self.mu = self.lam // 2
        self.rng = rng
        self.mean = np.array(mean, dtype=np.float64)
        self.sigma = float(sigma)
        weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = weights / weights.sum()
        self.mu_eff = 1.0 / float(np.sum(self.weights**2))
        n = self.n
        self.c_c = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.c_s = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.c_1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff),
        )
        self.d_s = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.c_s
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
        self.p_s = np.zeros(n)
        self.p_c = np.zeros(n)
        self.cov = np.eye(n)
        self.generation = 0
        self._decompose()

    def _decompose(self) -> None:
        eigenvalues, eigenvectors = np.linalg.eigh(self.cov)
        eigenvalues = np.maximum(eigenvalues, 1e-20)
        self.b = eigenvectors
        self.d = np.sqrt(eigenvalues)
        self.inv_sqrt_cov = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T

    def ask(self) -> np.ndarray:
        """采 λ 个候选（相对均值的偏移保存在 self.y 里，tell 要用）。"""
        z = self.rng.standard_normal((self.lam, self.n))
        self.y = z @ np.diag(self.d) @ self.b.T
        return self.mean[None, :] + self.sigma * self.y

    def tell(self, fitness: np.ndarray) -> None:
        """按名次更新均值、步长、协方差。fitness 越大越好。"""
        order = np.argsort(-fitness, kind="stable")
        y_w = self.weights @ self.y[order[: self.mu]]
        self.mean = self.mean + self.sigma * y_w
        self.p_s = (1.0 - self.c_s) * self.p_s + math.sqrt(
            self.c_s * (2.0 - self.c_s) * self.mu_eff
        ) * (self.inv_sqrt_cov @ y_w)
        self.generation += 1
        p_s_norm = float(np.linalg.norm(self.p_s)) / math.sqrt(
            1.0 - (1.0 - self.c_s) ** (2 * self.generation)
        )
        self.sigma *= math.exp((self.c_s / self.d_s) * (p_s_norm / self.chi_n - 1.0))
        h_s = float(p_s_norm / self.chi_n < 1.0 + 4.0 / (self.n + 1.0))
        self.p_c = (1.0 - self.c_c) * self.p_c + h_s * math.sqrt(
            self.c_c * (2.0 - self.c_c) * self.mu_eff
        ) * y_w
        y_mu = self.y[order[: self.mu]]
        rank_mu = (y_mu.T * self.weights) @ y_mu
        self.cov = (
            (1.0 - self.c_1 - self.c_mu) * self.cov
            + self.c_1 * (np.outer(self.p_c, self.p_c) + (1.0 - h_s) * self.c_c * (2.0 - self.c_c) * self.cov)
            + self.c_mu * rank_mu
        )
        self._decompose()


def _pack_genome(weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return np.concatenate((np.asarray(weights, dtype=np.float64).ravel(), np.asarray(bias, dtype=np.float64)))


def _unpack_genome(theta: np.ndarray, feature_dim: int) -> tuple[np.ndarray, np.ndarray]:
    theta = np.asarray(theta, dtype=np.float64)
    return theta[: 2 * feature_dim].reshape(2, feature_dim).copy(), theta[2 * feature_dim :].copy()


def _atomic_savez(path: Path, **values: object) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as temporary_file:
            np.savez(temporary_file, **values)
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _atomic_write_json(path: Path, value: object) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
            json.dump(value, temporary_file, indent=2, allow_nan=False)
            temporary_file.write("\n")
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _collect_replay(
    config: CatMouseConfig,
    weights: np.ndarray,
    bias: np.ndarray,
    seeds: list[int],
    patrol: bool = False,
    plan: str | None = None,
) -> dict[str, np.ndarray]:
    env = CatMouseEnv(config)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    next_observations: list[np.ndarray] = []
    rewards: list[float] = []
    terminateds: list[bool] = []
    truncateds: list[bool] = []
    captures: list[int] = []
    capture_offset = 0

    try:
        policy = CatPolicy(weights, bias, config, patrol=patrol, plan=plan)
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            policy.reset()
            episode_observations: list[np.ndarray] = []
            episode_actions: list[np.ndarray] = []
            episode_next_observations: list[np.ndarray] = []
            episode_rewards: list[float] = []
            episode_terminateds: list[bool] = []
            episode_truncateds: list[bool] = []
            episode_captures: list[int] = []

            while True:
                action = policy.act(observation)
                next_observation, reward, terminated, truncated, info = env.step(action)
                episode_observations.append(observation.copy())
                episode_actions.append(action)
                episode_next_observations.append(next_observation.copy())
                episode_rewards.append(float(reward))
                episode_terminateds.append(bool(terminated))
                episode_truncateds.append(bool(truncated))
                episode_captures.append(int(info["captures"]))
                observation = next_observation
                if terminated or truncated:
                    break

            episode_capture_count = int(info["captures"])
            if episode_capture_count < 1:
                continue
            observations.extend(episode_observations)
            actions.extend(episode_actions)
            next_observations.extend(episode_next_observations)
            rewards.extend(episode_rewards)
            terminateds.extend(episode_terminateds)
            truncateds.extend(episode_truncateds)
            captures.extend(capture_offset + count for count in episode_captures)
            capture_offset += episode_capture_count
    finally:
        env.close()

    obs_dim = observation_dim(config)
    return {
        "observations": (
            np.asarray(observations, dtype=np.float32)
            if observations
            else np.empty((0, obs_dim), dtype=np.float32)
        ),
        "actions": (
            np.asarray(actions, dtype=np.float32)
            if actions
            else np.empty((0, 2), dtype=np.float32)
        ),
        "next_observations": (
            np.asarray(next_observations, dtype=np.float32)
            if next_observations
            else np.empty((0, obs_dim), dtype=np.float32)
        ),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "terminateds": np.asarray(terminateds, dtype=np.bool_),
        "truncateds": np.asarray(truncateds, dtype=np.bool_),
        "captures": np.asarray(captures, dtype=np.int64),
    }


def _select_by_reevaluation(
    pool,
    candidates: list[tuple[np.ndarray, np.ndarray, int]],
    args: argparse.Namespace,
) -> dict[str, object]:
    """前几名多局重评，压「入选代赢家诅咒」。

    训练内每代只拿 10 局评估局挑冠军，最大值偏差会把运气好的那一代选出来
    （实测：训练内 0.80 → 重测 0.52）。这里把每代训练适应度前几名的基因都归档，
    训练结束后两阶段重评：
      第一阶段  所有归档候选各跑 ``reeval_episodes`` 局（同一组种子）；
      第二阶段  第一阶段抓到率前 ``reeval_finalists`` 名各跑 ``reeval_final_episodes`` 局。
    先比抓到率，再比抓到的平均步数。重评种子与训练、评估用的种子都不重叠
    （训练 seed+代号×10000+局号，评估 seed+900000 起，重评 seed+700000 / 750000 起）。
    返回最终入选的基因、它的代号，以及每个候选两阶段的成绩表。
    """
    unique: list[tuple[np.ndarray, np.ndarray, int]] = []
    seen: set[bytes] = set()
    for weights, bias, generation in candidates:
        key = weights.tobytes() + bias.tobytes()
        if key not in seen:
            seen.add(key)
            unique.append((weights, bias, generation))

    def stage(seeds: list[int], items: list[tuple[np.ndarray, np.ndarray, int]]):
        chunks = pool.map(_evaluate_genome, [(w, b, seeds) for w, b, _ in items])
        rates = np.asarray(
            [np.mean([episode[1] > 0 for episode in chunk]) for chunk in chunks],
            dtype=np.float64,
        )
        steps = np.asarray(
            [
                np.mean([episode[2] for episode in chunk if episode[1] > 0])
                if any(episode[1] > 0 for episode in chunk)
                else math.inf
                for chunk in chunks
            ],
            dtype=np.float64,
        )
        return rates, steps

    stage1_rates, stage1_steps = stage(
        [args.seed + 700000 + index for index in range(args.reeval_episodes)], unique
    )
    order = np.lexsort((stage1_steps, -stage1_rates))[: args.reeval_finalists]
    finalists = [unique[int(index)] for index in order]
    stage2_rates, stage2_steps = stage(
        [args.seed + 750000 + index for index in range(args.reeval_final_episodes)],
        finalists,
    )
    finalist_rank = {int(value): rank for rank, value in enumerate(order)}
    table = [
        {
            "generation": int(item[2]),
            "stage1_rate": float(stage1_rates[index]),
            "stage2_rate": float(stage2_rates[finalist_rank[index]])
            if index in finalist_rank
            else None,
        }
        for index, item in enumerate(unique)
    ]
    best = int(np.lexsort((stage2_steps, -stage2_rates))[0])
    chosen = finalists[best]
    chosen_steps = float(stage2_steps[best])
    return {
        "weights": chosen[0],
        "bias": chosen[1],
        "generation": int(chosen[2]),
        "rate": float(stage2_rates[best]),
        # 一次都没抓到时平均步数没有定义（排序里按 +∞ 处理），JSON 里记 null。
        "steps": chosen_steps if math.isfinite(chosen_steps) else None,
        "candidates": len(unique),
        "table": table,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    resolve_speed_ranges(args)
    _validate_args(parser, args)
    opponent_mouse = str(args.mouse_genome) if args.mouse_genome else ""
    search_plan = args.search_plan or ""  # npz 里存字符串，空串 = 默认计划
    if args.mouse_genome is not None:
        if args.prey_type != "mouse":
            parser.error("--mouse-genome only applies to --prey-type mouse")
        if not args.mouse_genome.is_file():
            parser.error(f"--mouse-genome not found: {args.mouse_genome}")
    try:
        overrides = stage_overrides(args.stage)
        config = CatMouseConfig(
            **overrides,
            max_episode_steps=args.max_episode_steps,
            progress_shaping=args.progress_shaping,
            prey_type=args.prey_type,
            **config_kwargs(args),
        )
    except ValueError as exc:
        parser.error(str(exc))
    obs_dim = observation_dim(config)
    feature_version = MEMORY_FEATURE_VERSION if args.memory else FEATURE_VERSION
    feature_dim = obs_dim + 3 + (MEMORY_DIM if args.memory else 0)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cma: CMAES | None = None
    if args.optimizer == "cma":
        # CMA-ES 没有种群：每代从均值 m 采 λ 个候选，均值从内置本能出发。
        cma = CMAES(
            _pack_genome(*_instinct_genome(obs_dim, memory=args.memory)),
            args.cma_sigma,
            args.cma_lambda,
            rng,
        )
        population: list[tuple[np.ndarray, np.ndarray]] = []
    else:
        population = _initial_population(
            rng, args.population, obs_dim, args.instinct_fraction, args.memory
        )
    generation_records: list[dict[str, float | int]] = []
    best_weights, best_bias = (
        _unpack_genome(cma.mean, feature_dim) if cma is not None else population[0]
    )
    best_fitness = -math.inf
    rules = rule_summary(config)

    # 最终交付的基因按「评估局」挑全局最优，不取最后一代的当代最好：
    # 当代最好只看了几局训练局，噪声极大（实测相邻两代评估胜率能在 0 和 0.8 之间跳）；
    # 评估局每代 10 局。先比抓到率，再比抓到的平均步数（越快越好），都一样留更早的那一代。
    champion_key: tuple[float, float] | None = None
    champion = (best_weights.copy(), best_bias.copy())
    champion_fitness = 0.0
    champion_generation = 0
    # 每代按训练适应度归档前几名，训练结束后多局重评（见 _select_by_reevaluation）。
    archive: list[tuple[np.ndarray, np.ndarray, int]] = []

    context = mp.get_context("spawn")
    with context.Pool(
        processes=args.workers,
        initializer=_initialize_worker,
        initargs=(config, args.search_reward, args.search_weight, args.search == "patrol", opponent_mouse or None, args.search_plan),
    ) as pool:
        for generation in range(args.generations):
            if cma is not None:
                candidates = cma.ask()
                population = [_unpack_genome(theta, feature_dim) for theta in candidates]
            seeds = [
                args.seed + generation * 10000 + episode
                for episode in range(args.episodes_per_genome)
            ]
            results = pool.map(
                _evaluate_genome,
                [(weights, bias, seeds) for weights, bias in population],
            )
            fitness = np.asarray(
                [np.mean([episode[0] for episode in genome]) for genome in results],
                dtype=np.float64,
            )
            if cma is not None:
                cma.tell(fitness)
                # 评估和归档用均值：它是这一代全部候选的加权中心，比「这一代采样里
                # 最好的那个」抗噪（后者多半是运气）。
                best_weights, best_bias = _unpack_genome(cma.mean, feature_dim)
                best_fitness = float(np.max(fitness))
            else:
                best_index = int(np.argmax(fitness))
                best_weights, best_bias = population[best_index]
                best_fitness = float(fitness[best_index])
            if args.archive_top > 0 and not args.no_reeval:
                if cma is not None and args.archive_top >= 2:
                    archive.append((best_weights.copy(), best_bias.copy(), generation))
                    top = population[int(np.argmax(fitness))]
                    archive.append((top[0].copy(), top[1].copy(), generation))
                else:
                    for index in np.argsort(-fitness)[: args.archive_top]:
                        archive.append(
                            (
                                population[int(index)][0].copy(),
                                population[int(index)][1].copy(),
                                generation,
                            )
                        )

            eval_seeds = [
                args.seed + 900000 + generation * 100 + episode
                for episode in range(args.eval_episodes)
            ]
            # 一局一个任务，评估局并行跑（每代的评估种子不同，避免「挑最会考这 10 局的」）。
            evaluation = [
                episode
                for chunk in pool.map(
                    _evaluate_genome,
                    [(best_weights, best_bias, [seed]) for seed in eval_seeds],
                )
                for episode in chunk
            ]
            eval_captures = np.asarray(
                [episode[1] for episode in evaluation], dtype=np.float64
            )
            eval_first = np.asarray(
                [episode[2] for episode in evaluation], dtype=np.float64
            )
            eval_collisions = np.asarray(
                [episode[3] for episode in evaluation], dtype=np.float64
            )
            record = {
                "generation": generation,
                "best_fitness": best_fitness,
                "mean_fitness": float(np.mean(fitness)),
                "eval_success_rate": float(np.mean(eval_captures > 0)),
                "eval_mean_captures": float(np.mean(eval_captures)),
                "eval_mean_first_capture_steps": float(np.mean(eval_first)),
                "eval_mean_collisions": float(np.mean(eval_collisions)),
            }
            if cma is not None:
                record["sigma"] = float(cma.sigma)
            generation_records.append(record)

            key = (
                float(record["eval_success_rate"]),
                -float(record["eval_mean_first_capture_steps"]),
            )
            if champion_key is None or key > champion_key:
                champion_key = key
                champion = (best_weights.copy(), best_bias.copy())
                champion_fitness = best_fitness
                champion_generation = generation
                _atomic_savez(
                    args.save_dir / "best_genome.npz",
                    weights=champion[0],
                    bias=champion[1],
                    feature_version=feature_version,
                    feature_dim=feature_dim,
                    obs_dim=obs_dim,
                    n_segments=config.n_segments,
                    body_model=config.body_model,
                    body_revision=body_revision(config),
                    stage=args.stage,
                    prey_type=config.prey_type,
                    search=args.search,
                    search_plan=search_plan,
                    opponent_mouse=opponent_mouse,
                    generation=champion_generation,
                    best_fitness=champion_fitness,
                    eval_success_rate=champion_key[0],
                    eval_mean_first_capture_steps=-champion_key[1],
                )
            _atomic_write_json(
                args.save_dir / "evolution_metrics.json",
                {
                    "stage": args.stage,
                    "prey_type": config.prey_type,
                    "seed": args.seed,
                    "rules": rules,
                    # best_genome.npz 是第几代的（评估局里的全局最优），不是最后一代。
                    "selected_generation": champion_generation,
                    "generations": generation_records,
                },
            )
            print(
                f"generation={generation} best_fitness={best_fitness:.6f} "
                f"mean_fitness={record['mean_fitness']:.6f} "
                f"eval_success_rate={record['eval_success_rate']:.3f} "
                f"eval_mean_captures={record['eval_mean_captures']:.3f} "
                f"first_capture_steps={record['eval_mean_first_capture_steps']:.1f} "
                f"collisions={record['eval_mean_collisions']:.1f} "
                + (f"sigma={cma.sigma:.3f} " if cma is not None else "")
                + f"selected={champion_generation}",
                flush=True,
            )

            if generation + 1 < args.generations and cma is None:
                population = _next_population(
                    rng,
                    population,
                    fitness,
                    args.elite,
                    args.mutation_std,
                    args.random_immigrants,
                )

        # ---- 训练结束：前几名多局重评，定最终冠军 ----
        naive_champion = (champion[0].copy(), champion[1].copy())
        naive_generation, naive_key = champion_generation, champion_key
        selection: dict[str, object] = {
            "method": "training_eval",
            "selected_generation": naive_generation,
            "training_eval_rate": naive_key[0] if naive_key else None,
        }
        if not args.no_reeval and archive:
            reeval = _select_by_reevaluation(
                pool, [(champion[0], champion[1], champion_generation)] + archive, args
            )
            champion = (reeval["weights"], reeval["bias"])
            champion_generation = int(reeval["generation"])
            selection = {
                "method": "reeval",
                "candidates": int(reeval["candidates"]),
                "stage1_episodes": args.reeval_episodes,
                "stage2_episodes": args.reeval_final_episodes,
                "selected_generation": champion_generation,
                "selected_stage2_rate": reeval["rate"],
                "selected_stage2_steps": reeval["steps"],
                "naive_generation": naive_generation,
                "naive_training_eval_rate": naive_key[0] if naive_key else None,
                "table": reeval["table"],
            }
            if naive_champion[0].tobytes() + naive_champion[1].tobytes() != (
                champion[0].tobytes() + champion[1].tobytes()
            ):
                _atomic_savez(
                    args.save_dir / "naive_best_genome.npz",
                    weights=naive_champion[0],
                    bias=naive_champion[1],
                    feature_version=feature_version,
                    feature_dim=feature_dim,
                    obs_dim=obs_dim,
                    n_segments=config.n_segments,
                    body_model=config.body_model,
                    body_revision=body_revision(config),
                    stage=args.stage,
                    prey_type=config.prey_type,
                    search=args.search,
                    search_plan=search_plan,
                    opponent_mouse=opponent_mouse,
                    generation=naive_generation,
                    best_fitness=champion_fitness,
                    eval_success_rate=naive_key[0] if naive_key else 0.0,
                    eval_mean_first_capture_steps=-(naive_key[1]) if naive_key else 0.0,
                )
            print(
                f"重评：{reeval['candidates']} 个归档候选 → 第一阶段各 {args.reeval_episodes} 局 → "
                f"前 {args.reeval_finalists} 名各 {args.reeval_final_episodes} 局；"
                f"入选第 {champion_generation} 代（重评抓到率 {reeval['rate']:.3f}，"
                f"平均 {reeval['steps'] if reeval['steps'] is not None else '—'} 步）；"
                f"旧规则选的是第 {naive_generation} 代",
                flush=True,
            )
            _atomic_savez(
                args.save_dir / "best_genome.npz",
                weights=champion[0],
                bias=champion[1],
                feature_version=feature_version,
                feature_dim=feature_dim,
                obs_dim=obs_dim,
                n_segments=config.n_segments,
                body_model=config.body_model,
                body_revision=body_revision(config),
                stage=args.stage,
                prey_type=config.prey_type,
                search=args.search,
                search_plan=search_plan,
                opponent_mouse=opponent_mouse,
                generation=champion_generation,
                best_fitness=champion_fitness,
                eval_success_rate=reeval["rate"],
                eval_mean_first_capture_steps=reeval["steps"] if reeval["steps"] is not None else 0.0,
            )
        _atomic_write_json(
            args.save_dir / "evolution_metrics.json",
            {
                "stage": args.stage,
                "prey_type": config.prey_type,
                "seed": args.seed,
                "rules": rules,
                "policy": {
                    "memory": bool(args.memory),
                    "feature_version": feature_version,
                    "feature_dim": feature_dim,
                },
                "search": {
                    "mode": args.search,
                    "plan": args.search_plan or (DEFAULT_SEARCH_PLAN if args.search == "patrol" else None),
                    "patrol_turn": PATROL_TURN if args.search == "patrol" else None,
                    "patrol_spin_turns": PATROL_SPIN_TURNS if args.search == "patrol" else None,
                },
                "search_reward": {
                    "mode": args.search_reward,
                    "weight": args.search_weight if args.search_reward != "none" else 0.0,
                },
                "body_revision": body_revision(config),
                "optimizer": (
                    {
                        "name": "cma",
                        "lambda": args.cma_lambda,
                        "mu": cma.mu,
                        "sigma0": args.cma_sigma,
                        "sigma_final": cma.sigma,
                    }
                    if cma is not None
                    else {
                        "name": "es",
                        "population": args.population,
                        "elite": args.elite,
                        "mutation_std": args.mutation_std,
                        "random_immigrants": args.random_immigrants,
                    }
                ),
                "episodes_per_genome": args.episodes_per_genome,
                "opponent_mouse": opponent_mouse or "scripted",
                # best_genome.npz 是第几代的（重评入选；关闭重评时是评估局里的全局最优）。
                "selected_generation": champion_generation,
                "selection": selection,
                "generations": generation_records,
            },
        )

    replay = _collect_replay(
        config,
        champion[0],
        champion[1],
        [args.seed + 1000000 + episode for episode in range(args.collect_episodes)],
        patrol=args.search == "patrol",
        plan=args.search_plan,
    )
    _atomic_savez(args.save_dir / "successful_replay.npz", **replay)
    print(
        f"完成：best_genome.npz 取第 {champion_generation} 代"
        f"（入选依据见 evolution_metrics.json 的 selection；"
        f"训练内评估抓到率 {champion_key[0]:.2f} 是旧规则的数字）",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())