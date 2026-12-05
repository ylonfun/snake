"""探针：本能猫对脚本鼠，一局里「猫看得见鼠」「鼠看得见猫」各占多少步。

目的：网页冒烟里「一局里出现过看得见老鼠」这条挂了，先量清楚是偶发还是规则实现有问题。
用法（项目根目录）：
    .venv\\Scripts\\python.exe _scratch\\probe_visibility.py [局数] [种子起点]
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from snake3d.config import observation_dim  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.evolve import _instinct_genome, _policy_action  # noqa: E402

games = int(sys.argv[1]) if len(sys.argv) > 1 else 100
seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else 5000

env = CatMouseEnv()
weights, bias = _instinct_genome(observation_dim(env.config))

outcomes: Counter[str] = Counter()
hunt_steps = 0
cat_sees = 0
mouse_sees = 0
both_blind = 0
cat_sees_mouse_blind = 0
zero_sighting_games = 0
first_capture: list[float] = []
first_capture_zero_sight: list[float] = []
sample = []

for index in range(games):
    seed = seed0 + index
    obs, info = env.reset(seed=seed)
    total = 0
    seen = 0
    mseen = 0
    blind_both = 0
    c_sees_m_blind = 0
    captured_at = None
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(
            _policy_action(weights, bias, obs, env.config)
        )
        done = terminated or truncated
        if info["phase"] == "hunt":
            total += 1
            visible = bool(info["prey_visible"])
            mouse_sees_cat = bool(info["mouse_sees_cat"])
            seen += visible
            mseen += mouse_sees_cat
            blind_both += (not visible) and (not mouse_sees_cat)
            c_sees_m_blind += visible and (not mouse_sees_cat)
            if captured_at is None and info["captures"]:
                captured_at = info["steps"]
    outcome = info["outcome"]
    outcomes[str(outcome)] += 1
    hunt_steps += total
    cat_sees += seen
    mouse_sees += mseen
    both_blind += blind_both
    cat_sees_mouse_blind += c_sees_m_blind
    if seen == 0:
        zero_sighting_games += 1
    if captured_at is not None:
        first_capture.append(captured_at)
        if seen == 0:
            first_capture_zero_sight.append(captured_at)
    if index < 12:
        sample.append(
            (seed, outcome, total, seen, mseen, None if captured_at is None else captured_at)
        )

print(f"局数 {games}，种子 {seed0}–{seed0 + games - 1}")
print(f"结果分布：{dict(outcomes)}")
print(f"猫一次都没看见鼠的局：{zero_sighting_games}（其中仍然抓到的 {len(first_capture_zero_sight)} 局）")
print(f"追捕阶段总步数 {hunt_steps}")
print(f"  猫看得见鼠：{cat_sees} 步 = {100 * cat_sees / max(hunt_steps, 1):.1f}%")
print(f"  鼠看得见猫：{mouse_sees} 步 = {100 * mouse_sees / max(hunt_steps, 1):.1f}%")
print(f"  双方都看不见：{both_blind} 步 = {100 * both_blind / max(hunt_steps, 1):.1f}%")
print(f"  猫看得见而鼠没发现（绕到背后）：{cat_sees_mouse_blind} 步 = "
      f"{100 * cat_sees_mouse_blind / max(cat_sees, 1):.1f}% of 猫看得见")
if first_capture:
    print(f"首捕步数均值 {np.mean(first_capture):.1f}，最小 {min(first_capture)}，最大 {max(first_capture)}")
print("样本（种子, 结果, 追捕步数, 猫看见步数, 鼠看见步数, 首捕步）：")
for row in sample:
    print("  ", row)
