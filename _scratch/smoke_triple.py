"""第三轮新增代码无头冒烟：三头世界模型加载 + 两个新智能体真实对局。"""
import os
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np

from rl_env import SnakeEnv
from triple_world_model import TripleWorldModel
from dynamic_path_agent import DynamicPathAgent
from mp_planner_agent import TripleMPCAgent

# 1) 模型加载与基本形状
m = TripleWorldModel()
m.load("triple_ckpt/final.npz")
env = SnakeEnv(state_mode="grid", food_deadline=0)
env.reset(seed=42)
g = env.get_state()
z = m.encode(g)
assert z.shape == (1, 64), z.shape
p_e, p_d, d = m.heads(z, np.array([0]))
assert p_e.shape == (1,) and 0.0 <= p_e[0] <= 1.0
print("[PASS] 世界模型加载，z 形状", z.shape,
      "p_eat=%.3f p_death=%.3f dist=%.3f" % (p_e[0], p_d[0], d[0]))


def rollout(agent, label, max_steps=400):
    e = SnakeEnv(state_mode="grid", food_deadline=0)
    e.reset(seed=7)
    score = 0
    for t in range(max_steps):
        state = e.get_state()
        a = agent.act(state, env=e)
        _, r, done, info = e.step(a)
        score = info["score"]
        if done:
            break
    print("[PASS] %s：%d 步，得分 %d，done=%s" % (label, t + 1, score, done))
    return score


# 2) 纯解析动态路径
s1 = rollout(DynamicPathAgent(use_learned=False), "DynamicPath 纯解析")
# 3) 带学习模型 tie-break
s2 = rollout(DynamicPathAgent(use_learned=True), "DynamicPath + learned")
# 4) MPC 短程规划
s3 = rollout(TripleMPCAgent(depth=5, beam=3), "TripleMPC")
print("scores:", s1, s2, s3)
print("ALL SMOKE PASS")
