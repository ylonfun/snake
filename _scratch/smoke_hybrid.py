"""Hybrid 无头冒烟。"""
import os
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from rl_env import SnakeEnv
from hybrid_agent import ShortestBiasedBeamAgent

h = ShortestBiasedBeamAgent(bias=0.3, depth=10, beam=2,
                            space_weight=8.0, tail_pen=5.0, food_weight=0.0)
h.load("cnn_ckpt/best.npz")
e = SnakeEnv(state_mode="grid", deadline_growth=1.0)
s = e.reset(0)
done = False
for _ in range(80):
    a = h.act(s, training=False, env=e)
    s, r, done, info = e.step(a)
    if done:
        break
print("hybrid smoke OK: steps=%d score=%d done=%s" % (e.steps, info["score"], done))
