"""最短路径偏置的动态束搜索：把三目标尽量拉到同一个方案里。

- 安全性与吃苹果：沿用 CNNBeamAgent 的多步环境克隆 + flood fill / tail-reachability，
  这是当前唯一能稳定吃到 98 分、2/3 局吃满全图的动态方法（无固定回路）。
- 最短路径：每步先用 DynamicPathAgent 的时间扩展 BFS 求出动态障碍下的
  最短**安全**路径，把它的首动作作为束搜索的偏好项（加一个可调 bias）。
- 两者都是逐步重新规划，没有任何预设 cycle。

bias 很小（默认 1.0）时只是等分场景下的 tie-break；调大则更偏向短路径、
可能牺牲安全性，用 eval_three_goals.py --hybrid 量化这个权衡。
"""
import numpy as np

from cnn_beam_agent import CNNBeamAgent
from dynamic_path_agent import DynamicPathAgent


class ShortestBiasedBeamAgent(CNNBeamAgent):
    def __init__(self, bias=1.0, path_kwargs=None, **kw):
        super().__init__(**kw)
        self.bias = bias
        self.path_agent = DynamicPathAgent(
            **(path_kwargs or {"use_learned": False}))

    def act(self, state, training=True, env=None):
        if training or env is None:
            return super().act(state, training=training)
        preferred = self.path_agent.act(state, env)
        best_a, best_v = 0, -np.inf
        for a in range(self.n_actions):
            v = self._beam_value(env, a)
            if a == preferred:
                v += self.bias
            if v > best_v:
                best_v, best_a = v, a
        return best_a
