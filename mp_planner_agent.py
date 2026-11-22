"""三目标短程 MPC：用学到的世界模型在想象里挑「安全 + 吃到苹果 + 路径最短」的动作。

三个目的按词典序（而非平权加权）落实：
  1. 不死亡 —— 首动作硬安全屏蔽（真实环境试一步）+ 想象中死亡头超阈值的分支直接作废
                + 连通空间 / 尾巴可达的拓扑安全盾；
  2. 吃苹果 —— 想象里命中苹果给大额奖励并终止该分支；
  3. 最短路径 —— 每一步都扣固定步数成本，越早吃到得分越高，并对"离苹果距离"给梯度。

不使用任何预设回路：每一步从当前真实观测重新编码隐状态（MBPO 式短分支），
动作完全由当前局面 + 模型预测决定。use_model=False 可切换成纯解析启发式，
用于量化世界模型到底贡献了多少。
"""
from collections import deque

import numpy as np

from settings import DIRECTIONS
from triple_world_model import TripleWorldModel

DTYPE = np.float32


def flood_fill(head, body_set, rows, cols):
    seen, stack = set(), [head]
    while stack:
        x, y = stack.pop()
        if (x, y) in seen:
            continue
        if x < 0 or x >= cols or y < 0 or y >= rows or (x, y) in body_set:
            continue
        seen.add((x, y))
        for dx, dy in DIRECTIONS:
            stack.append((x + dx, y + dy))
    return len(seen)


def can_reach_tail(head, tail, body_set, rows, cols):
    if head == tail:
        return True
    blocked = set(body_set) - {tail}
    q, seen = deque([head]), set()
    while q:
        x, y = q.popleft()
        if (x, y) == tail:
            return True
        if (x, y) in seen:
            continue
        seen.add((x, y))
        for dx, dy in DIRECTIONS:
            p = (x + dx, y + dy)
            if (0 <= p[0] < cols and 0 <= p[1] < rows
                    and p not in blocked and p not in seen):
                q.append(p)
    return False


class TripleMPCAgent:
    def __init__(self, model_path="triple_ckpt/final.npz", depth=6, beam=4,
                 w_eat=8.0, eat_bonus=12.0, w_step=0.45, w_death_thr=0.35,
                 w_dist=5.0, w_space=4.0, w_tail=6.0, use_model=True):
        self.m = TripleWorldModel()
        self.m.load(model_path)
        self.depth, self.beam = depth, beam
        self.w_eat, self.eat_bonus = w_eat, eat_bonus
        self.w_step, self.w_dist = w_step, w_dist
        self.death_thr = w_death_thr
        self.w_space, self.w_tail = w_space, w_tail
        self.use_model = use_model

    def _first_step_info(self, env, action):
        """真实环境试走一步：是否合法、连通空间、尾巴是否可达。"""
        snap = env.clone_state()
        env.restore_state(snap)
        _, _, done, _ = env.step(action)
        if done and env.death_cause not in ("full",):
            env.restore_state(snap)
            return False, 0.0, False, None
        body = list(env.body)
        head, food = body[0], env.food
        cells = env.rows * env.cols
        space = flood_fill(head, set(body[1:]), env.rows, env.cols) / cells
        tail_ok = can_reach_tail(head, body[-1], set(body[1:]),
                                 env.rows, env.cols)
        manhattan = (abs(head[0] - food[0]) + abs(head[1] - food[1])) / cells
        env.restore_state(snap)
        return True, space, tail_ok, manhattan

    def _imagine(self, z0, first_action):
        """在学到的世界模型里，从 z0 执行 first_action 后再展开 depth-1 步。"""
        branches = [(z0, 0.0)]
        actions = np.asarray([first_action], np.int64)
        p_eat, p_death, dist = self.m.heads(z0, actions)
        if p_death[0] > self.death_thr:
            return -1e9
        delta = self.w_eat * p_eat[0] - self.w_step - self.w_dist * dist[0]
        if p_eat[0] > 0.5:
            return delta + self.eat_bonus
        z = self.m.step(z0, actions)
        branches = [(z, delta)]
        best = delta

        for _ in range(self.depth - 1):
            if not branches:
                break
            zs = np.repeat(np.concatenate([b[0] for b in branches], axis=0),
                           4, axis=0)
            acts = np.tile(np.arange(4, dtype=np.int64), len(branches))
            p_eat, p_death, dist = self.m.heads(zs, acts)
            z_next = self.m.step(zs, acts)
            cands = []
            for i, (_, score) in enumerate(branches):
                for a in range(4):
                    j = i * 4 + a
                    if p_death[j] > self.death_thr:
                        continue
                    d = (self.w_eat * p_eat[j] - self.w_step
                         - self.w_dist * dist[j])
                    val = score + d
                    if p_eat[j] > 0.5:
                        best = max(best, val + self.eat_bonus)
                    else:
                        cands.append((z_next[j:j + 1], val))
            branches = sorted(cands, key=lambda x: -x[1])[:self.beam]
            best = max([best] + [v for _, v in branches])
        return best

    def act(self, state, env=None, training=False):
        if env is None:
            return 0
        info = [self._first_step_info(env, a) for a in range(4)]
        legal = [(a, space, tail_ok, manhattan)
                 for a, (ok, space, tail_ok, manhattan) in enumerate(info) if ok]
        if not legal:
            return 0

        def shield(a, space, tail_ok, manhattan):
            return self.w_space * space - self.w_tail * (0.0 if tail_ok else 1.0) \
                - (0.0 if manhattan is None else manhattan)

        if not self.use_model:
            return max(legal, key=lambda x: shield(*x))[0]

        z0 = self.m.encode(np.asarray(state, DTYPE))
        best_a, best_v = legal[0][0], -np.inf
        for a, space, tail_ok, manhattan in legal:
            v = self._imagine(z0, a) + shield(a, space, tail_ok, manhattan)
            if v > best_v:
                best_v, best_a = v, a
        return int(best_a)
