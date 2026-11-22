"""动态障碍最短路径智能体：时间扩展前瞻 + 吃完后安全性验证，无任何预设回路。

三个目的统一成一句话：**在「安全可行」的路径集合里求最短路**。

1. 身体是随时间移动的障碍。BFS 的每个节点携带一份想象中的身体副本 B_t，
   每走一步按贪吃蛇规则更新（新头插入、尾部弹出），所以第 t 步的障碍集合是
   实时推出来的，而不是把初始身体当静态墙。这允许穿过"下一步刚好让开"的尾部格。
2. 每条到苹果的候选路径都在想象里走完，得到"吃完且变长后"的身体 B_after，
   再验证：能否追到尾巴、连通空间是否装得下身体并留有余量（为下一个苹果），
   以及**继续追尾巴若干步**是否仍能存活——后者防止"吃完瞬间还活着、几步后
   把自己封死"的经典困死。
3. 取通过验证的**最短**路径的第一步；若所有到苹果的路径都不安全，则转入
   动态保命（朝尾巴、保连通空间），等身体移开后下一步重新规划。

不使用哈密顿回路或任何固定路径；每一步都从当前真实局面重新求解。
可选 use_learned=True：用训练好的三头世界模型在等长候选路径之间做 tie-break，
用于量化"学到的模型"对这条规划路线有没有贡献（安全判据始终不交给网络）。
"""
from collections import deque

import numpy as np

from settings import DIRECTIONS

DTYPE = np.float32


def flood_fill(head, blocked, rows, cols):
    seen, stack = set(), [head]
    while stack:
        x, y = stack.pop()
        if (x, y) in seen:
            continue
        if x < 0 or x >= cols or y < 0 or y >= rows or (x, y) in blocked:
            continue
        seen.add((x, y))
        for dx, dy in DIRECTIONS:
            stack.append((x + dx, y + dy))
    return len(seen)


def reachable(start, goal, blocked, rows, cols):
    return bfs_to(start, goal, blocked, rows, cols) is not None


def bfs_to(start, goal, blocked, rows, cols):
    """起点到终点的最短路径；终点本身允许落在 blocked 里（用于追尾巴）。"""
    if start == goal:
        return [start]
    q, came = deque([start]), {start: None}
    while q:
        cur = q.popleft()
        for dx, dy in DIRECTIONS:
            p = (cur[0] + dx, cur[1] + dy)
            if p in came or not (0 <= p[0] < cols and 0 <= p[1] < rows):
                continue
            if p != goal and p in blocked:
                continue
            came[p] = cur
            if p == goal:
                path = [p]
                while came[p] is not None:
                    p = came[p]
                    path.append(p)
                return path[::-1]
            q.append(p)
    return None


class DynamicPathAgent:
    def __init__(self, use_learned=False,
                 model_path="triple_ckpt/final.npz",
                 max_paths=48, slack=2, max_nodes=30000,
                 branch_limit=3, space_margin=2, learned_weight=0.5,
                 deep_checks=8, chase_steps=12):
        self.use_learned = use_learned
        self.max_paths = max_paths
        self.slack = slack
        self.max_nodes = max_nodes
        self.branch_limit = branch_limit
        self.space_margin = space_margin
        self.learned_weight = learned_weight
        self.deep_checks = deep_checks
        self.chase_steps = chase_steps
        self.model = None
        if use_learned:
            from triple_world_model import TripleWorldModel
            self.model = TripleWorldModel()
            self.model.load(model_path)

    # ---------- 1. 时间扩展 BFS：障碍随时间变化 ----------

    def shortest_paths(self, body, food, rows, cols, forbidden_first=None,
                       slack=None):
        """返回 [(path, body_after_eat), ...]，按路径长度升序。

        path[0] 是当前头，path[-1] 是苹果；body_after_eat 是吃完变长后的
        身体副本。全程只操作想象中的列表，不触碰真实环境。
        """
        L = len(body)
        head = body[0]
        # 节点 = (当前格, 路径, 走完之后未吃的身体, 走这一步之前的身体)
        q = deque([(head, [head], list(body), list(body))])
        found, best_len, nodes = [], None, 0
        # (位置, 已走步数) 去重：同一时空点最多保留 branch_limit 条路径，
        # 否则队列按 4^depth 指数爆炸，最短路径还没搜到就耗尽节点预算。
        seen = {}
        max_t = 3 * rows * cols
        slack = self.slack if slack is None else slack
        while q and nodes < self.max_nodes:
            pos, path, b_t, b_before = q.popleft()
            nodes += 1
            t = len(path)
            key = (pos, t)
            if seen.get(key, 0) >= self.branch_limit:
                continue
            seen[key] = seen.get(key, 0) + 1
            if best_len is not None and t > best_len + slack:
                break
            if t > max_t:
                break
            if pos == food:
                found.append((path, [pos] + b_before))   # 吃到苹果：不弹尾
                if best_len is None:
                    best_len = t
                if len(found) >= self.max_paths:
                    break
                continue
            blocked = set(b_t[:-1])                     # 尾巴下一步会让开
            for dx, dy in DIRECTIONS:
                p = (pos[0] + dx, pos[1] + dy)
                if not (0 <= p[0] < cols and 0 <= p[1] < rows) or p in blocked:
                    continue
                if (t == 1 and forbidden_first is not None
                        and (p[0] - head[0], p[1] - head[1]) == forbidden_first):
                    continue                             # 环境会钳制 180° 反向
                b_next = ([p] + b_t)[:L]                 # 动态障碍：身体跟着移动
                q.append((p, path + [p], b_next, b_t))
        return sorted(found, key=lambda x: len(x[0]))

    # ---------- 2. 吃完后验证：为下一个苹果留空间 ----------

    def verify_after_eat(self, b_after, rows, cols, margin=None):
        m = self.space_margin if margin is None else margin
        head, tail = b_after[0], b_after[-1]
        tail_ok = reachable(head, tail, set(b_after[:-1]), rows, cols)
        space = flood_fill(head, set(b_after[1:]), rows, cols)
        roomy = space >= len(b_after) + m
        return tail_ok and roomy, space, tail_ok

    def tail_chase_ok(self, body, rows, cols, steps=None):
        """吃完后再模拟「一直追自己尾巴」N 步，检查过程不会把自己封死。"""
        n = self.chase_steps if steps is None else steps
        b = list(body)
        for _ in range(n):
            path = bfs_to(b[0], b[-1], set(b[:-1]), rows, cols)
            if path is None or len(path) < 2:
                return False
            p = path[1]
            if (not (0 <= p[0] < cols and 0 <= p[1] < rows)
                    or p in set(b[:-1])):
                return False
            b = ([p] + b)[:len(b)]
        return flood_fill(b[0], set(b[1:]), rows, cols) >= len(b)

    # ---------- 3. 动态保命（没有安全的觅食路径时） ----------

    def survival_action(self, env):
        snap = env.clone_state()
        cells = env.rows * env.cols
        cur = env.direction
        reverse = (-cur[0], -cur[1])
        best_a, best_v = None, -np.inf
        for a, delta in enumerate(DIRECTIONS):
            if delta == reverse:        # 会被环境钳制成直行，不作为独立候选
                continue
            env.restore_state(snap)
            _, _, done, _ = env.step(a)
            if done and env.death_cause not in ("full",):
                continue
            body = list(env.body)
            space = flood_fill(body[0], set(body[1:]), env.rows, env.cols)
            path = bfs_to(body[0], body[-1], set(body[:-1]),
                          env.rows, env.cols)
            tail_ok = path is not None
            # 连通空间优先，其次能追到尾巴且离尾巴近，同时持续朝苹果靠拢
            h, f = body[0], env.food
            food_dist = (abs(h[0] - f[0]) + abs(h[1] - f[1])) / cells
            v = (space / cells + (0.5 if tail_ok else 0.0)
                 - (0.15 * (len(path) - 1) / cells if tail_ok else 0.0)
                 - 0.35 * food_dist)
            if v > best_v:
                best_v, best_a = v, a
        env.restore_state(snap)
        if best_a is not None:
            return best_a
        return DIRECTIONS.index(cur) if cur in DIRECTIONS else 0

    # ---------- 4. 决策 ----------

    def act(self, state=None, env=None, training=False):
        if env is None:
            return 0
        body, food = list(env.body), env.food
        rows, cols = env.rows, env.cols
        cur = env.direction
        forbidden = (-cur[0], -cur[1])
        deadline = getattr(env, "food_deadline", 0)
        urgency = (min(1.0, env.steps_since_food / max(1, deadline))
                   if deadline else 0.0)
        # 快饿死时放宽前瞻：不吃也是死，允许次短路径与更宽松的安全判据
        if urgency > 0.55:
            slack = self.slack + 2
            margin, chase_steps = 0, max(3, self.chase_steps // 3)
            deep = self.deep_checks * 3
        else:
            slack, margin = self.slack, self.space_margin
            chase_steps, deep = self.chase_steps, self.deep_checks

        paths = self.shortest_paths(body, food, rows, cols, forbidden, slack)
        quick = []
        for path, b_after in paths:
            ok, space, _ = self.verify_after_eat(b_after, rows, cols, margin)
            if ok:
                quick.append({"len": len(path), "space": space,
                              "first": path[1], "b_after": b_after})
        quick.sort(key=lambda s: (s["len"], -s["space"]))

        # 深度前瞻只对最短的若干条做，控制单步决策耗时
        safe = [s for s in quick[:deep]
                if self.tail_chase_ok(s["b_after"], rows, cols, chase_steps)]
        if not safe:
            return self.survival_action(env)

        if self.model is not None and len(safe) > 1:
            acts = []
            for s in safe:
                delta = (s["first"][0] - body[0][0],
                         s["first"][1] - body[0][1])
                acts.append(DIRECTIONS.index(delta)
                            if delta in DIRECTIONS else 0)
            z = self.model.encode(np.asarray(state, DTYPE))
            zs = np.repeat(z, len(acts), axis=0)
            p_eat, _, dist = self.model.heads(zs, np.asarray(acts, np.int64))
            for i, s in enumerate(safe):
                s["learned"] = float(p_eat[i] - dist[i])
            safe.sort(key=lambda s: (s["len"],
                                     -self.learned_weight * s["learned"],
                                     -s["space"]))

        delta = (safe[0]["first"][0] - body[0][0],
                 safe[0]["first"][1] - body[0][1])
        return DIRECTIONS.index(delta) if delta in DIRECTIONS else 0
