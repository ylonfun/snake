"""三目标世界模型：完整 grid 表征 + latent 动力学 + 三个后果预测头。

设计意图（对应「不死亡 / 吃苹果 / 走最短路径」三个目的）：
  - E  : 6 通道 grid(600) -> 有界隐状态 z(64)
  - D  : (z, 动作 onehot) -> 下一隐状态，目标为 EMA 编码器 E_t(next_grid)
  - H_eat   : (z, 动作) -> 这一步是否吃到苹果（目的 2）
  - H_death : (z, 动作) -> 这一步是否撞墙/撞身（目的 1）
  - H_dist  : (z, 动作) -> 下一局面蛇头到食物的最短距离（目的 3）

与旧 latent_world_model 的区别：
  1. 输入是零歧义的完整棋盘，不再是 42 维有损射线；
  2. 不重建观测（decoder-free），损失全部落在"对决策有用"的量上；
  3. 后果头用二分类而非标量回归，避免稀疏 +10 奖励被回归到均值；
  4. 头的梯度不回传编码器（stop-gradient），编码器只由一致性目标训练，
     避免多目标互相拉扯导致的塌缩。
"""
import numpy as np

from mlp import MLP

DTYPE = np.float32


def sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


class TripleWorldModel:
    def __init__(self, state_dim=600, z_dim=64, n_actions=4, lr=3e-4,
                 ema_tau=0.02, eat_pos_weight=2.0, death_pos_weight=3.0,
                 head_grad_scale=0.5):
        self.state_dim = state_dim
        self.z_dim = z_dim
        self.n_actions = n_actions
        self.ema_tau = ema_tau
        self.eat_pos_weight = eat_pos_weight
        self.death_pos_weight = death_pos_weight
        self.head_grad_scale = head_grad_scale
        self.E = MLP([state_dim, 128, z_dim], lr, out_act="tanh")
        self.E_t = MLP([state_dim, 128, z_dim], lr, out_act="tanh")
        self._hard_copy(self.E, self.E_t)
        self.D = MLP([z_dim + n_actions, 128, z_dim], lr, out_act="tanh")
        self.H_eat = MLP([z_dim + n_actions, 64, 1], lr)
        self.H_death = MLP([z_dim + n_actions, 32, 1], lr)
        self.H_dist = MLP([z_dim + n_actions, 64, 1], lr)

    @staticmethod
    def _hard_copy(src, dst):
        dst.W = [w.copy() for w in src.W]
        dst.b = [b.copy() for b in src.b]

    def _nets(self):
        return [("E", self.E), ("Et", self.E_t), ("D", self.D),
                ("He", self.H_eat), ("Hd", self.H_death), ("Hs", self.H_dist)]

    @staticmethod
    def _onehot(actions, n_actions):
        a = np.asarray(actions).reshape(-1)
        oh = np.zeros((len(a), n_actions), DTYPE)
        oh[np.arange(len(a)), a] = 1.0
        return oh

    def encode(self, grid):
        """grid: (6,H,W)、(N,6,H,W) 或 (N,600)。返回 (N,64) 隐状态。"""
        arr = np.asarray(grid, DTYPE)
        if arr.ndim == 3:
            arr = arr[None]
        return self.E.forward(arr.reshape(arr.shape[0], -1))

    def encode_single(self, grid):
        return self.encode(grid)

    def step(self, z, actions):
        x = np.concatenate([np.asarray(z, DTYPE),
                            self._onehot(actions, self.n_actions)], axis=1)
        return self.D.forward(x)

    def heads(self, z, actions):
        """返回 (p_eat, p_death, dist)，均为 (N,) float32。"""
        x = np.concatenate([np.asarray(z, DTYPE),
                            self._onehot(actions, self.n_actions)], axis=1)
        p_eat = sigmoid(self.H_eat.forward(x)[:, 0])
        p_death = sigmoid(self.H_death.forward(x)[:, 0])
        dist = np.clip(self.H_dist.forward(x)[:, 0], 0.0, 1.0)
        return p_eat.astype(DTYPE), p_death.astype(DTYPE), dist.astype(DTYPE)

    def update(self, grid, action, next_grid, eat, death, dist):
        """一个 batch 的联合更新，返回各项损失用于诊断。"""
        n = len(grid)
        g = np.asarray(grid, DTYPE).reshape(n, -1)
        g2 = np.asarray(next_grid, DTYPE).reshape(n, -1)
        oh = self._onehot(action, self.n_actions)
        y_eat = np.asarray(eat, DTYPE).reshape(-1)
        y_death = np.asarray(death, DTYPE).reshape(-1)
        y_dist = np.asarray(dist, DTYPE).reshape(-1)

        for _, net in self._nets():
            net.zero_grad()

        z = self.E.forward(g)
        z_target = self.E_t.forward(g2)          # 停止梯度的目标
        x = np.concatenate([z, oh], axis=1)

        # 1) 一致性：D(z,a) 预测下一观测的编码
        z_pred = self.D.forward(x)
        g_z = 2.0 * (z_pred - z_target) / n
        g_from_d = self.D.backward(g_z)[:, :self.z_dim]

        # 2) 三个后果头，同时把对 z 的梯度按比例回传编码器
        g_heads = np.zeros((n, self.z_dim), DTYPE)
        logit_e = self.H_eat.forward(x)[:, 0]
        p_e = sigmoid(logit_e)
        w_e = np.where(y_eat > 0.5, self.eat_pos_weight, 1.0)
        g_heads += self.H_eat.backward(
            ((p_e - y_eat) * w_e / n).reshape(-1, 1))[:, :self.z_dim]

        logit_d = self.H_death.forward(x)[:, 0]
        p_d = sigmoid(logit_d)
        w_d = np.where(y_death > 0.5, self.death_pos_weight, 1.0)
        g_heads += self.H_death.backward(
            ((p_d - y_death) * w_d / n).reshape(-1, 1))[:, :self.z_dim]

        d_pred = self.H_dist.forward(x)[:, 0]
        g_heads += self.H_dist.backward(
            (2.0 * (d_pred - y_dist) / n).reshape(-1, 1))[:, :self.z_dim]

        # 3) 编码器：一致性目标 + 头梯度（可调权重）
        self.E.backward(g_from_d + self.head_grad_scale * g_heads)

        for tag, net in self._nets():
            if tag == "Et":
                continue
            net.clip_grads(5.0)
            net.adam_step()

        # 4) EMA 目标编码器
        for i in range(len(self.E.W)):
            self.E_t.W[i] = ((1 - self.ema_tau) * self.E_t.W[i]
                             + self.ema_tau * self.E.W[i])
            self.E_t.b[i] = ((1 - self.ema_tau) * self.E_t.b[i]
                             + self.ema_tau * self.E.b[i])

        return {
            "consistency": float(np.mean((z_pred - z_target) ** 2)),
            "eat_bce": float(-np.mean(y_eat * np.log(p_e + 1e-8)
                                      + (1 - y_eat) * np.log(1 - p_e + 1e-8))),
            "death_bce": float(-np.mean(y_death * np.log(p_d + 1e-8)
                                        + (1 - y_death) * np.log(1 - p_d + 1e-8))),
            "dist_mae": float(np.mean(np.abs(d_pred - y_dist))),
            "eat_acc": float(np.mean((p_e > 0.5) == (y_eat > 0.5))),
            "death_recall": (float(np.mean(p_d[y_death > 0.5] > 0.5))
                             if np.any(y_death > 0.5) else float("nan")),
        }

    def save(self, path):
        data = {}
        for tag, net in self._nets():
            for i in range(len(net.W)):
                data[f"{tag}_W{i}"] = net.W[i]
                data[f"{tag}_b{i}"] = net.b[i]
        np.savez(path, **data)

    def load(self, path):
        data = np.load(path)
        for tag, net in self._nets():
            for i in range(len(net.W)):
                net.W[i] = data[f"{tag}_W{i}"].copy()
                net.b[i] = data[f"{tag}_b{i}"].copy()
