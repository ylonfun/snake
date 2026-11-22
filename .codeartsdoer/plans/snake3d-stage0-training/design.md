# Snake3D 第0步：最简环境训练管线

## 1. Requirements

### R1: 可复现的阶段消融配置
系统应允许通过配置关闭障碍、区域和生理消耗，使第0步环境只包含蛇、移动苹果、地面和围墙。
- When 使用 `stage0`，the system shall 禁用 obstacle geoms、全部区域效果和能量/疲劳/健康消耗。
- The system shall 默认保持 `full` 行为与现有环境一致，不改变观测/info 字段结构。

### R2: 可判定的训练成效
系统应在 PPO 训练中用独立评估环境定期测量捕食成功率、平均捕获数和回合长度。
- When 评估完成，the system shall 记录指标到 JSON 并保存当前最优模型。
- Where 设置目标成功率，the system shall 在连续两次评估达标后提前停止并保存最终模型。
- The system shall 区分训练环境步数和评估环境步数，评估不消耗训练预算。

### R3: 真实训练执行
系统应安装 CPU 版 PyTorch 与 Stable-Baselines3，先进行短程冒烟训练，再进行后台正式训练。
- The system shall 不伪造成功率；所有指标来自实际评估回合。

## 2. Technical Design

### 2.1 Architecture and Implementation Boundaries

`Snake3DConfig` 增加三个布尔开关，默认 True。`build_mujoco_xml` 根据开关省略 `obstacle_*` 和 `zone_*`，围墙始终保留。`Snake3DEnv` 在 zones 关闭时 `_zone_at` 恒为 `none` 且无区域奖励；physiology 关闭时 health/energy/fatigue 恒为 1/1/0，`death_cause` 恒为 None，避免第0步出现非碰撞死亡。stage0 保留移动/逃跑苹果（0.45 m/s，蛇 1.2 m/s），最大回合步数截断逻辑不变。

`train_ppo.py` 新增 `--stage/--eval-freq/--eval-episodes/--target-success-rate/--n-envs/--run-name`。评估环境使用同 stage 配置和 `seed+1000`，每个评估回合用确定性策略。成功率定义为 `captures>=1` 的评估回合比例。指标 JSON 与最优模型放在 `save_path` 同目录。

### 2.2 Interface Contracts

### C-STAGE@1: 阶段开关
- Provider / Consumers: `snake3d.config`、`snake3d.model`、`snake3d.env` / `snake3d.train_ppo` 及全部现有调用方; Requirements: R1
- Public surface: `Snake3DConfig` 新增字段 `enable_obstacles:bool=True`、`enable_zones:bool=True`、`enable_physiology:bool=True`；模块级 `STAGES:dict[str,dict[str,bool]]` 含 `"stage0": {"enable_obstacles":False,"enable_zones":False,"enable_physiology":False}` 与 `"full": {}`；`stage_overrides(stage:str)->dict[str,bool]` 返回对应字典的拷贝，未知 stage 抛 `ValueError`。
- Environment semantics: `enable_obstacles=False` 时无 `obstacle_*` geom；`enable_zones=False` 时无 `zone_*` geom、`_zone_at()` 返回 `"none"`、无区域奖励；`enable_physiology=False` 时 `_update_physiology()` 不产生消耗或恢复，health/energy/fatigue 保持 1.0/1.0/0.0，`death_cause` 为 None。观测维度、顺序、info 键不变。
- Failure semantics: 开关组合均不得改变模型命名合同中仍存在的实体；缺失 zone geom 不得导致 `_geom_id` 异常或碰撞误判。
- Interaction semantics / status: 纯配置切换；相同 seed/action 序列在同一开关组合下可复现；READY。

### C-TRAIN@1: 训练与评估入口
- Provider / Consumers: `snake3d.train_ppo` / 用户命令行; Requirements: R2, R3
- Public surface: 现有参数保留，新增 `--stage {stage0,full}`（默认 full）、`--n-envs int`（默认1）、`--eval-freq int`（默认10000，0 关闭）、`--eval-episodes int`（默认10）、`--target-success-rate float`（默认 None，范围 0～1）、`--run-name str`（默认等于 stage）。
- Outputs: `save_path` 最终模型；同目录 `<stem>_best.zip` 评估最优模型；`<stem>_metrics.json` 结构为 `{"stage":str,"seed":int,"evaluations":[{"timesteps":int,"success_rate":float,"mean_captures":float,"mean_episode_length":float,"mean_reward":float}],"stopped_early":bool}`。
- Failure semantics: 非法 stage/target 范围由 parser.error 拒绝；评估异常不静默记为成功；早停也保存最终模型和 metrics。
- Interaction semantics / status: `n_envs>1` 使用 SubprocVecEnv 且保留 `if __name__ == "__main__"` 保护；评估环境独立于训练环境并始终关闭；READY。

### C-SHAPE@1: 接近进度塑形奖励
- Provider / Consumers: `snake3d.config`、`snake3d.env`、`snake3d.train_ppo` / 训练命令行; Requirements: R2, R3
- Public surface: `Snake3DConfig` 追加字段 `progress_shaping:float=0.0`；`train_ppo` 新增 `--progress-shaping float`（默认 0.0，非法负值/非有限由 parser.error 拒绝）。
- Reward semantics: 当权重 `w>0`，每次 `step` 的奖励增加 `w*(previous_distance-new_distance)`，距离为蛇头到苹果的欧氏距离；previous 在物理推进前测量，new 在物理与猎物更新后测量。捕获当步 progress 项为 0，避免苹果重定位产生虚假负奖励；`reset` 不产生塑形；zones/physiology 开关不改变该公式。
- Observability: metrics JSON 顶层增加 `"progress_shaping":float`，其余字段不变。
- Failure semantics: `w=0` 时奖励与之前完全一致；捕获/死亡/截断判定不受塑形影响。
- Interaction semantics / status: 纯奖励整形，不改变观测、动作或终止语义；同 seed/action 在相同 w 下可复现；READY。

### 2.3 Service Interaction Matrix & Open Decisions

| Caller | Callee | Method | Transaction boundary | Lock order | Idempotency / boundary semantics |
| --- | --- | --- | --- | --- | --- |
| train_ppo | config | `stage_overrides()`、`Snake3DConfig(**overrides)` | 不可变配置创建 | 无锁 | 同 stage 产生同开关组合 |
| train_ppo | env | `reset/step/close`（训练与评估实例独立） | 每环境独立回合 | 无跨实例锁 | 评估不影响训练 RNG/步数 |
| env | model | `build_mujoco_xml(config)` | 纯 XML 生成 | 无锁 | 同配置同 XML，无缺失 geom 引用错误 |

开放项仅为正式训练总步数与目标成功率，由 leader 根据冒烟吞吐决定，不影响代码合同。