# 第0步训练实施任务

## T1: 环境阶段消融开关

- **Objective**: 为配置、MJCF 生成和环境规则增加可复现的阶段开关，使 stage0 成为蛇+移动苹果+地面/围墙的最简环境。
- **Requirements**: R1
- **Write set**: `snake3d/config.py`, `snake3d/model.py`, `snake3d/env.py`
- **Provides**: C-STAGE@1 (design.md §2.2)
- **Consumes**: none
- **Blocked by**: none
- **Deliverable**: 三个布尔配置字段、`STAGES/stage_overrides()`、按开关省略障碍与区域 geom 的 XML、区域/生理关闭时的环境行为，且 full 模式与现有行为兼容。

## T2: PPO 评估与达标训练

- **Objective**: 为 PPO 训练增加阶段选择、独立评估、成功率指标、最优模型保存、多环境选项和达标早停。
- **Requirements**: R2, R3
- **Write set**: `snake3d/train_ppo.py`
- **Provides**: C-TRAIN@1 (design.md §2.2)
- **Consumes**: C-STAGE@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: 扩展后的 CLI、定期确定性评估回调、`_metrics.json` 与 `_best.zip` 产物、连续两次达标早停和资源关闭逻辑。
## T3: 接近进度塑形奖励

- **Objective**: 通过可配置的接近进度塑形解决稀疏奖励下 PPO 无正样本的问题，同时保持默认奖励不变。
- **Requirements**: R2, R3
- **Write set**: `snake3d/config.py`, `snake3d/env.py`, `snake3d/train_ppo.py`
- **Provides**: C-SHAPE@1 (design.md §2.2)
- **Consumes**: C-STAGE@1, C-TRAIN@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: `progress_shaping` 配置与 CLI、捕获安全的距离进度奖励和 metrics 中的权重记录。