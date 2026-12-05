# 紧凑猫模型实施任务

## T1: 紧凑猫配置、MJCF 与环境适配

- **Objective**: 实现默认单体猫模型、显式 chain 兼容模式和无蛇形关节的环境行为。
- **Requirements**: R1, R2
- **Write set**: `snake3d/config.py`, `snake3d/model.py`, `snake3d/env.py`
- **Provides**: C-CAT-MODEL@1 (design.md §2.2)
- **Consumes**: none
- **Blocked by**: none
- **Deliverable**: `body_model` 配置与校验、19 维默认观测、紧凑猫 MJCF、无装饰碰撞的主体模型，以及猫模式下仅 drive/steer 的物理控制。

## T2: 网页与俯视猫形显示

- **Objective**: 将 Three.js 和 pygame 的角色显示从多节蛇形链改为完整紧凑猫。
- **Requirements**: R3
- **Write set**: `snake3d/web_state.py`, `snake3d/web/scene.js`, `demo_pursuit.py`
- **Provides**: C-CAT-VIEW@1 (design.md §2.2)
- **Consumes**: C-CAT-MODEL@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: `body_model` 快照字段、Three.js 组合猫模型、旧链式显示兼容，以及 pygame 椭圆身体/头/耳/腿/尾巴绘制。

## T3: 新模型训练元数据与候选路径

- **Objective**: 为新猫模型训练提供独立产物目录、默认候选和基因模型版本校验。
- **Requirements**: R2, R4
- **Write set**: `snake3d/evolve.py`
- **Provides**: C-CAT-TRAIN@1 (design.md §2.2)
- **Consumes**: C-CAT-MODEL@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: `artifacts/evolution_catmodel_v1` 默认候选、`body_model` NPZ 元数据、加载时模型不匹配错误，以及旧产物保留逻辑。