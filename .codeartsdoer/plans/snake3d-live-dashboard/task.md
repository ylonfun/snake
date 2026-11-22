# 实时可视化实施任务

## T1: AI 自动演示与训练指标后端

- **Objective**: 让网页后端加载最优追鼠基因、支持 AI/人工切换并提供只读逐代指标 API。
- **Requirements**: R1, R2, R3, R4
- **Write set**: `snake3d/webapp.py`
- **Provides**: C-DEMO@1, C-METRICS@1 (design.md §2.2)
- **Consumes**: 现有 `snake3d.evolve.load_genome()`、`_policy_action()` 与 `Snake3DEnv`
- **Blocked by**: none
- **Deliverable**: 基因加载与降级逻辑、AI 节拍动作、模式消息、快照策略元数据、`/api/evolution` 和对应启动参数。

## T2: 实时三维演示控制与训练仪表盘

- **Objective**: 在网页中提供 AI/人工切换、猎物状态显示、逐代曲线与最新训练指标。
- **Requirements**: R1, R2, R3, R4
- **Write set**: `snake3d/web/index.html`, `snake3d/web/style.css`, `snake3d/web/app.js`, `snake3d/web/dashboard.js`
- **Provides**: 实时可视化用户界面
- **Consumes**: C-DEMO@1, C-METRICS@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: 控制模式按钮与状态、猎物状态 HUD、原生 Canvas 逐代曲线、2 秒指标轮询、更新时间和错误状态显示。