# 进化引导实施任务

## T1: 大种群进化与成功轨迹采集

- **Objective**: 实现线性基因策略、并行捕食适应度评估、精英/变异/新血选择、未见种子成功率评估和成功回放保存。
- **Requirements**: R1, R2, R3, R4
- **Write set**: `snake3d/evolve.py`
- **Provides**: C-EVO@1 (design.md §2.2)
- **Consumes**: 现有 `Snake3DConfig`、`stage_overrides()`、`Snake3DEnv`
- **Blocked by**: none
- **Deliverable**: `python -m snake3d.evolve` 完整训练入口，以及 `best_genome.npz`、`evolution_metrics.json`、`successful_replay.npz` 三类产物。

## T2: 追食本能基因与方位交互特征

- **Objective**: 修复纯线性基因无法表达追逐交互且缺少初始成功个体的问题，引入方位特征和可遗传追食本能初始化。
- **Requirements**: R1, R2, R3
- **Write set**: `snake3d/evolve.py`
- **Provides**: C-INSTINCT@1 (design.md §2.2)
- **Consumes**: C-EVO@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: `bearing_v1` 特征、追食本能基准基因、按比例变异的初始种群、基因文件版本元数据和兼容性校验。
## T2: 追食本能基因与方位交互特征

- **Objective**: 修复纯线性基因无法表达追逐交互且缺少初始成功个体的问题，引入方位特征和可遗传追食本能初始化。
- **Requirements**: R1, R2, R3
- **Write set**: `snake3d/evolve.py`
- **Provides**: C-INSTINCT@1 (design.md §2.2)
- **Consumes**: C-EVO@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: `bearing_v1` 特征、追食本能基准基因、按比例变异的初始种群、基因文件版本元数据和兼容性校验。