# Phase 1A 实施任务

## T1: 脚本老鼠与生态环境集成

- **Objective**: 新增可复现的老鼠状态机、猎物配置、MJCF 外观/巢穴和环境捕获集成，同时保持苹果兼容。
- **Requirements**: R1, R2
- **Write set**: `snake3d/config.py`, `snake3d/prey.py`, `snake3d/model.py`, `snake3d/env.py`
- **Provides**: C-PREY@1 (design.md §2.2)
- **Consumes**: none
- **Blocked by**: none
- **Deliverable**: `MouseState`、`ScriptedMouse`、猎物配置字段、老鼠/苹果双模式环境、巢穴休息安全与重定位行为，以及扩展后的 `prey_type/prey_state` info。

## T2: 网页老鼠显示与启动模式

- **Objective**: 让网页服务支持老鼠/苹果启动选择，并在 Three.js 中显示猎物类型、状态和巢穴。
- **Requirements**: R3
- **Write set**: `snake3d/webapp.py`, `snake3d/web_state.py`, `snake3d/web/scene.js`
- **Provides**: C-WEB-PREY@1 (design.md §2.2)
- **Consumes**: C-PREY@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: `--prey-type` 启动参数、扩展快照、老鼠椭球外观、巢穴圆形区域和默认老鼠网页模式。

## T3: 通用基因评估器

- **Objective**: 提供对现有或后续基因进行固定种子、指定猎物类型评估的统一命令和 JSON 产物。
- **Requirements**: R4
- **Write set**: `snake3d/evaluate_genome.py`
- **Provides**: C-EVAL@1 (design.md §2.2)
- **Consumes**: C-PREY@1 (design.md §2.2)、现有 `snake3d.evolve.load_genome()` 与 `_run_episode()`
- **Blocked by**: none
- **Deliverable**: `python -m snake3d.evaluate_genome` 命令行入口、成功率/平均捕获/平均适应度指标、逐回合捕获列表和可选 JSON 文件输出。
## T4: 进化训练猎物类型参数

- **Objective**: 让进化训练通过命令行选择苹果或老鼠，并在基因与逐代指标中记录猎物类型。
- **Requirements**: R1, R2, R4
- **Write set**: `snake3d/evolve.py`
- **Provides**: C-EVO-PREY@1 (design.md §2.2)
- **Consumes**: C-PREY@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: `--prey-type` 训练参数、worker 与独立评估共用配置、基因和指标中的猎物类型元数据。