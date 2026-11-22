# Snake3D MVP 实施任务

## T1: 三维配置与 MuJoCo 模型

- **Objective**: 建立新版包的不可变配置、观测维度约定和完整 MJCF 场景生成器。
- **Requirements**: R1, R2, R3, R6
- **Write set**: `snake3d/__init__.py`, `snake3d/config.py`, `snake3d/model.py`
- **Provides**: C-CONFIG@1, C-MODEL@1 (design.md §2.2)
- **Consumes**: none
- **Blocked by**: none
- **Deliverable**: `Snake3DConfig`、公共命名常量、`observation_dim()` 与 `build_mujoco_xml()`，提供多节蛇、根运动/身体执行器、头部相机、猎物 mocap、障碍和三类区域的三维模型定义。

## T2: 动态生态 Gymnasium 环境

- **Objective**: 实现低维观测、连续高层动作、物理推进、移动猎物、生理状态与奖励/终止规则。
- **Requirements**: R1, R2, R4
- **Write set**: `snake3d/env.py`
- **Provides**: C-ENV@1 (design.md §2.2)
- **Consumes**: C-CONFIG@1, C-MODEL@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: `Snake3DEnv` 及确定性复位、逐动作状态转移、猎物逃跑/游走、捕食重定位、区域效果和结构化 info，供 GUI 与两个训练入口共用。

## T3: 手势控制与交互扩展接口

- **Objective**: 建立不依赖具体摄像头库的帧源、识别器、统一控制命令和可注册物体交互路由。
- **Requirements**: R5
- **Write set**: `snake3d/controls.py`, `snake3d/interactions.py`
- **Provides**: C-CONTROL@1 (design.md §2.2)
- **Consumes**: C-ENV@1 (design.md §2.2，仅类型边界)
- **Blocked by**: none
- **Deliverable**: `ControlCommand`、`InteractionCommand`、`GestureInputAdapter`、`InteractionRouter` 和相关 Protocol/结果类型，后续可注入摄像头手势与摘取、触碰、拨动处理器且默认无设备副作用。

## T4: 双相机三维演示

- **Objective**: 实现自由/蛇头相机、GLFW 渲染和键盘鼠标人工操作，并接入手势输入与交互路由边界。
- **Requirements**: R1, R3, R5, R6
- **Write set**: `snake3d/cameras.py`, `snake3d/viewer.py`, `snake3d/play.py`
- **Provides**: C-PLAY@1 (design.md §2.2)
- **Consumes**: C-CONFIG@1, C-MODEL@1, C-ENV@1, C-CONTROL@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: `CameraController`、三维查看器与 `main()` 演示入口，提供 `Tab` 视角切换、自由相机六自由度移动、蛇头视角、方向键运动、休息/复位/退出及可选外部控制命令处理。

## T5: PyTorch 世界模型与经验训练

- **Objective**: 用 PyTorch 实现动作条件隐空间单步世界模型和从真实环境经验训练/保存检查点的命令入口。
- **Requirements**: R4
- **Write set**: `snake3d/torch_models.py`, `snake3d/train_world_model.py`
- **Provides**: `snake3d.torch_models.SnakeWorldModel` 与 `snake3d.train_world_model.main()`
- **Consumes**: C-CONFIG@1, C-ENV@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: 编码器、GRU 动力学、下一观测/奖励/终止/事件/生理增量预测头，以及无渲染经验收集、batch 自动求导更新、验证集损失输出和 `.pt` 检查点保存流程。

## T6: PPO 基线与独立启动配置

- **Objective**: 提供无渲染 PPO 连续控制训练入口、新版依赖清单和统一三维演示启动脚本。
- **Requirements**: R4, R6
- **Write set**: `snake3d/train_ppo.py`, `snake3d/requirements.txt`, `snake3d/__main__.py`, `run_snake3d.py`
- **Provides**: `snake3d.train_ppo.main()` 与新版安装/启动入口
- **Consumes**: C-CONFIG@1, C-ENV@1, C-PLAY@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: Stable-Baselines3 PPO 参数化训练与模型保存命令、PyTorch/MuJoCo/Gymnasium/GLFW 依赖声明，以及 `python run_snake3d.py` 和 `python -m snake3d` 两种人工演示入口。