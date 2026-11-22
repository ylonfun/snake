# Snake3D MVP 设计

## 1. Requirements

### R1: 三维多节蛇物理环境
系统应提供独立于旧二维项目的 MuJoCo 三维地面场景，包含 8 节默认蛇身、障碍物和可由高层动作驱动的平面运动。
- When 调用者创建环境并执行复位，the system shall 创建蛇身、关节、执行器、猎物、障碍与三类区域，并返回固定结构的低维观测。
- While 蛇处于存活状态，when 调用者提交 `(turn, speed, rest)` 动作，the system shall 推进物理仿真并更新蛇身运动。

### R2: 动态生态与生存规则
系统应提供移动猎物、危险区、一次性奖励区、休息区，以及健康、能量和疲劳状态。
- When 蛇头进入捕食距离，the system shall 记录捕获、补充能量并在其他位置生成猎物。
- While 蛇位于危险区，the system shall 持续降低健康；当健康或能量耗尽时终止回合。
- While 蛇在休息区低速休息，the system shall 恢复能量并降低疲劳，且不提供可无限刷取的区域正奖励。
- When 回合达到步数上限，the system shall 返回 `truncated=True`，并区分健康/能量导致的 `terminated=True`。

### R3: 双视角与人工操作
系统应提供外部六自由度观察相机和蛇头第一人称相机，并允许运行时切换。
- When 用户按 `Tab`，the system shall 在自由相机和蛇头相机之间切换。
- While 自由相机激活，when 用户使用鼠标与 `W/A/S/D/Q/E`，the system shall 旋转或平移观察相机而不改变蛇的动作。
- While 蛇头相机激活，the system shall 使用 MuJoCo 中绑定蛇头的命名相机。
- When 用户使用方向键、空格、`R`、`Esc`，the system shall 分别控制转向/速度、休息、复位和退出。

### R4: PyTorch 学习底座
系统应使用 PyTorch 提供世界模型网络、监督式经验训练入口和 PPO 无模型基线入口。
- When 用户启动世界模型训练命令，the system shall 从环境收集经验、通过自动求导更新网络并保存 PyTorch 检查点。
- When 用户启动 PPO 命令，the system shall 在低维观测上训练连续动作策略并保存模型，训练过程不启动渲染。
- The system shall 将真实训练与演示分开，不声称未执行的长期训练已经完成。

### R5: 摄像头手势与场景交互扩展口
系统应提供与具体摄像头/手势库解耦的输入与交互接口，默认不打开摄像头。
- Where 后续接入摄像头帧源和手势识别器，the system shall 能把识别结果转换为统一控制命令，无需改写环境或训练代码。
- When 控制命令携带摘取、触碰或拨动交互，the system shall 将其交给可注册的场景交互路由器。
- If 未安装摄像头依赖或未注册具体物体交互，the system shall 保持现有游戏与训练可用，并返回未处理结果而非隐式开启设备。

### R6: 独立依赖与启动方式
系统应把新版代码放在 `snake3d` 包中，保留旧 NumPy 二维项目，并提供独立依赖清单和启动入口。
- When 用户安装新版依赖，the system shall 提供三维演示、PPO 训练和世界模型训练三个命令入口。
- The system shall 不要求旧二维训练脚本改用 PyTorch。

## 2. Technical Design

### 2.1 Architecture and Implementation Boundaries

`snake3d.config/model` 负责不可变配置和 MJCF；`env` 负责 Gymnasium 状态机、猎物与生理规则；`cameras/viewer/play` 负责 GLFW 显示和人工控制；`controls/interactions` 定义未来摄像头与物体交互边界；`torch_models/train_world_model` 提供 PyTorch 单步隐空间世界模型；`train_ppo` 提供 Stable-Baselines3 基线。环境低维训练不渲染，自由相机不作为智能体观测。

首版采用平面根关节 `root_x/root_y/root_yaw` 加身体 yaw 关节，根速度执行器实现可控高层运动，身体位置执行器产生 serpenoid 波动。这是三维渲染与接触场景中的地面爬行抽象，不是软体、攀爬或全关节力矩生物仿真。实际摄像头识别、山水花草柳枝资产及其物理交互、视觉 DreamerV3、TD-MPC2 和长期训练不在本轮实现范围。

### 2.2 Interface Contracts

### C-CONFIG@1: 配置与观测维度
- Provider / Consumers: `snake3d.config` / `snake3d.model`、`snake3d.env`、`snake3d.torch_models`、`snake3d.train_ppo`、`snake3d.train_world_model`; Requirements: R1, R2, R4
- Public surface: `snake3d.config.Snake3DConfig` 为 frozen dataclass，字段及默认值依次为 `n_segments:int=8`、`arena_half_size:float=8.0`、`timestep:float=0.02`、`frame_skip:int=5`、`max_episode_steps:int=2000`、`segment_length:float=0.42`、`segment_radius:float=0.12`、`max_turn_rate:float=1.8`、`max_speed:float=1.2`、`prey_radius:float=0.22`、`capture_distance:float=0.38`、`prey_speed:float=0.45`、`zone_radius:float=1.1`、`hazard_center:tuple[float,float]=(2.5,2.0)`、`reward_center:tuple[float,float]=(-3.0,2.5)`、`rest_center:tuple[float,float]=(-2.5,-2.5)`；`observation_dim(config:Snake3DConfig)->int` 返回 `2*config.n_segments+18`；常量 `HEAD_CAMERA_NAME="head_camera"`、`PREY_BODY_NAME="prey"`。
- Ownership: provider 写 `snake3d/config.py`；上述 consumers 各写自己的同名模块，不改 config。
- Failure semantics: 配置在 `__post_init__` 中对 `n_segments<4`、非正尺寸/步数/速度、`frame_skip<1` 抛 `ValueError`；构造失败无副作用。
- Interaction semantics / status: 配置不可变；观测维度只由节数决定，同一配置重复调用结果相同；READY。

### C-MODEL@1: MuJoCo XML 与命名实体
- Provider / Consumers: `snake3d.model` / `snake3d.env`、`snake3d.viewer`; Requirements: R1, R2, R3
- Public surface: `build_mujoco_xml(config:Snake3DConfig)->str` 返回可由 `mujoco.MjModel.from_xml_string` 加载的 MJCF。必须包含根关节 `root_x/root_y/root_yaw`，身体 `segment_0...segment_{n-1}`，身体 yaw 关节 `joint_1...joint_{n-1}`，执行器顺序为 `drive_x/drive_y/steer/bend_1...bend_{n-1}`，固定头部相机名使用 `HEAD_CAMERA_NAME`，唯一 mocap 猎物体使用 `PREY_BODY_NAME`，区域 geom 为 `zone_hazard/zone_reward/zone_rest`，地面 geom 为 `ground`。
- Ownership: provider 写 `snake3d/model.py`；consumer 写 `snake3d/env.py` 与 `snake3d/viewer.py`。
- Failure semantics: 无效配置直接抛 `ValueError`；函数不创建文件、不修改全局 MuJoCo 状态。
- Interaction semantics / status: 相同配置生成相同 XML；`drive_x/drive_y` 为世界系线速度目标，`steer` 为 yaw 速度目标，`bend_*` 为关节位置目标；区域为非碰撞 geom，猎物为唯一 `data.mocap_pos[0]` 对应物体；READY。

### C-ENV@1: Gymnasium 环境
- Provider / Consumers: `snake3d.env` / `snake3d.play`、`snake3d.viewer`、`snake3d.train_ppo`、`snake3d.train_world_model`、`snake3d.interactions`; Requirements: R1, R2, R4, R5
- Public surface: `class Snake3DEnv(gymnasium.Env)`，构造 `Snake3DEnv(config:Snake3DConfig|None=None)`；公开属性 `config`、`model:mujoco.MjModel`、`data:mujoco.MjData`、`action_space:gymnasium.spaces.Box(shape=(3,))`、`observation_space:gymnasium.spaces.Box`；方法 `reset(*,seed:int|None=None,options:dict|None=None)->tuple[np.ndarray,dict]`、`step(action:np.ndarray)->tuple[np.ndarray,float,bool,bool,dict]`、`close()->None`。
- Observation: `np.float32`，长度调用 `observation_dim(config)`，顺序为头位置归一化 `x,y`、朝向 `sin,cos`、头速度 `vx,vy`、各 `joint_i` 的角度与速度、猎物相对头位置 `dx,dy` 与猎物速度 `vx,vy`、`health,energy,fatigue`、上一动作 `turn,speed,rest`、当前区域 one-hot `none,hazard,reward,rest`；所有内部量归一到 `[0,1]`，观测无 NaN/Inf。
- Action / info: 动作顺序为 `[turn,speed,rest]`，范围 `turn=[-1,1]`、`speed=[0,1]`、`rest=[0,1]`，`rest>0.5` 表示休息；`info` 必含 `steps:int`、`captures:int`、`health:float`、`energy:float`、`fatigue:float`、`zone:str`（`none|hazard|reward|rest`）、`reward_zone_claimed:bool`、`collision:bool`、`death_cause:str|None`。
- Ownership: provider 只写 `snake3d/env.py`；consumers 不写该文件。
- Failure semantics: 非 `(3,)` 或含非有限数的动作抛 `ValueError`；有限越界动作裁剪到 action space。已终止回合再次 `step` 抛 `RuntimeError`，要求调用者复位。`close()` 幂等。
- Interaction semantics / status: 每次 `step` 先应用动作，再推进 `frame_skip` 个物理步，随后更新猎物、区域和生理状态并计算奖励；捕获 `+10`、首次奖励区 `+2`、死亡 `-10`、普通步成本 `-0.01`，休息区只改变生理量不逐步加分；奖励区每回合最多领取一次。`reset` 清空捕获、区域领取、死亡原因和内部状态；固定 seed 与动作序列产生相同逻辑状态；READY。

### C-CONTROL@1: 手势输入与场景交互
- Provider / Consumers: `snake3d.controls`、`snake3d.interactions` / `snake3d.play`、后续摄像头模块; Requirements: R3, R5
- Public surface: `controls.ControlCommand` 为 dataclass，字段 `turn:float=0.0`、`speed:float=0.0`、`rest:bool=False`、`reset:bool=False`、`toggle_camera:bool=False`、`quit:bool=False`、`camera_move:tuple[float,float,float]=(0.0,0.0,0.0)`、`camera_rotate:tuple[float,float]=(0.0,0.0)`、`interaction:InteractionCommand|None=None`。`InteractionCommand` 字段为 `kind:Literal["pick","touch","poke"]`、`origin:tuple[float,float,float]`、`direction:tuple[float,float,float]`、`confidence:float=1.0`。`FrameSource.read()->tuple[bool,np.ndarray]`、`GestureRecognizer.recognize(frame:np.ndarray)->ControlCommand|None` 为 Protocol；`GestureInputAdapter(frame_source:FrameSource,recognizer:GestureRecognizer)` 提供 `poll()->ControlCommand|None` 和 `close()->None`。
- Interaction routing: `interactions.InteractionResult` 字段为 `handled:bool`、`object_name:str|None=None`、`message:str=""`；`InteractionHandler=Callable[[InteractionCommand,Snake3DEnv],InteractionResult]`；`InteractionRouter.register(kind:Literal["pick","touch","poke"],handler:InteractionHandler)->None`、`dispatch(command:InteractionCommand,env:Snake3DEnv)->InteractionResult`。
- Ownership: provider 写 `snake3d/controls.py` 与 `snake3d/interactions.py`；consumer 写 `snake3d/play.py`，后续模块只实现 Protocol。
- Failure semantics: 帧读取失败或识别器返回 `None` 时 `poll()` 返回 `None`；识别异常不得隐式重开摄像头。未注册 kind 时返回 `InteractionResult(False,None,"no handler registered")`；重复注册同一 kind 以后注册者替换前者。
- Interaction semantics / status: adapter 不 import OpenCV/MediaPipe、不自行实例化摄像头；`close()` 只调用传入 frame source 的 `close()`（若存在）且幂等。路由器和环境复位均不隐式清空调用者注册的 handler，handler 自己声明并恢复对环境的修改；READY。

### C-PLAY@1: 演示入口
- Provider / Consumers: `snake3d.play` / 根目录 `run_snake3d.py`、`snake3d.__main__`; Requirements: R3, R5, R6
- Public surface: `main()->None` 创建 `Snake3DEnv`、GLFW 查看器和可选输入源并运行人工演示；`run_snake3d.py` 与 `python -m snake3d` 均只调用此函数。
- Ownership: provider 写 `snake3d/play.py`、`snake3d/cameras.py`、`snake3d/viewer.py`；consumer 写 `run_snake3d.py` 与 `snake3d/__main__.py`。
- Failure semantics: 无显示服务器或 GLFW 初始化失败时抛带明确三维显示依赖说明的 `RuntimeError`；失败前已创建的环境必须 `close()`。
- Interaction semantics / status: 每次只渲染当前相机；`Tab` 切换不改变环境状态，自由相机移动不改变动作；未注入手势源不会访问摄像头；READY。

### 2.3 Service Interaction Matrix & Open Decisions

| Caller | Callee | Method | Transaction boundary | Lock order | Idempotency / boundary semantics |
| --- | --- | --- | --- | --- | --- |
| env / viewer / trainers | config | `Snake3DConfig()`、`observation_dim()` | 不可变值对象，无事务 | 无锁，单线程环境实例 | 相同参数结果相同；非法参数在写入任何状态前失败 |
| env | model | `build_mujoco_xml(config)` | 单次纯函数调用 | 无锁 | 重复调用生成相同 XML，不共享可变模型 |
| play / viewer / trainers | env | `reset()`、`step()`、`close()` | 每个环境实例独立；`step` 完成全部物理与逻辑更新后才返回 | 无跨实例锁；同一实例不并发调用 | `reset` 重置完整回合；终止后拒绝 `step`；`close` 幂等 |
| play | interactions | `InteractionRouter.dispatch()` | 单个 handler 同步执行，异常向演示入口传播 | 无锁；不得从 handler 并发调用同一 env | 未注册返回未处理；重复 dispatch 的副作用由具体 handler 自行保证 |
| future gesture source | controls | `GestureInputAdapter.poll()`、`close()` | 单帧读取与识别 | 无锁 | 无新命令返回 `None`；不自动重试/打开设备；`close` 幂等 |
| run_snake3d / `python -m snake3d` | play | `main()` | 完整 GUI 生命周期 | 无锁，单实例 | 每次调用创建新环境，退出时释放资源 |

无跨任务数据库、网络服务或后台写入。后续摄像头品牌、手势模型、花草水体资产和具体交互物理尚未选型；现有 Protocol 不预设这些依赖，不影响本轮 READY 合同。