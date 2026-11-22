# Phase 1A：脚本老鼠猎物设计

## 1. Requirements

### R1: 可切换的脚本老鼠猎物
系统应在不改变观测维度和动作空间的前提下，支持苹果和老鼠两种猎物。
- When 配置 `prey_type="mouse"`，the system shall 使用游荡、警觉、逃跑、返回巢穴和休息状态机。
- While 老鼠处于巢穴休息状态，the system shall 将其视为暂时不可捕获，并在休息结束后恢复游荡。
- The system shall 保持 `prey_type="apple"` 的既有行为与观测兼容性。

### R2: 可复现的猎物运动与捕获
系统应使用环境随机数生成器和固定物理时间步推进老鼠。
- When 蛇进入警觉范围，the system shall 经过反应时间后让老鼠逃跑。
- When 老鼠被捕获，the system shall 记录一次捕获并重新生成猎物。
- If 老鼠到达场地边界，the system shall 限制位置并改变运动方向。

### R3: 网页中的老鼠与巢穴显示
系统应在网页快照中提供猎物类型、状态和可选巢穴，并用不同外观显示苹果与老鼠。
- When 网页以默认参数启动，the system shall 使用老鼠模式。
- Where 选择苹果模式，the system shall 保持原有苹果显示。

### R4: 可复用的基因评估入口
系统应提供统一命令，对任意兼容基因在指定阶段、猎物类型和种子组上报告成功率与捕获数。
- When 评估完成，the system shall 输出 JSON 指标，并可保存到指定文件。
- The system shall 将评估环境与训练环境分离。

## 2. Technical Design

### 2.1 Architecture and Implementation Boundaries

`prey.py` 只实现脚本老鼠的运动状态机，不接触 Gymnasium 奖励；`env.py` 负责捕获、奖励、随机重定位和观测同步；`config.py` 追加猎物配置；`model.py` 仅改变猎物外观并添加巢穴非碰撞 geom。网页通过配置和 info 获取猎物语义，不复制状态机。评估器复用 `evolve.load_genome()` 与 `_run_episode()`，不修改进化算法。

首版不包含爆发动作、伏击奖励、FOV/遮挡、老鼠强化学习、体力模型或竞争者。老鼠巢穴休息期间不可捕获，但休息必须自动结束，防止永久无敌。观测仍提供猎物相对位置和速度，属于 Phase 1A 的低维特权传感。

### 2.2 Interface Contracts

### C-PREY@1: 猎物配置与脚本老鼠
- Provider / Consumers: `snake3d.config`、`snake3d.prey`、`snake3d.model`、`snake3d.env` / `snake3d.webapp`、`snake3d.web_state`、`snake3d.evaluate_genome`; Requirements: R1, R2
- Config surface: `Snake3DConfig` 在现有字段后追加 `prey_type:str="apple"`、`mouse_nest_center:tuple[float,float]=(6.0,-6.0)`、`mouse_nest_radius:float=0.8`、`mouse_wander_speed:float=0.35`、`mouse_flee_speed:float=0.70`、`mouse_alert_distance:float=4.0`、`mouse_turn_rate:float=2.0`、`mouse_reaction_time:float=0.2`、`mouse_rest_duration:float=3.0`。`prey_type` 仅允许 `"apple"|"mouse"`；速度/半径/警觉距离/转向速度为正有限数，反应时间非负，休息时长为正。
- Mouse surface: `snake3d.prey.MouseState(str,Enum)` 成员 `WANDER/ALERT/FLEE/RETURN/REST`，值分别为 `wander/alert/flee/return/rest`；`ScriptedMouse(config:Snake3DConfig)` 公开 `position:np.ndarray`、`velocity:np.ndarray`、`heading:float`、`state:MouseState`、`rest_remaining:float`、`alert_remaining:float`、`at_nest:bool`；方法 `reset(position:Sequence[float],heading:float)->None`、`step(dt:float,snake_head:np.ndarray,rng:np.random.Generator)->None`。
- Mouse transitions: `WANDER` 以 wander speed 随机转向；蛇进入 alert distance 后进入 `ALERT` 并等待 reaction time，随后 `FLEE` 以 flee speed 远离蛇且转向速率受限；蛇离开 `1.5*alert_distance` 后进入 `RETURN` 朝巢移动；进入巢半径后进入 `REST`，速度为0，休息 `mouse_rest_duration` 秒后回到 `WANDER`。`at_nest` 仅在 `REST` 为 True。
- Environment semantics: mouse 模式每次 `reset` 和捕获后调用 mouse.reset 重定位；`step` 使用同一 `self.np_random` 和 `dt=timestep*frame_skip`；老鼠位置/速度同步到原观测槽位和 mocap；`captured` 仅在距离不超过 `capture_distance` 且 `not mouse.at_nest` 时成立。`info` 新增 `prey_type:str` 与 `prey_state:str`，苹果状态为 `None`。苹果逻辑不变。
- Model semantics: mouse 模式增加非碰撞 `mouse_nest` cylinder geom，猎物 geom 使用棕色；apple 模式无该 geom。碰撞过滤包含 `mouse_nest`。
- Failure semantics: 非法 prey_type 或非法鼠标参数在配置构造时抛 ValueError；`ScriptedMouse` 在 apple 配置下构造抛 ValueError；非法 dt/蛇头形状抛 ValueError。
- Interaction semantics / status: 同一配置、seed、动作序列产生相同猎物轨迹；捕获重定位清除警觉/休息计时并回到 `WANDER`；READY。

### C-WEB-PREY@1: 网页猎物显示与启动
- Provider / Consumers: `snake3d.webapp`、`snake3d.web_state`、`snake3d/web/scene.js` / 浏览器用户; Requirements: R3
- Public surface: `create_app(prey_type:str="mouse")->FastAPI`，每个 WebSocket 会话以 `Snake3DConfig(prey_type=prey_type)` 建环境；`main()` 新增 `--prey-type {apple,mouse}`，默认 `mouse`。
- Snapshot surface: `prey` 扩展为 `{"position":[x,y,z],"radius":float,"kind":"apple|mouse","state":str|null,"nest":null|{"position":[x,y,z],"radius":float}}`；apple 的 nest 必须为 null；其余快照字段不变。
- View semantics: apple 保持原外观；mouse 使用棕色、略扁椭球外观；nest 非 null 时显示对应圆形区域，null 时不显示；切换类型不得复用错误外观。
- Failure semantics: 非法 prey_type 由 parser.error 拒绝；缺失 kind/state 的旧快照按 apple/null 兼容处理；快照序列化不推进环境。
- Interaction semantics / status: 默认启动只改变网页猎物类型，不改训练脚本默认值；同一 WebSocket 会话类型固定；READY。

### C-EVAL@1: 通用基因评估器
- Provider / Consumers: `snake3d.evaluate_genome` / 用户命令行; Requirements: R4
- Public surface: `python -m snake3d.evaluate_genome --genome PATH [--stage stage0] [--prey-type apple|mouse] [--episodes 20] [--max-episode-steps 600] [--seed 3000] [--output PATH]`；使用 `load_genome(path,config)` 和 `_run_episode()`，种子为 `seed+i`。
- Output: 打印并可选写入 JSON `{"genome":str,"stage":str,"prey_type":str,"seed":int,"episodes":int,"max_episode_steps":int,"success_rate":float,"mean_captures":float,"mean_fitness":float,"captures":list[int]}`。
- Failure semantics: 文件缺失、基因不兼容、非法阶段/猎物类型或非正回合数直接报错退出，不写伪造成功结果；输出父目录可创建，评估环境在 finally 关闭。
- Interaction semantics / status: 评估不训练、不修改基因；固定种子重复执行结果一致；READY。

### C-EVO-PREY@1: 进化训练的猎物类型参数
- Provider / Consumers: `snake3d.evolve` / 用户训练命令行; Requirements: R1, R2, R4
- Public surface: `python -m snake3d.evolve` 新增 `--prey-type {apple,mouse}`，默认 `apple`；该值写入训练与评估共用的 `Snake3DConfig`，并保存到 `best_genome.npz` 的 `prey_type` 字段及 `evolution_metrics.json` 顶层。
- Failure semantics: 非支持类型由 parser.error 拒绝；旧基因缺少该字段仍可按原兼容规则加载，评估器通过当前配置决定实际猎物类型。
- Interaction semantics / status: 默认值保持旧训练行为；worker 初始化与最优基因独立评估使用同一猎物配置；READY。

### 2.3 Service Interaction Matrix & Open Decisions

| Caller | Callee | Method | Transaction boundary | Lock order | Idempotency / boundary semantics |
| --- | --- | --- | --- | --- | --- |
| env | prey | `reset()`、`step()` | 每环境一个 mouse 实例，单回合串行 | 无跨实例锁 | 同 seed/动作序列可复现；reset 清空全部猎物状态 |
| env | model | `build_mujoco_xml()` | 初始化一次性纯函数 | 无锁 | 同配置同 XML，apple/mouse geom 明确 |
| webapp | env | `Snake3DEnv(config)`、reset/step | 每 WebSocket 独立环境 | 无共享锁 | 会话猎物类型固定，reset 不影响其他会话 |
| webapp / scene | web_state / snapshot | `scene_snapshot()` / `SnakeScene.update()` | 单帧完整快照 | 单线程 | 只读序列化；后帧替换前帧 |
| evaluate_genome | env / evolve | `_run_episode()`、`load_genome()` | 独立评估环境，逐回合 | 无锁 | 只读基因；固定 seed 可复现 |

无未决跨任务选型。后续爆发动作、伏击奖励、FOV/遮挡和老鼠 RL 均不属于本计划，不能在本阶段顺带改变动作或观测维度。