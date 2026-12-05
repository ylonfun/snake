# 紧凑猫模型与重训设计

## 1. Requirements

### R1: 真正的猫形物理与视觉模型
系统应将默认角色从 8 节蛇形链改为单体紧凑猫，包含橙色躯干、头、耳朵、四肢和尾巴。
- When 使用默认配置，the system shall 只生成一个主体碰撞体与 `root_yaw` 关节，不生成蛇形身体关节。
- The system shall 让装饰部件不参与碰撞，避免四肢和耳朵导致异常接触。
- The system shall 保留猫的平面速度/转向驱动、回合、视野、巢穴和地图规则。

### R2: 新观测与旧模型隔离
系统应将默认观测维度改为 19，并拒绝把旧蛇形基因误用到紧凑猫模型。
- Where 显式配置 `body_model="chain"` 并设置多节参数，the system should 保留旧链式实现用于对照。
- When 基因的 `n_segments`、`body_model` 或观测维度不匹配，the system shall 拒绝加载。

### R3: 网页与俯视界面显示猫形
系统应在 Three.js 和 pygame 俯视演示中显示紧凑猫，而不是继续画蛇形链。
- While 猫移动，the system shall 让完整猫形随主体位置和朝向更新。

### R4: 重新训练与独立产物
系统应使用新观测重新训练猫对脚本鼠策略，并将产物写入独立目录。
- The system shall 默认优先加载 `artifacts/evolution_catmodel_v1/best_genome.npz`，不存在时按原逻辑回退。
- The system shall 保留历史蛇形结果，不覆盖 `evolution_catmouse` 或 `coevolution_catmouse`。

## 2. Technical Design

### 2.1 Architecture and Implementation Boundaries

`CatMouseConfig` 新增 `body_model="cat"`，默认 `n_segments=1`、`segment_length=0.70`、`segment_radius=0.12`，因此 `observation_dim=2*n_segments+17=19`。`chain` 仅作显式历史兼容模式，要求 `n_segments>=4`。紧凑猫仍使用 `segment_0` 作为主体名和 `segment_0_geom` 作为主碰撞体，使现有环境索引、碰撞检测和快照主体路径保持简单。

MuJoCo 中主碰撞体是沿局部 x 轴的胶囊；`cat_head`、`cat_ear_left/right`、`cat_leg_fl/fr/bl/br`、`cat_tail` 均为 `contype=0 conaffinity=0` 的装饰 geom。猫身高约 0.18 m，腿底接近地面，装饰布局按 `segment_length/radius` 推导。根速度执行器不变，弯关节执行器在猫模式为空；环境在猫模式跳过 FTL 轨迹计算。

前端根据 `config.body_model` 选择紧凑猫组合网格或旧链式网格。训练默认路径新增 `artifacts/evolution_catmodel_v1` 与 `coevolution_catmodel_v1` 候选，后者仅预留，不在本轮训练。训练保存 `body_model` 元数据；旧 NPZ 缺少该字段时仍按原维度规则判断。

### 2.2 Interface Contracts

### C-CAT-MODEL@1: 配置、MJCF 与环境
- Provider / Consumers: `snake3d.config`、`snake3d.model`、`snake3d.env` / `snake3d.evolve`、`snake3d.web_state`、`demo_pursuit`; Requirements: R1, R2
- Config surface: `CatMouseConfig` 追加 `body_model:str="cat"`；默认改为 `n_segments:int=1`、`segment_length:float=0.70`、`segment_radius:float=0.12`。`body_model` 仅允许 `"cat"|"chain"`；cat 模式要求 `n_segments==1`，chain 模式要求 `n_segments>=4`。`observation_dim()` 公式不变，默认返回 19。
- MJCF surface: cat 模式仅创建 `segment_0` 主体与 `segment_0_geom` 主碰撞胶囊，并保留 `root_x/root_y/root_yaw/drive_x/drive_y/steer`；不创建 `joint_i/bend_i`。装饰 geom 名为 `cat_head`、`cat_ear_left`、`cat_ear_right`、`cat_leg_fl`、`cat_leg_fr`、`cat_leg_bl`、`cat_leg_br`、`cat_tail`，全部 `contype=0 conaffinity=0`。主体沿局部 x 轴，装饰包含头、双耳、四肢和尾巴。chain 模式保留原循环实现。
- Environment semantics: cat 模式 `_body_joint_ids=[]`、`_bend_actuators=[]`；`_set_physics_controls()` 仍只设置 drive/steer，并跳过 FTL 路径记录与 `_spine_targets()`；观测中无关节分量，其余布局不变。出生、碰撞、视野、捕获与回合规则不增加新参数。
- Failure semantics: 非法 body_model 或节数组合在配置构造时抛 ValueError；装饰 geom 不得进入 `_cat_geoms` 之外的碰撞统计；模型 XML 必须可创建环境。
- Interaction semantics / status: 同配置生成同 XML；chain 仅作显式历史兼容路径，不作为默认回退；READY。

### C-CAT-VIEW@1: 网页与俯视渲染
- Provider / Consumers: `snake3d.web_state`、`snake3d/web/scene.js`、`demo_pursuit.py` / 用户观察界面; Requirements: R3
- Snapshot surface: `config` 新增 `body_model:"cat"|"chain"`；`cat` 仍按实际 body 列表给出 `segment_0` 的 position/quaternion，其他字段不变。
- View semantics: `body_model="cat"` 时 Three.js 使用单个组合猫模型（躯干、头、双耳、四肢、尾巴），整体应用 segment_0 的位姿；`body_model="chain"` 时沿用逐节 capsule。`demo_pursuit._draw_cat()` 在 cat 模式绘制椭圆躯干、头、耳、腿和尾巴，不再连接多节线条。
- Failure semantics: 缺失 body_model 的旧快照按 chain 处理；不得因组合模型为 Group 而在清理旧网格时访问不存在的 `.geometry`。
- Interaction semantics / status: 每个完整快照只改变显示位姿，不推进物理；组合模型切换时移除旧链式网格；READY。

### C-CAT-TRAIN@1: 训练元数据与默认候选
- Provider / Consumers: `snake3d.evolve` / `snake3d.webapp`、`demo_pursuit.py`; Requirements: R2, R4
- Public surface: 新训练输出目录为 `artifacts/evolution_catmodel_v1/`；`default_genome_candidates()` 在 script 对手下优先返回该目录的 `(best_genome.npz,evolution_metrics.json)`，之后才是旧目录；learned 对手下优先 `artifacts/coevolution_catmodel_v1/`（预留，不要求本轮训练）。
- Metadata: `best_genome.npz` 新增 `body_model=config.body_model`；`load_genome()` 在该字段存在且与配置不一致时抛 ValueError，缺失时沿用原 n_segments/obs_dim 兼容规则。
- Failure semantics: 旧模型文件不得覆盖新目录；没有兼容新基因时允许原有内置本能回退，不得加载维度不匹配的旧基因。
- Interaction semantics / status: 训练只写 save-dir；候选解析只读路径；同配置同目录的产物结构不变；READY。

### 2.3 Service Interaction Matrix & Open Decisions

| Caller | Callee | Method | Transaction boundary | Lock order | Idempotency / boundary semantics |
| --- | --- | --- | --- | --- | --- |
| env / viewers / trainers | config | `CatMouseConfig()`、`observation_dim()` | 不可变配置创建 | 无锁 | 同参数同模型；非法组合在环境创建前失败 |
| env | model | `build_mujoco_xml()` | 初始化一次性纯函数 | 无锁 | 同配置同 XML，装饰 geom 无碰撞副作用 |
| webapp / demo | web_state / scene | `scene_snapshot()` / `_syncCat()` / `_draw_cat()` | 单帧只读更新 | 单连接/单线程 | 快照不推进环境，后帧替换前帧 |
| webapp / demo | evolve | `load_genome()`、`resolve_default_genome()` | 启动时只读加载 | 无锁，数组只读 | 不匹配明确失败；无新基因时回退本能 |

训练在本实现完成后由 leader 启动，输出到 `artifacts/evolution_catmodel_v1/`。本轮不做真实四足步态、腿部关节学习、软体尾巴、坡道或 3D 视锥；这些不属于“改掉蛇形外观”所必需的范围。