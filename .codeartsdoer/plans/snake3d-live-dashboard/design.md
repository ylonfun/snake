# 蛇鼠成果实时可视化设计

## 1. Requirements

### R1: 最优基因自动演示
系统应让网页直接展示训练后的追鼠基因行为，而不仅是人工控制。
- When 网页以默认配置启动，the system shall 加载当前追鼠最优基因并自动推进环境。
- When 用户切换 AI/人工模式，the system shall 保持当前环境状态并改变后续动作来源。
- If 基因文件缺失或不兼容，the system shall 明确报错并允许人工模式继续。

### R2: 逐代训练仪表盘
系统应显示逐代最优/平均适应度、评估成功率和平均捕获数。
- When 指标文件更新，the system shall 在轮询后刷新曲线和最新数值，无需重启网页。
- The system shall 区分最近更新与确定运行状态，不把文件时间戳当作训练进程存活的证明。

### R3: 实时行为状态与问题观察
系统应显示当前控制模式、猎物状态、捕获数、生理状态和相机模式。
- While AI 演示运行，the system shall 持续更新三维蛇鼠位置与状态面板。
- If 回合终止、截断、断开或指标读取失败，the system shall 显示明确状态。

### R4: 本地资源与兼容性
系统应保持本地网页、人工控制和苹果模式兼容，不引入大型前端依赖。
- The system shall 使用原生 Canvas 绘制训练曲线，不增加 npm 构建步骤。

## 2. Technical Design

### 2.1 Architecture and Implementation Boundaries

后端复用 `evolve.load_genome()` 和 `_policy_action()`，每个 WebSocket 会话独立加载同一文件的只读参数并拥有自己的环境。AI 模式仍由浏览器每 100ms 发送动作节拍，但服务端忽略其动作值并调用基因策略；这样不新增后台模拟线程，也不改变现有 WebSocket 时钟。`mode` 消息只切换动作来源。指标 API 只读取启动时指定的单个 JSON 文件，防止任意路径读取。

前端新增 `dashboard.js`，每 2 秒轮询 `/api/evolution` 并用 Canvas 画三条归一化曲线：成功率、平均捕获数、最优适应度。现有 `app.js` 负责控制模式、HUD 与快照，不重复实现网络协议。训练完成后指标文件不再更新，仪表盘仍保留完整曲线。

### 2.2 Interface Contracts

### C-DEMO@1: AI/人工控制与 WebSocket 协议
- Provider / Consumers: `snake3d.webapp` / `snake3d/web/app.js`、`snake3d/web/dashboard.js`; Requirements: R1, R3, R4
- Public surface: `create_app(prey_type:str="mouse", genome_path:str|Path="artifacts/evolution_stage1_mouse/best_genome.npz", metrics_path:str|Path="artifacts/evolution_stage1_mouse/evolution_metrics.json", control_mode:str="ai")->FastAPI`；CLI 新增 `--genome`、`--metrics`、`--control-mode {ai,manual}`，默认值相同。
- Policy loading: 启动时通过 `load_genome(genome_path, Snake3DConfig(prey_type=prey_type))` 加载一次只读参数；失败时 `policy.available=false`、记录错误、模式退回 `manual`，HTTP 服务仍可启动。非法 control_mode 抛 ValueError。
- Snapshot additions: 每份 state 顶层增加 `control_mode:"ai"|"manual"` 与 `policy:{"name":str,"available":bool,"error":str|null}`；其他快照结构不变。
- Client messages: 新增 `{"type":"mode","mode":"ai"|"manual"}`，仅改变动作来源，不推进环境；`reset` 保持当前模式；既有 `action` 消息在 manual 模式按原校验执行，在 ai 模式仅作为 100ms 节拍，忽略动作字段并用 `_policy_action(weights,bias,latest_obs,env.config)` 推进。
- Failure semantics: 请求 ai 但不可用时返回 `{"type":"error","message":"policy unavailable"}` 且不改变模式；AI 动作异常返回 error、停止推进并保留最近状态；非法 mode 返回 error。
- Interaction semantics / status: 每连接独立环境与控制模式，策略数组只读共享；同连接消息串行；reset 重设观测但保留基因与模式；READY。

### C-METRICS@1: 逐代训练指标 API
- Provider / Consumers: `snake3d.webapp` / `snake3d/web/dashboard.js`; Requirements: R2, R3, R4
- Public surface: `GET /api/evolution` 只读取 create_app 配置的 metrics_path，返回原指标 JSON 字段，并增加 `generation_count:int`、`latest:object|null`、`updated_at:float`、`updated_recently:bool`。
- Exact semantics: `generation_count=len(generations)`；`latest` 为最后一代或 null；`updated_at` 为文件 mtime 的 Unix 秒；`updated_recently = (time.time()-mtime)<=30`，仅表示最近更新，不证明进程存活。
- Failure semantics: 文件不存在返回 404 `{"detail":"evolution metrics not found"}`；JSON 损坏或字段类型不符返回 503，不缓存错误；API 只读，不接受路径参数。
- Interaction semantics / status: 客户端每 2 秒轮询；每次请求读取当前文件，原子替换期间按完整新/旧文件之一处理；READY。

### 2.3 Service Interaction Matrix & Open Decisions

| Caller | Callee | Method | Transaction boundary | Lock order | Idempotency / boundary semantics |
| --- | --- | --- | --- | --- | --- |
| webapp | evolve | `load_genome()` | 启动时一次只读加载 | 无锁，数组只读共享 | 同一文件同参数；加载失败退回 manual |
| browser | webapp | `mode` / `action` / `reset` | 单连接串行处理 | 每连接独立 env，无共享锁 | mode 不推进；action 单次推进；reset 保留模式 |
| dashboard.js | webapp | `GET /api/evolution` | 单文件只读快照 | 无锁，训练只原子替换文件 | 重复 GET 无副作用；错误不缓存 |
| app.js / dashboard.js | scene / Canvas | `update()` / 绘制 | 单帧完整更新 | 浏览器主线程 | 后帧替换前帧，曲线重绘不累积状态 |

无开放技术选型；不把“最近更新”解释为训练进程保活，AI 演示也不代表当前策略具有真实视觉感知。