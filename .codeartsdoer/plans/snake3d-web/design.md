# Snake3D 网页版设计

## 1. Requirements

### R1: 同一环境的三维网页显示
系统应通过浏览器显示现有 `Snake3DEnv` 的真实状态，不另写一套 JavaScript 生态规则。
- When 浏览器建立实时连接，the system shall 创建独立环境会话并显示蛇身、猎物、障碍、围墙与三类区域。
- When 网页提交动作，the system shall 在原 Python 环境推进一步并返回最新三维状态。

### R2: 网页双视角与人工控制
系统应在网页中提供自由观察相机与蛇头第一人称相机。
- When 用户点击视角按钮或按 `Tab`，the system shall 切换相机且不改变环境状态。
- While 自由相机激活，the system shall 支持鼠标环绕/缩放和 `W/A/S/D/Q/E` 六向平移。
- While 蛇头相机激活，the system shall 根据蛇头位置和姿态更新第一人称画面。
- When 用户按住方向键或空格，the system shall 将转向、速度和休息命令发送给当前环境会话。

### R3: 状态面板与会话操作
系统应显示连接状态、捕获数、健康、能量、疲劳和当前区域，并提供复位与暂停操作。
- When 用户点击复位或按 `R`，the system shall 重置当前浏览器会话。
- While 用户暂停，the system shall 停止提交物理动作且保持最后一帧画面。
- If 回合结束或连接失败，the system shall 显示明确状态，不在后台隐式创建新会话。

### R4: 轻量本地启动
系统应提供独立网页依赖和单一启动命令，默认只监听本机并自动打开浏览器。
- When 用户运行 `run_snake3d_web.py`，the system shall 启动本地 HTTP/WebSocket 服务并打开 `http://127.0.0.1:8000`。
- The system shall 保留原 GLFW 桌面入口和 PyTorch 训练入口。
- The system shall 使网页显示依赖独立于 PyTorch、Stable-Baselines3 和 GLFW。

### R5: 后续浏览器手势扩展
系统应保留浏览器输入与场景显示模块边界，后续可接入手势识别而不修改 Python 生态规则。
- Where 后续实现浏览器手势输入，the system shall 复用当前动作消息格式。
- The system shall 默认不请求摄像头权限，不在本轮实现手势识别或花草水体物理交互。

## 2. Technical Design

### 2.1 Architecture and Implementation Boundaries

后端 `web_state.py` 把 MuJoCo body/geom 状态序列化为 JSON，`webapp.py` 提供 FastAPI 静态页面、健康检查和每连接独立环境的 WebSocket 会话。前端 Three.js `scene.js` 只渲染快照，`app.js` 负责 WebSocket 和 HUD，`controls.js` 把键盘状态映射为动作。客户端每 100ms 提交一次当前动作，服务端同步推进环境并立即回帧；暂停由客户端停止提交实现。

Three.js 0.170.0 与 OrbitControls 使用固定版本 CDN import map，无 npm 构建步骤；首次加载需要访问 CDN。网页坐标直接采用 MuJoCo 的 Z-up 坐标，Three.js 相机也设置为 Z-up，避免坐标转换分歧。本轮只监听 `127.0.0.1`，不提供公网认证、多用户共享房间或模型训练服务。

### 2.2 Interface Contracts

### C-SNAPSHOT@1: 三维状态快照
- Provider / Consumers: `snake3d.web_state` / `snake3d.webapp`、`snake3d/web/scene.js`、`snake3d/web/app.js`; Requirements: R1, R3
- Public surface: `scene_snapshot(env:Snake3DEnv, *, info:dict, reward:float=0.0, terminated:bool=False, truncated:bool=False)->dict`。
- Exact payload: 顶层为 `{"type":"state","reward":float,"terminated":bool,"truncated":bool,"config":dict,"snake":list,"prey":dict,"zones":list,"obstacles":list,"info":dict}`；`config` 含 `n_segments:int`、`arena_half_size:float`、`segment_length:float`、`segment_radius:float`；`snake` 按头到尾排列，每项为 `{"name":"segment_i","position":[x,y,z],"quaternion":[w,x,y,z]}`；`prey` 为 `{"position":[x,y,z],"radius":float}`；`zones` 每项为 `{"kind":"hazard|reward|rest","position":[x,y,z],"radius":float}`；`obstacles` 包含全部 `wall_*` 与 `obstacle_*`，每项为 `{"name":str,"type":"box|cylinder","position":[x,y,z],"size":[sx,sy,sz],"quaternion":[w,x,y,z]}`，box size 为半尺寸，cylinder size 为 `[radius,half_height,0]`；`info` 原样携带环境公开 info 字段。
- Ownership: provider 写 `snake3d/web_state.py`；server consumer 写 `snake3d/webapp.py`；frontend consumers 写 `snake3d/web/scene.js` 与 `snake3d/web/app.js`。
- Failure semantics: 序列化不推进物理、不修改 info；所有数值转换为原生有限 `float/int/bool`，四元数顺序固定 wxyz。
- Interaction semantics / status: 每次动作响应是一份完整快照，无增量补丁和跨帧写依赖；相同环境状态重复序列化结果相同；READY。

### C-WS@1: HTTP 与 WebSocket 协议
- Provider / Consumers: `snake3d.webapp` / `snake3d/web/app.js`; Requirements: R1, R3, R4
- Public surface: `create_app()->fastapi.FastAPI`；`GET /` 返回网页 index，`GET /api/health` 返回 `{"status":"ok"}`，`/static/*` 提供前端文件，`WebSocket /ws` 为每连接一个 `Snake3DEnv`。
- Client messages: `{"type":"action","turn":number,"speed":number,"rest":boolean}` 或 `{"type":"reset","seed":integer|null}`，reset 可省略 seed；动作 turn 范围 `[-1,1]`、speed 范围 `[0,1]`。
- Server messages: 连接建立时先 reset 并发送 C-SNAPSHOT 快照；action 推进一步后发送快照；reset 后发送清零快照。错误为 `{"type":"error","message":str}`。
- Ownership: provider 写 `snake3d/webapp.py`；consumer 写 `snake3d/web/app.js`。
- Failure semantics: 非法 JSON、未知消息类型、非有限或越界动作只返回 error，不推进环境；已结束回合收到 action 时重发最后快照而不再次 step；WebSocket 断开在 `finally` 关闭该连接环境。
- Interaction semantics / status: 单连接消息串行处理，响应顺序与请求一致；action 非幂等且只执行一次；reset 清空同连接回合，不影响其他连接；暂停不发送消息、不在服务端启动后台循环；READY。

### C-SCENE@1: Three.js 显示接口与 DOM
- Provider / Consumers: `snake3d/web/scene.js` / `snake3d/web/app.js`; Requirements: R1, R2, R3, R5
- Public surface: 导出 `class SnakeScene`，构造 `new SnakeScene(container:HTMLElement)`；方法 `update(state:dict)->void`、`toggleCamera()->"free"|"head"`、`setCameraMode(mode:"free"|"head")->void`、`updateCamera(dtSeconds:number,pressedKeys:Set<string>)->void`、`resize()->void`、`dispose()->void`；只读属性 `cameraMode:"free"|"head"`。
- DOM contract: `index.html` 必须提供 `#scene-container`、`#connection`、`#status`、`#captures`、`#health`、`#energy`、`#fatigue`、`#zone`、`#camera-mode`、`#pause-button`、`#reset-button`、`#camera-button`；app 可添加暂停文字，scene 不修改这些 HUD 元素。
- Ownership: provider 写 `snake3d/web/scene.js`、`snake3d/web/index.html`、`snake3d/web/style.css`；consumer 写 `snake3d/web/app.js` 与 `snake3d/web/controls.js`。
- Failure semantics: 在首帧前 `updateCamera/resize` 安全；未知 geom type 忽略而非中断整帧；`dispose` 释放 Three 几何、材质、renderer 和事件监听。
- Interaction semantics / status: `update` 以最新完整快照替换动态对象位置，不自行推进生态；相机切换不发送动作；head 模式禁用 OrbitControls，free 模式启用；READY。

### C-ENTRY@1: 网页启动入口
- Provider / Consumers: `snake3d.webapp` / `run_snake3d_web.py` 与用户命令行; Requirements: R4
- Public surface: `main(argv:list[str]|None=None)->None`，支持 `--host`（默认 `127.0.0.1`）、`--port`（默认 `8000`）、`--no-browser`；根脚本仅调用 `main()`。
- Ownership: provider 写 `snake3d/webapp.py`、`snake3d/requirements-web.txt`；consumer 写 `run_snake3d_web.py`，该根脚本与 provider 同属本任务，无跨任务共享写入。
- Failure semantics: 端口占用或依赖缺失直接显示启动错误；`--no-browser` 不调用系统浏览器；服务退出时关闭仍存活的环境会话。
- Interaction semantics / status: 默认延迟调用 `webbrowser.open("http://127.0.0.1:8000")` 后启动 uvicorn；重复启动不同端口互不影响，同一端口不自动终止已有进程；READY。

### 2.3 Service Interaction Matrix & Open Decisions

| Caller | Callee | Method | Transaction boundary | Lock order | Idempotency / boundary semantics |
| --- | --- | --- | --- | --- | --- |
| webapp | web_state | `scene_snapshot()` | 单帧只读序列化 | 单连接串行，无跨会话锁 | 纯读取，重复调用不推进环境 |
| web app | webapp | `WebSocket /ws` action/reset | 每个请求完成一步或一次复位后返回完整快照 | 每连接独立 env，无共享锁 | action 单次非幂等；reset 仅重置当前会话；非法输入零副作用 |
| web app | scene | `SnakeScene.update()` | 单份完整快照渲染 | 浏览器主线程 | 后到的完整状态替换旧显示；无服务端事务 |
| web app | scene | `toggleCamera()`、`updateCamera()` | 仅浏览器相机状态 | 浏览器主线程 | 重复切换可逆；不修改环境 |
| run_snake3d_web | webapp | `main()` | uvicorn 服务生命周期 | 无锁，单进程 | 退出释放会话；不杀已有端口进程 |

开放项仅为后续 Three.js 资产本地化、摄像头手势识别器和自然物体交互选型；当前固定 CDN 版本与动作协议无需等待这些决策。