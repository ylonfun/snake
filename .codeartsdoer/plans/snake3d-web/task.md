# Snake3D 网页版实施任务

## T1: FastAPI 环境服务与轻量启动

- **Objective**: 将现有 MuJoCo 环境以本地 HTTP/WebSocket 服务暴露，并提供独立网页依赖和自动打开浏览器的入口。
- **Requirements**: R1, R3, R4
- **Write set**: `snake3d/web_state.py`, `snake3d/webapp.py`, `snake3d/requirements-web.txt`, `run_snake3d_web.py`
- **Provides**: C-SNAPSHOT@1, C-WS@1, C-ENTRY@1 (design.md §2.2)
- **Consumes**: 现有 `snake3d.config.Snake3DConfig` 与 `snake3d.env.Snake3DEnv`
- **Blocked by**: none
- **Deliverable**: 三维快照序列化器、FastAPI 静态页/健康检查/WebSocket 会话、动作和复位处理、轻量依赖清单及 `run_snake3d_web.py` 启动命令。

## T2: Three.js 三维场景与网页布局

- **Objective**: 在浏览器中渲染后端快照并提供自由/蛇头双相机和完整中文显示布局。
- **Requirements**: R1, R2, R3, R5
- **Write set**: `snake3d/web/index.html`, `snake3d/web/style.css`, `snake3d/web/scene.js`
- **Provides**: C-SCENE@1 (design.md §2.2)
- **Consumes**: C-SNAPSHOT@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: `SnakeScene`、Three.js 蛇身/猎物/区域/障碍显示、OrbitControls 自由相机、蛇头第一人称相机、六向平移以及包含 HUD 和操作按钮的网页结构。

## T3: 网页实时控制与状态面板

- **Objective**: 连接 WebSocket、提交连续人工动作、驱动三维画面并显示生态状态和会话控制。
- **Requirements**: R1, R2, R3, R5
- **Write set**: `snake3d/web/app.js`, `snake3d/web/controls.js`
- **Provides**: 浏览器实时控制行为
- **Consumes**: C-SNAPSHOT@1, C-WS@1, C-SCENE@1 (design.md §2.2)
- **Blocked by**: none
- **Deliverable**: WebSocket 生命周期、100ms 动作提交、键盘映射、暂停/复位/视角按钮、状态栏更新、错误与断连显示，以及后续手势可复用的动作消息边界。