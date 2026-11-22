# Snake3D 精简版：纯追鼠（2026-11-22）

> 面向在其它机器 / 会话接手本项目的 AI 或助手：本文描述 `snake3d/` 当前**实际生效**的接口。
> `.codeartsdoer/plans/*/design.md` 是生成时的历史设计存档，里面写的区域、生理系统、3 维动作**均已失效**，不要当作接口合同。

## 1. 一句话结论

把 MuJoCo 3D 贪吃蛇从"生态环境模拟器"收敛成**追捕任务**：删掉危险区 / 奖励区 / 休息区、健康 / 能量 / 疲劳，以及与之绑定的第三维「休息」动作；只保留「控制多节身体 → 尽快接近老鼠 → 吃掉老鼠」。默认猎物改为老鼠，障碍物保留。

## 2. 删掉了什么（逐文件）

| 类别 | 删除内容 | 涉及文件 |
| --- | --- | --- |
| 三个区域 | `zone_hazard` / `zone_reward` / `zone_rest` 的场景 geom、进入判定 `_zone_at`、+2 奖励与 `reward_zone_claimed`、4 维区域 one-hot 观测、前端 3 个彩色圆环与「当前区域」HUD | `config.py` `model.py` `env.py` `web_state.py` `web/scene.js` `web/index.html` `web/app.js` |
| 生理系统 | `health` / `energy` / `fatigue` 状态、每帧衰减/恢复、危险区扣血、"饿死/耗尽"终止、`-10` 死亡惩罚、3 维观测、HUD 三条指标、世界模型的 `physiology_head` 与 `physiology_delta` 损失 | `env.py` `config.py` `torch_models.py` `train_world_model.py` `web/index.html` `web/app.js` |
| 第三维动作 | `rest` 动作（`[turn, speed, rest]` → `[turn, speed]`）、`_resting` 冻结物理、`ControlCommand.rest`、Web 消息里的 `rest` 字段、桌面 Space 键「休息」 | `env.py` `controls.py` `viewer.py` `play.py` `webapp.py` `web/controls.js` |
| 配置开关 | `enable_zones` / `enable_physiology` / `zone_radius` / 三个区域中心，`STAGES["stage0"]` 只剩 `enable_obstacles=False` | `config.py` |

**保留**（不要误删）：静态障碍物（`enable_obstacles`，`full` 默认开启）、老鼠状态机 `WANDER→ALERT→FLEE→RETURN→REST` 与巢穴、双相机、手势/交互 Protocol、PPO / 进化 / PyTorch 世界模型三条学习线、Web 逐代仪表盘、`apple` 猎物类型（可选）。
注意：前端 `preyStateLabels.rest = "休息"` 与 `prey.py` 的 `MouseState.REST` 是**老鼠回巢休息的行为状态**，不是被删的「休息区」，属于追鼠玩法，特意保留。

## 3. 当前接口

- **动作**：`Box([-1, 0], [1, 1], shape=(2,))` → `[转向, 速度]`。
- **观测**：`observation_dim = 2*n_segments + 10`，默认 8 节 = **26 维**，全部归一化到 `[0,1]`。
  `0-1` 头位置、`2-3` sin/cos(yaw)、`4-5` 头速度、`6..` 各关节角/角速度 `2(n-1)` 维、接着猎物相对位置 2、猎物速度 2、上一步动作 2。
  猎物速度用 `max(prey_speed, mouse_flee_speed)` 归一化，避免老鼠逃跑时速度观测饱和。
- **奖励**：`-0.01`（每步时间成本）`+10`（捕获）`+0.2*(上一步距离-当前距离)`（未捕获时，`progress_shaping`）。
- **终止**：`terminated` 恒为 `False`（没有死亡）；`truncated` 仅由 `max_episode_steps` 触发。
- **info 新增**：`capture_steps`（每次捕获所用步数列表）、`mean_capture_steps`、`last_capture_steps`、`steps_since_capture`、`distance_to_prey`、`collisions`（累计）。保留 `steps` / `captures` / `collision` / `prey_type` / `prey_state`。
- **碰撞口径修正**：旧实现把蛇身各节之间的正常接触也算碰撞（`stage0` 无障碍却记 45 次）。现在只有「蛇身 geom ↔ 墙 / 静态障碍 geom」才计一次。

## 4. 为「尽快追到」调整的参数（可一键回退）

删完功能后实测发现目标**不可达**：`oracle` 解析追击跑 600 步 0 捕获——蛇的 `max_speed=1.2` 经 MuJoCo 速度伺服后头部实际只有约 0.9，而老鼠 `flee` 速度 0.70 且 `mouse_alert_distance=4.0` 大于初始距离，导致老鼠全程逃命。以下调整让追捕可达，但保留挑战性（老鼠仍会逃、回巢、休息）。

| 配置项 | 旧值 | 新值 | 理由 / 回退位置 |
| --- | --- | --- | --- |
| `max_speed` | 1.2 | **1.8** | 伺服后头部约 1.0~1.6，明显快于老鼠 0.70 |
| `capture_distance` | 0.38 | **0.45** | 蛇头 0.12 + 猎物 0.22 = 0.34，留接触余量 |
| `mouse_alert_distance` | 4.0 | **3.0** | 让蛇先有接近窗口，而不是开局即永久 FLEE |
| `progress_shaping` | 0.0 | **0.2** | 稠密「靠近」信号，配合时间惩罚鼓励快 |
| `prey_type` 默认 | `apple` | **`mouse`** | 聚焦追鼠 |
| evolve 适应度步数惩罚 | 0.002 | **0.005** | 同样抓 1 只，50 步必须优于 100 步 |

全部集中在 `snake3d/config.py`（前五项）与 `snake3d/evolve.py::_run_episode`（最后一项）。

## 5. 实测结果（本机，`.venv` Python 3.13 / mujoco 4.0.1 / torch 2.15 CPU）

**统一评测** `python -m snake3d.eval_pursuit --games 5 --max-episode-steps 400 --genome artifacts/evolution_mouse_slim/best_genome.npz`
（`full` 带障碍、seed 2000，报告 `artifacts/pursuit_report.json`；主指标是「首次捕获步数」，越小越好）

| 策略 | 成功率 | 均捕获 | 首次捕获步数 | 平均捕获步数 | 碰撞 |
| --- | --- | --- | --- | --- | --- |
| oracle 解析追击 | 0.80 | 1.20 | 232.4 | 206.2 | 45.2 |
| 内置追食本能（未训练） | 1.00 | 1.40 | 206.4 | 192.3 | 44.4 |
| 随机动作 | 0.00 | 0.00 | 400.0（未抓到） | — | 15.8 |
| **6 代进化基因（推荐）** | **1.00** | 1.20 | **193.6** | 208.3 | 47.6 |

另一口径 `python -m snake3d.evaluate_genome --genome ... --prey-type mouse --episodes 5 --max-episode-steps 400`
（`stage0` 无障碍、seed 3000）：成功率 **1.00**、均捕获 1.00、首次捕获 **222.6 步**（171/298/287/250/107）。两份报告口径不同（有无障碍、不同 seed），**不要并列比较**。

**训练链路冒烟**：6 代短进化完成并产出 `artifacts/evolution_mouse_slim/{best_genome.npz, evolution_metrics.json, successful_replay.npz}`；PPO 400 步训练产出 `artifacts/ppo_slim_smoke.zip`；世界模型 300 样本 / 2 轮 `validation_loss 1.095 → 0.431`，产出 `artifacts/world_model_slim.pt`。

**结论不粉饰**：第 0 代（本能先验）成功率就是 1.0，6 代短进化没有稳定超过它（评估只 3 局、噪声大），再次印证旧项目「结构化先验 > 纯学习」。首次捕获约 194 步（≈19 秒 @ dt=0.1s）、碰撞约 45 次/局，说明**避墙与身体控制**是下一个真正的瓶颈，继续调奖励权重收益有限。

## 6. 复现命令

```bash
# 统一追捕评测（主指标：首次捕获步数）
python -m snake3d.eval_pursuit --games 5 --max-episode-steps 400 \
  --genome artifacts/evolution_mouse_slim/best_genome.npz

# 重新进化（默认输出 artifacts/evolution_mouse_slim/）
python -m snake3d.evolve --prey-type mouse --generations 20 --population 64

# PPO / 世界模型（默认追鼠）
python -m snake3d.train_ppo --stage stage0 --total-timesteps 100000
python -m snake3d.train_world_model --steps 10000 --epochs 10

# 桌面演示 / 网页演示
python run_snake3d.py
python run_snake3d_web.py
```

## 7. 兼容性（重要）

- **旧 checkpoint 全部不兼容**：`artifacts/evolution_stage0_instinct/`、`artifacts/evolution_stage1_mouse/` 等旧基因是 34 维观测 + 3 动作；旧 PPO `.zip` 与世界模型权重同理。`load_genome` 会明确报 `genome obs_dim=34, expected 26` 并提示重训，不会静默错位。
- **网页演示不会因此白屏**：`create_app()` 加载基因失败时自动回退到 `_instinct_genome()` 解析构造的「追食本能」策略，HUD 显示「内置追食本能（未训练）」并在 `title` 里给出原因。
- 默认基因 / 指标路径已改为 `artifacts/evolution_mouse_slim/`。

## 8. 已知边界与后续可做

1. **老鼠 REST 期间不可捕获**（`_update_prey` 的 `not mouse.at_nest` 条件）：这是保留的猎物行为机制，蛇追到巢边也吃不到。若想纯追捕，可去掉该条件或把 `mouse_rest_duration` 调小。
2. **世界模型的 `termination_head` 训练目标恒 0**（现在没有死亡终止），仅为 Gymnasium 接口完整而保留，可删。
3. **碰撞仍偏高**：oracle 与本能策略都不会主动避墙。要让蛇"控制好自己的身体"，下一步应把避障/身体姿态写进观测或奖励，而不是继续调逃跑速度。
4. **历史文档已失效**：`.codeartsdoer/plans/` 下 6 份 design.md / task.md 描述的是含区域与生理系统的旧接口；`snake3d/3D化提示词.md` 顶部已加版本提示，其中 P2「生理耦合」「休息区温湿度」「食物补充能量」若以后要补，必须先按当前 26 维 / 2 动作接口重写。
5. **补回被删功能的顺序**（若以后需要）：`config.py` 加字段 → `model.py` 加 geom → `env.py` 加观测维度与奖励/终止 → `web_state.py` + 前端加显示 → `torch_models.py` 加预测头 → 重新训练所有 checkpoint。不要只改其中一层。

所有改动与新产物**均未提交 git**。系统临时目录 `C:\Users\yu320\AppData\Local\Temp\snake3d_backup_20261122_2005` 留有改动前的 `snake3d/` 完整备份。

---

## 9. 本机能力边界（2026-11-22 实测，后续方案请勿超纲）

> 用户明确要求：所有方案必须贴合这台笔记本，不要给跑不起来的东西。以下为实测值，不是估算。给本项目提任何训练/架构建议前先读这一节。

### 9.1 硬件与运行环境

| 项 | 实测值 | 对方案的约束 |
| --- | --- | --- |
| CPU | Intel i7-14650HX，**16 物理核 / 24 逻辑线程** | CPU 训练完全够用，不必上 GPU |
| 内存 | 16.94 GB 总量，**当前可用仅约 4.0 GB（占用 76%）** | 别开大 replay buffer、别同时开 Web 服务与训练、worker 数 ≤ 4 |
| 显卡 | RTX 4060 Laptop **8 GB**（`nvidia-smi` 8188 MiB，驱动 616.92） | ⚠️ **但用不上**：见下一条 |
| PyTorch | `2.15.0+cpu`，`torch.cuda.is_available() == False`，16 线程 | **所有训练实际走 CPU**；任何假设 CUDA / `device="cuda"` 的代码会失败或静默退化 |
| Python / 库 | 3.13.14；numpy 2.5.5、mujoco 4.0.1、gymnasium 1.4.0、SB3 2.9.2、fastapi 0.165.0、pygame 2.6.1 | 已装齐，不要再引入 JAX / CUDA 版 torch / 大型框架 |
| 磁盘 | D: 剩余 468 GB | 不紧张 |
| 系统 | Windows 11 专业版 64 位 | multiprocessing 用 `spawn`，worker 启动有开销 |

**内存峰值未能可靠测得**（系统 API 采样两次返回不合理的 9 MB、一次解析失败），因此本文不给出内存峰值数字。可依据的是：上述所有规模的训练都**实际跑完、无 OOM**；20k 样本仅约 2 MB 数据、模型 1.15 MB，主要占用是 PyTorch 运行时，远低于 4 GB 可用量。

### 9.2 实测吞吐（单进程、纯 CPU、无 CUDA）

| 任务 | 规模 | 墙钟时间 |
| --- | --- | --- |
| MuJoCo 环境步进 | 2000 步 | 1.05 s → **1898 步/秒** |
| `eval_pursuit.py` | 3 策略 × 5 局 × 400 步 | 3 s |
| `train_world_model.py` | 3k 样本 / 5 轮 / batch 64 | 6.2 s |
| `train_world_model.py` | 20k 样本 / 10 轮 / batch 128 | 19.1 s（val loss 0.1248，产物 `artifacts/world_model_laptop.pt`） |
| `train_ppo.py` | 3k 步 | 8.6 s |
| `train_ppo.py` | 10k 步 / n_steps 512 | 17.7 s |
| `evolve.py` | 6 代 / 24 种群 / 4 workers / 400 步 | 25 s |

### 9.3 预算表

**放心跑（已实测）**
- `eval_pursuit.py`、`evaluate_genome.py`、`selftest.py`（秒级）；
- `evolve.py` ≤ 20 代 / population ≤ 64 / **workers ≤ 4** / 400 步；
- `train_ppo.py` ≤ 100k 步（按 10k≈18 s 线性外推约 3 分钟，n_steps 调大会更慢）；
- `train_world_model.py` ≤ 5 万样本 / 20 轮 / batch ≤ 128；
- `run_snake3d_web.py` 或 `run_snake3d.py` 演示 —— **不要与训练同时开**（可用内存只有约 4 GB）。

**能跑但要先减量**
- workers > 4：每个 spawn worker 各带一份 MuJoCo + numpy；
- batch > 256、样本 > 1e5：CPU 上时间近似线性增长，且吃内存；
- 想跑更长训练：先关掉浏览器/其它占用内存的程序，再开跑。

**明确不要碰（超纲）**
- **30M 环境步 / 17 天游戏时间**（DreamerV3 挖钻石的量级）：纯环境步进就约 4.4 小时，加上训练远超本机预算；
- DreamerV3 默认配置：`replay.size: 5e6`、`envs: 16`、200M 参数 RSSM、`train_ratio: 32`；
- **在线 RSSM + actor/critic 并发想象循环**：CPU-only + 4 GB 可用内存下，三网络 + replay + 想象 batch 同驻，调试成本远大于收益；
- IRIS Transformer、MCTS、像素编码器（26 维状态不需要）；
- 为了"用上 4060"去装 CUDA 版 torch：需下载 2~3 GB、匹配驱动 616.92 对应的 CUDA 版本，而本项目模型仅 1.15 MB，GPU kernel 启动开销很可能比 CPU 更慢。**现在不做**。

### 9.4 对 `WORLD_MODEL_RESEARCH.md` 第 9.4 节建议的降级

上一轮把「RSSM + 在线 actor/critic 想象循环」称为"最小实验"，**在本机配置下不成立，予以撤回**。按实测预算裁剪后：

| 上一轮建议 | 本机结论 |
| --- | --- |
| RSSM（离散 z + KL free bits） | ❌ 撤回，CPU-only + 4 GB 不值得 |
| 在线想象循环 + λ-return 更新 actor/critic | ❌ 撤回，同上 |
| `reward_head` → symlog / two-hot | ✅ **唯一保留**：纯 PyTorch 小改动，离线监督 20k 样本 19 秒可验证 |
| 短想象 15 步、三网络并发训练（理念） | ✅ 只作为读代码时的参照，不落地 |

**主推路线改为不学世界模型**：环境 1898 步/秒、MuJoCo 本身零误差，继续用 `evolve.py` / 真实环境短程 MPC 提升"首次捕获步数"（当前基线 193.6 步），性价比远高于学近似模型。真正瓶颈仍是避墙与身体控制（约 45 次碰撞/局），应改观测或奖励，不是加模型。

---

## 10. 下一步决策快照（2026-11-22 21:00，基于通盘盘点 + 实测）

> 这是**当时的决策**，若用户改变方向请先更新本节。依据：用户目标（控制身体 / 尽快追到并吃掉老鼠 / 不死亡 / 不要固定回路）、第 9 节的本机能力边界、以及下面 10.2 的新实测。

### 10.1 优先级（别跳步）

| 序 | 动作 | 为什么 | 预算 | 验收 |
| --- | --- | --- | --- | --- |
| **0** | **先 `git commit` 一个稳定快照** | 盘点发现 **43+ 项改动全部未提交**（14 个已修改 + 29 个未跟踪），其中大量未跟踪文件删除后不可恢复；前一天刚发生过一次手动回退；而第 1 步会改观测维度，导致所有旧 checkpoint 失效 | 5 分钟，不动代码 | 有一个可回退的提交 |
| **1** | **给观测加几何信息并重训基因**（主推） | 见 10.2：策略看不见墙和障碍是已量化的瓶颈 | 约 30 分钟，其中训练约 2 分钟 | 首次捕获 < 160 步、碰撞 < 35、成功率不降 |
| **2** | 条件性把碰撞写进奖励 | **仅当第 1 步后仍明显贴墙**；改奖励会改变任务定义，先别动 | 10 分钟 | 与第 1 步同口径对比 |
| 3 | 工程债收尾（不阻塞主线） | 见 10.5 | 可选 | — |

### 10.2 支撑证据（本轮新增实测，`full` / 进化基因 / 5 局 400 步 / seed 2000–2004）

- **碰撞来源拆解**：`obstacle_1` 120 次、`obstacle_0` 41、`obstacle_2` 24，四墙合计 94 → **静态障碍占约 78%**。
- **障碍的代价**：`stage0`（无障碍，墙仍在）首次捕获 **164.2 步** / 均捕获 1.6 / 均碰撞 36.6；`full` 为 **193.6 步** / 1.2 / 47.6 —— 三个障碍让捕获慢约 18%、少抓 0.4 只。
- **信息缺失**：26 维观测里没有任何墙距、障碍方位或自碰撞量；`evolve._policy_features` 与 `diagnose_stage0.oracle_action` 只用猎物 delta + yaw 算转向，策略**完全不避障**。
- **信息值钱的直接证明**：一段**未落盘**的临时规则（前方 1.0 m 净空 < 0.45 就朝更空的一侧转向、速度限 0.6）让首次捕获 **193.6 → 156.4 步（-19%）**、碰撞 **47.6 → 38.6**，均捕获仍 1.2；改善几乎全部来自原本最差的两局（274→193、300→195），快的局基本不变（98→99、109→109、187→186）。

结论：瓶颈是「策略看不见几何」，不是权重没调好、不是老鼠跑太快、更不是缺世界模型。

### 10.3 第 1 步具体落点（贴合 26 维 / 2 动作接口）

1. `env._get_observation()` **在末尾追加 6~8 维**：头前方 / 左 / 右三个方向上「到最近墙的距离」与「到最近静态障碍的净空」，归一化到 `[0,1]`；`observation_dim()` 由 `2*n+10` 改为 `2*n+16`（默认 26 → 32）。
   - 追加在**末尾**，因此 `evolve._prey_delta` 的硬编码索引 `6 + 2*(n_segments-1)`、`diagnose_stage0.oracle_action` 的同一索引都不受影响；
   - `torch_models.py` 输入维度由 `observation_dim()` 自动跟随；`web_state.py` 无需改。
2. `load_genome` 会因 `obs_dim` 变化拒绝旧基因（26 维）→ **必须重训**。命令：`python -m snake3d.evolve --prey-type mouse --generations 20 --population 32 --workers 4 --max-episode-steps 400 --save-dir artifacts/evolution_mouse_geo`（按 6 代 25 s 外推约 1.5 分钟，workers ≤ 4 符合第 9 节预算）。
3. 验收：`python -m snake3d.eval_pursuit --games 5 --max-episode-steps 400 --genome artifacts/evolution_mouse_geo/best_genome.npz`，与 `artifacts/pursuit_report.json` 的 193.6 步 / 47.6 碰撞同口径比较。
4. **不要把临时避障规则写死进策略**：用户明确否定「一直走固定路 / 预设走法」；那段规则只用于验证信息价值，最终要让策略自己学会利用几何特征。

### 10.4 什么时候换方向

- 20 代后首次捕获不再下降 → 线性策略 + 局部观测到顶，再试 `train_ppo.py`（100k 步约 3 分钟）或短程 MPC，都在预算内。
- 避障解决后若天花板变成老鼠 `FLEE` / `REST`（回巢 3 秒不可捕获）→ 那时才讨论调猎物行为；现在动它会掩盖避障问题。
- **现在不要碰**：世界模型 RSSM / 在线想象循环（第 9.4 已撤回）、`reward_head` two-hot（收益不确定）、2D 继续加算法（99 分封顶）、补回区域与生理系统（用户说以后再补）、手势/温湿度/交互（`3D化提示词.md` P0–P3，与当前目标无关）、CUDA 版 torch。

### 10.5 顺带发现的工程债（不阻塞主线）

- `README.md` / `CHANGES.md` 里「36 / 37 个产品级 `.py`」已过时，顶层实有 **48 个**。
- 43 项改动全部未提交；`CHANGES.md:5` 自述的「13 个 M + 1 个 ??」也已过期。
- 只写不读的产物：`successful_replay.npz`、各 `ppo*.zip`、`world_model*.pt`；`torch_models.termination_head` 训练目标恒 0（没有死亡终止）。
- 6 份 `.codeartsdoer/plans/*/task.md` 没有状态字段，其中 `snake3d-evolution-bootstrap/task.md` 的 T2 重复两遍；这些设计文档描述旧接口，已在 README/CHANGES 声明失效。
- `_scratch/` 仍有 168 个历史脚本带硬编码路径（上一轮有意保留）。

以上放到第 3 步收尾，不影响"尽快追到老鼠"这条主线。
