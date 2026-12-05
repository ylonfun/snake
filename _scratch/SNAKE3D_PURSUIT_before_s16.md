# Snake3D 技术文档：纯追鼠（第 1–15 节，2026-11-22）→ 猫抓老鼠（第 16 节起，2026-11-24）

> 面向在其它机器 / 会话接手本项目的 AI 或助手：**现行生效的规则与接口从第 16 节开始**（2026-11-24 起的回合制「猫抓老鼠」）。第 1–15 节描述的是 2026-11-22 当天实际生效的「纯追鼠」版接口，现已过期，保留作历史。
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
- **观测**：`observation_dim = 2*n_segments + 16`，默认 8 节 = **32 维**，全部归一化到 `[0,1]`。
  `0-1` 头位置、`2-3` sin/cos(yaw)、`4-5` 头速度、`6..` 各关节角/角速度 `2(n-1)` 维、接着猎物相对位置 2、猎物速度 2、上一步动作 2；
  **末尾 6 维是几何净空**（2026-11-22 新增）：前 / 左 / 右三个方向 ×（到墙距离、到最近静态障碍净空），探测上限 4 m。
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

- **旧 checkpoint 全部不兼容**：`artifacts/evolution_stage0_instinct/`、`artifacts/evolution_stage1_mouse/` 等旧基因是 34 维观测 + 3 动作；2026-11-22 上午的 `evolution_mouse_slim/` 是 26 维（无几何净空）；旧 PPO `.zip` 与世界模型权重同理。`load_genome` 会明确报 `genome obs_dim=26, expected 32` 并提示重训，不会静默错位。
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
- IRIS Transformer、MCTS、像素编码器（32 维状态不需要）；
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

## 10. 下一步决策快照（2026-11-22 21:00，已执行 → 结果见第 11 节）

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

- `README.md` / `history/CHANGES.md` 里「36 / 37 个产品级 `.py`」已过时，顶层实有 **48 个**。
- 43 项改动全部未提交；`history/CHANGES.md` 第 5 行自述的「13 个 M + 1 个 ??」也已过期（该节写于 2026-11-21，仅作历史）。
- 只写不读的产物：`successful_replay.npz`、各 `ppo*.zip`、`world_model*.pt`；`torch_models.termination_head` 训练目标恒 0（没有死亡终止）。
- 6 份 `.codeartsdoer/plans/*/task.md` 没有状态字段，其中 `snake3d-evolution-bootstrap/task.md` 的 T2 重复两遍；这些设计文档描述旧接口，已在 README/CHANGES 声明失效。
- `_scratch/` 仍有 168 个历史脚本带硬编码路径（上一轮有意保留）。

以上放到第 3 步收尾，不影响"尽快追到老鼠"这条主线。

---

## 11. 第 1 步执行结果（2026-11-22 21:40）：几何观测已落地，但没有提升成绩

### 11.1 改了什么

- `env._get_observation()` **末尾追加 6 维几何净空**（前 / 左 / 右 × 墙距 / 障碍净空，探测 4 m），`observation_dim` **26 → 32**；新增 `_collect_obstacle_shapes()` 与 `_ray_clearance()`。数值已验证：贴近北墙时前向墙距 0.12、正对障碍时净空 0.10，与解析值一致。
- `evolve._run_episode` 适应度加入 **`-0.05 × collisions`**，返回值改为四元组；逐代指标新增 `eval_mean_collisions`；`evaluate_genome` 输出 `mean_collisions`。
- `webapp` 默认基因 / 指标路径改到 `artifacts/evolution_mouse_geo/`（旧 26 维基因已不兼容，会自动回退内置本能）。
- 新增验证脚本 `_scratch/mpc_probe.py`（MuJoCo 状态克隆 + 短程 MPC，一次性质疑验证）。

### 11.2 三次学习尝试，都没超过内置本能（full / mouse / 400 步 / 10 局同口径）

| 策略 | 成功率 | 均捕获 | 首次捕获步数 | 碰撞 |
| --- | --- | --- | --- | --- |
| **内置追食本能（解析构造）** | **1.00** | **1.30** | **185.9** | 44.4 |
| oracle 解析追击 | 0.90 | 1.10 | 203.9 | 61.0 |
| 进化 20 代（32 维，无碰撞惩罚） | 0.90 | 1.20 | 200.3 | 55.9 |
| 进化 20 代（32 维 + 碰撞惩罚） | 1.00 | 1.40 | 205.2 | 58.4 |
| PPO 100k 步（32 维，默认 2000 步 episode） | 0.20 | 0.40 | — | — |

> PPO 的 episode 长度与上表不同（`max_episode_steps` 默认 2000），但成功率 0.2 / 均捕获 0.4 已足以说明它没有学会追捕。训练曲线 `ep_rew_mean` 长期停在 -20 附近。

### 11.3 一个必须纠正的推断

上一轮根据「78% 碰撞来自静态障碍」推断「补几何观测就能更快」，**这个推断被数据推翻了一半**：

- 障碍确实让捕获变慢（`stage0` 164.2 vs `full` 193.6，5 局）；
- 但**主动避障没有把时间拿回来**：本能 + 安全层把碰撞从 44.4 降到 **24.3**，首次捕获反而 185.9 → **190.0**；更强的安全层（1.5 m / 0.6）把碰撞压到 16.3，首次退化到 **250.5**。
- 因此：**碰撞次数不是有效瓶颈指标**。绕开障碍本身就要多走路，强行避障反而增加路程；捕获慢主要来自「追捕控制 + 老鼠逃跑」，不是「撞上去减速」。

### 11.4 短程 MPC 也不行

`_scratch/mpc_probe.py`：真实 MuJoCo `mj_getState/mj_setState` 克隆 + 10 组候选动作 × 5 步前瞻，评分 = 距离和 + 碰撞惩罚。5 局结果：首次 **243.2** 步、捕获 1.20、碰撞 **8.0**。碰撞极低但追捕太保守，仍不如本能。说明「每步局部贪心规划」不足以超过解析追击；要更好需要多步动作序列搜索 + 老鼠运动模型，工作量与收益不匹配。

### 11.5 当前结论

1. **3D 线当前最优策略是内置追食本能（185.9 步 / 1.30 捕获）**，不是任何训练产物。这与 2D 线「解析 / 结构化方法 > 学习」的结论一致。
2. 32 维几何观测与碰撞惩罚**保留**：它们是正确的基础设施，只是当前学习器用不上；也正因为有了它们，「策略看不见几何」这个假设才被干净地证伪。
3. **不建议继续在「提升分数」上加投入**：三次学习 + 一次 MPC 都没超过解析本能，继续调参属于低收益。
4. 若还要提升，只剩两条路，且都要改任务设定或显著加复杂度：
   - 多步动作序列搜索 + 老鼠运动模型（预测逃跑方向），而不是单步贪心；
   - 课程学习（先静止 / 慢速老鼠，再逐步加速），让学习路线有机会。
5. 更实际的收尾：把 3D 线定位为「可运行、可演示、可继续研究的平台」，Web 默认用本能，补一次 git 提交，然后回到 2D 线整理展示材料（2D 已有完整故事）。

### 11.6 复现

```bash
python -m snake3d.eval_pursuit --games 10 --max-episode-steps 400 \
  --genome artifacts/evolution_mouse_geo/best_genome.npz
python _scratch/mpc_probe.py
```

---

## 12. 实验看板（每轮改动后更新）

**为什么另做**：2D 菜单里的「世界模型 Dreamer」是 `launcher.py` 的第 7 个模式，展示的是 2D Dreamer 的 10 个阶段存档，与 3D 追鼠不是同一套环境、同一套指标。把 3D 结果接到那个按钮上会把两条实验线混在一起，所以看板独立存在。

- **生成**：`python -m snake3d.report` → `artifacts/pursuit_dashboard.html`（自包含、无 CDN 依赖、约 17 KB）。
- **查看**：直接双击 HTML；或 `python run_snake3d_web.py` 后访问 `/dashboard`（`webapp.py` 已加该路由）。
- **数据源**（全部读 JSON，缺失显示 "—"，不手抄、不编造）：
  - `artifacts/pursuit_geo_report.json`（eval_pursuit 10 局）
  - `artifacts/pursuit_ablations.json`（安全层 / MPC 等未自动落盘的手工消融）
  - `artifacts/evolution_mouse_geo{, _pen}/evolution_metrics.json`（逐代曲线）
  - `artifacts/ppo_mouse_geo_metrics.json`（PPO 评估曲线）
- **页面内容**：执行阶段（0 快照 / 1a 观测 / 1b 重训 / 2 下一步）、关键数字、首次捕获步数条形图、碰撞条形图、进化与 PPO 训练曲线、关键发现、已知问题、下一步选项、复现命令、git 提交链。
- **惯例（重要）**：以后每轮改动 / 训练 / 评测后，**先跑 `python -m snake3d.report` 更新看板，再向用户汇报**；新增的手工消融数据写进 `artifacts/pursuit_ablations.json`，不要直接改 HTML。

### 12.1 实时演示（随机出生，不是录屏）

- **启动**：`python run_snake3d_web.py` → 打开 `http://127.0.0.1:8000`（端口可用 `--port` 改）。
  - 默认 `--policy genome`：加载训练权重 `artifacts/evolution_mouse_geo/best_genome.npz`；
  - `--policy instinct`：改用内置解析本能（10 局实测 **185.9 步**，比训练基因 200.3 更快）。
- **每次开局 / 点「复位」都随机**：蛇头位置 + 朝向、老鼠位置全部重新采样。实现是 `env.reset(randomize_spawn=True)` → `_randomize_spawn()`，逐节检查墙与障碍净空（最多 64 次采样）。
- **不影响训练与评测**：默认 `reset()` 仍是固定出生 `(0,0)`，`eval_pursuit` / `evolve` 的成绩保持可复现。
- **已验证**：10 个 seed 的蛇头位置标准差 4.19 / 3.82、朝向随机、最小净空 0.53 m（不会生成在墙或障碍里）；WebSocket 实测初始 `spawn_randomized=True`，12 帧后蛇头移动、距离变化，复位后 `steps=0` 且换到新位置。

---

## 13. 物理修正（2026-11-22 22:15）：真正的瓶颈是「身体太重 + 伺服太弱」

### 13.1 用户观察

「这条蛇只能控制头部、控制不了尾部，速度慢，身体还会因惯性甩过去，严重影响行走节奏。」——**观察完全正确**，而且这是此前所有策略都追不上老鼠的根因。

### 13.2 诊断（实测，不是推测）

| 项 | 实测值 | 含义 |
| --- | --- | --- |
| 每节质量 | **26.239 kg**（8 节共 211 kg），root 仅 1 kg | MuJoCo 按 geom 体积 × 默认密度 1000 自动算出；头只占 0.5% |
| 关节伺服 | kp=5、力矩上限 **±2 N·m** | 对 0.845 kg·m² 的节段来说角加速度只有约 2.4 rad/s² |
| 关节跟踪误差 | 均值 **0.399 rad（23°）**，最大 0.628 rad | 身体根本没按目标波形走，ctrrange 只有 ±0.8 |
| 速度 | 指令 1.8 → 实测 **0.431 m/s（24%）** | 老鼠逃跑速度 0.70 m/s，**物理上追不上** |
| 甩尾 | 尾部速度与头部夹角均值 **68.6°**、最大 180° | 横向速度最大 0.965 m/s，比前进速度还大 |
| 体波贡献 | 振幅 0→0.8 扫过，速度**完全不变**（0.431） | 正弦摆动对推进零贡献，只增加跟踪误差与甩尾 |

关键教训：之前把 `max_speed` 从 1.2 调到 1.8 只改了**指令**，没改**实际速度**（仍是 0.43），所以那一步等于没调。

### 13.3 修正（4 处，全部实测验证）

| 项 | 旧值 | 新值 | 位置 | 理由 |
| --- | --- | --- | --- | --- |
| geom density | 默认 1000（26.2 kg/节） | **50**（1.31 kg/节，全身 10.5 kg） | `model.py` | 头部要能带动身体 |
| bend forcerange | ±2 N·m | **±10 N·m** | `model.py` | 关节要有力矩跟上波形 |
| bend kp | 5 | **20** | `model.py` | 提高位置伺服刚度 |
| 体波振幅 | 0.55 | **0.15** | `env.py` | 实测对推进无贡献，只保留视觉波动 |

> 质量再降到 ×0.02（0.5 kg/节）会出现 `QACC NaN` 数值不稳定，所以停在 1.31 kg/节。

### 13.4 结果（10 局 / full / 400 步 / seed 2000–2009）

| 策略 | 修正前首次捕获 | 修正后首次捕获 | 修正后均捕获 | 修正后碰撞 |
| --- | --- | --- | --- | --- |
| 内置追食本能 | 185.9 | **63.0** | 3.10 | 93.8 |
| 进化基因 | 200.3 | **76.2** | 3.00 | 90.7 |
| oracle 解析追击 | — | 97.5 | 2.60 | 132.4 |
| 随机动作 | 400（未捕获） | 400（未捕获） | 0.00 | 129.4 |

- 直线速度：**0.431 → 1.631 m/s（指令的 91%）**。
- 验收线 `<160 步` **达成**（63.0，超出 97 步）。
- 旧物理下的所有历史成绩（185.9 / 200.3 / 195 等）**与新物理不可比**，不要混用。

### 13.5 新瓶颈（从"追不上"变成"转不过来 + 撞得多"）

1. ~~碰撞 90~132 次/局~~：**已被第 14 节取代** —— 身体改为沿头部轨迹主动跟随，直线横向速度归零；碰撞仍在 92~138，但不影响得分。
2. ~~身体仍无主动控制~~：**已修**，见第 14 节。7 个关节不再开环正弦，而是由 `_spine_targets` 压到头部走过的轨迹上。若要让策略自己决定步态，仍需把振幅/相位差加进动作空间（未做）。
3. **`evolve` 不保存全局最优**：每代覆盖 `best_genome.npz`；本次训练第 11 代评估出现过 **56.4 步**的个体，但最终文件是最后一代（153.8 步，10 局复测 76.2）。这是一个独立的小 bug，可修。
4. 老鼠回巢休息 3 秒不可捕获；旧 26 维 checkpoint 不兼容。

### 13.6 下一步（按性价比）

- **A 转向/碰撞优化**：在修正物理下重训（已跑 20 代，基因 76.2）并加转向平滑/碰撞惩罚；先修 `evolve` 的全局最优保存。
- ~~**B 给身体加主动控制**~~：**已按另一种方式实现**（第 14 节，轨迹跟随）。若还想让策略自己决定步态，再把 CPG 振幅/相位差作为额外动作维度。
- **C 课程学习**：先慢速老鼠再加速。

实时演示默认加载 `artifacts/evolution_mouse_fast/best_genome.npz`（76.2 步）；`--policy instinct` 用更快的解析本能（63.0 步）。

## 14. 身体主动控制（2026-11-22 22:40）：把「链条第」改成「蛇」

### 14.1 用户观察与实测确认

用户反馈：转向后尾部仍朝原方向甩，像一节无动力的链条在光滑桌面上，影响前进方向。

实测（`full`，直线 30 步）确认属实且比观感更严重：

| 指标 | 修正前 |
| --- | --- |
| 各节横向速度（垂直头部前进方向） | 均值 **2.083 m/s**、峰值 6.132 m/s（头部前进只有 1.66 m/s） |
| 尾部与头部速度夹角 | 均值 **38.6°**、最大 76° |
| 松舵后朝向继续被尾巴推动 | **118.4°** |
| 关节被动弯曲 RMS | 0.254 rad |

原因有两层：`<joint>` 没有写 `damping`（MuJoCo 默认 0），位置伺服只有 kp 20、力矩 ±10 N·m，属于欠阻尼；同时 7 个关节只喂**开环正弦**，策略完全无法决定身体姿态。

### 14.2 改法：沿头部轨迹主动跟随（path-following spine）

`env.py` 新增：

- `self._head_path`：每个**物理子步**（frame_skip=5）记录一次头部位置，deque 512 点；
- `_spine_targets(head)`：从头部沿轨迹回退，取弧长 `i × segment_length` 处的点作为第 i 节的目标位置；相邻节段方向之差即关节目标角；轨迹不足时沿最早一段方向向后直伸；
- `_set_physics_controls`：不再喂正弦，改为把 `_spine_targets` 写进 7 个位置伺服。

`model.py`：

- 7 个 `joint_i` 增加 `damping="0.5"`（粘弹性，纯数值/物理稳定用，不是主要手段）；
- `steer` 速度伺服 `kv` **10 → 20**。原因见 14.4。

### 14.3 效果（同口径，10 局 / 20 局）

| 指标 | 修正前 | 修正后 |
| --- | --- | --- |
| 直线各节横向速度 | 2.083 m/s | **0.000 m/s** |
| 直线关节角 | 被动摆动 | **全部 0** |
| 直线头速 | 1.66 m/s | **1.80 m/s**（指令 100%） |
| 松舵后朝向漂移 | 118.4° | **0°** |
| 本能首次捕获 | 185.9（旧物理）/ 63.0（修正物理） | **51.4** |
| 进化基因首次捕获 | 76.2（旧物理） | **44.9** |
| 成功率 | 0.8~1.0 | **1.0（10/10）** |

20 局稳定性压测（seed 3000~3019）：本能 61.0 步 / 均捕获 3.50；spine 基因 61.8 步 / 均捕获 **4.40**、碰撞 92.0；**0 局数值发散**。

### 14.4 两个必须记下来的坑

1. **贴死后转向力矩不足**：身体贴到轨迹上以后，头部顶住障碍时 `steer` 只有 9 N·m，顶不过接触约束——实测 100 步只转 0.33 rad、头速 0.00，2/10 局永久卡死。把 `kv` 提到 **20** 后卡死消失（0/20）；提到 25/30 会震荡，40 直接 QACC NaN 发散。**20 是稳定上限**。
2. **不要用 `biasprm[1]` 改速度伺服**：`velocity` 执行器的阻尼系数在 `biasprm[2]`（`biasprm = [0, 0, -kv, 0]`），`position` 执行器才在 `biasprm[1]`。之前一轮扫参写错索引，得到的数据全部作废，已在本节更正。

### 14.5 时长上限已移除

`Snake3DConfig.max_episode_steps` 默认从 2000 改为 **0 = 不限时长**；`env.step` 只在 `> 0` 时截断。实时演示、桌面演示因此可以一直跑。

评测/训练脚本仍保留 `--max-episode-steps`（默认 400/600），那是**测量窗口**：没有它，一局永远不会结束，算不出「首次捕获步数」。这不是游戏规则。

### 14.6 已知边界

- `evolve` 每代覆盖 `best_genome.npz`，不保存全局最优：本次中间代出现过 53 步个体，最终文件是末代（106 步）。独立 bug，未修。
- 碰撞 92~138 次/局（速度快、转向仍只控根节点），不影响得分但会让贴墙变慢。
- 关节限位 ±0.8 rad，急 S 弯时目标角会顶到限位；放宽到 ±1.2 实测无提升，暂不改。
- 身体姿态由跟随算法决定，策略只能通过头部转向/速度**间接**影响。若要让策略自己决定步态，需要把振幅/相位差作为额外动作维度（未做）。

### 14.7 复现

```bash
python -m snake3d.eval_pursuit --games 10 --max-episode-steps 400 \
  --genome artifacts/evolution_mouse_spine/best_genome.npz
python -m snake3d.evolve --stage full --generations 12 --population 24 --workers 4 \
  --save-dir artifacts/evolution_mouse_spine
python -m snake3d.report          # 看板
python run_snake3d_web.py         # 实时演示（默认加载 evolution_mouse_spine，不限时长）
```

## 15. 按「复用优先」补做的检索与决策（2026-11-22 23:05）

用户定的规则：遇到问题先查论文 / GitHub，能用就用、能改就改、完全不适配才自研；自研前必须说明为什么现成方案不行。本节是对第 14 节「身体控制」的补课——当时没查就自己写了，现在回头核对。

### 15.1 一手核实过的来源

| 来源 | 与本项目的关系 | 核实方式 |
| --- | --- | --- |
| Choset & Henning, *A Follow-the-Leader Approach to Serpentine Robot Motion Planning*, J. Aerospace Engineering **12(2):65–73, 1999**, DOI `10.1061/(ASCE)0893-1321(1999)12:2(65)` | **Follow-the-Leader（FTL）的原始出处**：只操控头部，其余各节沿头部走过的路径跟随 | ASCE 官网论文页 + DOI 页，确认作者、卷期、页码 |
| Liljebäck, Pettersen, Stavdahl, Gravdahl, *Path following control of snake robots in unstructured environments*, ICRA 2011, pp. 503–510, DOI `10.1109/ICRA.2011.5979566` | 蛇形机器人路径跟随框架：body wave + 环境适应 + 航向控制三部分 | NTNU Open 全文页（含摘要与页码） |
| Liljebäck et al., *Controllability and Stability Analysis of Planar Snake Robot Locomotion*, IEEE TAC **56(6):1365–1380, 2011**, DOI `10.1109/TAC.2010.2088830` | **关键判决**：各向同性摩擦下平面蛇形机器人不可控；靠身体摆动推进必须有各向异性摩擦 | SINTEF 论文页（摘要明确写出该结论） |
| Liljebäck et al., *Compliant Control of the Body Shape of Snake Robots*, ICRA 2014, pp. 4548–4555, DOI `10.1109/ICRA.2014.6907523` | 身体形状控制：给形状曲线加质量-弹簧-阻尼 | NTNU Open 全文页 |
| Mohammad et al., *An Efficient Follow-the-Leader Strategy for Continuum Robot Navigation and Coiling*, IEEE RA-L **6(4):7493–7500, 2021**, DOI `10.1109/LRA.2021.3097265` | FTL 的工程实现：在线逐步调整、16 自由度 | 诺丁汉大学机构库（含作者、卷期、页码、许可证说明） |
| *A geometric approach for follow-the-leader motion of serpentine manipulator*, Advances in Mechanical Engineering 2019, DOI `10.1177/1729881419874638` | FTL 的几何解法：让新构型尽量贴合理想路径，10 节每步 <0.5 ms | Sage 期刊页（摘要含该数字） |
| Hirose, *Biologically Inspired Robots: Snake-like Locomotors and Manipulators*, Oxford University Press, 1993 | Serpenoid 曲线：靠身体正弦波产生推进 | 书目信息经 Caltech 1996 论文（Ostrowski & Burdick）引用核实；**未打开出版社页**，按二手标注 |

GitHub（只作为参考实现，不引入依赖）：

- `XiaoJian923/Snake_Robot_Gait`：MuJoCo 蛇形机器人多种步态（serpentine / inchworm / rolling / crawler），Python + MATLAB，**仓库未声明许可证**，只能读思路不能复制代码；
- `ERC-BPGC/SnakeBot`：模块化无轮蛇形机器人 + MuJoCo 模型，有 LICENSE；
- `MohamedtHomsi/MuJoCoSnake`：螺旋推进，与本题无关，排除。

### 15.2 决策矩阵

| 候选 | 判定 | 理由 |
| --- | --- | --- |
| Serpenoid / CPG 身体波（Hirose 1993） | **不用** | 推进依赖各向异性摩擦（TAC 2011 已证明各向同性下不可控）；本项目根部是速度伺服（等效轮式），实测振幅 0→0.8 速度完全不变，摆动只会甩尾 |
| 蛇形机器人路径跟随（ICRA 2011，body wave + 航向控制） | **不用** | 同上：它的 body wave 是推进手段，我们不需要推进；航向控制我们已有 `steer` |
| 形状控制 / 柔性形状（ICRA 2014，质量-弹簧-阻尼） | **改后用了一部分** | 给关节加 `damping=0.5` 就是它的简化版；完整的形状曲线控制对 8 节离散模型过重 |
| **Follow-the-Leader（1999）** | **采用** | 与需求完全一致：只操控头部，身体沿头部走过的路径。第 14 节的 `_spine_targets` 就是离散分段版 FTL |
| FTL 的参考路径平滑 / 误差最小化（RA-L 2021、Sage 2019） | **采用（窗口 3）** | 实测：不平滑 44.9 步 / 均捕获 3.80 / 碰撞 138.5；窗口 3 → **44.7 / 4.50 / 90.4**；窗口 9 退化到 55.2 步 |

**结论**：第 14 节不是"白造轮子"，但当时确实该先查——它对应的是 1999 年就有的 FTL；检索还额外带回一个真实的改进（路径平滑，碰撞 −28%）。**没有复制任何代码**：仓库要么无许可证、要么结构/框架不匹配；只借了机制。

### 15.3 为什么不能直接搬这些实现

- Liljebäck 的控制器假设**关节由力矩驱动、靠身体波推进**；我们的根部是速度伺服，身体不参与推进，直接搬会让蛇原地扭动不前进（第 13 节实测振幅无效）。
- FTL 的原始论文是为**全局路径规划**（roadmap）设计的，我们只需要"身体跟随头部"这一层，不需要它的 roadmap。
- GitHub 仓库面向连续/多自由度样机，段长、关节限位、执行器类型都不同；且 `XiaoJian923/Snake_Robot_Gait` 未声明许可证。

### 15.4 复现

```bash
python -m snake3d.eval_pursuit --games 10 --max-episode-steps 400 \
  --genome artifacts/evolution_mouse_spine/best_genome.npz
# 平滑消融：把 Snake3DConfig.spine_smoothing 设为 0 / 3 / 9 再跑
```
