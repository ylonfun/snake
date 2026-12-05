# 改动交接说明（给其它环境 / AI 接手者）

> **本文件位置**：`snake-main/history/CHANGES.md`（2026-11-23 从项目根目录迁入，集中存放全部改动记录）。
> **性质**：按轮次追加的累计日志，第 1 节最早、最后一节最新。**只追加、不覆盖**；旧结论若被推翻，在被推翻的节末尾加「勘误」。
> **读者**：另一台机器、另一个会话、另一个 AI 助手，不需要本次对话上下文即可理解改了什么、为什么改、如何验证、哪些是遗留问题。
> **注意**：第 1–8 节写于 2026-11-21，其中「改动全部未提交 git」等状态**已过时**，仅作历史记录；当前状态一律以 `history/README.md` 顶部的「当前状态」为准。

---

## 1. 一句话结论

原项目已开源到 GitHub，但在本机之外几乎跑不起来：8 个训练/评估脚本把项目绝对路径写死，两个 Windows 启动脚本指向一个**已经不存在**的第三方沙箱 Python，且默认环境缺 `numpy` / `pygame`。本次把产品代码与启动脚本的路径全部改为基于 `__file__` 自定位，补了带版本约束的依赖清单、项目内虚拟环境和一键自检脚本。**算法、训练逻辑、模型存档、奖励规则一律未改。**

## 2. 修复前的三个阻塞点

| # | 问题 | 具体表现 |
|---|---|---|
| 1 | 8 个产品脚本写死路径 | `os.chdir(r"D:\Duobao-workpalce\NN-net-learn\snake-main")` / `root = r"..."`，换机器或换目录即失效 |
| 2 | 启动脚本指向失效解释器 | `启动贪吃蛇.bat`、`静默启动.vbs` 里的 `C:\Users\yu320\AppData\Local\Doubao\...\python.exe` 已不存在，双击必然失败 |
| 3 | 依赖缺失且无版本约束 | 本机默认 Python 无 `numpy`/`pygame`；Anaconda 有 numpy 2.1.3 但无 pygame；`requirements.txt` 原来只有两行裸包名 |

这些脚本之所以要 `chdir`，是因为它们用相对路径读写 `*_ckpt/`、`genes/`、`logs/` 等目录；改成"chdir 到脚本自身所在目录"后，语义等价且从任意工作目录调用都成立。

## 3. 当前运行环境（本机已建立）

- 项目内 `.venv/`，Python **3.13.14**（已被 `.gitignore` 忽略，不进版本库）
- `numpy 2.5.5`、`pygame 2.6.1`（SDL 2.28.4）；实测与项目里的手写 NumPy 网络无兼容问题
- 所有 Python 命令用 `.venv\Scripts\python.exe`；Linux/macOS 对应 `.venv/bin/python`
- 无图形界面时设 `SDL_VIDEODRIVER=dummy`（`selftest.py` 已自动设置）

## 4. 逐文件改动清单

### 4.1 路径自定位（8 个产品脚本）

统一替换规则：

```python
# 旧
os.chdir(r"D:\Duobao-workpalce\NN-net-learn\snake-main")
root = r"D:\Duobao-workpalce\NN-net-learn\snake-main"

# 新
os.chdir(os.path.dirname(os.path.abspath(__file__)))
root = os.path.dirname(os.path.abspath(__file__))
```

| 文件 | 旧写法 | 新写法 |
|---|---|---|
| `compare.py` | `os.chdir(绝对路径)` | `os.chdir(os.path.dirname(os.path.abspath(__file__)))` |
| `build_world.py` | 同上 | 同上 |
| `exp_adj.py` | 同上 | 同上 |
| `exp_energy.py` | 同上 | 同上 |
| `exp_survival.py` | 同上 | 同上 |
| `train_policy.py` | 同上 | 同上 |
| `train_world_cnn.py` | `root = 绝对路径` | `root = os.path.dirname(os.path.abspath(__file__))` |
| `train_world_fixed.py` | `root = 绝对路径` | 同上 |

后两个文件保留后续 `os.chdir(root); sys.path.insert(0, root)` 不变。

### 4.2 Windows 启动脚本（2 个）

`启动贪吃蛇.bat` 现在先 `cd /d %~dp0`，优先用 `.venv\Scripts\python.exe`，不存在则回退 PATH 里的 `python`，并在失败时打印安装提示：

```bat
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" launcher.py
```

`静默启动.vbs` 同样优先 `.venv\Scripts\pythonw.exe`，回退 `pythonw`；`ws.CurrentDirectory` 仍设为脚本所在目录。
**注意**：在没有 `pythonw` 的系统上、且未建 `.venv` 时，静默启动会没有可见反应——这是已知的回退边界，不是新引入的 bug。

### 4.3 依赖与忽略规则

- `requirements.txt`：`numpy>=1.26.0,<3`、`pygame>=2.5.0,<3`，并注明「Python 3.10+、神经网络全为 NumPy 手写、实测 3.13.14 + numpy 2.5.5 + pygame 2.6.1」。
- `.gitignore`：新增 `.venv/`、`venv/`。

### 4.4 新增 `selftest.py`

一键自检，只读、不写存档、自动无头，退出码 0/1。7 项检查：

1. 依赖版本可导入
2. 根目录全部 `.py` 编译通过
3. `global_cycle` 在 10/11/12/14/15 五种尺寸构造合法回路
4. 无头跑一局 `HamiltonSnake`，断言 99 分且 0 死亡
5. `SnakeEnv` 的 local 42 / full 300 / grid 6ch 三种表征与 `clone_state`/`restore_state` 一致
6. 5 个关键存档存在（`genes/record/genes`、`dqn_ckpt/final.npz`、`cnn_ckpt/best.npz`、`dreamer_ckpt/latest.npz`、`world_frozen.npz`）
7. `launcher` 8 个菜单模式可导入且 `draw_menu` 能渲染（需先 `pg.init()`，否则报 `font not initialized`）

### 4.5 `README.md`

- 「四、快速开始」重写为：建 `.venv` → 装依赖 → 跑 `selftest.py` → 启动 `launcher.py`；说明启动脚本的回退逻辑与"从任意工作目录调用均可"。
- 目录结构补上 `selftest.py`，`requirements.txt` 注释改为「含版本约束」。
- 文档索引补上本文件 `CHANGES.md`。

## 5. 复现与验证（本机实测输出）

```bash
# 在 snake-main/ 下
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe selftest.py
```

实测 `selftest.py`：**7/7 PASS，耗时约 1.0s**，含「5 种尺寸回路合法 100/120/144/196/224」「一局吃满 99 分 / 1576 步 / 0 死亡」「菜单渲染正常」。

其它已执行验证：

- `python -m compileall -q *.py` → 根目录 37 个 `.py` 全部编译通过。
- 从**项目外**目录 `D:\Duobao-workpalce` 调用 `compare.py` → 成功；`chdir` 正确解析到 `snake-main`，证明路径改动生效。
- `compare.py` 30 局横向对比 → `GA 26.3 / DQN 13.2 / Dreamer 0.7 / 哈密顿 99.0（30 局全满分、0 死亡、平均 1457 步）`，与 README 数值逐位一致。
- 产品代码与启动脚本内硬编码路径残留：**0**。

## 6. 项目现状速览（帮助接手者建立上下文）

- 这不是普通贪吃蛇游戏，而是 36 个产品 `.py`（约 6300 行）+ 178 个 `_scratch` 实验脚本 + 1627 行 `DQN开发日志.md` 组成的 AI 实验平台；8 个菜单模式，所有神经网络用 NumPy 手写。
- 技术路线与成绩：遗传算法 26.3 → NumPy DQN 13.2 → CNN-DQN ≈17 → Dreamer 世界模型 0.7 → 离线束搜索 97.4 → 哈密顿回路 99.0。**学习型路线全部未成功，最终靠纯图论的确定性回路通关**；项目真正的价值是完整保留了每一步的证伪过程与数据。
- 关键入口：`launcher.py`（菜单）、`rl_env.py`（Gym 风格环境）、`path_game.py`（BFS + 哈密顿回路）、`cnn_beam_agent.py`（束搜索）、`compare.py`（评估）、`selftest.py`（自检）。
- 完整背景见 `DQN开发日志.md`；`movie/` 是 Manim 讲解视频工程。

## 7. 已知遗留问题（**不要误判为本次改动引入的 bug**）

1. **`_scratch/` 里仍有 168 个历史实验脚本、169 处写死路径**。README 已声明 `_scratch`「不属于产品代码」，本次**有意保留历史原貌**；若接手者要清理，注意会产生 168 个文件的大 diff，且 `_scratch` 中部分脚本用 `root` 拼接 `_scratch/` 内的文件，替换时项目根应是 `__file__` 的**两级**父目录。
2. **README「效果速览」对比表混用三套评测口径**：GA/DQN/Dreamer/哈密顿来自 `compare.py` 30 局（其中 GA 与哈密顿走独立框架、无饥饿期限，DQN/Dreamer 走 `SnakeEnv`、60 步饥饿死 + 气味与重复访问奖励）；CNN-DQN「16~18」与 beam「97.4」来自 `_scratch/compare_agents.py` 的 5 局、seed 5000–5004、动态期限；「平均得分」列里还混了「训练平台」这类非均分值。数据本身已复现，但不宜直接并列。
3. `global_cycle` 支持 10/11/12/14/15，但 `launcher.run_path` 未传 `cycle`，**菜单只能玩 10×10**；大棋盘只在 `_scratch/verify_global_cycle.py` 等脚本里验证过。
4. `cnn_dqn_agent` 的 `GRID_FLAT=600` 绑死 10×10（原作者已知的设计边界）；「离线束搜索」虽继承 CNN 智能体并加载 `best.npz`，决策时并不使用 Q 网络。
5. 本次改动**未提交 git**，也未推送到 GitHub。

## 8. 给接手 AI 的操作守则

1. 动手前先跑 `.venv\Scripts\python.exe selftest.py`，确认基线 7/7；任何改动后重跑一次。
2. 不要覆盖 `*_ckpt/`、`genes/`、`world_frozen.npz` 里的训练存档；多个 `train_*.py` 默认会把 checkpoint 写进这些目录，重训前先备份或指定临时目录。
3. 无显示环境一律设 `SDL_VIDEODRIVER=dummy`；别在 CI 里调用 `launcher.main()`（菜单循环会等待事件）。
4. 若要继续推进，建议优先级：**B 统一 benchmark 评测口径**（同一 `SnakeEnv`、同一批 seed、同一规则、自动生成对比表）→ 清理 `_scratch` → 用完整棋盘表征重训学习型路线 → 整理成展示材料。
5. 修改训练/评估脚本时，保持"基于 `__file__` 定位项目根"的约定，不要再引入绝对路径。

---

## 9. 追加改动（同日第二次）：三口径重测 + 世界模型界面优化

### 9.1 起因

用户反馈：世界模型模式「阶段 × 种子 × 轮」两级界面太繁琐且全是早死局；CNN 模式三轮约 50 多分；DQN 演示速度过快，且分数应是 20 多而不是文档里的 13.2，怀疑数据有误。

### 9.2 重测结论（`benchmark.py`，仅加载训练权重、纯贪心、不重新训练）

三套口径定义：

- `menu`：`SnakeEnv.reset(seed)`，seed 0 起，食物只在内部格，固定 60 步饥饿期限
- `train`：同环境但 seed 5000 起；CNN / 束搜索另开 `deadline_growth=1.0`
- `compare`：`compare.py` 历史口径，随机初始蛇头 + 全盘随机苹果，seed 0 起

| 口径 | DQN 40 维生产权重 | DQN 旧 32 维 | DQN 300 维全图 |
|---|---|---|---|
| menu | **19.1** | 15.9 | 1.4 |
| train | **20.9** | 18.0 | 1.6 |
| compare | **13.2** | 17.3 | 1.5 |

→ 用户看到的「20 多分」= train 口径 20.9；原文档 13.2 = compare 口径。**数字没错，是口径混用**，README 表格已改为逐行标注口径。

- CNN：单步 Q 贪心 13.4(menu) / 14.2(train)；`CNNMultiSpaceAgent` 多步空间规划 **52.2(menu) / 49.2(train)**。用户「50 多分」对应菜单实际加载的模式；README 原表的「CNN-DQN 16~18」是训练平台值，已修正并拆成两行。
- Dreamer：10 个阶段全部 **0.9~1.3 分、最高 2~3 分、每阶段 10/10 局死于 `hunger`**（60 步未进食饿死），阶段间几乎无差别，最佳局也几乎全是 seed=2 得 2 分 → 原「10 阶段 × 10 种子 = 100 次点击」的两级浏览没有信息量。
- Beam：3 局复测 **98.0 / 峰值 99**（历史 5 局 97.4），与历史结论一致。

### 9.3 代码改动

- 新增 `benchmark.py`：三口径统一评测，输出 `eval_report.json`（含每阶段 `best_seed`、0 苹果局数、死因分布）；`--beam` 可补测慢速束搜索，`--games` 等参数可调局数。
- `launcher.py`
  - 世界模型 `_choose` 由两级（选阶段 → 从 10 个随机种子再选一局）改为**单层 10 张卡片**，每张显示该阶段均分 / 最高分 / 0 苹果局数 / 饿死局数；点击直接播放 `best_seed` 代表局；新增「随机一局」「返回菜单」按钮；无报告时降级为随机 seed 并提示运行 `benchmark.py`。
  - `_end_wait` 增加结算行（得分 / 步数 / 中文死因），`_play_world_game` 标题区分「最佳局 / 随机局」。
  - 删除 `_random_seeds`、`N_GAMES` 等旧两级浏览遗留；新增 `import json` 与 `_load_stage_stats()`。
  - `_play_env_loop` 默认帧率 **120 → 15**、局间停顿 400ms（DQN 演示不再一闪而过）；`run_cnn` 显式 30fps；`run_beam` 保持不限帧。
- `selftest.py`：启动器检查增加世界模型总览渲染（无头 post QUIT 事件验证）。
- `README.md`：对比表新增「评测口径」列、修正数值与说明；模式 5/6/7 描述更新；快速开始、训练脚本表、目录结构补 `benchmark.py` / `eval_report.json`。
- 新增 `eval_report.json`：评测数据，随仓库提交，世界模型界面直接读取。

### 9.4 验证

- `selftest.py` **7/7 PASS**，含「阶段数据 10 条」与世界模型总览渲染。
- 无头模拟点击第一张卡片 → `('play', 0, 2)`；播放阶段 9 最佳局 → 「得分 3 · 134 步 · 未进食饿死」。
- `benchmark.py --beam` 完整跑通，耗时 150.2s；`launcher.py` / `benchmark.py` / `selftest.py` 语法检查通过。
- `launcher.py` 无 `_random_seeds` / `N_GAMES` / `level == "game"` 残留。

### 9.5 仍未做

- **没有改任何训练权重、奖励规则或算法**：Dreamer 依旧是失败路线，界面只是把失败结论呈现清楚，不是把成绩做上去。
- `_scratch/` 里 168 个历史实验脚本的硬编码路径仍未清理。
- 所有改动仍未提交 git。

---

## 10. 追加交付：世界模型调研文档（纯文档，无代码改动）

- 应用户要求「翻真实论文 + 看 GitHub 上能用的世界模型思路」，新增 `WORLD_MODEL_RESEARCH.md`。
- 核实方式：逐页打开 arXiv 摘要页 / Nature 文章页 / GitHub 仓库 README，不采信二手整理。共核实 **12 篇论文**（World Models、PlaNet、Dreamer v1/V2/V3、IRIS、V-JEPA、MBPO、MOPO、MuZero、EfficientZero、TD-MPC2）与 **10 个仓库**（danijar/dreamerv3、danijar/dreamerv2、google-research/planet、eloialonso/iris、nicklashansen/tdmpc2、YeWR/EfficientZero、google-deepmind/mctx、JannerM/mbpo、tianheyu927/mopo、facebookresearch/jepa）。
- 勘误三处：MOPO 正确编号 `arXiv:2005.13239`（`2006.13241` 实为 *The Bike Sharing Problem*）；IRIS 正确编号 `arXiv:2209.00588`、ICLR 2023、仓库 `eloialonso/iris`；DreamerV3 预印本与 Nature 2025 期刊版标题不同（Nature 640:647–653, DOI 10.1038/s41586-025-08744-2）；另注明 `danijar/dreamerv3` 是 reimplementation 而非 Google 官方实现。
- 核心建议：目标是分数就别修世界模型（解析规划已 99 分）；目标是练方法则按 **R0 诊断基准 → R1 换 grid 表征 + short rollout + 分类式奖励头 + 联合训练 → R2 decoder-free / RSSM 架构** 推进。全部 R1 改动可在现有纯 NumPy 框架内完成，不建议引入 JAX/PyTorch 依赖。
- README「八、文档与演示视频」已加入该文档索引。**本轮无代码改动**。

---

## 11. 追加交付：三目标动态最短路（新增代码，未提交 git）

- 用户澄清目标：身体是**随时间移动的障碍**，要在动态障碍上求最短路，吃完后为下一个苹果留出空间；**明确否定固定回路**（哈密顿式"能抄近路还绕固定路"）。三目标按词典序：安全可行性 → 吃到苹果 → 在可行集合内取最短。
- 新增 `triple_world_model.py` + `train_triple_world.py`：完整 grid → latent 动力学 → 三个后果头（吃苹果 / 碰撞死亡 / 离苹果距离）。40k transitions、类别平衡采样、头梯度按比例回传编码器；留出集 eat 准确率 0.847 / 召回 0.695，death 召回 0.660 / 误报 0.018，dist MAE 0.068。初训（无平衡采样）death 召回为 0，已修。
- 新增 `dynamic_path_agent.py`：时间扩展 BFS（每个节点携带想象中的身体副本 `B_t`，逐步更新动态障碍）+ 吃完验证（尾巴可达 / 连通空间 / 追尾 N 步生存模拟）+ 饥饿紧迫度自适应 + 无预设回路。修复三个 bug：BFS 队列 4^depth 爆炸、吃到苹果时身体重复包含食物格、180° 反向被环境钳制导致规划不一致。
- 新增 `mp_planner_agent.py`：早期"纯 learned latent MPC"探索，**未纳入最终方案**（安全判据不交给网络），保留供对照。
- 新增 `eval_three_goals.py`（均分 / 每苹果步数 / 路径比 / 死因，输出 `three_goals_report.json`）、`play_three_goals.py`（pygame 可视化）、`THREE_GOALS.md`（完整说明）。
- 训练产物 `triple_ckpt/final.npz`。README 文档索引补充 THREE_GOALS.md。
- 新增 `hybrid_agent.py`（`ShortestBiasedBeamAgent`）：用动态最短路首动作给束搜索加可调 `bias`，作为三目标折中旋钮；`eval_three_goals.py --hybrid` 评测。
- **三目标评测结论**（menu 口径 3 局，报告 `three_goals_report.json` / `hybrid_report.json` / `hybrid_bias03_report.json`）：DynamicPath 46.3 分 / 9.3 步每苹果 / 路径比 1.64；+学到的世界模型 40.0 分 / 8.6 步 / 路径比 1.31（路径更短但掉分）；Beam fw0 98.3 分 / 13.6 步 / 1 局死亡；Beam fw2 96.7 分；Hybrid bias1 86.3 分 / 12.7 步 / 路径比 1.43；**Hybrid bias0.3 96.3 分 / 12.1 步 / 路径比 1.77 为推荐折中**；Hamilton 固定回路 99 分但 14.7 步每苹果（对照，口径不同）。三目标形成帕累托前沿，未同时拉满，瓶颈是长身体全局空间管理与 60 步饥饿上限。
- `selftest.py` 仍 7/7 PASS；`play_three_goals.py` 两种方案无头渲染冒烟通过；新增 7 个 .py 全部 py_compile 通过。

---

## 12. 追加：全局拓扑 + 抄近路评测（用户追问）

- 用户追问：能否用全局拓扑保证"填满整个格子之前不死"，同时抄近路提升路径效率，并明确不接受纯哈密顿绕圈。
- **结论：能，且 `path_game.HamiltonSnake` 早已实现，只是文档没讲清**。回路不是行走轨道而是安全不变量：只允许索引单调前进 ⇒ 尾→身→头 顺序不乱 ⇒ 数学上保证不死；`_search`（索引子图 BFS）与 `_choose_single`（单步跳跃）在约束内跳到更靠前的回路格抄近路；`cutoff=0.55` 之后停用捷径求稳。
- 新增 `eval_topology_shortcuts.py` + `topology_shortcuts_report.json`：10×10 30 局，纯回路 25.9 步/苹果 → 捷径 14.8（省 43%），两者都 99 分、0 死亡；捷径步仅占 11.8%。cutoff 扫描 0.30/0.45/0.55/0.65/0.75/1.00，0.55 最优，1.00 退化到 23.4。多尺寸 10/11/12/14/15 缩短 40~47%，全 0 死亡、全部吃满。
- 洞察：真正的权衡是**「不死的可证明性」↔「路径自由度」**，不是"最短路 vs 不死"；捷径轨迹仍以回路为骨架（约 88% 步），DynamicPath 更短（9.3 步/苹果）但没有全局证书，46 分就困死。
- `THREE_GOALS.md` 新增第 7 节（原理、实测表、洞察、边界、复现命令）；README「模式 3」描述补充拓扑捷径与实测数据，训练脚本表加入评测入口。
- 已知边界：菜单 `run_path` 未接 `global_cycle`（仅 10×10），渲染尺寸绑死 10×10；10×10 理论下界约 6.6 步/苹果，当前 14.8 仍有约 2 倍空间。
- 全部改动未提交 git。

---

## 13. 追加：3D 项目精简为纯追鼠（2026-11-22，跨日新会话）

> 完整交接见 **`SNAKE3D_PURSUIT.md`**（接口、参数调整表、实测数据、兼容性、补回指引）。

- 用户要求：删掉 11-22 新增的 `snake3d/` 里「危险区 / 奖励区 / 休息区」与「健康 / 能量 / 疲劳」这六个没用的子系统，以后可以再补；当前只聚焦「控制身体 + 尽快追到老鼠 + 吃掉老鼠」。
- **改动 19 个文件 + 新增 2 个文件**：三个区域（场景 geom / 判定 / 奖励 / one-hot 观测 / 前端圆环与 HUD）、生理三指标（状态 / 衰减 / 死亡终止 / 观测 / 世界模型 physiology 头）、以及绑定的第三维 `rest` 动作全部移除；动作收敛为 `[turn, speed]`，观测 `2*n_segments+10`（默认 26 维），`terminated` 恒 False。静态障碍物、老鼠状态机与巢穴、双相机、PPO / 进化 / 世界模型三条学习线、Web 仪表盘均保留，`prey_type` 默认改 `mouse`。
- **修了两个会让目标不可达的真问题**（不是纯删功能）：MuJoCo 速度伺服后蛇实际跑不过老鼠，`max_speed 1.2→1.8`、`capture_distance 0.38→0.45`、`mouse_alert_distance 4.0→3.0`、`progress_shaping 0→0.2`；旧「碰撞」统计把蛇自身各节接触也算进去（stage0 无障碍却记 45 次），改为只统计蛇身 ↔ 墙/障碍。逐项理由与回退位置见 SNAKE3D_PURSUIT.md 第 4 节。
- **新增主指标「首次捕获所用步数」**：`env.info.capture_steps` / `mean_capture_steps` / `distance_to_prey` / `collisions`；`eval_pursuit.py` 统一评测 oracle / 内置本能 / 随机 / 进化基因；`evolve.py`、`evaluate_genome.py`、`train_ppo.py` 的评估指标同步加上它。
- **实测**（`full` 带障碍、400 步、5 局）：oracle 成功率 0.80 / 首次 232.4 步；内置本能 1.00 / 206.4；随机 0.00；**6 代进化基因 1.00 / 193.6 步**（`artifacts/pursuit_report.json`）。`stage0` 无障碍另一口径成功率 1.00 / 222.6 步。PPO 400 步与世界模型 300 样本短训练均跑通；前端 4 个 ES module 语法检查通过；Web 快照已无 `zones` 字段。
- **兼容性**：旧基因（34 维观测 / 3 动作）与旧 PPO、世界模型权重全部不兼容，`load_genome` 明确报错并提示重训；`webapp.create_app()` 会自动回退到解析构造的「内置追食本能」策略，网页演示不会白屏。新产物在 `artifacts/evolution_mouse_slim/`、`artifacts/pursuit_report.json`、`artifacts/pursuit_genome_eval.json`、`artifacts/world_model_slim.pt`、`artifacts/ppo_slim_smoke.zip`。
- **历史文档提醒**：`.codeartsdoer/plans/*/design.md` 描述旧接口（含区域与生理系统），已失效；`snake3d/3D化提示词.md` 顶部加了版本提示。
- `.venv` 与 `.workbuddy` 未动；改动前的 `snake3d/` 完整备份在系统临时目录 `snake3d_backup_20261122_2005`；全部改动未提交 git。

---

## 14. 追加调研（2026-11-22，纯文档，无代码改动）

- 用户问 Google DeepMind 的「梦境训练」（DreamerV3）从零挖到 Minecraft 钻石，对本项目有何帮助。
- `WORLD_MODEL_RESEARCH.md` 新增第 9 节：一手核实论文（arXiv:2301.04104 / Nature 640:647–653 (2025)）、作者项目页「30M 环境步 / 17 天游戏时间」、官方 `configs.yaml`（`imag_length: 15`、`train_ratio: 32`、symexp two-hot 255 bins、free bits 1 nat）、ar5iv 全文（向量输入用 MLP 编解码器）。
- 结论：**当教科书，不当发动机**。世界模型的价值是「用便宜想象替代昂贵交互 + 给稀疏奖励补稠密信号」，而本项目 3D 追鼠是 26 维完整状态、奖励已稠密、环境实测 1898 步/秒（跑完 30M 步约 4.4 小时）、MuJoCo 本身即精确模拟器 —— 学近似模型是负收益。
- 可借四点：只想象 15 步且从真实状态分支、三网络并发训练、symlog/two-hot 奖励头、离散 categorical z + KL free bits；分别对应日志里已证伪的长想象漂移、两阶段冻结模型利用、奖励头向均值收缩、自回归 z 漂移。不借：CNN 编解码器、30M 步规模、把 JAX 仓库当依赖。
- 若要实验，唯一适配的是 3D 追鼠线（2D 已封顶）；最小方案与验收顺序写在第 9.4 节，基线为 `artifacts/pursuit_report.json` 的 193.6 / 206.4 / 232.4 步。

---

## 15. 追加：本机能力边界实测与方案降级（2026-11-22，纯文档 + 1 个训练产物）

- 用户提醒「注意笔记本配置，方案要贴合，不要超纲跑不起来」。实测而非估算：
  - CPU i7-14650HX（16 核 / 24 线程）；内存 16.94 GB，**当前可用仅约 4.0 GB（占用 76%）**；磁盘 D 剩 468 GB；
  - GPU RTX 4060 Laptop **8 GB**（`nvidia-smi` 8188 MiB，驱动 616.92），**但 `.venv` 的 torch 是 `2.15.0+cpu`，`cuda.is_available() == False`，GPU 用不上**；
  - Python 3.13.14，numpy 2.5.5 / mujoco 4.0.1 / gymnasium 1.4.0 / SB3 2.9.2 / fastapi 0.165.0 / pygame 2.6.1 已装齐。
- 实测吞吐（纯 CPU 单进程）：MuJoCo 环境 **1898 步/秒**；`eval_pursuit` 3 策略×5 局×400 步 3 s；世界模型 3k/5 轮 6.2 s、20k/10 轮 19.1 s；PPO 3k 步 8.6 s、10k 步 17.7 s；进化 6 代/24 种群/4 workers 25 s。全部跑完、无 OOM。内存峰值采样未得到可信数值，**未编造**，改以「可用约 4 GB」作保守约束。
- **方案降级（重要）**：撤回上一轮「RSSM + 在线 actor/critic 想象循环」建议（CPU-only + 4 GB 可用内存下属超纲）；只保留 `reward_head` 换 two-hot 这一项；主推不学世界模型、直接用真实环境进化 / 短程 MPC 提升首次捕获步数。别碰清单：30M 步、replay 5e6、16 并行环境、200M 参数、IRIS/MCTS、为用 4060 去装 CUDA 版 torch。
- `SNAKE3D_PURSUIT.md` 新增第 9 节（硬件清单 / 吞吐 / 能跑-能跑但减量-别碰 三级预算表 / 降级对照）；`WORLD_MODEL_RESEARCH.md` 第 9.4 节加醒目降级注记；`CHANGES.md` 本节记录。
- 新增一个实测产物 `artifacts/world_model_laptop.pt`（20k 样本 / 10 轮 / batch 128，19.1 s，validation_loss 0.1248），证明笔记本级训练可完整跑完。**本轮无代码改动**，全部未提交 git。

---

## 16. 追加：通盘盘点与下一步决策（2026-11-22 21:00，纯文档）

- 用户要求「整体文件都看一下，按目的 + 电脑配置 + 现阶段推测下一步」。全库只读盘点 + 两项新实测，结论写入 **`SNAKE3D_PURSUIT.md` 第 10 节**（决策、证据、具体落点、换方向时机、工程债）。
- **新实测①（碰撞来源拆解）**：`full` 场地 5 局 400 步，静态障碍占碰撞约 **78%**（`obstacle_1` 120 次 / `_0` 41 / `_2` 24，四墙合计 94）；`stage0` 无障碍首次捕获 164.2 步 / 1.6 捕获 / 36.6 碰撞，`full` 为 193.6 步 / 1.2 / 47.6 —— 障碍让捕获慢约 18%。
- **新实测②（信息价值验证，未落盘）**：26 维观测无任何墙距/障碍方位；临时 10 行避障规则使首次捕获 **193.6 → 156.4 步（-19%）**、碰撞 47.6 → 38.6，改善集中在原本最差的两局（274→193、300→195）。
- **推荐顺序**：0 先 `git commit` 稳定快照（43+ 项改动全未提交，且第 1 步会让旧 checkpoint 失效）→ 1 `env._get_observation()` 末尾追加 6~8 维几何净空、`observation_dim` 26→32、重训进化 20 代（约 1.5 分钟）、用 `eval_pursuit` 验收「首次 <160 步 / 碰撞 <35 / 成功率不降」→ 2 仅当仍贴墙才把碰撞写进奖励 → 3 工程债收尾。
- 明确不做：世界模型 RSSM / 在线想象、two-hot 奖励头、2D 继续加算法、补回区域与生理、手势温湿度、CUDA 版 torch。
- 盘点附带发现：README/CHANGES 的「36/37 个 .py」已过时（实为 48）；`successful_replay.npz` / `ppo*.zip` / `world_model*.pt` 只写不读；`termination_head` 目标恒 0；6 份 `.codeartsdoer/plans/*/task.md` 无状态字段。
- **本轮无代码改动、无新训练产物**，全部改动仍未提交 git。

---

## 17. 执行：git 快照 + 几何观测（2026-11-22 21:40，含负结果）

- **第 0 步已完成**：提交 `4cf12d0`「快照：2D 实验平台收尾 + 3D 追鼠精简版」，127 files / +10850 / -120，覆盖 2D 与 3D 两条线、全部文档与 `artifacts/` 产物。此后所有改动都有可回退点。
- **第 1 步已执行**：`env._get_observation()` 末尾追加 6 维几何净空（前/左/右 × 墙距/障碍净空，4 m 探测），`observation_dim` **26 → 32**；新增 `_collect_obstacle_shapes()` / `_ray_clearance()`。数值验证：贴北墙前向净空 0.12、正对障碍 0.10，与解析值一致。
- `evolve._run_episode` 适应度加入 `-0.05 × collisions`，返回值改为四元组；`eval_mean_collisions` 进入逐代指标；`evaluate_genome` 输出 `mean_collisions`；`webapp` 默认基因路径改到 `artifacts/evolution_mouse_geo/`。
- **负结果（如实记录）**：三次学习尝试都没超过内置解析本能（full / mouse / 400 步 / 10 局同口径）：

| 策略 | 成功率 | 均捕获 | 首次捕获步数 | 碰撞 |
| --- | --- | --- | --- | --- |
| **内置追食本能** | **1.00** | **1.30** | **185.9** | 44.4 |
| oracle 解析追击 | 0.90 | 1.10 | 203.9 | 61.0 |
| 进化 20 代（32 维） | 0.90 | 1.20 | 200.3 | 55.9 |
| 进化 20 代（32 维 + 碰撞惩罚） | 1.00 | 1.40 | 205.2 | 58.4 |
| PPO 100k 步（32 维，2000 步 episode） | 0.20 | 0.40 | — | — |

- **推断修正**：上一轮「78% 碰撞来自障碍 → 补几何观测就能更快」只对了一半。障碍确实让捕获变慢（164.2 → 193.6），但主动避障拿不回时间：本能 + 安全层把碰撞 44.4 → **24.3**，首次却 185.9 → **190.0**；更强安全层碰撞 16.3、首次退化到 **250.5**。**碰撞次数不是有效瓶颈指标。**
- **MPC 也不行**：新增 `_scratch/mpc_probe.py`（MuJoCo `mj_getState/mj_setState` 克隆 + 10 候选 × 5 步前瞻），5 局首次 **243.2**、捕获 1.20、碰撞 **8.0** —— 碰撞极低但太保守。
- **当前结论**：3D 线最优策略是内置追食本能 185.9 步 / 1.30 捕获；不建议继续在「提分」上投入。32 维观测与碰撞惩罚保留（基础设施正确，且干净证伪了「看不见几何」假设）。若还要提升，只剩「多步动作序列搜索 + 老鼠运动模型」或「课程学习」两条重活。
- 产物：`artifacts/evolution_mouse_geo/`、`artifacts/evolution_mouse_geo_pen/`、`artifacts/ppo_mouse_geo.zip`、`artifacts/pursuit_geo_report.json`、`_scratch/mpc_probe.py`；`SNAKE3D_PURSUIT.md` 新增第 11 节（完整结果与建议）；README / WORLD_MODEL_RESEARCH / 3D化提示词的 26 维表述同步改为 32 维。
- 旧 26 维基因（`evolution_mouse_slim/` 等）已不兼容，`load_genome` 明确报错；Web 默认路径已切到兼容的新基因，加载失败时仍自动回退内置本能。

---

## 18. 追加：3D 追鼠实验看板（2026-11-22 21:45，可视化交付）

- 用户要求「每次做完先给一个可视化，能看改进在哪、到哪一步、问题是什么」，并问是否接到 2D 菜单的「世界模型 Dreamer」按钮上。
- **决定另做**：那个按钮是 `launcher.py` 的第 7 个模式，展示 2D Dreamer 的 10 个阶段存档，与 3D 追鼠不是同一环境/指标，硬接会混淆两条实验线。
- 新增 `snake3d/report.py`：读 `artifacts/` 下的 JSON 生成自包含看板 `artifacts/pursuit_dashboard.html`（约 17 KB，无 CDN，离线可看）。入口 `python -m snake3d.report`。
- 新增 `artifacts/pursuit_ablations.json`：存放 eval_pursuit 未自动落盘的安全层 / MPC 手工消融结果，保证看板每个数字都有出处。
- `webapp.py` 新增 `GET /dashboard`，启动 `run_snake3d_web.py` 后可直接访问。
- 看板内容：执行阶段（0 快照 / 1a 观测 / 1b 重训 / 2 下一步）、关键数字、首次捕获步数条形图、碰撞条形图、进化 20 代与 PPO 100k 训练曲线、关键发现、已知问题、下一步 A/B/C、复现命令、git 提交链。
- **新惯例**：以后每轮改动 / 训练 / 评测后，先跑 `python -m snake3d.report` 更新看板再汇报；新增手工消融写入 `pursuit_ablations.json`，不直接改 HTML。已写入 `SNAKE3D_PURSUIT.md` 第 12 节与项目长期笔记。
- 已用 Edge 无头截图检查布局：9 个区块、条形图与两条折线均正常，无重叠/溢出。本轮**无模型或训练改动**。

---

## 19. 实时演示：随机出生 + 训练权重在线追捕（2026-11-22 21:55）

- 用户要求「一定要有过程，不能是离线剪好的片段；用训练出来的权重，对随机出生位置的老鼠实时追捕」。
- `env.reset()` 新增 `randomize_spawn: bool = False` 参数与 `_randomize_spawn()`：随机蛇头位置 + 朝向，逐节检查墙/障碍净空（最多 64 次采样）；`info` 新增 `spawn_randomized`。**默认仍为 False**，训练与评测可复现。
- `webapp.create_app()` 新增 `policy_mode`（`genome` / `instinct`），命令行 `--policy`；每次连接与「复位」都传 `randomize_spawn=True`。默认加载训练权重，`--policy instinct` 切更快的解析本能。
- 实测验证：
  - 10 个 seed：蛇头位置标准差 **4.19 / 3.82**、朝向随机、最小净空 **0.53 m**，无穿墙/穿障碍；
  - WebSocket 直连：初始 `spawn_randomized=True`、策略 `best_genome.npz`，12 帧后 `steps=12` 且蛇头移动；复位后 `steps=0`、蛇头换到新随机位置。
- 看板新增「实时演示（随机出生，不是录屏）」区块，写清启动命令、随机出生验证与"训练/评测仍固定出生"的区别。
- 已启动本地服务供预览（`--no-browser --port 8010`）；会话结束后进程会停止，之后可用 `python run_snake3d_web.py` 重新启动。
- `snake3d/report.py` 与 `artifacts/pursuit_dashboard.html` 同步更新（18.8 KB）。

---

## 20. 物理修正：真正瓶颈是身体质量与关节伺服（2026-11-22 22:15）

- 用户观察「蛇只能控制头部、尾部被惯性甩、速度慢、节奏乱」。实测证实并定位为**物理参数缺陷**，不是算法问题。
- **诊断**：每节质量 **26.239 kg**（8 节 211 kg、root 1 kg，MuJoCo geom 默认密度 1000）；关节 kp=5、力矩仅 **±2 N·m**，跟踪误差均值 0.399 rad；速度指令 1.8 实测 **0.431 m/s（24%）**；尾部速度与头部夹角均值 68.6°、最大 180°。体波振幅 0→0.8 扫过，速度完全不变，说明摆动对推进零贡献。
- **修正 4 处**：`model.py` geom `density` 1000→**50**（每节 1.31 kg）、bend `forcerange` ±2→**±10 N·m**、`kp` 5→**20**；`env.py` 体波振幅 0.55→**0.15**。质量再降到 ×0.02 会 `QACC NaN`，故停在 1.31 kg/节。
- **结果（10 局 / full / 400 步）**：直线速度 **0.431 → 1.631 m/s（91% 指令）**；内置本能首次捕获 **185.9 → 63.0 步**、均捕获 1.3→3.1；进化基因 **200.3 → 76.2 步**。验收线 `<160` 达成。
- **关键教训**：此前把 `max_speed` 1.2→1.8 只改指令、没改实际速度（仍 0.43），而老鼠逃跑 0.70 —— 所以物理上一直追不上。**旧物理下的所有历史成绩与新物理不可比**，不要混用。
- **新瓶颈**：碰撞 90~132/局（速度快 + 转向只控根节点）；身体仍无主动控制（关节开环正弦）；`evolve` 每代覆盖 `best_genome.npz`、不保存全局最优（本次第 11 代曾评出 56.4 步但未保留）。
- 产物：`artifacts/evolution_mouse_fast/`（20 代重训）、`artifacts/pursuit_fast_report.json`（新物理 10 局）、`artifacts/pursuit_ablations.json` 新增 `physics` 前后对照；`webapp` 默认基因切换为 fast；实时演示已用新物理重启。
- 文档：`SNAKE3D_PURSUIT.md` 第 13 节（诊断/修正/结果/新瓶颈/下一步）、看板新增「物理修正」区块；README 第九节同步。

## 21. 身体主动控制：从开环正弦改为沿头部轨迹跟随（2026-11-22 22:40）

用户反馈「转向后尾巴仍朝原方向甩，像链条第、不像蛇」。实测确认：直线行进时各节横向速度均值 **2.083 m/s**（头部前进 1.66），峰値 6.132；松舵后朝向还被尾巴推着继续转 **118.4°**。

根因两层：7 个 `<joint>` 没有 `damping`（默认 0），位置伺服 kp 20 / 力矩 ±10 N·m 属欠阻尼；且关节只喂开环正弦，策略无法决定身体姿态。

改动：

- `snake3d/env.py`：新增 `_head_path`（每物理子步记一次头部位姿，deque 512）、`_spine_targets()`（沿轨迹按弧长取各节目标点，相邻节段方向差即关节目标角）、`_record_head_path()`；`_set_physics_controls` 删除正弦，改为写轨迹跟随目标；`reset` 清空轨迹。
- `snake3d/model.py`：7 个 `joint_i` 加 `damping="0.5"`；`steer` 速度伺服 `kv` 10 → 20。
- `snake3d/config.py`：`max_episode_steps` 默认 2000 → **0（不限时长）**，`__post_init__` 只校验非负；`env.step` 仅在 `> 0` 时截断。
- `snake3d/train_ppo.py`：训练默认窗口显式设 2000（PPO 需要可结束的回合）。
- `snake3d/webapp.py`：默认基因切到 `artifacts/evolution_mouse_spine/`。
- `artifacts/pursuit_ablations.json`：新增 `body.before/after` 与说明；`snake3d/report.py` 新增「身体控制」区块并切换数据源到 `pursuit_spine_report.json`。

效果（10 局 / 400 步窗口）：

| | 修正前 | 修正后 |
| --- | --- | --- |
| 直线各节横向速度 | 2.083 m/s | **0.000** |
| 直线头速 | 1.66 m/s | **1.80**（指令 100%） |
| 松舵后朝向漂移 | 118.4° | **0°** |
| 本能首次捕获 | 63.0 | **51.4** |
| 进化基因首次捕获 | 76.2 | **44.9**（成功率 1.0） |

**两个坑**：

1. 身体贴死后，头部顶住障碍会因转向力矩不足（9 N·m）锁死：100 步只转 0.33 rad、头速 0.00，2/10 局永久卡死。`kv` 提到 20 解锁（0/20），25/30 震荡，40 直接 QACC NaN。
2. `velocity` 执行器的阻尼系数在 `biasprm[2]`，`position` 执行器才在 `biasprm[1]`。之前一轮按 `biasprm[1]` 扫 `steer kv` 得到的数据作废。

新产物：`artifacts/evolution_mouse_spine/`、`artifacts/pursuit_spine_report.json`；重训的 `evolution_mouse_spine2` 末代 106 步、更差且出现数值发散警告，**不作为默认**。文档新增 `SNAKE3D_PURSUIT.md` 第 14 节。所有改动仍未提交 git 前的旧提交链见看板 footer。

## 22. 按「复用优先」补课：身体控制确认为 FTL，并采用参考路径平滑（2026-11-22 23:05）

用户定下工作规则：遇到问题先查论文 / GitHub，能用就用、能改就改、完全不适配才自研，自研前要说明为什么不行。第 14 节的身体控制当时没查就自己写了，本节是补课。

核实到的一手来源（详见 `SNAKE3D_PURSUIT.md` 第 15 节）：

- **Choset & Henning, J. Aerospace Engineering 12(2):65–73, 1999, DOI 10.1061/(ASCE)0893-1321(1999)12:2(65)** —— Follow-the-Leader 原始出处，第 14 节的 `_spine_targets` 正是其离散分段版；
- Liljebäck et al., ICRA 2011, DOI 10.1109/ICRA.2011.5979566（蛇形路径跟随）；
- Liljebäck et al., IEEE TAC 56(6):1365–1380, 2011, DOI 10.1109/TAC.2010.2088830 —— **各向同性摩擦下平面蛇形机器人不可控**，解释了本项目"体波振幅 0→0.8 速度不变"的实测；
- Liljebäck et al., ICRA 2014, DOI 10.1109/ICRA.2014.6907523（形状控制的质量-弹簧-阻尼，对应我们的关节阻尼 0.5）；
- FTL 的路径平滑 / 误差最小化：RA-L 6(4):7493–7500, 2021, DOI 10.1109/LRA.2021.3097265；Sage 2019, DOI 10.1177/1729881419874638。

决策：Serpenoid / CPG 与 ICRA 2011 的 body-wave 控制器**不用**（它们靠身体推进，我们的根部是速度伺服）；形状控制**只取阻尼**；FTL **采用**；FTL 的路径平滑**采用**。

代码改动：

- `snake3d/config.py` 新增 `spine_smoothing: int = 3`（0/1/2 = 不平滑），并校验非负；
- `snake3d/env.py` 新增 `_smoothed_path()`：对头部参考轨迹做窗口滑动平均、端点保持原值；`_spine_targets` 改用平滑后的轨迹，注释标注 FTL 出处。

实测（10 局，进化基因，400 步窗口）：

| 平滑窗口 | 首次捕获 | 均捕获 | 碰撞 |
| --- | --- | --- | --- |
| 0（不平滑） | 44.9 | 3.80 | 138.5 |
| **3（默认）** | **44.7** | **4.50** | **90.4** |
| 9 | 55.2 | 4.20 | 107.8 |

直线各节横向速度仍为 0.000 m/s，头速 1.80 m/s。**没有复制任何仓库代码**（`XiaoJian923/Snake_Robot_Gait` 未声明许可证；其余框架/结构不匹配），只借机制。文档：`SNAKE3D_PURSUIT.md` 第 15 节。

## 23. 改动记录迁入 `history/`（2026-11-23 22:25）

用户要求：建一个历史文件夹，把所有改动说明放进去，并实时更新。

结构：

- `history/README.md`：**唯一入口**。轮次索引（按日期分组）、当前状态（更新时间 / 最新提交 / 2D 与 3D 基线 / 未解决问题）、每轮固定动作。
- `history/CHANGES.md`：本文件，从项目根目录迁入，按轮次追加。

约定（写进项目长期记忆）：

1. 每轮结束在 `history/CHANGES.md` 末尾追加一节，标题 `## N. 主题（YYYY-MM-DD HH:MM）`；
2. 每节必须写清：改了什么、为什么、怎么验证（命令 + 同口径数字，失败也写）、遗留；
3. 回来更新 `history/README.md` 顶部「当前状态」；
4. **只追加、不覆盖**；旧结论被推翻时在原节加「勘误」。

同时更新：根 `README.md` 的目录树与文档索引（`CHANGES.md` → `history/`）、`WORLD_MODEL_RESEARCH.md` 与 `SNAKE3D_PURSUIT.md` 中的路径引用。**本轮纯文档重构，无代码、无权重改动**。

## 24. 新增《项目说明文档》生成/维护提示词（2026-11-23 22:35）

用户要求：整理并优化一份用于生成/维护项目说明文档的提示词，覆盖背景与目标、需求范围、已完成、当前进度、下一步与阶段表、时间/资源/缓冲、隐患、应对、待确认九块。

产出 `PROJECT_BRIEF_PROMPT.md`：

- 固定 9 模块结构，每块写明必备字段与表格列（如风险表要写触发信号、应对表要写回退方案）；
- 新增四条约束：事实来源优先级（代码/评测 > 改动日志 > 文档 > 口述）、数字必须带口径、计划与已完成严格分开、失败与负结果必须保留；
- 附生成后自检清单（10 项）与「维护模式」（只改差异、保留变更记录、旧结论标注取代关系）；
- 末尾给出本项目的最小输入示例（提交 `fb43bd0`、44.7 步基线、CPU-only / 4 GB 约束）。

**本轮纯文档，无代码与权重改动。**

### 勘误（2026-11-23 22:27）

用户认为该提示词过于专业、徒增使用负担，已删除 `PROJECT_BRIEF_PROMPT.md`，并清理 README 与 `history/README.md` 的索引。本节第 24 节仅保留为历史记录，文件已不存在。

## 25. 新增俯视实时演示入口（2026-11-23 22:40）

用户要求：在项目里加一个可直接打开的可视化演示/测试入口，自动随机开局，看算法完整追捕过程，界面要有地图、角色、目标、决策路径、得分、步数、成功情况，以及开始/暂停/重开/新局按钮，零配置。

新增：

- `demo_pursuit.py`：把 MuJoCo 追鼠场景做 2D 俯视渲染（pygame），启动即随机出生并自动开跑。
  - 画面：地图网格、墙、3 个静态障碍、巢穴、8 节蛇身（头上有朝向线）、老鼠；黄线为蛇头走过的决策路径（越新越深），红虚线为当前目标方向。
  - HUD：策略名、得分（捕获数）、步数、首次捕获步数、距目标、碰撞、老鼠状态（中文）、当前转向/速度指令；顶部横幅显示「追捕中 / 捕获 +1 / 已捕获 N 只」。
  - 操作：空格暂停、R 重开同局、N 随机新局、P 切换训练基因/内置本能、1/2/3 改每帧步数、ESC 退出；对应三个按钮可点击。
  - 默认加载 `artifacts/evolution_mouse_spine/best_genome.npz`，缺失时自动回退本能并打印警告。
- `启动追鼠演示.bat`：与 `启动贪吃蛇.bat` 同风格，优先 `.venv`，回退 PATH 的 python；失败时暂停显示原因。

验证：

- 无头跑 140 帧并截图，地图/HUD/按钮/路径均正常，蛇头与路径末端坐标完全一致（差 0.00000）；
- 事件逻辑实测：空格 → `paused=True`；R → `steps=0` 且 seed 不变；N → seed 改变；P → genome→instinct；数字键 3 → `speed=3`；
- 随机出生 12 局：训练基因成功率 0.92、均捕获 5.25；内置本能成功率 1.00、均捕获 3.58。

**未改任何算法、权重或环境参数**；2D `selftest.py` 仍 7/7。

## 26. 猫抓老鼠改造：需求拆解与调研（2026-11-23 23:05，纯调研 + 1 个探针脚本）

用户提出五项改造：一键启动 / 蛇→猫改名 / 巢穴禁入与惩罚 / 猫鼠双智能体共进化（猫更快）/ 鼠道与连通性；要求先拆解需求、做调研。**本轮不改产品代码、不改权重。**完整内容见 **`history/猫抓老鼠-拆解与调研.md`**。

**做了什么**：

- 通读 `snake3d/`（config / model / env / prey / evolve / torch_models / play）与 `demo_pursuit.py`、两个启动 bat、现有 `.lnk`；
- 新增探针 `_scratch/probe_gap.py`：实测多节猫身能穿过多窄的直缝；
- 文献核实 4 篇（Rosin & Belew 1997、Lanctot et al. 2017 PSRO、Bighashdel et al. IJCAI 2024 综述、Baker et al. 2019 捉迷藏）与 2 个可借鉴仓库（`TestingRat-blip/Tom_and_Jerry`、`UHUMALAB/PPAGE`，只借机制、未复制代码、许可证未核实）。

**关键实测**（两道平行薄墙留直缝，猫头 3 m 外正对全速直行 150 步）：

| 缝宽 | 0.16~0.23 | **0.24** | ≥0.25 |
| --- | --- | --- | --- |
| 猫能否穿过 | 否 | 是 | 是 |

临界值 0.24 m = 猫身直径（节半径 0.12）。

**结论**：

1. **需求 5 在现有尺寸下不成立**：老鼠球半径 0.22（直径 0.44）比猫粗一倍，不存在"鼠能过、猫不能过"的缝；且鼠无碰撞体（`contype=0`），"能过"本身无意义。必须先把鼠缩到半径 ≤0.10 并给它补碰撞判定。
2. 现有巢穴只是视觉圆片，猫可穿行，**惩罚逻辑为零**（当前代码无任何惩罚字段）；`REST` 期间禁捕是按状态而非按几何判定。
3. 猫 1.80 : 鼠 0.70 m/s ≈ 2.57 倍，需求 4 的速度前提已满足，但未写成断言。
4. 只有猫在进化，鼠是写死的状态机，不是智能体。
5. 新地图会触发的三个旧缺陷：障碍按**外接圆**近似（细墙会失真）、鼠无碰撞无避障、鼠重生点全场均匀采样（会落进墙/巢穴）。
6. 设计风险：**猫守在巢口**——单出口巢穴等于陷阱；**绝对安全的避难所会让博弈停摆**（Baker 2019 的箱子堡垒阶段），所以惩罚与时限必须有。
7. 现有 `贪吃蛇.lnk` 指向项目外的豆包沙箱运行时，桌面无快捷方式。

**探针踩坑**（如实记录）：第一版把补丁打在 `model` 模块上，但 `env.py` 用 `from .model import build_mujoco_xml` 直接绑定了名字，缝没插进去，所有缝宽输出同一个数（7.671 / 88）。改为打在 `snake3d.env` 上并加断言后才得到有效数据。

**建议阶段**：A1 一键启动 → A2 改名 → A3 巢穴 → **B 地图与鼠道（含连通性自检、重测基线）→ C 共进化**。后两项建议 B 先 C 后，因为训练依赖地图。

**遗留 / 待拍板**：

1. 谁来实现——`.codeartsdoer/plans/catmouse/` 已有另一个 AI 的同题计划，两个 AI 同改一批文件会互相覆盖；
2. 包目录 `snake3d/` 是否一并改名（建议保留）；
3. 是否接受鼠半径 0.22 → 0.08（历史成绩将不可比，需重测基线）；
4. 巢穴惩罚的具体数值（宽限/倍率/强制离巢）未定，需小扫描；
5. 3D 线没有独立自检（2D `selftest.py` 不覆盖），需补连通性、巢穴、命名残留三项。

## 27. 猫抓老鼠需求 v2：8 条细化整理与"非有必要勿增实体"精简（2026-11-23 23:30，纯调研 + 1 张尺寸图）

用户对第 26 节给出 8 条细化意见（尺寸直观化 ×2、速度可调、巢穴形状可调可移动、共进化视频、快捷方式、任意方向进出巢穴、离巢机制二选一），要求先整理再调研并按剃刀原则删减。**本轮仍不改产品代码、不改权重。** 完整内容见 **`history/猫抓老鼠-需求v2与精简.md`**，尺寸图见 `artifacts/尺寸直观图.png`。

**做了什么**：

- 新增 `_scratch/make_scale_card.py`（pygame 无头绘制，等比例 1 cm = 14 px），生成 `artifacts/尺寸直观图.png`，并经 Read 核验（第一版迷你地图超出画布，已修正重绘）；
- 确认用户记忆的视频为 OpenAI 官方 **Multi-Agent Hide and Seek**（https://www.youtube.com/watch?v=kopoLzvh5jY ，1100 万播放；即 Baker et al. 2019，arXiv:1909.07528）；
- 核实 MuJoCo 碰撞过滤机制（官方文档：默认按 contype/conaffinity 位掩码，静态-静态对跳过），确认单向屏障方案可行；
- 核对 config 速度字段（`max_speed`/`prey_speed`/`mouse_wander_speed`/`mouse_flee_speed` 均已存在）与 prey.py 巢穴 FSM、demo_pursuit.py 巢穴绘制。

**关键直观口径**（厘米 + 日常参照）：猫身宽 24 cm ≈ 篮球直径；现老鼠 44 cm 比猫还粗；新老鼠直径 16 cm ≈ 大屏手机长度；鼠道缝 20 cm ≈ A4 纸短边；场地 1600 cm，猫身仅占 1.5%。

**剃刀决策（砍掉/暂缓的实体）**：

1. 自定义平滑曲线巢穴 → 暂缓（点-多边形碰撞+距离查询是一整套新子系统），只保留圆形、方形两种原生 geom；长方体/正方体合并为方形（俯视即矩形）；
2. 固定出入口/多出口/鼠道隧道 → 删除（与"任意方向进出"冲突）；
3. 巢内惩罚倍率、逐秒扣分 → 删除，由"巢内 T_in 强制离巢 + 巢外 T_out 才能再进"两个计时器替代；
4. 猫守巢口额外惩罚 → 不做（鼠可从周长 5 m 边界任意点离开，几何天然平衡）；
5. 觅食/饥饿/鼠食物 → 不做（至少三个新实体），离巢建议选时间限制方案；
6. 鼠的复杂神经网络策略 → 不做，与猫同构线性策略即可；
7. 不新增任何依赖（无 matplotlib/PIL，pygame 已够用）。

**验证**：尺寸图脚本退出码 0、输出文件存在且 Read 核验通过；视频链接经搜索结果确认标题与播放量；碰撞过滤与速度字段均有官方文档/代码原文支撑。

**隐患**：

- T_in/T_out 初值（建议各 5 s）未经实验，实施时需小扫描；
- 鼠改小（半径 0.22→0.08 m）后历史成绩全部不可比，需重测基线；
- 另一个 AI 的同题计划（`.codeartsdoer/plans/catmouse/`）仍未解决并行冲突。

**遗留 / 待拍板**：①离巢机制确认（建议时间限制）；②鼠改小确认；③实现方定一边；④包名 `snake3d/` 建议保留。确认后按 A1→A2→A3→B→C 顺序实施。

## 28. R5 快捷方式位置修订（2026-11-23 23:35，纯需求修订，无代码改动）

用户明确：快捷方式**不要生成在桌面、不要生成在开始菜单，只在项目文件夹中显示**。

**改了什么**：

- `history/猫抓老鼠-需求v2与精简.md` R5 行改为：快捷方式只放在项目根目录（与现有 `贪吃蛇.lnk` 同位置），由创建脚本生成/修复，目标只指向项目内 `.venv`；不写桌面、不写开始菜单；并在该文档第 9 节「修订记录」留痕。

**为什么**：用户希望启动入口留在项目内、不污染系统位置；与现有 `贪吃蛇.lnk` 的使用习惯一致。

**验证**：Grep 该文档确认无其他"桌面/开始菜单"残留表述（v1 调研文档中的旧表述属历史记录，保留不动）。

**遗留**：无新增；待拍板四项不变（离巢机制、鼠改小、实现方、包名）。

## 29. 确认捉迷藏演进路线 + 新增 R9 扇形视角（2026-11-23 23:45，纯需求/调研，无代码改动）

用户认可"借规则不借代码"的演进路线，并提出加入视角：鼠在猫背后时猫看不见，询问当前是二维还是三维。

**核对结论（代码原文）**：

- 物理世界是 3D MuJoCo，但猫鼠只在地面平面运动（仅 yaw 朝向，无俯仰/飞行/攀爬）；渲染有 GLFW 3D 窗口与 pygame 俯视两种；
- 因此当前是**平面视觉问题，用扇形视角**，3D 视锥待垂直玩法再做；
- 现状观测（env.py 498–507 行）无条件包含鼠的 delta 位置与速度，猫 360° 全知且隔墙可见；
- 遮挡设施现成：`_obstacle_shapes` + `_ray_clearance` 已在做 2D 射线-障碍求交，直接复用。

**做了什么**：

- `history/猫抓老鼠-需求v2与精简.md` 新增 R9 行（张角/视距/遮挡三参数 + 可见标志位，观测 32→33 维），新增第 10 节完整演进路线（阶段 1 规则：回合制/准备阶段/稀疏奖励/离巢计时器/扇形视角；阶段 2 共进化；阶段 3 可选推箱子并修订 R6），第 9 节修订记录留痕。

**关键设计决策**：

1. 可见三条件：距离 ≤ 视距、夹角 ≤ 半张角（初值 120° 张角、8 m 视距，待小扫描）、视线不被障碍遮挡；
2. 不可见时鼠位置/速度填 0，不做最后已知位置（记忆实体，剃掉）；
3. 巢穴只挡移动不挡视线；鼠的对称视角在猫视角落地后同机制补做；
4. 不 fork OpenAI 代码：仓库已归档、Python 3.6 + mujoco-py 老栈、第四阶段 1.323 亿局/34 小时分布式训练，笔记本不可复现。

**隐患**：张角/视距过小会导致猫永远抓不到背后的鼠，需与回合时限联调；观测维度变更使旧权重失效（与 R8 鼠改小同轮，不额外增加成本）。

**遗留 / 待拍板**：原四项不变（离巢机制、鼠改小、实现方、包名）；R9 初值待实施时小扫描。

## 30. 垂直玩法列入远期计划（2026-11-23 23:55，纯需求修订，无代码改动）

用户引用上一轮对话并澄清：其"可以"是对整体方案的肯定；选中的"等以后加了坡道、跳跃这类垂直玩法"要求加入后续开发任务——现在不搞，但计划中必须有。

**改了什么**：

- `history/猫抓老鼠-需求v2与精简.md` 第 10 节新增**阶段 4：远期垂直玩法（已入计划，当前不实施、不排期）**，含三项：①坡道（可移动/攀爬，对应 OpenAI ramp use）；②跳跃（垂直方向动作）；③3D 视锥（R9 扇形升级，加俯仰角与高低遮挡）；并写明启动前置为阶段 1–3 落地、平面博弈研究充分；第 9 节修订记录留痕。

**为什么**：把口头约定固化为路线图条目，避免后续讨论中丢失；同时明确"不实施、不排期"，不违反当前剃刀原则。

**验证**：Read 文档确认阶段 4 条目与修订记录均已写入，阶段 3 中坡道相关表述已改为指向阶段 4。

**遗留 / 待拍板**：无新增；原四项（离巢机制、鼠改小、实现方、包名）不变。
