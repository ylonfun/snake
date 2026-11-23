# 世界模型优化思路调研（论文 + GitHub，2026-11-21）

> **核实声明**：本文所有论文链接均逐一打开 arXiv 摘要页 / Nature 文章页核对过标题、作者、年份与编号；所有 GitHub 链接均逐一打开仓库页确认存在与内容。**不引用二手整理里的说法**。核实中剔除/纠正了三处常见误传，见第 8 节。
> 面向：在其它机器或会话接手本项目的 AI / 开发者。项目根目录 = 本文件所在目录。

---

## 1. 先给结论

1. **如果目标是「把贪吃蛇分数做上去」，不要继续优化世界模型。** 这个环境确定性、规则已知、用 6 通道 grid 后完全可观测，解析规划已经封顶：哈密顿回路 99.0（30/30 满分、0 死亡）、离线束搜索 98.0（3 局复测）。世界模型在这里属于**方法错配**（开发日志「第二步总结论」已自己写过）。
2. **如果目标是「练习 / 验证世界模型这套方法」，最大问题不是策略，是训练目标与表征。** 继续在 42 维局部射线上调奖励权重、加 epoch、换种子，已被日志明确证伪。
3. **最值得做的三步**（按性价比）：
   - **R0 先建可测量的诊断基准**（单步预测、多步漂移、事件可分性），别再只看最终分数；
   - **R1 换完整表征 + 短 rollout + 分类式奖励头 + 联合训练**，全部能在现有纯 NumPy 框架内完成；
   - **R2 换成 decoder-free 的隐式世界模型**（MuZero / TD-MPC2 路线），最契合本项目"手写 MLP、无自动微分框架"的约束。
4. 不建议把 DreamerV3 / IRIS 这类 JAX / PyTorch 大仓库整体搬进来当依赖；**借损失设计与训练流程，不借代码**。

---

## 2. 本项目世界模型现状（来自代码与 `DQN开发日志.md`）

### 2.1 实现

| 组件 | 现状 |
|---|---|
| 隐状态 | `latent_world_model.py`：`E` 把 42 维局部观测压成 32 维 **确定性 tanh** 隐状态 `z∈[-1,1]`，无随机性、无 KL |
| 动力学 | `D(z, onehot(a)) → z'`，目标由 EMA 目标编码器 `E_t` 给出（τ=0.02），解决早期"无界隐状态爆炸" |
| 预测头 | `R`（线性标量回归奖励，clip 到 [-10,10]）、`C`（sigmoid 终止头，死亡样本 BCE 加权 30）、`Dec`（重构观测，**独立训练、梯度不回传 E**） |
| 策略 | `dreamer_agent.py`：两阶段**冻结世界模型**后专训 actor-critic；λ-return 解析目标；从 REINFORCE 改成"软 MPC 梯度" `d = p(meanQ - Q)`；想象 horizon 从 10 缩到 5 |
| 环境 | `rl_env.py`：已有 `clone_state`/`restore_state` 精确快照（含随机数状态），以及 `state_mode="grid"` 的 6 通道完整棋盘 |

### 2.2 已证伪的失败链（日志 W1–W6、#83–#87）

1. **表征层有损**：2 万个局面去重只有 **52 种**局部观测，61.5% 一个观测对应多个真实局面；单点气味只给距离不给方向。改用 grid 后 2 万局面得到 **64 个唯一 grid、零歧义**。注意：这是**观测表征选择**造成的，不是环境本身 POMDP（环境棋盘完全可观测）。
2. **奖励头向均值收缩**：吃苹果样本约 7~10%、真实 +10，R 只预测 4.10（加宽到 64 也只有 4.86），普通步真实 -0.02 却预测 +0.27~0.46 → 觅食相对优势被抹平。加权 `food_r_weight=10` 已试过并失败：特征不可分时加权只会整体抬高预测。
3. **终止头类别不平衡**：真实 done 仅 1.2%，C 坍缩为"永远继续"；加权 BCE 后死亡误判率降到 9.7%，但这是"打补丁"。
4. **自回归 z 漂移**：想象第 1 步 |Δz| 就 0.105、第 5 步约 0.20；R/C 在分布外 z 上失真。用真实下一状态编码过 C 时安全动作误判终止 0%，用一步想象的 z 过 C 误判 **28.6%**。R 限幅把症状从"乐观外推虚高 Q"换成"悲观误判、Q 全负"，根因没变。
5. **模型利用（model exploitation）**：两阶段冻结后 actor 在固定的不完美想象里钻漏洞，得到高想象回报但现实无收益，固化为确定性空转环。
6. **结果**：`benchmark.py` 三口径重测中，Dreamer 10 个阶段全部 **0.9~1.3 分、最高 2~3 分、每阶段 10/10 局因 `hunger`（60 步未进食）结束**，阶段之间几乎无差异，最佳局也基本都是 seed=2 拿 2 分。

### 2.3 已有但没利用好的资产

- `rl_env._grid_state()`：6 通道 (头/身/食物/气味/访问/边界)，零歧义。
- `grid_forward_model.py`（W5）：全卷积保分辨率预测 next grid，奖励改由规则解析计算 —— **方向其实对**，但 done 头仍用全局平均 + 加权 BCE，在稀有死亡事件上失效。
- `SnakeEnv.clone_state()`：精确环境克隆，是 MBPO 式"从真实状态分支短 rollout"的现成基础设施。
- `benchmark.py` / `eval_report.json`：已能按三口径复现所有方法成绩，可直接扩展成世界模型的诊断基准。

---

## 3. 真实论文清单（全部一手核实）

### A. 表征 / 隐状态 / 长程一致性

| 论文（链接） | 年份 · 发表 | 核心机制 | 对应本项目哪个痛点 |
|---|---|---|---|
| [World Models](https://arxiv.org/abs/1803.10122) — David Ha, Jürgen Schmidhuber | 2018 · arXiv（NeurIPS 版本名为 *Recurrent World Models Facilitate Policy Evolution*） | VAE 压缩空间 + MDN-RNN 时序 + 小控制器，可在"梦"里训练 | 历史脉络；说明"先学表征再学策略"的原始形态 |
| [Learning Latent Dynamics for Planning from Pixels (PlaNet)](https://arxiv.org/abs/1811.04551) — Hafner, Lillicrap, Fischer, Villegas, Ha, Lee, Davidson | 2019 · ICML 2019 | **RSSM**（确定性 recurrent + 随机 latent）、**latent overshooting** 多步变分一致性、潜空间 CEM 规划 | 直接针对"自回归 z 漂移 / 长程复合误差"；论文引言明确列出 *accumulating errors of multi-step predictions* 与 *overconfident predictions outside of the training distribution* |
| [Dream to Control (Dreamer v1)](https://arxiv.org/abs/1912.01603) — Hafner, Lillicrap, Ba, Norouzi | 2020 · ICLR 2020 | 在想象轨迹上回传**解析价值梯度**训 actor | 本项目用的 REINFORCE/软 MPC 是简化版；可对照其 λ-return 实现 |
| [Mastering Atari with Discrete World Models (DreamerV2)](https://arxiv.org/abs/2010.02193) — Hafner, Lillicrap, Norouzi, Ba | 2021 · ICLR 2021 | **离散 categorical 隐变量 + straight-through 梯度 + KL 约束**；世界模型与策略分开训练 | 替代确定性 tanh z；离散分布能给"吃苹果 / 死亡"这类多模态事件留出可分空间 |
| [Mastering Diverse Domains through World Models (DreamerV3 预印本)](https://arxiv.org/abs/2301.04104) — Hafner, Pasukonis, Ba, Lillicrap | 2023 提交 / 2024 v2；期刊版 [Nature 640:647–653 (2025)](https://www.nature.com/articles/s41586-025-08744-2)，DOI `10.1038/s41586-025-08744-2`，标题 *Mastering diverse control tasks through world models* | **symlog 变换 + two-hot 目标**、categorical latent、**KL balancing + free bits**、百分位回报归一化、world model / actor / critic **同时训练** | ① 直接解决"稀疏 ±10 奖励回归向均值收缩"；② 解决"两阶段冻结被钻空子"；③ 解决稀疏 done 的类别不平衡 |
| [Transformers are Sample-Efficient World Models (IRIS)](https://arxiv.org/abs/2209.00588) — Micheli, Alonso, Fleuret | 2023 · ICLR 2023 (notable top 5%) | **离散自编码器 token + 自回归 Transformer**，把动力学当序列建模 | 若想解决"历史信息 / 记忆"，这是主流路线；但纯 NumPy 实现成本高，仅作灵感 |
| [Revisiting Feature Prediction for Learning Visual Representations from Video (V-JEPA)](https://arxiv.org/abs/2404.08471) — Bardes, Garrido, Ponce, Chen, Rabbat, LeCun, Assran, Ballas | 2024 · arXiv | **只预测特征、不重建像素** | 佐证"解码器不一定是必需项"，与 decoder-free 世界模型同向；不是 RL 论文，作思路参考 |

### B. 复合误差 / 模型利用 / 分布外

| 论文（链接） | 年份 · 发表 | 核心机制 | 对应本项目哪个痛点 |
|---|---|---|---|
| [When to Trust Your Model: Model-Based Policy Optimization (MBPO)](https://arxiv.org/abs/1906.08253) — Janner, Fu, Zhang, Levine | 2019 · NeurIPS 2019 | **从真实经验状态出发、只做 k 步短模型 rollout**（k≪episode 长度）+ 模型集成 | 直击"自回归长想象漂移"；本项目已有 `clone_state`，可直接照搬"短分支"思想 |
| [MOPO: Model-based Offline Policy Optimization](https://arxiv.org/abs/2005.13239) — Yu, Thomas, Yu, Ermon, Zou, Levine, Finn, Ma | 2020 · NeurIPS 2020 | 用**动力学模型的不确定性作为奖励惩罚**，理论上最大化真实 MDP 回报下界 | 针对"策略钻模型漏洞 / 分布外乐观外推"；纯 NumPy 可用"与真实 z 流形的距离"做简化惩罚，不必训集成模型 |

### C. 不重建观测的价值型模型（最契合纯 NumPy）

| 论文（链接） | 年份 · 发表 | 核心机制 | 对应本项目哪个痛点 |
|---|---|---|---|
| [Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model (MuZero)](https://arxiv.org/abs/1911.08265) — Schrittwieser 等 12 人 | 2020 · [Nature 588:604–609](https://doi.org/10.1038/s41586-020-03051-4) | 学一个模型只预测**对规划有用的量：奖励 / 策略 / 价值**，**不重建观测**，配合 MCTS | 去掉 `Dec` 重建损失，避免"重建误差主导表征"；项目日志当初因"手写 MCTS 成本高"放弃此路线，但价值预测部分仍可单用 |
| [Mastering Atari Games with Limited Data (EfficientZero)](https://arxiv.org/abs/2111.00210) — Ye, Liu, Kurutach, Abbeel, Gao | 2021 · NeurIPS 2021 | MuZero + 自监督一致性（SimSiam 式）+ value prefix + off-policy correction | 小样本下让隐状态不漂移的自监督约束，可借鉴其一致性损失思路 |
| [TD-MPC2: Scalable, Robust World Models for Continuous Control](https://arxiv.org/abs/2310.16828) — Hansen, Su, Wang | 2024 · ICLR 2024 | **decoder-free（隐式）世界模型**：只学 latent 动力学 + reward/value/termination，用短程 MPC 规划 | 与本项目 `CNNBeamAgent` 的"环境克隆 + 短规划"哲学最接近，是"学出来的短规划器"的成熟形态 |

---

## 4. GitHub 仓库清单（全部打开确认存在）

| 仓库 | 状态 / 框架 | 能直接用 / 借鉴什么 |
|---|---|---|
| [danijar/dreamerv3](https://github.com/danijar/dreamerv3) | JAX，Python 3.11+；README 明确是**基于开源 DreamerV2 代码的 reimplementation**，与 Google/DeepMind 内部实现无关 | 可 `pip install -r requirements.txt` 后跑 `--configs debug`；重点读 `configs.yaml` 的 loss scales 与 symlog/two-hot 实现 |
| [danijar/dreamerv2](https://github.com/danijar/dreamerv2) | TensorFlow 2，Stable release，可 `pip3 install dreamerv2`，自带 MiniGrid 示例 | categorical 隐变量 + straight-through 梯度最易读的官方实现；README 的 Method 段就是设计说明 |
| [google-research/planet](https://github.com/google-research/planet) | TensorFlow 1.x 时代代码，README 标注 *not an official Google product*；偏历史归档 | 看 `models/` 里 latent overshooting / RSSM 的实现；`--params mean_only:True` 等消融开关可直接对照"纯确定性 vs 加随机" |
| [eloialonso/iris](https://github.com/eloialonso/iris) | PyTorch，ICLR 2023 官方代码，含预训练模型 | 离散 token + 自回归 Transformer 的完整训练/想象可视化脚本（`scripts/play.sh -w` 可在世界模型里手动操作） |
| [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) | PyTorch，官方实现，**MIT**，300+ 开源 checkpoint，2025 年起支持 episodic（有终止）任务 | decoder-free 世界模型最完整的参考；`episodic=true` 与贪吃蛇的死亡终止设定相关 |
| [YeWR/EfficientZero](https://github.com/YeWR/EfficientZero) | PyTorch + Ray + C++/Cython 扩展 | 自监督一致性损失 + value prefix 的具体写法；注册新环境的步骤写得清楚 |
| [google-deepmind/mctx](https://github.com/google-deepmind/mctx) | JAX，`pip install mctx`，提供 `muzero_policy` / `gumbel_muzero_policy` | 如果将来要补 MCTS，不用自己手写树搜索；`recurrent_fn` 接口定义很干净 |
| [JannerM/mbpo](https://github.com/JannerM/mbpo)（GitHub 显示为 `jannerm/mbpo`） | MuJoCo 1.5 / softlearning 依赖 | `rollout_schedule: [start_epoch, end_epoch, 1, 5]` —— 短 rollout 长度调度的原型 |
| [tianheyu927/mopo](https://github.com/tianheyu927/mopo) | MuJoCo 2.0 / D4RL 依赖 | 不确定性惩罚的具体实现，可简化成"z 偏离真实数据流形就扣分" |
| [facebookresearch/jepa](https://github.com/facebookresearch/jepa) | PyTorch，V-JEPA 官方 | "只预测表示、不重建像素"的工程范例 |

> **使用边界**：这些仓库都依赖 JAX / PyTorch / MuJoCo 与 GPU，与本项目"仅 numpy + pygame"的约束冲突。**不要作为依赖引入**；正确用法是读它们的损失函数和训练循环，用 `mlp.py` / `conv.py` 复刻其中一小块。

---

## 5. 优化路线（按优先级，含具体落点）

### R0 · 先把"失败"变成可测量的基准（建议第一步，成本最低）

现在只有"最终得分 1 分"这一个指标，无法区分是表征错、动力学错还是规划错。建议扩展 `benchmark.py` / 新建 `diag_world_model.py`，固定产出：

- 单步 next-grid / next-z 预测误差，与 1/3/5/10 步自回归漂移曲线（日志已有临时脚本，产品化）；
- **事件可分性**：从真实隐状态 z 判定"吃到苹果 / 死亡"的 AUC 与召回/误报（日志测过：召回 100%、误报 31.8%、准确率 71%）；
- **真实编码 vs 想象 z 的头部分歧**：同一状态下 R / C 用 `E(o2)` 与 `D(z,a)` 的预测差（日志测过 C：0% vs 28.6% 误判）；
- 每个改动只比这些指标，**不看最终分数**，避免又陷入调参循环。

参考：MBPO 的"模型泛化误差决定该用多少模型数据"、PlaNet 的多步一致性目标。

### R1 · 不动框架的最小改造（纯 NumPy 可做，收益最高）

| 改动 | 落点 | 依据 |
|---|---|---|
| ① 输入换成 6 通道 grid 完整表征 | `latent_world_model.py` 的 `state_dim`，`build_world.py` 数据收集改用 `SnakeEnv(state_mode="grid")` | 日志 #82 已验证 64 个唯一 grid、零歧义；这是**唯一必须先做**的一项，否则后面全是沙上建塔 |
| ② 奖励头：标量回归 → **事件分类 / two-hot** | `R` 改成输出"吃苹果 / 死亡 / 普通步"的 softmax（或 symlog 分桶 two-hot），损失用交叉熵 | DreamerV3 的 symlog two-hot；日志「下一步」自己已提出"结构化奖励头"但没落地 |
| ③ 终止/奖励由**解析规则**给出，模型只学状态转移 | `grid_forward_model.py` 已在做（奖励从 grid 变化解析计算）；把 done 也改成碰撞规则判定，删掉 `done_head` | 贪吃蛇规则完全已知，让网络去学 1.2% 稀有死亡事件是没有信息增益的；W5 的失败正是卡在学 done 头 |
| ④ 短 rollout：想象长度 k=1~5，**每步从真实经验状态重新分支** | `dreamer_agent._action_values` / `_imagine_and_update`，配合 `SnakeEnv.clone_state()` | MBPO；直接切断自回归漂移 |
| ⑤ 分布外惩罚（轻量版 MOPO） | 收集真实 `E(o)` 的 z 集合，rollout 中若 z 与最近邻距离超阈值，就给奖励加惩罚或截断该分支 | MOPO 的 uncertainty-penalized reward，无需训模型集成 |
| ⑥ 联合 / 交替训练替代两阶段冻结 | 把 `build_world.py` + `train_policy.py` 合成一个循环：采真实数据 → 更新世界模型 → 从真实状态短想象 → 更新 actor-critic | DreamerV2 的 README 明确写"alternates between training the world model, training the policy, and collecting experience"；DreamerV3 是三网络同时训练 |

**验收标准**：先让 R0 的四个诊断指标变好（z 漂移下降、事件 AUC 上升、头部分歧下降），再看 `benchmark.py` 的 menu 口径得分是否从 ~1 分上升。**不要跳过 R0 直接看分数。**

### R2 · 架构替换（中期，工作量较大）

1. **RSSM / categorical latent**（PlaNet → DreamerV2/V3）：把 `E` 从确定性 tanh 改成"确定性 h + 若干组 categorical z"，加 KL balancing + free bits，用 straight-through 梯度。需要在 `mlp.py` 里加 softmax + 采样 + 直通梯度，工作量约 1~2 个新文件。**这是最"对标论文"的路线**。
2. **decoder-free 隐式世界模型**（MuZero / TD-MPC2）：删掉 `Dec`，只保留动力学 + reward/value/continue 三个头，损失全部落在"对决策有用"的量上。最契合纯 NumPy，且天然避开"重建误差主导表征"。
3. **离散 token + 自回归**（IRIS）：需要实现注意力层，纯 NumPy 成本高；除非想专门练 Transformer，否则不建议。
4. **MCTS 规划**（mctx / EfficientZero）：可用 `google-deepmind/mctx` 的接口设计作参考，但本项目已有 `CNNBeamAgent` 这个确定性强规划器，重复造轮子意义不大。

### R3 · 不推荐 / 边界

- ❌ 在 42 维局部射线上继续加奖励权重、加 epoch、换种子、调 horizon —— 日志已系统性证伪。
- ❌ 两阶段冻结 + 长想象（H≥10）—— 模型利用的温床。
- ❌ 把 DreamerV3 / IRIS 仓库当依赖引入纯 NumPy 项目。
- ❌ 用哈密顿回路 / 束搜索当专家做行为克隆再喂给世界模型 —— 日志一开始就验证过 BC/DAgger 因分布漂移失败（完整地图训练准确率 96%、闭环仍崩）。
- ❌ 如果目标是**分数**：世界的正确答案已经是解析规划，世界模型在这里只适合当教学实验。

---

## 6. 一个措辞纠正（写给别人看时别再沿用）

项目日志与旧 README 把失败归因于「局部观测是 POMDP」。严格说不准确：贪吃蛇棋盘**完全可观测**，只是本项目选择了 40/42 维射线这一**有损表征**；日志自己也写「改成 grid 就从源头消除 POMDP」。准确表述应为「该观测表征信息不足」，而不是「任务本身是 POMDP」。这个区别会影响接手者判断该修表征还是该修算法。

---

## 7. 关联文件

- 代码诊断：`latent_world_model.py`、`grid_forward_model.py`、`dreamer_agent.py`、`build_world.py`、`train_policy.py`、`rl_env.py`
- 开发日志：`DQN开发日志.md`（W1–W6、#83–#87、#98–#103）
- 评测：`benchmark.py`、`eval_report.json`、`README.md`「效果速览」
- 改动交接：`history/CHANGES.md`（索引见 `history/README.md`）

---

## 8. 核实过程与勘误记录

| 事项 | 常见误传 | 一手核实结果 |
|---|---|---|
| MOPO 的 arXiv 号 | `2006.13241` | 该编号实为 *The Bike Sharing Problem*（Czyzowicz 等，cs.DS），与 RL 无关。**正确：`arXiv:2005.13239`**，*MOPO: Model-based Offline Policy Optimization*，NeurIPS 2020 |
| IRIS 的编号与仓库 | `2205.13366` / `micheli22/iris` | **正确：`arXiv:2209.00588`**，ICLR 2023 (notable top 5%)，官方仓库 `eloialonso/iris` |
| DreamerV3 标题 | 预印本与期刊版混用 | 预印本 `arXiv:2301.04104` 标题 *Mastering Diverse Domains through World Models*（2023，v2 2024）；期刊版 *Mastering diverse control tasks through world models*, **Nature 640:647–653 (2025)**, DOI `10.1038/s41586-025-08744-2` |
| 官方代码身份 | 常说 "Google 官方实现" | `danijar/dreamerv3` README 的 Disclaimer 明确写：基于开源 DreamerV2 代码的 **reimplementation**，与 Google / DeepMind 无关 |

核实方式：逐页打开 `arxiv.org/abs/...`、`nature.com/articles/...`、`github.com/...` 读取标题、作者、提交历史、README 与 Disclaimer；未采信任何二手 wiki / 博客条目。

---

## 9. 追加核实（2026-11-22）：DreamerV3「从零挖钻石」对本项目的意义

> 用户问：谷歌的「梦境训练」能从零挖到钻石，对本项目有什么帮助？以下事实全部一手核实（arXiv / Nature / 作者项目页 / 官方仓库配置），不采信二手新闻稿。

### 9.1 一手事实

| 项 | 核实结果 | 来源 |
| --- | --- | --- |
| 论文 | *Mastering Diverse Domains through World Models*，Hafner、Pasukonis、Ba、Lillicrap（Google DeepMind + 多伦多大学），2023-01-10 提交、2024-04-17 v2；期刊版 *Mastering diverse control tasks through world models*，**Nature 640:647–653 (2025)**，DOI `10.1038/s41586-025-08744-2` | [arXiv:2301.04104](https://arxiv.org/abs/2301.04104) · [Nature](https://www.nature.com/articles/s41586-025-08744-2) |
| 成就 | 首个**无人类数据、无课程**从零在 Minecraft 挖到钻石；作者项目页写明第一颗钻石出现在 **30M 环境步 / 17 天游戏时间**，且每局只对第一颗钻石给奖励 | [作者项目页](https://danijar.com/project/dreamerv3/) |
| 问题设定 | 64×64 像素、稀疏奖励、开放式程序化世界、长时序与强探索；配置里每局长度 36000 步 | [configs.yaml](https://raw.githubusercontent.com/danijar/dreamerv3/main/dreamerv3/configs.yaml) |
| 核心机制 | RSSM（确定性 recurrent `h` + 离散 categorical `z`，straight-through 梯度，free bits 1 nat）；**symlog / symexp two-hot** 奖励与价值头（255 bins）；`dyn` / `rep` 双向 KL；5–95 百分位回报归一化；世界模型 / actor / critic **并发训练** | Nature 正文 Learning algorithm 段 + configs.yaml |
| 关键超参 | `imag_length: 15`（想象只有 15 步）、`horizon: 333`、`imag_loss.lam: 0.95`、`train_ratio: 32`（每个真实环境步做 32 次梯度更新）、`loss_scales.rep: 0.1` | configs.yaml |
| 易忽略的一点 | 论文正文写明 encoder/decoder **对向量输入用 MLP**，只有图像输入才用 CNN —— 低维状态也能直接套，不必为了用 Dreamer 而造像素 | [ar5iv 全文](https://ar5iv.labs.arxiv.org/html/2301.04104) |

> 二手报道常写「单张 V100 训练 N 天」，本轮未在一手页面核实到确切墙钟时间与硬件，故不写死。30M 步 / 17 天是**作者项目页**的原话（17 天指游戏内时间）。

### 9.2 为什么「它能挖钻石」不等于「本项目需要它」

| 维度 | DreamerV3 / Minecraft | 本项目 3D 追鼠（精简版） |
| --- | --- | --- |
| 观测 | 64×64 像素，高维、部分可观测 | 32 维完整状态（含 6 维墙与障碍净空），已含猎物相对位置/速度、各关节角与角速度 |
| 奖励 | 稀疏（只有钻石） | 每步 `-0.01` + `0.2×` 距离缩短 + 捕获 `+10`，已稠密 |
| 时序 | 长时序、需要找树/过湖/翻山、程序化世界 | 首次捕获约 200 步，单一封闭场地 |
| 交互成本 | 真实交互昂贵，所以 1 步要配 32 次梯度更新 | 本机实测 **1898 环境步/秒**，跑完 30M 步约 4.4 小时（未计训练） |
| 有无精确模型 | 没有，只能学近似 | MuJoCo 本身就是精确可 `reset/step` 的模拟器，且已有解析 oracle 追击 |

**世界模型的核心价值是「用便宜的想象替代昂贵的真实交互」+「给稀疏奖励补上稠密学习信号」。** 本项目这两样都不缺：交互极便宜、信号已稠密、还有解析解（进化基因 193.6 步 / 本能 206.4 步 / oracle 232.4 步，见 `artifacts/pursuit_report.json`）。在这里学一个近似模型，等于主动引入预测误差去替换一个零误差模拟器 —— 对**分数**是负收益。

### 9.3 真正能借的四点（方法价值，不是分数价值）

1. **只想象 15 步、从真实经验状态分支**：直接纠正本项目 2D 的「长想象 H≥10 + 冻结模型 → 模型利用」（日志 W4/W6）。"梦境训练"不是无限做梦，这是最容易被误解的一点。
2. **三个网络并发训练**：替代 2D 的「先离线监督训世界模型、再冻结训策略」两阶段，也替代 3D 现在的 `train_world_model.py`（离线随机采样 + 纯监督，没有 actor/critic）。
3. **symlog / symexp two-hot 奖励头**：专治「标量回归向均值收缩」（2D 日志：真实 `+10` 只预测 4.10）。3D 的 `reward_head` 目前是单标量 MSE，可直接换成 255-bin two-hot。
4. **离散 categorical z + KL free bits**：抑制自回归漂移（2D 想象第 5 步 `|Δz|≈0.20`，导致终止头误判 28.6%）。

**不要借**：CNN 编解码器与重建损失（32 维状态没有重建必要，反而让重建误差主导表征）、30M 步规模、长想象、把 `danijar/dreamerv3` 当依赖引入（JAX + GPU，与项目约束冲突，且它是 reimplementation 而非官方代码）。

### 9.4 若真要做，最小实验怎么摆

- **2D 线不要做**：确定性网格 + 哈密顿 99 分已封顶，方法错配（第 1 节结论不变）。
- **3D 追鼠线才是唯一还算适配的试验台**：连续动力学、身体控制非解析、无闭式解，更接近世界模型的适用场景。
- 落点：`torch_models.py` 的 `GRUCell` → RSSM（`h` + 离散 `z`，free bits）；`reward_head` → symexp two-hot；`train_world_model.py` → 在线循环「真实交互 → 更新模型 → 从 replay 真实状态想象 15 步 → λ-return 更新 actor/critic → 继续交互」；用 `eval_pursuit.py` 的**首次捕获步数**验收，与 193.6 / 206.4 / 232.4 三组基线对照。
- 验收顺序仍按 R0：先让单步/多步漂移、事件可分性、真实 z 与想象 z 的头部分歧变好，**再看分数**。
- 诚实预期：这更可能验证「想象训练在这套代码里能不能跑通」，而不是刷新追鼠成绩；当前瓶颈是避墙与身体控制（约 45 次碰撞/局），且真实环境太便宜，学模型的性价比低于直接用真实环境做 MPC / 搜索（TD-MPC2 式的 decoder-free 短规划更贴本项目，见第 3 节 C 组）。

> ⚠️ **2026-11-22 补充（本机能力边界，优先级高于本节）**：实测这台笔记本是 i7-14650HX / 16 GB 内存（**可用仅约 4 GB**）/ RTX 4060 8 GB **但 torch 为 `2.15.0+cpu`、CUDA 不可用**。因此本节 9.4 提出的「RSSM + 在线 actor/critic 想象循环」**予以撤回**，属于超纲；只保留「`reward_head` 换 two-hot」这一项（离线监督 20k 样本实测 19 秒）。详见 `SNAKE3D_PURSUIT.md` 第 9 节：完整硬件清单、实测吞吐、能跑/别碰预算表。任何后续方案先按该节裁剪。

### 9.5 一句话

**DreamerV3 对这个项目的帮助是当教科书，不是当发动机。** 它给出的四条工程修正（短想象、并发训练、two-hot 奖励头、离散隐变量）都精确对应日志里已证伪的四个病根；但它解决的那类难题（高维像素、稀疏奖励、昂贵交互、长时序探索）本项目一个都没有。
