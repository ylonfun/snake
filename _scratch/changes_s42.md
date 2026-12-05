
## 42. 共进化训练器升级（CMA + 巡游）、学习型鼠的真实强度、下半场搜索的取舍（2026-12-04 03:10）

接第 41 节遗留 7（「`coevolve.py` 仍是旧 ES、未在紧凑猫上重训」）。无人值守自主演进：先补这个缺口，再用训练出来的学习型鼠当对手找新问题。

**改了什么**

1. `snake3d/coevolve.py`
   - `_play` 里的猫带巡游：模块级 `_COEVOLVE_PATROL`，由 `_initialize_worker(config, patrol)` 经 `initargs` 传进工作进程（与 `evolve.py` 的 `_PATROL` 同一做法）。
   - 新参数：`--search {patrol,gene}`（默认 patrol）、`--optimizer {cma,es}`（默认 cma）、`--cma-lambda 24`、`--cma-sigma 0.1`。CMA 模式下猫的候选 = `CMAES.ask()`（均值从内置本能出发，复用 `evolve.py` 的 `CMAES / _pack_genome / _unpack_genome`），评估完按原顺序 `tell(cat_fitness)`；`_next_population`（精英 + 高斯变异）只用于鼠。`--population / --elite / --mutation-std / --random-immigrants / --instinct-fraction` 对猫不再起作用，对鼠照旧。
   - `--eval-episodes` 默认 10 → 40。原因：固定基线每代只量 10 局时，8/10 的 95% 区间是 0.49–0.94，冠军按这条线全局最优入选，基本靠抽签；40 局只多花约 1/4 时间。
   - 猫基因 npz 加 `search` 字段：没有它 `load_genome_policy` 会把共进化猫当纯基因策略加载、丢掉巡游。`coevolution_metrics.json` 的 `rules` 加 `cat_search / cat_optimizer / cat_lambda / eval_episodes`。
2. `snake3d/evolve.py`：新增 `--mouse-genome`（训练对手换成学习型鼠，`_run_episode` 多一个 `mouse` 参数，npz 与 metrics 记 `opponent_mouse`）。
3. `snake3d/report.py`：共进化图的注释写明猫的算子、搜索、λ、评估局数（旧记录没有这些字段就什么都不写）；「入选鼠对本能猫存活率」后的「训练时 N 局」不再写死 10；复现命令里共进化的时长改为约 5 分钟。
4. `snake3d/selftest.py`：新增 1 项「共进化默认 CMA-ES + 巡游，猫基因带 search 字段且能被识别为巡游」，95 项全过。
5. 产品产物 `artifacts/coevolution_catmodel_v2/`（此前不存在）：默认 20 代、12 进程 2 分 58 秒，入选猫第 12 代 / 鼠第 9 代（旧版估「约 15 分钟」是 8 进程 + 旧 ES 的数）。
6. 诊断脚本（`_scratch/`，都不进产品）：`coevolve_cross.py`（猫 × 鼠交叉评测）、`unstick_exp.py`（卡住侧转实验）、`never_seen_diag.py` 加 `--mouse-genome / --plan`、`patrol_v2.py` 加 `--mouse-genome / --cat-speed / --mouse-speed / --weak-avoid` 和一版加强的 goto 避障（让路状态保持到前方 > 1.6 m、朝向误差 > 0.7 rad 时原地对准；`--weak-avoid` 退回旧逻辑作对照）。

**结果（全部 MuJoCo 实跑，300 局口径 = 种子 2000）**

A. 训练器对比（40 代、同一 seed 0、各 40 局评估，`_scratch/coevolve_cma40` 与 `_scratch/coevolve_es40_gene`）

| 配置 | 训练曲线（对脚本鼠） | 入选猫 | 300 局重测（对脚本鼠） |
| --- | --- | --- | --- |
| CMA + 巡游（新） | 0.75–0.78 一条平线 | 第 22 代 | 73.7%（221） |
| 旧 ES + 纯基因（旧） | 0.60–0.70 | 第 32 代 | 69.0%（207） |
| 产品默认 20 代（CMA + 巡游） | 0.75–0.78 | 第 12 代 | **75.0%**（225，赢局 159.2 步，碰撞 0.7） |

猫这边没有「训练进步」可言：第 0 代最好的个体就已经 0.75（= 巡游 + 本能的随机扰动里挑一个），40 代都在 75% 附近随机游走。

B. 正式评测（`eval_pursuit --games 300 --seed 2000`，现有 8 行）：进化猫·巡游 75.0、**共进化猫 75.0**、巡游·本能 74.7、解析追击 62.7、内置本能 62.3、随机 0.7；**对手换成学习型鼠（产品第 9 代）：本能猫 16.7%、共进化猫 33.7%**（这两行是互搏 / 参考，此消彼长，不是进步指标；看板上单独一张表、明说不能和上一张比）。泛化（种子 4000，各 60 局）：共进化猫 63 / 65 / 65 / 60（进化猫 63 / 65 / 63 / 62）。看板 27.3 KB、`check_dashboard` ALL OK；selftest 95 ALL PASS；网页冒烟 38 PASS。

C. 学习型鼠怎么赢的（`never_seen_diag.py --mouse-genome artifacts/coevolution_catmodel_v2/...` 用的是 cma40 的鼠，产品进化猫·巡游，300 局）：从未看见 **166 局（55%）** = 整局不在 8 m 视距 102 + 视距内被掩体挡 62；追捕阶段开始时鼠离场心 ≥ 7 m 的有 113/166（≥ 9 m 的 61 局）；象限 x≥0,y<0 104 局、x<0,y<0 59 局。**鼠在 9.6 s 的准备阶段里就跑到下半场的远角（巢穴 (6,−6) 那一侧），离场心 7–9 m；猫在场心怎么转，到它都超过 8 m。**对不巡游的本能猫更极端：从未看见 73%（141 局不在视距）。看见过的局里抓到 117/134 = 87%——瓶颈在「找」不在「追」。对产品学习鼠（第 9 代）同样：进化猫 33.7%、共进化猫 33.7%；对 cma40 学习鼠 39.0% / 38.3%。

D. 搜索单独拿出来试（`patrol_v2.py`，300 局，对脚本鼠 / 对 cma40 学习鼠）

| 计划 | 脚本鼠 | 学习鼠 | 从未看见（脚本 / 学习） | 碰撞（脚本 / 学习） |
| --- | --- | --- | --- | --- |
| 产品：自转一圈 → 等舵 0.4 | 74.3% | 38.3% | 0.15 / 0.55 | 1.0 / 0.5 |
| goto (0,−5) → 自转 → goto (−5,−5) → 等舵（两角） | 43.3% | 52.7% | 0.43 / 0.11 | 31 / 46 |
| goto (−5,−5) → 自转 → goto (5,−5) → 等舵 | 31.3% | 49.7% | 0.55 / 0.46 | 49 / 46 |
| 自转 → goto (5,−5) → 等舵 | 60.7% | 43.3% | 0.34 / 0.28 | 16 / 26 |
| 自转 → goto (0.2,−5) → 自转 → 等舵（走廊） | 61.0% | 53–58% | 0.28 / 0.07–0.10 | 6 / 13–24 |
| **自转 → 等舵 3 s → goto (0,−5) → 等舵** | **80.0%**（1000 局 74.8% vs 产品 71.4%） | **45.3%** | 0.10 / 0.02 | 1.2 / 0.7 |

解读：
- 下半场扫一遍能把对学习鼠的「从未看见」压到 2–11%、胜率 +7–20 pp，但无条件离开场心的几个计划对脚本鼠损失 13–43 pp——脚本鼠多半在场心附近晃，猫一离开场心就漏掉上半场。
- 条件式（先在场心转 6.5 s 再下去）在默认随机速度下对脚本鼠 +3.4（1000 局）～+5.7（300 局）pp，合并 1300 局 76.0% vs 72.1%，p≈0.02；对学习鼠 +7 pp。**但按速度档各 300 局**：1.8/0.5 +2.7、1.8/0.7 +2.3、**1.6/0.6 −1.7（从未看见 0.12 → 0.28）**、1.4/0.7 −0.6。
- 脆弱性：等舵 2.5 s → 73.7%（碰撞 18），3.5 s → 77.3%；goto 的避障换成加强版后反而 73.0%（碰撞 5.5）。80% 靠的是「等舵 3 s 结束时猫恰好站在通往 (0,−5) 的净空线上」，是按时长调出来的相位，不是稳健导航（等舵圈的半径随速度变，相位就变）。**不进产品。**

E. 两个对症实验，都是负结果

- 追击段「卡住就侧转」（看见鼠且速度 < 0.25 m/s 持续 6–10 步 → 朝净空大侧满舵 10–16 步，`unstick_exp.py`）：脚本鼠 74.3–74.7%（对照 75.0），学习鼠 38.3–38.7%（对照 39.0）。产品的卡住本来就少（3/300），对学习鼠的失败也主要是没看见，不是卡住。
- 只训猫、对手换学习鼠（`evolve --mouse-genome artifacts/coevolution_catmodel_v2/mouse_best_genome.npz`，30 代，重评入选第 29 代，`_scratch/cma30_vslearned`）：对脚本鼠 74.7%、对产品学习鼠 34.3%（产品猫 33.7%）、对 cma40 学习鼠 39.0%（产品猫 39.0%）。**线性权重改不了搜索**——看不见鼠时是巡游脚本在管，训练只动追击权重。CMA 的 σ 从 0.10 涨到 0.157（没有一致的梯度方向）。产品 `evolution_catmodel_v2` 仍是第 25 代，不换。

**怎么验证**

```
.venv\Scripts\python.exe -m snake3d.coevolve --generations 4 --workers 12 --population 16 --cma-lambda 12 --episodes-per-match 2 --eval-episodes 4 --save-dir _scratch/coevolve_smoke_cma   # 8.7 秒跑通
.venv\Scripts\python.exe -m snake3d.coevolve --optimizer es --search gene ...   # 旧路径同样跑通
.venv\Scripts\python.exe -m snake3d.coevolve --workers 12                       # 产品：2 分 58 秒 → artifacts/coevolution_catmodel_v2/
.venv\Scripts\python.exe snake3d\eval_pursuit.py --games 300 --seed 2000         # 8 行 66 秒，写 catmouse_report.json
.venv\Scripts\python.exe snake3d\eval_generalization.py                         # 22 秒
.venv\Scripts\python.exe -m snake3d.report && .venv\Scripts\python.exe _scratch\check_dashboard.py
.venv\Scripts\python.exe snake3d\selftest.py                                     # 95 ALL PASS
.venv\Scripts\python.exe _scratch\smoke_web.py                                   # 38 PASS
python _scratch/coevolve_cross.py --games 300 --workers 6                         # 3 只猫 × 2 只鼠交叉
python _scratch/never_seen_diag.py --games 300 --genome artifacts/evolution_catmodel_v2/best_genome.npz --mouse-genome _scratch/coevolve_cma40/mouse_best_genome.npz --out _scratch/never_seen_learned_cma40.json
python _scratch/patrol_v2.py --games 300 --plan "spin 6.283; steer 0.4" --plan "spin 6.283; steer 0.4; hold 3.0; goto 0 -5; steer 0.4" [--mouse-genome ...] [--cat-speed 1.6 --mouse-speed 0.6]
python _scratch/unstick_exp.py --games 300 --workers 8 --mouse-genome _scratch/coevolve_cma40/mouse_best_genome.npz --rules "0,0;8,12;6,10;10,16"
.venv\Scripts\python.exe -m snake3d.evolve --workers 12 --mouse-genome artifacts/coevolution_catmodel_v2/mouse_best_genome.npz --save-dir _scratch/cma30_vslearned
```

日志：`logs/coevolve_smoke_cma_1204.log`、`logs/coevolve_smoke_es_1204.log`、`logs/coevolve_cma40_1204.log`、`logs/coevolve_es40_gene_1204.log`、`logs/coevolve_product_1204.log`、`logs/eval_coevolve_300_1204.log`、`logs/eval_generalization_coevolve_1204.log`、`logs/coevolve_cross_1204.log`、`logs/never_seen_learned_cma40_1204.log`、`logs/never_seen_plan_learned_1204.log`、`logs/patrol_v2_{learned1,scripted_lower,cond_*,cond2_*,corridor*,big_default,gen*}_1204.log`、`logs/unstick_exp_1204.log`、`logs/train_vslearned_1204.log`、`logs/eval_vslearned_1204.log`、`logs/selftest_1204_coevolve2.txt`、`logs/smoke_web_1204_coevolve.txt`。数据：`_scratch/coevolve_cross.json`、`_scratch/never_seen_learned_cma40.json`、`_scratch/never_seen_plan_learned.json`、`_scratch/patrol_v2_*.json`、`_scratch/unstick_exp.json`、`_scratch/eval_coevolve_*.json`。

**遗留**

- (a) 对学习鼠 55% 从未看见是「场地半径 > 视距」的几何问题：要么搜索得走出场心（需要稳健的绕障导航——栅格 A* 或视线图 + 路径跟随，纯追踪 + 让路那种 goto 在不同速度下相位就乱），要么规则层面缩场 / 扩视距。
- (b) 条件式下半场扫（对脚本鼠 +3–6 pp、对学习鼠 +7 pp）要等 (a) 的稳健导航才敢进产品；当前产品脚本对脚本鼠仍是最优。
- (c) 看板「对手换成学习型鼠」两行是互搏 / 参考，不是进步指标；学习型鼠只会「跑远角 + 借掩体」这一招，不代表它会绕圈反跑。
- (d) 只训猫的训练对手只能是脚本鼠或一只固定的学习鼠；真正的对手适应只能走共进化。
- (e) git 未提交（与第 41 节同）。
