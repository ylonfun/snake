## 43. 栅格导航 + 可配置搜索计划、军备竞赛镜像现象、等舵随速度缩放（2026-12-04 04:10）

接第 42 节遗留 (a)(b)：「搜索得走出场心，但需要稳健的绕障导航」。无人值守自主演进：先把导航做出来（栅格 A* + 路径跟随），把巡游改写成可配置的「搜索计划」引擎，再用它做三类实验（计划对比、按速度档、共进化军备竞赛），顺手抓出一个与导航无关但更值钱的问题（固定等舵在低速度档撞圆柱）。

**改了什么**

1. **新建 `snake3d/nav.py`**（「非有必要勿增实体」：只放导航，不放策略）
   - `NavMap(shapes, half_size, cell=0.25, margin=0.45)`：把 `env.obstacles + env.nest_walls` 和场地边界按 margin 膨胀进 64×64 栅格（`from_config` 建图 0.4 s）。`astar(start, goal)` 八连通、禁对角穿角、贪心视线平滑（≤ 9 ms）；`segment_free / is_free / nearest_free`。
   - `PathFollower(nav, arrive_radius=0.35)`：`plan(x, y) → step(x, y, yaw)` 出（转向，速度，到达）；朝向误差 > 0.6 rad 原地对准，否则带速；卡住计数 `stall_steps`。
   - 实测：场心到 (0,−5) 直线 2 个路点；竖墙后的口袋路径从墙端 (−2,−7) 以下绕出去；栅栏猫门宽 0.8 m < 2×膨胀 0.9 m，栅格里不可过（从栅栏右端 x > 2 绕）。膨胀 0.6 / 0.75 与 0.45 结果无差别——碰撞不来自导航。
2. **`snake3d/evolve.py`：巡游 → 搜索计划引擎**
   - 语法 `parse_search_plan(text)`：`spin θ`（原地对准累计转角）/ `nav x y`（A* + 跟随，0.5 m 内算到）/ `steer c` 或 `steer auto`（等舵全速，前方净空 < 1.2 m 让路）/ `hold T`；分号分隔；指令不认识或参数个数不对直接 `ValueError`。
   - `SearchPlan(text, config)`：段序号、追丢回到搜索时 nav 从当前位置重算、卡住 25 步重规划、nav 段前方 < 0.9 m 让路。`CatPolicy(w, b, config, patrol, plan)`：`act` 不可见时走 `search.act`，可见时交给基因；旧 `_patrol_action / _turn_acc / _prev_yaw` 删除。**默认计划与旧巡游逐步动作完全一致（12/12 局逐帧比对）**，正式评测数字不变。
   - 计划随基因走：npz 新字段 `search_plan`（空串 = 默认，旧 npz 没有该字段也按默认）、`genome_search_plan(path)`、`load_genome_policy` 装配；`_run_episode / _initialize_worker / _evaluate_genome / _collect_replay` 全链路传 `plan`；CLI `--search-plan`；metrics `search.plan`。
   - **`steer auto`**（本节最后一项改动）：`DEFAULT_SEARCH_PLAN` 从 `"spin 6.283; steer 0.4"` 改为 `"spin 6.283; steer auto"`。原因见下面 C.2：固定等舵的角速度恒 0.72 rad/s，半径 = 速度 / 角速度，速度档 1.4 m/s 时半径从 2.5 m 缩到 1.9 m，正好贴着场心圆柱 (−1.2, 1.1) r 0.45 转，300 局碰撞 22.5 次/局。auto = 0.4 × 实际速度 / 1.8，限幅 [0.2, 0.6]（`STEER_MIN, STEER_MAX`），半径在所有速度档都是 2.5 m。`SearchPlan._cruise()` 是唯一出口（hold 中和序列走完后都走它）。
3. **`snake3d/coevolve.py`**：`--cat-plan`（猫的搜索计划，`_COEVOLVE_PLAN` 经 `initargs` 进工作进程），npz 写 `search_plan=args.cat_plan or ""`，rules 记 `cat_search_plan`。
4. **`snake3d/eval_pursuit.py`**：`_genome_act_fn(..., plan=None)`，两处调用点传 `genome_search_plan`；**`snake3d/eval_generalization.py`** 改用 `load_genome_policy`（自动带巡游 + 计划）。
5. **`snake3d/report.py`**：`DEFAULT_SEARCH_PLAN` 字面量同步为 `steer auto`（report 不 import 训练模块）；`search_plan_text(payload)`，非默认计划写进进化 / 共进化图的注释。
6. **`snake3d/selftest.py`**：新增 6 项（默认计划 = 原巡游、坏指令被拒绝、栅格路径绕墙端、路径跟随朝向误差大时原地对准、自转结束后进入 nav 段、`search_plan` 字段读回、auto 等舵在 1.4 档缩到 0.311）→ **101 项 ALL PASS**（`logs/selftest_1204_nav2.txt`）。
7. 诊断脚本（`_scratch/`，不进产品）：`patrol_v2.py` 加 `nav x y` / `steer auto` / `--nav-margin` / `--out`；新建 `never_seen_where.py`（从未看见的局：是否进过 8 m、结束时鼠在哪个象限）；新建 `coevolve_cross.py` 已有，本轮用 `patrol_v2.py --mouse-genome` 做交叉。

**结果（全部 MuJoCo 实跑，300 局/格，种子 2000，「产品」= `evolution_catmodel_v2` 第 25 代）**

A. 导航先把「走得出去」做实了

| 计划（脚本鼠） | 胜率 | 从未看见 | 碰撞 | 重规划 |
| --- | --- | --- | --- | --- |
| 产品：自转 → 等舵 0.4 | 74.3% | 0.15 | 1.0 | — |
| 自转 → nav (0,−5) → 自转 → 等舵 | 63.0% | 0.28 | 2.3 | 0.49 |
| 自转 → nav (0,−5) → nav (−5,−5) → 等舵 | 61.3% | 0.26 | 2.1 | 0.96 |
| 自转 → nav (0,−5) → nav (5,−5) → 等舵 | 61.7% | 0.21 | 1.9 | 0.92 |
| 自转 → nav (0,−5) → 自转 → nav (−5,−5) → 等舵 | 63.0% | 0.24 | 2.4 | 0.83 |
| 自转 → nav (0,−4) → 自转 → 等舵 | 63.3% | 0.24 | 2.8 | 0.49 |

第 42 节 D 里纯追踪 + 让路的 goto 计划碰撞 16–49 次/局、胜率 31–61%，换成 A* 后碰撞 2–3 次/局，但**胜率没有变好**：对脚本鼠 −9～−13 pp（脚本鼠多半在场心附近晃，猫一离开场心就漏掉上半场）。导航解决的是「撞」，不是「找」。

B. 同一批计划对学习鼠（cma40）——结论反过来

| 计划 | 脚本鼠 | 学习鼠 | 从未看见（脚本 / 学习） |
| --- | --- | --- | --- |
| 产品 | 74.3% | 38.3% | 0.15 / 0.55 |
| 自转 → nav (0,−5) → 自转 → 等舵 | **63.0%** | **84.0%** | 0.28 / 0.11 |
| 自转 → nav (0,−5) → 等舵 | — | 76.3% | — / 0.08 |
| 自转 → nav (0,−5) → 自转 → nav (0,0) → 等舵 | — | 83.3% | — / 0.12 |
| 自转 → nav (0,−5) → nav (5,−5) → 等舵 | 61.7% | 76.3% | 0.21 / 0.20 |

对产品学习鼠（第 9 代）：nav 计划 68.0–68.7%（产品 31.0%）。**同一个计划对两种鼠差 21 个百分点、方向相反**——鼠在哪，决定哪个计划好。

C. 两个诊断

1. **从未看见的局猫在哪、鼠在哪**（`never_seen_where.py`，nav 计划对脚本鼠 300 局，从未看见 83 局）：61 局鼠曾进入 8 m 但被掩体挡、22 局始终太远；结束时鼠所在象限：上左 37、上右 23、下左 23、**下右 0**。离开场心去下半场，丢的恰好是栅栏后的上半场和左下口袋。
2. **固定等舵在低速度档撞圆柱**：速度实测——全速 = 速度上限（1.8 / 1.6 / 1.4），等舵 0.4 的角速度恒 0.72 rad/s，半径 = 速度 / 角速度 = **2.49 / 2.21 / 1.93 m**（文档此前写「约 2.2 m」，是 1.6 档的数，勘误为 2.5 m）。按速度档各 300 局（脚本鼠）：

| 档位 | 等舵 0.4 | 碰撞 | **等舵 auto** | 碰撞 |
| --- | --- | --- | --- | --- |
| 1.8 / 0.7 | 74.3% | 1.0 | 75.0% | 1.0 |
| 1.6 / 0.6 | 68.7% | 11.8 | **73.7%** | 1.4 |
| 1.4 / 0.7 | 61.3% | 22.5 | **69.0%** | 1.5 |

nav 计划加 auto 不变（63.0 / 62.7 / 58.3%）。**这是产品此前泛化曲线在低速度档掉分的真正原因**（不是鼠变快），与导航无关；修法 3 行。

D. 军备竞赛：计划互为镜像

用 nav 计划当猫跑共进化 40 代（`coevolve --generations 40 --workers 12 --cat-plan "spin 6.283; nav 0 -5; spin 6.283; steer 0.4" --save-dir _scratch/coevolve_cma40_nav`，入选猫第 36 代 / 鼠第 7 代，猫对脚本鼠训练时 0.60 平线）。追捕开始时鼠的位置：**84% 在上半场，y 中位 +5.92**（cma40 鼠是 −6.1，镜像）。交叉评测（300 局）：

| 猫 | 对 cma40 鼠（跑下半场） | 对 nav 共进化鼠（跑上半场） |
| --- | --- | --- |
| 产品（场心巡游） | 38.3% | **95.0%**（从未看见 0.00） |
| nav 计划（去下半场） | 84.0% | 34.0%（从未看见 0.57） |

**固定计划互为克星**：逃避者会镜像搜索者。按搜索理论这是预期结果——搜寻者对逃避者分布的最优响应是「按对方分布扫」，对方再镜像，均衡是混合策略而不是纯策略。产品默认保持场心巡游（对脚本鼠最优、对镜像鼠 95%），下半场计划作为 `--search-plan` 可选项留给用户。

E. 产品换默认计划 `steer auto` 后的正式数字（全部重跑）

- `eval_pursuit --games 300 --seed 2000`：进化猫·巡游 **75.0%**、共进化猫 **75.0%**、巡游·本能 74.7%、解析追击 62.7%、本能 62.3%、随机 0.7%（与改前完全一致，1.8 档 auto = 0.398 ≈ 0.4）；对学习鼠 16.7% / 33.7%（不变）。
- 泛化（种子 4000，各 60 局，产品口径）：进化猫 63 / 65 / 63 / 60，共进化猫 63 / 65 / 63 / 58，巡游·本能 63 / 63 / 57 / 57。**同一评测加到 300 局/格**（`--out _scratch/catmouse_generalization_300_sterauto.json`）：进化猫 **74 / 74 / 73 / 67**、共进化猫 74 / 74 / 73 / 65、巡游·本能 73 / 73 / 69 / 64、内置本能 54 / 53 / 54 / 51。60 局/格的标准误 ±6 个百分点，看低速度档的趋势要用 300 局那张。
- 看板刷新（27334 字节）、`check_dashboard` ALL OK、网页冒烟 38 PASS；默认计划在看板上不显示为「非默认」（report 的默认字面量已同步）。

**怎么验证**

```
.venv\Scripts\python.exe -m snake3d.selftest                                     # 101 ALL PASS
.venv\Scripts\python.exe -m snake3d.eval_pursuit --games 300 --seed 2000         # 8 行，写 catmouse_report.json
.venv\Scripts\python.exe -m snake3d.eval_generalization                           # 60 局/格 → artifacts/
.venv\Scripts\python.exe -m snake3d.eval_generalization --games 300 --workers 12 --out _scratch/catmouse_generalization_300_sterauto.json
.venv\Scripts\python.exe -m snake3d.report && .venv\Scripts\python.exe _scratch\check_dashboard.py
.venv\Scripts\python.exe _scratch\smoke_web.py
.venv\Scripts\python.exe -m snake3d.evolve --generations 2 --workers 4 --search-plan "spin 6.283; nav 0 -5; spin 6.283; steer auto" --save-dir _scratch/cma2_navplan   # 计划随 npz 存
.venv\Scripts\python.exe -m snake3d.coevolve --generations 2 --workers 4 --population 8 --cma-lambda 8 --episodes-per-match 2 --eval-episodes 4 --cat-plan "spin 6.283; nav 0 -5; spin 6.283; steer 0.4" --save-dir _scratch/coevolve_smoke_nav
python _scratch/patrol_v2.py --games 300 --workers 12 --plan "spin 6.283; steer 0.4" --plan "spin 6.283; steer auto" --plan "spin 6.283; nav 0 -5; spin 6.283; steer auto" [--mouse-genome ...] [--cat-speed 1.4 --mouse-speed 0.7] --out _scratch/x.json
python _scratch/never_seen_where.py --games 300 --workers 12 --plan "spin 6.283; nav 0 -5; spin 6.283; steer 0.4" --out _scratch/never_seen_where_h0_scripted.json
.venv\Scripts\python.exe -m snake3d.coevolve --generations 40 --workers 12 --cat-plan "spin 6.283; nav 0 -5; spin 6.283; steer 0.4" --save-dir _scratch/coevolve_cma40_nav   # 约 6 分钟
```

日志：`logs/selftest_1204_nav.txt`（100 项，引擎等价性）、`logs/selftest_1204_nav2.txt`（101 项，auto）、`logs/eval_nav_engine_1204.log`（引擎等价性 300 局）、`logs/eval_sterauto_1204.log`、`logs/eval_generalization_sterauto_1204.log`、`logs/eval_generalization_300_sterauto_1204.log`、`logs/patrol_v2_nav_*_1204.log`、`logs/patrol_v2_sterauto_*_1204.log`、`logs/never_seen_where_h0_1204.log`、`logs/coevolve_cma40_nav_1204.log`、`logs/report_sterauto_1204.log`、`logs/check_dashboard_sterauto_1204.log`、`logs/smoke_web_sterauto_1204.txt`。数据：`_scratch/patrol_v2_nav_{scripted,cma40,learned}.json`、`_scratch/patrol_v2_nav_tier_*.json`、`_scratch/patrol_v2_nav_margin_{0.6,0.75}.json`、`_scratch/patrol_v2_sterauto_*.json`、`_scratch/patrol_v2_nav_vs_navmouse.json`、`_scratch/never_seen_where_h0_scripted.json`、`_scratch/coevolve_cma40_nav/`、`_scratch/catmouse_generalization_300_sterauto.json`。

**踩过的坑**

- `np.asarray(...) or np.asarray(...)`：数组真值歧义直接 `ValueError`，scratch 与产品各修一次（`_yield` 的返回改成显式 `is None` 判断）。
- PowerShell 路径里的 `\n`（`_scratch\never_seen_where.py`）被当转义吃掉，路径统一用 `/`。
- `eval_pursuit._run_policy` 要的是 `act_fn(obs, env)` 可调用对象，`CatPolicy` 不是 callable，要用 `_genome_act_fn`。
- selftest 里 f-string 的 detail 在 check 表达式之后才求值，会多走一步改变 follower 状态——先存元组再 check。
- `Read` 工具偶发「Invalid Read arguments」，重试或改用 Grep -A；Grep 正则里 `"{count` 触发「repetition quantifier」错误。

**遗留**

- (a) **没有单一稳健的搜索计划**（D 节）：对脚本鼠最优是场心巡游、对学习鼠最优是去下半场，差 21 个百分点且方向相反。要两头兼顾只能：(1) 猫在准备阶段 / 追捕前几秒估计鼠在哪半场（现在观测里没有这个信息，只有 8 m 内视距）；(2) 混合策略（按局随机选计划）——期望值在两条线之间，不是解；(3) 规则层面。留给用户决定方向。
- (b) 60 局/格的泛化表（产品口径）在 1.4 / 0.7 档 60% vs 300 局 67%，差距来自样本量；看板要不要换成 300 局/格（每格 +70 秒）由用户定。
- (c) `PathFollower` 仍是「路点跟随 + 让路」，不是轨迹跟踪；膨胀 0.45 m 是猫头半宽的经验值，没有按猫身（1.1 m 长）做 swept 检查。nav 计划 2–3 次/局的碰撞来自路点贴近掩体的转弯处。
- (d) 共进化 40 代（nav 猫）训练曲线仍是在 0.55–0.85 之间随机游走，没有「猫学会找」的迹象——CMA 只动 22 维追击权重，搜索是脚本。
- (e) git 未提交（与第 41 节同）。
