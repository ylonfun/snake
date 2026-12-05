
## 19. 2026-12-04 更新：共进化训练器升级 + 学习型鼠暴露的「找」问题（取代第 17.6 节遗留 3）

`history/CHANGES.md` 第 42 节。`snake3d.coevolve` 的猫改成 CMA-ES + 巡游（与只训猫一致，`--optimizer es --search gene` 退回旧做法），固定基线每代 40 局（原 10 局，入选基本靠抽签），猫基因带 `search` 字段；鼠仍是精英 + 高斯变异。产品共进化第一次在紧凑猫上跑出（`artifacts/coevolution_catmodel_v2/`，默认 20 代，12 进程 3 分钟）：入选猫第 12 代 / 鼠第 9 代。

300 局（种子 2000）：共进化猫 **75.0%**（赢局 159.2 步，碰撞 0.7）= 进化猫·巡游 75.0%，泛化 63 / 65 / 65 / 60%（进化猫 63 / 65 / 63 / 62%）。猫这边 40 代都在 75% 附近随机游走，没有「训练进步」可言——75% 是巡游脚本 + 本能的水平，权重只负责看见后的追击。

**学习型鼠才是这一节的发现。** 它对内置本能猫存活 83.3%（脚本鼠 37.7%），产品进化猫 / 共进化猫对它都只有 33.7%。它只学了一招：9.6 s 的准备阶段里跑到下半场远角（巢穴 (6,−6) 一侧，离场心 7–9 m；对 cma40 的鼠统计，300 局里 166 局从未被看见 = 55%，其中 102 局整局不在 8 m 视距内）。场心巡游的猫怎么转都够不着它。看见过的局猫 87% 能抓到——瓶颈在「找」不在「追」，这和第 17 节对脚本鼠的诊断一致，只是学习鼠把「找」的问题放大了一倍。

搜索单独试的结论（`_scratch/patrol_v2.py --mouse-genome`，300 局）：

| 计划 | 对脚本鼠 | 对学习鼠 |
| --- | --- | --- |
| 产品：自转一圈 → 等舵 0.4 | 74.3% | 38.3% |
| 两角扫：goto (0,−5) → 自转 → goto (−5,−5) → 等舵 | 43.3% | 52.7% |
| 走廊：自转 → goto (0.2,−5) → 自转 → 等舵 | 61.0% | 53–58% |
| 条件式：自转 → 等舵 3 s → goto (0,−5) → 等舵 | 80.0%（1000 局 74.8% vs 产品 71.4%） | 45.3% |

脚本鼠多半在场心附近晃，猫一离开场心就漏掉上半场，所以无条件下半场扫损失 13–43 个百分点。条件式先在场心转 6.5 s 再下去，对脚本鼠 +3～6 个百分点、对学习鼠 +7 个百分点，但按速度档各 300 局：1.8/0.5 +2.7、1.8/0.7 +2.3、**1.6/0.6 −1.7（从未看见 0.12 → 0.28）**、1.4/0.7 −0.6；而且 80% 靠「等舵 3 s 结束时猫恰好站在通往 (0,−5) 的净空线上」——等舵 2.5 s 变 73.7%，把 goto 的避障加强后变 73.0%。等舵圈半径随速度变，相位就变，这是按时长调出来的，不是导航。**未进产品。**

两个对症实验都是负结果：追击段「卡住就侧转」对脚本鼠 74.3–74.7%、对学习鼠 38.3–38.7%（对照 75.0 / 39.0）；只训猫、对手换学习鼠（`evolve --mouse-genome`，30 代）对学习鼠 34.3%（产品猫 33.7%）——线性权重改不了搜索，看不见鼠时是巡游脚本在管。

**遗留**：(a) 对学习鼠 55% 从未看见是「场地半径 > 视距」的几何问题，要走出场心就得有稳健的绕障导航（栅格 A* / 视线图 + 路径跟随），或者规则层面缩场 / 扩视距；(b) 看板「对手换成学习型鼠」两行是互搏 / 参考，不是进步指标；(c) 学习型鼠只会跑远角 + 借掩体这一招，不代表会绕圈反跑；(d) 自检 95 项（`logs/selftest_1204_coevolve2.txt`）、网页冒烟 38 项。

### 19.1 入口与复现（新增部分）

```bash
python -m snake3d.coevolve                                   # 猫鼠共进化：CMA-ES + 巡游，约 5 分钟
python -m snake3d.coevolve --optimizer es --search gene      # 旧做法（对照）
python -m snake3d.evolve --mouse-genome artifacts/coevolution_catmodel_v2/mouse_best_genome.npz   # 只训猫、对手换学习鼠（负结果可复现）
python _scratch/coevolve_cross.py --games 300                # 猫 × 鼠交叉评测
python _scratch/never_seen_diag.py --games 300 --genome artifacts/evolution_catmodel_v2/best_genome.npz --mouse-genome artifacts/coevolution_catmodel_v2/mouse_best_genome.npz
python _scratch/patrol_v2.py --games 300 --plan "spin 6.283; steer 0.4" --plan "spin 6.283; steer 0.4; hold 3.0; goto 0 -5; steer 0.4" --mouse-genome artifacts/coevolution_catmodel_v2/mouse_best_genome.npz
python -m snake3d.selftest                                  # 95 项
```
