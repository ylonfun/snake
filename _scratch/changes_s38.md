
## 38. 补记 11-25 的外部改动；诊断并修复紧凑猫物理（2026-12-04 01:30，未提交 git）

**补记（2026-11-25 20:02–20:32，由另一工具完成，当时没有写进本文件，也没有更新自检、文档、启动器和看板）**：

- 蛇改猫：`config.body_model` 新增 `"cat"`（紧凑单体，`n_segments=1`，观测 19 维 = 2 × 节数 + 17），`"chain"` 保留为兼容模式；`model.py` 新增猫的胶囊身体；`evolve.py` 默认产物目录改为 `evolution_catmodel_v1`；新增 `artifacts/catmodel_smoke/`；`catmouse_report.json` 被覆盖为 300 局口径：解析追击 22.0%、内置本能 20.3%、进化猫 17.7%、随机 0.7%，**每局碰撞 91–98 次**，赢局均步 141–148 步。来源：`.codeartsdoer/plans/cat-compact-model/`（design.md / task.md / build.sh）。
- 看板 `artifacts/pursuit_dashboard.html` 停在 11-24 的数字（进化猫 52% 等），与 JSON 不同步。

**诊断（紧凑猫为什么掉一半；读完全部产品代码后找到 4 个缺陷）**：

1. **转向执行器增益被降到 2**。对方把猫的转动惯量硬写成 0.05 kg·m²（5 kg、0.94 m 长的胶囊真实值约 0.3），kv = 20 在显式欧拉下 `dt × kv / I = 6.7 > 2` 数值发散（实测 yaw 冲到 30254 rad/s 后 NaN），于是把 kv 降到 2。代价：转向力矩上限 3.6 N·m，而全速顶墙时鼻尖摩擦力矩约 34 N·m，**一贴墙就转不开**——鼻尖顶北墙 4 秒只转 24.8°，触墙 40/40 步（链式对照转 173°）。这是成绩掉一半的主因。
2. **「猫头」原点落到身体中心**。`_head_position()` 返回根节点，紧凑猫的根节点在身体正中，捕获判定 / 视野 / 雷达的原点后退 0.35–0.47 m；自检里「猫被巢穴围墙挡在外面」closest = 1.328 对期望 0.98 ± 0.25；鼻尖碰到鼠（相距 0.22 m）不算抓到。
3. 即使 kv = 2 仍有偶发 bad-QACC（MuJoCo 自动复位）。
4. **`chain` 兼容模式不是旧几何**：`segment_length` 默认被改成 0.70 且两种身体共用，8 × 0.70 = 5.6 m 长链（旧默认 8 × 0.42 m，HEAD 提交确认），旧基因跑在没训练过的身体上。

对照矩阵（`_scratch/diag_cat_fixes.py`，8 变体并行，每格 100 局、种子 2000–2099、速度 1.4–1.8 / 0.5–0.7 随机；解析追击 / 本能）：P0 现状 22% / 21%（碰撞 90）；P1 惯性按几何算 + kv = 20：48% / 51%（碰撞 8.6 / 6.4）；**P4 = P1 + 猫头前移 0.35 m：57% / 54%（碰撞 3.5 / 5.6，赢局 158 步）**；kv = 30 转向过冲（峰值 2.47 rad/s；稳定边界 dt × kv / I ≈ 2，不采用）；摩擦 0.5 完全无效果（MuJoCo 取两几何体摩擦逐分量最大值，墙仍是 1.0）；REF 旧链式几何 49% / 47%（碰撞 17 / 15.5，与 11-24 的 44% / 42% 在抽样误差内）。稳定性推导：I ≈ 0.295 kg·m²，kv = 20 → dt × kv / I = 1.36 稳定，采样后峰值正好 1.80 rad/s。

**改了什么**（全部未提交）：

- `snake3d/config.py`：`segment_length: float | None = None`，`__post_init__` 按身体模型解析（猫 0.70 / 链式 0.42）；新增 `DEFAULT_CAT_SEGMENT_LENGTH`、`DEFAULT_CHAIN_SEGMENT_LENGTH`；新增属性 `head_offset`（猫 = 0.5 × 节长 = 0.35 m，链式 0）。
- `snake3d/model.py`：删除猫的显式 `<inertial>`（惯性交给 MuJoCo 按胶囊几何算）；`body_density = CAT_MASS_KG / _capsule_volume(...)`（= 128.5 → 正好 5 kg），链式仍 50；`STEER_KV = 20` 两种身体共用；注释写明稳定条件与 11-25 事故原因。
- `snake3d/env.py`：新增 `_root_position()`；`_head_position()` = 根节点 + `head_offset` × 朝向；`_randomize_spawn` 改为根节点 = 猫头 − 偏移（检查整条身体）；模块 docstring 补「猫头」定义。
- `snake3d/web_state.py`：快照新增 `"head": [x, y, z]`；`snake3d/web/scene.js`：`_syncFov` 与 `_updateHeadCamera` 优先用 `state.head`。
- `snake3d/evolve.py`：`DEFAULT_RUN_DIR = evolution_catmodel_v2`、`COEVOLUTION_RUN_DIR = coevolution_catmodel_v2`（旧硬编码目录会在默认参数下覆盖 11-24 的共进化产物）；`CHAIN_BODY_REVISION = "chain_r1"`、`CAT_BODY_REVISION = "cat_r2"`、`body_revision(config)`；基因保存 `body_revision`，`load_genome` 在猫配置下要求标签 == `cat_r2`（**v1 基因一律拒绝**；链式基因在 chain 模式仍可加载）；`default_genome_candidates` 不再列 v1。
- `snake3d/coevolve.py`：`--save-dir` 默认改为 `COEVOLUTION_RUN_DIR`；猫基因带 `body_revision`。
- `snake3d/launcher_catmouse.py`：`training_status()` 与 evolve 同源（看 v2 目录）。
- `snake3d/selftest.py`：`place_cat` 按「猫头」放置；观测 19；新增配置检查（紧凑猫默认、chain 回旧几何、显式节长不被覆盖）；新增第六组「紧凑猫动力学」（质量 5 kg、最大主惯量 0.329；猫头偏移 0.350；空地转向峰值 1.80 rad/s；顶墙第 1 秒转 101°；4 秒脱离、触墙 2/40 步、离墙 0.33 m；bad QACC 0 次）；第八组加基因版本标签正反例。
- `_scratch/smoke_web.py`：「猫有 8 节」改为紧凑猫 1 节 + `body_model=cat`，新增 head 距身体中心 0.35 m 检查。

**验证**：

- `python -m snake3d.selftest`：改前 73 项 3 FAIL（`logs/selftest_1203_pre.txt`）→ 84 PASS / 0 FAIL（`logs/selftest_1204_physics.txt`）。
- `_scratch/smoke_web.py` 38 PASS（`logs/smoke_web_1204.txt`）。
- `_scratch/check_genome_compat.py`：链式基因在 chain 模式可加载（观测 2×8+... = 36 维）；v1 紧凑猫基因 REJECT；链式基因喂猫配置 REJECT。
- 正式 300 局（种子 2000，1.8 / 0.7）：解析追击 53.3%、内置本能 53.7%、随机 1.0%——与对照矩阵 P4 一致，比 11-25 的 22% / 20% 高出一倍以上。

**隐患**：

- `artifacts/evolution_catmodel_v1/` 是坏物理下训出来的，保留不删、不再加载；`artifacts/catmouse_report.json` 里的 11-25 数字要等下一次正式评测覆盖（见第 39 节）。
- 转向增益的稳定边界是 dt × kv / I ≈ 2：以后改猫的质量、长度或 dt 都要重算（`selftest` 第六组「空地转向峰值 1.80」是哨兵）。
- `chain` 模式只是「旧几何 + 新代码」，没有重训；旧链式基因在 chain 模式能加载，但 11-24 的评测数字不能直接类比。
