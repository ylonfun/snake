
---

## 45. 整个项目提交并推送 GitHub；补齐仓库状态（2026-12-05 23:0x）

**为什么**

用户明确要求「先把目前整个项目上传到 GitHub，然后更新一下这个项目」。这条指令本轮覆盖长期约定「只在出现重大版本突破时才提交并推送 Git，日常改动保留在本地」——不是助手自行判断该不该提交。

**改了什么**

- `git add -A` + 一次提交 `22475ec`：**468 个文件、13.3 MB**，其中 351 项是新增（`_scratch/` 205、`logs/` 118、`artifacts/` 14、`snake3d/` 5、`history/` 4、`.codeartsdoer/` 2 等），34 项是修改（`snake3d/evolve.py`、`selftest.py`、`nav.py`、`report.py`、`coevolve.py`、`eval_pursuit.py`、`eval_generalization.py` 与四份主文档）。
- 推送 `main → origin/main`：`ca0bd5f..22475ec`，本地此前落后的 **14 个提交**（含 `46b2279` 俯视演示入口及更早的 12 个）全部上云。远端 `refs/heads/main = 22475ec0b0abb91a3a0427099984be7b567296da`。
- 提交信息按节列了第 41–44 节的内容，并注明「本次为用户明确要求整个项目上传，与日常约定不同」。

**过程与排障**

- 首次 `git push` 失败：`Invalid username or token. Password authentication is not supported`。本机 `credential.helper=manager`（GCM 2.7.3），但 Windows 凭据管理器、`~/.git-credentials`、GCM store 三处都没有凭据——旧 token 已失效。
- 用 `git credential-manager github login` 重新走浏览器 OAuth，凭据落到 `git:https://github.com` 后推送成功。授权账号为 `ylonfun`。

**验证**

- `git status --porcelain` 干净；`git branch -vv` 显示 `main 22475ec [origin/main]`（无 ahead/behind）。
- `git ls-remote origin main` 与本地 HEAD 一致。
- **selftest 与正式评测本轮未复跑**——改动只有 git 操作与文档，代码路径未动，107 项自检与 300 局 75.0% 的口径保持第 44 节记录。

**隐患**

- `_scratch/`、`logs/`、`artifacts/` 已入库，之后每次提交都会继续带着它们（体积可控：全仓库 67.9 MB，`.git` pack 38 MB，最大单文件 `movie/bgm.mp3` 13.85 MB，未触及 GitHub 100 MB 单文件限制，也没启用 LFS）。
- `.codeartsdoer/plans/` 是另一个 AI 的计划文件，一并入库了；如果不想让它在版本库里，需要 `git rm -r --cached` 并加进 `.gitignore`（会再产生一次提交）。
- 仓库是公开的，`logs/` 里有本机绝对路径；无凭据、无密钥（提交前扫过 `ghp_/sk-/AKIA` 模式与 `*.env/*.key/*.pem`，均无命中）。

**下一步（未做，等用户定）**

- 是否把 `_scratch/`、`logs/` 从版本库移出（改 `.gitignore` + `--cached` 删除）。
- 仓库描述 / topics / README 首屏是否要按 3D 猫抓老鼠重写（当前根 README 仍以 2D 主线开头）。
- 待拍板的五条（混合策略、`navif` 去留、泛化表 300 局/格、M3 鼠族升正式对手池、M1 升 `body_revision`）不受本次提交影响，仍在 `history/猫抓老鼠-外包任务单.md` 第 5 节。
