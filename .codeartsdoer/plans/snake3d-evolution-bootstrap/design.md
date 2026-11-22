# 进化引导（Evolution Bootstrap）设计

## 1. Requirements

### R1: 大种群捕食选择
系统应以可继承的基因参数表示蛇的控制策略，通过并行大种群评估和捕食主导的选择形成追食本能。
- When 个体没有捕获，the system shall 仅用少量接近进度分保留多样性，捕获个体必须显著占优。
- The system shall 保留精英并引入变异和随机新血，避免过早收敛。

### R2: 可复现评估与真实指标
系统应让同代个体共享评估种子，并用独立未见种子评估最优个体的成功率。
- When 每代结束，the system shall 记录最优/平均适应度、最优个体成功率和平均捕获数。
- The system shall 不伪造成功率，指标来自实际环境回合。

### R3: 为世界模型产出正样本
系统应在进化结束后用最优基因收集包含捕获事件的轨迹数据集。
- The system shall 保存最优基因、逐代指标和可用于世界模型训练的 NPZ 回放缓冲。

### R4: 可并行、可恢复、与现有环境兼容
系统应复用 `Snake3DEnv` 和 stage 配置，支持 Windows 多进程、固定种子和命令行恢复输出目录。
- The system shall 不修改 PPO、网页或现有奖励语义。

## 2. Technical Design

### 2.1 Architecture and Implementation Boundaries

新增 `snake3d/evolve.py`，不改其他文件。基因为线性策略参数 `W(3×obs_dim)+b(3)`：`raw=W·obs+b`，`turn=tanh(raw[0])`、`speed=sigmoid(raw[1])`、`rest=sigmoid(raw[2])`。选择线性基因是为了种群小、可解释、可序列化；后续作为本能教师，不试图直接初始化 Dreamer 大网络。

适应度每回合为 `20*captures + 0.02*(initial_prey_distance-final_prey_distance) - 0.002*steps`，个体为适应度均值。每代评估种子为 `seed+generation*10000+episode_index`，同代共享；最优个体再用 `seed+900000+generation*100+episode` 的未见种子做成功率评估。

并行使用 `multiprocessing.Pool`（spawn 兼容），worker 初始化一次环境并复用。主进程负责种群、变异和指标。每代保存 `<save-dir>/best_genome.npz`（参数与配置元数据）和 `evolution_metrics.json`。结束后最优基因按 `--collect-episodes` 收集回放，保存 `successful_replay.npz`，字段 `observations/actions/next_observations/rewards/terminateds/truncateds/captures`，全部为一维时间轴拼接的数组，`captures` 为逐步累计值。

### 2.2 Interface Contracts

### C-EVO@1: 进化训练入口
- Provider / Consumers: `snake3d.evolve` / 用户命令行与后续世界模型数据管线; Requirements: R1-R4
- Public surface: `python -m snake3d.evolve` 支持 `--stage`（默认 stage0）、`--population`（默认64）、`--generations`（默认30）、`--elite`（默认8）、`--episodes-per-genome`（默认2）、`--workers`（默认8）、`--max-episode-steps`（默认600）、`--mutation-std`（默认0.15）、`--random-immigrants`（默认8）、`--eval-episodes`（默认5）、`--collect-episodes`（默认20）、`--seed`（默认0）、`--save-dir`（默认 `artifacts/evolution_stage0`）、`--progress-shaping`（默认0.0，仅透传环境，不用于适应度）。
- Outputs: `best_genome.npz` 必含 `weights`、`bias`、`obs_dim`、`n_segments`、`stage`、`generation`、`best_fitness`；`evolution_metrics.json` 为 `{"stage":str,"seed":int,"generations":[{"generation":int,"best_fitness":float,"mean_fitness":float,"eval_success_rate":float,"eval_mean_captures":float}]}`；`successful_replay.npz` 为上述回放字段。
- Failure semantics: population<4、elite<1 或 >=population、workers<1、episodes<1、负数 mutation-std 均由 parser.error 拒绝；评估异常不得写成成功。
- Interaction semantics / status: 同代种子共享、评估种子独立；`elite` 个体原样保留，其余由精英变异和随机新血组成；多进程环境只读配置，无共享写状态；READY。

### C-INSTINCT@1: 可遗传追食本能与方位特征
- Provider / Consumers: `snake3d.evolve` / 后续基因读取与世界模型数据管线; Requirements: R1, R2, R3
- Feature surface: 策略输入不再只用原始 obs，而是 `[obs, bearing_sin, bearing_cos, distance_norm]`。由观测中的蛇头 sin/cos 与苹果相对方位计算目标局部方位：`forward=cos_yaw*dx+sin_yaw*dy`、`lateral=cos_yaw*dy-sin_yaw*dx`、`bearing_sin=lateral/(distance+eps)`、`bearing_cos=forward/(distance+eps)`、`distance_norm=distance/(2*arena)`。
- Instinct surface: 新增 `--instinct-fraction`（默认0.25，范围0～1）。初始种群该比例为追食本能基因的小幅变异，其余随机。本能基准为 weights=0、bias=`[0,2,-4]`，且 turn 输出对 `bearing_sin` 的权重为4，其余权重为0，从而形成转向追食、较高前进速度、低休息概率的可遗传反射。
- Genome compatibility: `best_genome.npz` 增加 `feature_version="bearing_v1"` 与 `feature_dim`；`obs_dim` 仍表示原始环境观测维度，`weights` 第二维必须为 `feature_dim=obs_dim+3`。
- Failure semantics: instinct-fraction 越界由 parser.error 拒绝；不兼容旧纯线性 genome 时不得静默加载。
- Interaction semantics / status: 本能只影响初始种群，不改变后续适应度、选择或环境语义；同种子同配置可复现；READY。

### C-INSTINCT@1: 可遗传追食本能与方位特征
- Provider / Consumers: `snake3d.evolve` / 后续基因读取与世界模型数据管线; Requirements: R1, R2, R3
- Feature surface: 策略输入不再只用原始 obs，而是 `[obs, bearing_sin, bearing_cos, distance_norm]`。由观测中的蛇头 sin/cos 与苹果相对方位计算目标局部方位：`forward=cos_yaw*dx+sin_yaw*dy`、`lateral=cos_yaw*dy-sin_yaw*dx`、`bearing_sin=lateral/(distance+eps)`、`bearing_cos=forward/(distance+eps)`、`distance_norm=distance/(2*arena)`。
- Instinct surface: 新增 `--instinct-fraction`（默认0.25，范围0～1）。初始种群该比例为追食本能基因的小幅变异，其余随机。本能基准为 weights=0、bias=`[0,2,-4]`，且 turn 输出对 `bearing_sin` 的权重为4，其余权重为0，从而形成转向追食、较高前进速度、低休息概率的可遗传反射。
- Genome compatibility: `best_genome.npz` 增加 `feature_version="bearing_v1"` 与 `feature_dim`；`obs_dim` 仍表示原始环境观测维度，`weights` 第二维必须为 `feature_dim=obs_dim+3`。
- Failure semantics: instinct-fraction 越界由 parser.error 拒绝；不兼容旧纯线性 genome 时不得静默加载。
- Interaction semantics / status: 本能只影响初始种群，不改变后续适应度、选择或环境语义；同种子同配置可复现；READY。

### 2.3 Service Interaction Matrix & Open Decisions

| Caller | Callee | Method | Transaction boundary | Lock order | Idempotency / boundary semantics |
| --- | --- | --- | --- | --- | --- |
| evolve worker | env | reset/step | 单个体单回合 | 每 worker 独立 env，无共享锁 | 同基因同种子同结果；回合间 reset |
| 主进程 | workers | Pool.map(genome,seed_set) | 每代同步汇聚 | 无锁 | 同代所有评估完成后才选择 |
| 主进程 | 文件 | best_genome/metrics/replay 写出 | 每代原子替换目标文件 | 单写者 | 重写同名文件覆盖，不追加重复代 |

开放项为后续“回放→世界模型预训练”的数据加载器，不在本实验阻塞范围内。