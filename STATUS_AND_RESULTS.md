# ASRA-MAPPO MARL 执行端状态与复现结果汇总 (`STATUS_AND_RESULTS.md`)

> 协同仓库：`https://github.com/dengzixiang520/asra-mappo-marl-erqu.git`  
> 角色定位：RTX 4060 Laptop 强化学习实验执行端（基线复现与状态盘点阶段）  
> 最后更新：2026-12-21

---

## 1. 硬件与软件环境状态

### 1.1 硬件配置（实测）
| 项目 | 规格 |
| :--- | :--- |
| GPU | `NVIDIA GeForce RTX 4060 Laptop GPU`（显存 `8188 MiB`，盘点时可用 `6146 MiB`，驱动 `576.88`） |
| CPU | `13th Gen Intel(R) Core(TM) i7-13650HX`（14 核 / 20 线程） |
| 内存 | `15.81 GB` RAM |
| 磁盘（初始盘点） | `C:` 剩余 `30.34 GB`；`D:` 剩余 `103.48 GB`（工作区 `D:\erqu`） |
| 操作系统 | Windows + WSL2（已装 `Ubuntu2004` / `Ubuntu2204` / `Ubuntu2404`，当前均已关机释放内存） |

### 1.2 Python 与深度学习环境
* **使用环境**：`uv` 创建的独立 venv —— `d:\erqu\.venv`（**非 Conda**）
  * ⚠️ 注意：系统 `PATH` 默认 `python` (`D:\python`) 指向 **Python 2.7**，运行脚本时请务必显式调用 `d:\erqu\.venv\Scripts\python.exe`。
* **Python 版本**：`3.11.7`（64-bit Windows）
* **PyTorch & CUDA**：`torch==2.6.0+cu124`（CUDA Runtime `12.4`，`torch.cuda.is_available() == True`）
* **核心依赖清单（实测版本）**：

```text
torch==2.6.0+cu124
torchrl==0.7.2
tensordict==0.14.3
numpy==1.26.4
scipy==1.17.1
matplotlib==3.11.2
gymnasium==0.28.1
pettingzoo==1.24.3
sustaingym==0.1.7
pvlib==0.10.5
pygame==2.6.1
scikit-learn==1.9.1
pandas==2.3.3
tqdm==4.70.2
```

* **兼容性提示**：
  * `pvlib` 最新版（`0.16.1`）移除了 `pvlib.iotools.parse_epw`，会导致 `sustaingym==0.1.7` 报错；已固定为 **`pvlib==0.10.5`** 并固定 **`numpy==1.26.4`**。
  * GitHub 拉取/推送需走本机代理 `http://127.0.0.1:7897`；国内安装 Python 包（Windows `uv`）走直连清华/上海交大源更稳定。

---

## 2. 仓库目录说明

```text
.
├── STATUS_AND_RESULTS.md                  # 本汇总文档
├── .gitignore                             # 严格忽略权重、PDF、缓存、大型预存结果
├── verify_theory.py                       # 两篇论文理论算例数值核对与 Fig.1 复现
├── theory_verification/
│   ├── theory_verification.json           # 论文一 Example 1/2 与论文二 Example 4.2/4.6 数值结果
│   └── paper2_fig1_repro.png              # 论文二 Fig.1 (i) 免费午餐凹曲线 & (ii) 叉分岔复现图
├── robust-coMARL/                         # 论文一官方开源仓库源码（已忽略其 295MB results_seeds_*）
├── run_limited_drigm.py                   # 论文一 180 回合三算法并行对比脚本（调用官方 RobustVDN/VDNG）
├── limited_runs/
│   ├── summary.json                       # 180 回合训练曲线与 6 气候评估指标
│   └── limited_drigm_comparison.png       # 180 回合训练与跨气候对比图
├── drigm_fast/
│   ├── run_drigm_fast.py                  # 论文一全量 600 回合批处理 DRQN（9 组算法 + Exp 1-3，已完成 vdn_nr）
│   ├── eval_vdn_nr.py                     # vdn_nr.pt 的 Exp 1-3 评估脚本
│   └── results/vdn_nr_eval.json           # 满 600 回合 vdn_nr 跨气候/季节评估数据
├── overcooked_srpo/
│   ├── overcooked_env.py                  # 自研向量化 5x5 Overcooked 环境（按附录 D.2 & Fig.5）
│   ├── train_srpo.py                      # 自研 IPPO/SRPO 训练与交叉矩阵/tau 消融脚本
│   ├── smoke_test/                        # 2 种子冒烟测试结果与图
│   └── results/
│       ├── summary.json                   # 6+6 种子 12x12 交叉矩阵 + 5 档 tau 消融数据
│       └── overcooked_srpo_results.png    # 对齐论文二 Fig.2 三联图
├── tag_srpo/
│   ├── train_tag_srpo.py                  # PettingZoo simple_tag_v3 的 IPPO/SRPO 双跑者交叉脚本
│   └── results/
│       ├── summary.json                   # 5+5 种子 Seen/Unseen 双 10x10 交叉矩阵
│       └── tag_srpo_results.png           # 对齐论文二 Fig.3 三联图
└── hanabi_srpo/
    ├── hanabi_jaxmarl.py                  # 参考用 JaxMARL 纯 JAX Hanabi 规则源码
    ├── hanabi_env.py                      # 原生向量化 NumPy 3色3点 Hanabi 环境（~67k steps/s）
    ├── train_hanabi_srpo.py               # 2p/4p Hanabi IPPO/SRPO（4p 策略共享 + 随机对抗席位）
    └── results/
        ├── summary.json                   # 2p & 4p 各 5+5 种子双 10x10 交叉矩阵
        └── hanabi_srpo_results.png        # 对齐论文二 Fig.4/7/8 对比图
```

> 所有模型权重（`*.pt`）、论文 PDF（`*.pdf`）、序列化缓存（`*.pkl`）、日志文件（`*.log`）与 `robust-coMARL/results_seeds_*` 均已通过 `.gitignore` 严格排除，未推送至 GitHub。

---

## 3. 已完成复现清单与核心实验结果

### 3.1 论文一：`2602.11437` — DrIGM (ICLR 2026)
> *Distributionally Robust Cooperative Multi-Agent Reinforcement Learning via Robust Value Factorization*

#### A. 理论算例核对（`verify_theory.py`）
* **Example 2**（最坏情况可分解性）：名义模型 $P_1$ VDN 可加性残差 = **`-0.200`**（不满足 VDN）；最坏情况模型 $P_2$ 残差 = **`0.000`**（满足 VDN）。
* **Example 1**（核对发现原文数字笔误）：朴素单智能体鲁棒 $Q_i^{\text{rob}} = \min_P Q_i^P$ 贪心动作 `(2,1)` 不属于最优集 `{(1,1),(2,2)}`（违反 DrIGM）。同时数值核对发现原文给出的 $Q^{P_2}$ 矩阵中 $(1,2)$ 值为 `0.8` 大于 $(1,1)$ 的 `0.7`，即按原文具体数值，$P_2$ 自身最优动作是 `(1,2)` 而非 `(1,1)`，因此直接代值检查时锚定 `P_worst(s0,(1,1))` 得到 `(1,2)`、`P_worst(s0,(2,2))` 得到 `(2,1)`。

#### B. SustainGym `BuildingEnv`（`OfficeSmall`，6 智能体）—— 180 回合受限对比（`run_limited_drigm.py`）
* **超参 & 种子**：训练于 `Env_1 (Hot_Dry, Tucson)`，`num_episodes=180`（官方 600 的缩减版），`epsilon_decay=36000`，`target_update_freq=7000`，`seed=42`（仓库默认），`eval_episodes=30`；归一化回报公式 $\frac{\text{Return}+9000}{9000}$。
* **训练耗时**：三组并行总训练时间 `2377.4s`（`vdn_nr` `1262.6s`、`vdn_contam` `1262.1s`、`vdn_tv` `2372.9s`）。

| 评估环境 | VDN (Non-robust, $\rho=0.0$) | DrIGM VDN ($\rho$-contam, $\rho=0.008$) | DrIGM VDN (TV, $\rho=0.5$) |
| :--- | :---: | :---: | :---: |
| `Env_1` Tucson (训练域) | `-1.4993 ± 0.0442` | `-1.2082 ± 0.1435` | **`-0.0153 ± 0.0255`** |
| `Env_2` Tampa | `-1.4909 ± 0.0274` | `-1.1826 ± 0.1242` | **`0.0014 ± 0.0260`** |
| `Env_3` Honolulu | `-1.4037 ± 0.0159` | `-1.7360 ± 0.0482` | **`-0.2391 ± 0.0150`** |
| `Env_4` ElPaso | `-1.0511 ± 0.0960` | `-1.4562 ± 0.1290` | **`-0.0159 ± 0.0223`** |
| `Env_5` Seattle | `-0.8997 ± 0.1657` | `-2.3691 ± 0.2572` | **`-0.2754 ± 0.0788`** |
| `Env_6` NewYork | `-1.6732 ± 0.2363` | `-2.7942 ± 0.3186` | **`-0.6109 ± 0.1153`** |

* **结果图**：`limited_runs/limited_drigm_comparison.png` | **数据**：`limited_runs/summary.json`

#### C. SustainGym **满 600 回合**批处理 `vdn_nr` + Exp 1–3（`drigm_fast/`）
* **实现说明**：将 6 个智能体合并为带 6 维 `agent-ID one-hot` 的单网络 `BatchedDRQN`（`hidden_dim=64`, `n_actions=200`, `batch_size=64`, `buffer_capacity=10000`, `gamma=0.997`, `epsilon_decay=120000`, `target_update_freq=25000`, `seed=42`）。GPU 更新提速约 45×，但单组 600 回合端到端仍需 `1998.5s`（约 33 分钟，瓶颈在单步环境交互与贪心动作推理）。
* **收敛曲线**：`ep 200: -7024.2` → `ep 400: -1632.6` → **`ep 600: -825.1`**（归一化 `0.908`）。
* **Exp 1–3 评估（15 回合/项，数据见 `drigm_fast/results/vdn_nr_eval.json`）**：

| 实验项 | 环境 / 天数范围 | 原始回报 (Mean ± SE) | 归一化回报 (Mean ± SE) |
| :--- | :--- | :---: | :---: |
| Exp 1 (气候偏移) | `Env_1` Tucson (d0–200) | `-1230.3 ± 19.6` | **`0.863 ± 0.002`** |
| Exp 1 | `Env_2` Tampa (d0–200) | `-1235.3 ± 40.9` | **`0.863 ± 0.005`** |
| Exp 1 | `Env_3` Honolulu (d0–200) | `-1268.9 ± 71.2` | **`0.859 ± 0.008`** |
| Exp 1 | `Env_4` ElPaso (d0–200) | `-1614.7 ± 80.7` | **`0.821 ± 0.009`** |
| Exp 1 | `Env_5` Seattle (d0–200) | `-2080.1 ± 280.8` | **`0.769 ± 0.031`** |
| Exp 1 | `Env_6` NewYork (d0–200) | `-3454.0 ± 415.2` | **`0.616 ± 0.046`** |
| Exp 2 (季节偏移) | `Env_1` Tucson (d260–364) | `-1594.3 ± 132.7` | **`0.823 ± 0.015`** |
| Exp 2 (论文区间) | `Env_1` Tucson (d400–600) | `-1473.0 ± 0.0` | **`0.836 ± 0.000`** |
| Exp 3 (双重偏移) | `Env_6` NewYork (d260–364) | `-1772.3 ± 176.1` | **`0.803 ± 0.020`** |
| Exp 3 (论文区间) | `Env_6` NewYork (d400–600) | `-4258.0 ± 0.0` | **`0.527 ± 0.000`** |

* **尚未运行部分**：
  * `drigm_fast/run_drigm_fast.py` 中其余 8 组满 600 回合配置（`QMIX` / `QTRAN` / 鲁棒 `VDN`）因单组 ~33 min（串行共 ~4h），目前暂未跑完，脚本已就绪。
  * **SMAC `3s_vs_5z`**：官方 `crqu/robust-coMARL` 仓库不包含该部分代码，且需 WSL2 安装 20–30 GB Linux 版 SC2.4.10.3 + 单组 6–10h，本机未执行。

---

### 3.2 论文二：`2602.21515v2` — SRPO (NeurIPS 2026 Oral)
> *Training Generalizable Collaborative Agents via Strategic Risk Aversion*（无官方代码，全部自研实现）

#### A. 理论图复现（`verify_theory.py` → `theory_verification/paper2_fig1_repro.png`）
* **Example 4.2**（连续二次聚合博弈，$\epsilon=1$）：均衡效用由 $\tau=0$ 的 **`-0.8611`** 先升至峰值 **`-0.8500`**（$\tau \approx 0.503$），再因过度保守快速下降，验证“免费午餐”定理 4.1。
* **Example 4.6**（有限对称协作博弈，$\epsilon=0.2, c=0.4$）：在 $\tau=0$ 存在强不对称搭便车均衡（合作概率 `0.883` / `0.195`，`δ=0.275`），在 **$\tau \approx 0.83$** 处发生叉分岔（pitchfork bifurcation）彻底合并为唯一对称均衡（$\delta=0$）。

#### B. Overcooked 5×5 Gridworld（`overcooked_srpo/`）
* **环境与超参**：自建向量化 5×5 网格（中央锅 `(2,2)`、洋葱源 `(3,1)/(4,3)`、左上对称随机出生、移动 `-0.2`、碰撞 `-2.0`、捡/送 `+1/+10`、刷新概率 `0.2`、54 维 egocentric one-hot 观测）；`num_envs=64`, `rollout_len=128`, `hidden_dim=128`, `lr=3e-4`, `eps=0.1`, `tau=10.0`, `total_steps=393,216`/组（6 种子 IPPO `seed=100..105` + 6 种子 SRPO `seed=200..205`；消融 5 档 $\tau \times 2$ 种子），总耗时 `21m52s`。
* **主实验（`12×12` 交叉矩阵，25 回合/格）**：

| 算法 | TP (Mean ± Std) | CP (Mean ± Std) | 下降幅度 | `FR_delta` | 单组均值耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| IPPO ($\tau=0, \epsilon=0.1$) | `140.4 ± 8.9` | `109.5 ± 30.7` | **`-22.0%`** | `0.68` | `48.2s` |
| SRPO ($\tau=10.0, \epsilon=0.1$) | **`197.5 ± 12.1`** | **`189.6 ± 11.5`** | **`-4.0%`** | **`0.56`** | `61.2s` |

* **$\tau$ 消融（5 档 $\tau$，每档 2 种子）**：
  * `tau=0.0`: `TeamR=155.0`, `Deliv=19.00`, `FR_delta=0.23`
  * `tau=0.1`: `TeamR=172.7`, `Deliv=20.68`, `FR_delta=0.41`
  * `tau=1.0`: `TeamR=142.0`, `Deliv=18.63`, `FR_delta=0.47`
  * **`tau=10.0`**: **`TeamR=185.6`**, **`Deliv=23.75`**, `FR_delta=0.40`
  * `tau=100.0`: `TeamR=158.4`, `Deliv=22.57`, `FR_delta=0.69`（碰撞激增导致净回报回落）
* **结果图**：`overcooked_srpo/results/overcooked_srpo_results.png` | **数据**：`overcooked_srpo/results/summary.json`

#### C. Tag — PettingZoo `simple_tag_v3`（`tag_srpo/`）
* **环境与超参**：1 逃跑者 + 2 追捕者 + 2 静态障碍，离散动作，`max_cycles=100`，奖励缩放 `0.1`；先对抗训练 `runner_seen`（`seed=10`）与 `runner_unseen`（`seed=99`）各 `200,000` 步，再固定 `runner_seen` 训练 5 种子 IPPO（`seed=100..104`）+ 5 种子 SRPO（`seed=200..204`，`tau=10.0, eps=0.01`）各 **`320,000` 步**（仅为论文 `3e7` 步的 ~1%），总耗时 `48m27s`。
* **双 `10×10` 交叉矩阵（30 回合/格）**：

| 评估对象 | 算法 | TP (Mean ± Std) | CP (Mean ± Std) | 变化幅度 |
| :--- | :--- | :---: | :---: | :---: |
| Seen Runner | IPPO ($\epsilon=0.01$) | `11.53 ± 0.67` | `10.92 ± 1.45` | `-5.3%` |
| Seen Runner | SRPO ($\tau=10, \epsilon=0.01$) | `7.30 ± 0.30` | `6.93 ± 1.05` | `-5.0%` |
| Unseen Runner | IPPO ($\epsilon=0.01$) | `7.31 ± 1.27` | `7.13 ± 1.36` | `-2.5%` |
| Unseen Runner | SRPO ($\tau=10, \epsilon=0.01$) | `3.97 ± 0.66` | `4.16 ± 0.85` | **`+4.9%`** |

* **结果图**：`tag_srpo/results/tag_srpo_results.png` | **数据**：`tag_srpo/results/summary.json`

#### D. Hanabi 3 色 3 点（2 人 & 4 人，`hanabi_srpo/`）
* **环境与超参**：自研原生向量化 NumPy 环境（`[3,2,1]` 共 18 张牌，满分 9，手牌 3，含合法动作掩码与 bomb-out 归零惩罚；实测 2p `67,279 steps/s`、4p `61,675 steps/s`）。`eps=0.001, tau=0.01, lr_actor=7e-4, lr_critic=1e-3`, 2p `hidden=128`, 4p `hidden=256` + 策略共享 + 随机对抗席位；各 5 种子 IPPO（`seed=100..104`）+ 5 种子 SRPO（`seed=200..204`），`999,424` 步/组，总耗时 `21m15s`。
* **双 `10×10` 交叉矩阵（80 局/格）**：

| 模式 | 算法 | TP (Mean ± Std) | CP (Mean ± Std) | 下降幅度 |
| :--- | :--- | :---: | :---: | :---: |
| 2p (`hidden=128`) | IPPO ($\epsilon=0.001$) | `5.00 ± 0.18` | `4.50 ± 0.28` | `-10.0%` |
| 2p (`hidden=128`) | SRPO ($\tau=0.01, \epsilon=0.001$) | `4.21 ± 0.18` | `4.01 ± 0.24` | **`-4.7%`** |
| 4p (`hidden=256`, 共享) | IPPO ($\epsilon=0.001$) | `4.12 ± 0.27` | `3.99 ± 0.29` | `-3.2%` |
| 4p (`hidden=256`, 共享) | SRPO ($\tau=0.01, \epsilon=0.001$) | `3.94 ± 0.11` | `3.89 ± 0.19` | **`-1.3%`** |

* **结果图**：`hanabi_srpo/results/hanabi_srpo_results.png` | **数据**：`hanabi_srpo/results/summary.json`

#### E. 硬件受限未复现部分
* **GSM8K 多 LLM 辩论微调（`verl` + Qwen2.5-0.5B/3B, Qwen3-0.6B/4B）**：8 GB 显存 + 16 GB 系统内存无法承载 Ray + vLLM + Actor/Critic/Ref 全量 PPO。

---

## 4. 关键复现发现与已知问题（供主控机分析参考）

1. **固定风险厌恶参数 $\tau$ 的“保守性权衡”现象非常显著（ASRA 自适应机制的直接动机）**：
   * 在 **Overcooked**（满足近似聚合/强协作结构）上，`tau=10.0` 同时实现域内 `+40.7%` 与交叉 `+73.2%` 大幅提升，但 **`tau=100.0`** 时碰撞激增、净回报明显回落至 `158.4`；
   * 在 **Tag**（`320k` 有限步数，不满足 Theorem 4.1 聚合结构）上，固定 `tau=10.0` 虽显著压低跨种子方差并实现未见逃跑者下 `+4.9%` 无衰减，但域内绝对得分明显低于 IPPO（`7.30` vs `11.53`），存在显著过度保守掉点；
   * 在 **Hanabi**（`1M` 步）上，固定 `tau=0.01` 将 2p/4p 交叉下降均砍半以上（`-10.0% → -4.7%`、`-3.2% → -1.3%`），但也带来了一定的 TP 绝对分数折损（2p `5.00 → 4.21`）。
2. **搭便车 / 脆弱协同现象**：
   * 在我们的对称随机出生 + egocentric 观测 Overcooked 实现中，IPPO 与 SRPO 自身的纯移动代价差（`FR_delta`）均不大（`0.68` vs `0.56`），IPPO 的 `-22.0%` 交叉崩塌（最低 `57.1`）主要来自不同种子学到互不兼容的脆弱协作约定/失配；SRPO 显著拉平了跨伙伴表现（区块 `[168.5, 215.7]`）。
3. **代码与环境细节 / 遗留问题**：
   * `sustaingym/envs/building/env.py:345` 会把 `seed > 365` 截断到年末同一天，因此论文一 Exp 2/3 使用 `Day 400–600` 时所有评估 episode 实际完全相同（SE 为 `0.0`）。
   * 论文一官方 `robust-coMARL/algorithms/vdn_g.py` 第 249 行对偶损失取了平方（`torch.square(tmp2)`），而 `drigm_fast/run_drigm_fast.py` 使用的是论文 Eq. (17) 原始凸对偶损失。
   * 论文一 `robust-coMARL/networks/networks.py` 中 `StateValueNetwork.forward` 仅在传入 `list` 时定义 `hidden_features`（非 `list` 会触发 `UnboundLocalError`），`drigm_fast/run_drigm_fast.py` 已通过 `list(phis.unbind(dim=1))` 规避。
   * `robust-coMARL` 原版 `vdn.py` 未批处理，单组 600 回合约需 25–30 min；`drigm_fast` 批处理 GPU 更新加速明显，但环境交互与单步推理仍使每组 600 回合约耗时 33 min。
   * WSL2 `Ubuntu2404` GPU 直通正常（`6.5 GB` 可用），但 NAT 下访问 `mirrors.aliyun.com` 超时且 TUNA 返回 403，后续若需 Linux 专属依赖需先处理代理镜像转发。

---

## 5. 常用启动命令速查

所有命令均在仓库根目录 `D:\erqu` 下执行：

```powershell
# 1. 理论验证与 Fig.1 复现
d:\erqu\.venv\Scripts\python.exe verify_theory.py

# 2. 论文一：180 回合三算法对比
d:\erqu\.venv\Scripts\python.exe run_limited_drigm.py

# 3. 论文一：满 600 回合批处理（全 9 组约 4h）
d:\erqu\.venv\Scripts\python.exe drigm_fast\run_drigm_fast.py --episodes 600 --eval-episodes 30

# 4. 论文二：Overcooked 5x5（12x12 交叉 + 5 档 tau 消融，约 22 min）
d:\erqu\.venv\Scripts\python.exe overcooked_srpo\train_srpo.py --total-steps 400000 --num-seeds 6 --ablation-seeds 2 --tau 10.0 --ent-coef 0.1 --out-dir overcooked_srpo\results

# 5. 论文二：Tag simple_tag_v3（双 10x10 交叉，约 48 min）
d:\erqu\.venv\Scripts\python.exe tag_srpo\train_tag_srpo.py --runner-steps 200000 --total-steps 320000 --num-seeds 5 --tau 10.0 --ent-coef 0.01 --out-dir tag_srpo\results

# 6. 论文二：Hanabi 3c/3r（2p & 4p 双 10x10 交叉，约 21 min）
d:\erqu\.venv\Scripts\python.exe hanabi_srpo\train_hanabi_srpo.py --num-seeds 5 --total-steps 1000000 --tau 0.01 --ent-coef 0.001 --out-dir hanabi_srpo\results
```

---

## 6. 下一阶段待命
当前本地执行端环境与基线数据已整理就绪，等待主控电脑拉取分析后下发下一阶段任务（主考场建模、ASRA-MAPPO 算法实现、自适应风险调度与对比/消融实验）。
