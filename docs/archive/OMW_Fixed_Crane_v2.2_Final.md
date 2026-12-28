# OMW 装配式建筑多智能体协同调度：问题重构、核心方案升级与分阶段实验计划（高层固定塔吊版 v2.2 最终定稿）

> **文档定位**：本方案为经多轮代码级审计与边界推演后的**最终定稿版（v2.2 Final）**，面向**高层装配式建筑常驻共享塔吊（Fixed Shared Tower Crane）**场景。在不破坏冻结物理内核 `env/` 与现有动作空间（AA 保持 `Discrete(4)`）的前提下，完成从“单算例黑盒搜索”到“**共享塔吊 S 曲线断供归责博弈 + 分布级泛化 + 毫秒级滚动时间窗规划**”的方法论升级。

---

## 第一部分：核心问题诊断与现实工程/司法依据

### 1.1 前期实验暴露的三大结构性根源
1. **底层账本诱发 Reward Hacking（治 P0-5 & P1-2）**：原引擎默认首车到场后按 $2,800\text{ 元/h}$ 全天候（$24\text{h} \times 42\text{ 天}$）计提塔吊闲置费，导致塔吊费垄断总成本的 **97%**。智能体迅速学会“死憋发车直到被掩码强制触发”（TA 扣车率高达 $0.98 \sim 1.0$），将复杂三方博弈坍缩为无自由度的单调过程，导致 `mappo_wo_pbrs_none` 与 `happo` 工期精确重合在 $944.49667\text{ h}$，且 4 组消融中有 3 组出现“去掉组件反而更好”的倒挂现象。
2. **训练范式退化为单算例背题（治 P0-4 & P1-1）**：仅在固定 `base_26` 上训练与评测，既无法体现深度强化学习的分布泛化价值，又让为变规模设计的 Pointer/Attention 结构在固定槽位上失去用武之地，且多规模外推完工率跌至 $57.7\%$。
3. **对比口径与评测协议不严谨（治 P0-1 ~ P0-3 & P1-3 ~ P1-7）**：在确定性单算例上拿在线 MARL 硬碰离线搜索 GA；扰动场景下 GA 仅做静态重放、缺少限时滚动重搜基线与事后全知上界；各算法评测种子不统一、挑模与终评存在种子泄露，且缺少显著性检验。

### 1.2 高层固定塔吊的现实工程与司法归责假设（论文 Model Assumptions 核心依据）
结合国内建设工程司法裁判规则、《建设工程工程量清单计价规范》（GB50500）及高层装配式施工实务，确立以下两条核心工程假设：
* **假设 1（共享塔吊的优先级与插空分摊）**：高层施工现场的固定塔吊为多工种共享常驻设备（月租属于全项目固定沉没成本），但预制构件（PC）吊装享有最高调度优先级。在无 PC 作业的常规间隔期（如工厂 $72\text{h}$ 养护期或楼层施工间歇），塔吊自动转入钢筋、模板、混凝土等其他工种的插空短时吊运，因此**常规间隔期不向 PC 供应链计提塔吊闲置费**（不额外引入非 PC 抢钩禁吊窗口，保持工地端物理假设聚焦且真实）。
* **假设 2（进度基线 S 曲线断供归责与超期延租）**：依据 GB50500 停滞费口径、工程管理挣值进度基线（Earned Value / S-Curve）与司法减损原则，项目开工前由常规工程排程规则编制一份**审批版初始合同进度基线**（冻结为算例外部输入，所有对比算法共用）。仅当累计吊装进度落后于该基准 S 曲线超过允许缓冲 $\delta_{\text{buf}}$ 且塔吊空闲无 PC 可吊时，才计提**可归因于 PC 断供的机械分摊与专项吊装班组综合窝工费**（$c_{\text{starve}}$）；若延误最终导致总工期超过合同节点 $T_{\text{deadline}}$，则由原有的 $c_{\text{late}}$ 覆盖固定塔吊的增量延租费与合同违约金。

---

## 第二部分：核心方法论升级（三大支柱）

### 支柱一：基于基准进度 S 曲线的断供归责账本重构（零侵入动作空间）
在 `env_wrappers/` 中通过 **Mixin 子类组合**无侵入扩展（**100% 冻结原 `env/` 只读内核**），将原 `from_first_arrival` 全天候计费替换为置换不变的 S 曲线解析分段断供积分：

1. **基准进度 S 曲线生成与缓存（避免 `latest_start` 与单件 ID 锁死陷阱）**：
   * 使用确定性工程启发式 **`Heuristic (EDD/JIT)`**（严禁使用 `Best-Rule` 或 `GA`，避免目标泄露或基线过苛）在无扰动环境下前向仿真 1 次，收集全部 $N$ 块构件的基准吊装开始时间并升序排列，得到长度 $N$ 的冻结进度基线数组：
     $$T_{\text{curve}}[0] \le T_{\text{curve}}[1] \le \dots \le T_{\text{curve}}[N-1]$$
   * **零开销缓存**：固定算例（`base_26`、Val 集、Test 集）与训练集预生成算例池均按 `scenario_name` 预计算 `T_curve` 并缓存至内存/磁盘 JSON，**严禁在每次 `reset()` 时现场重跑前向仿真**。

2. **解析分段断供积分公式（适配任意规模 DAG 与质检报废）**：
   在任意事件跨度 $[t_{\text{now}}, t_{\text{next}}]$ 内，记当前已吊装完工的构件数为 $n_{\text{done}} = \text{count}(\text{status} == 6)$：
   * 若 $n_{\text{done}} \ge N$（全部完工），直接返回 $0.0$（数组越界防护）；
   * 否则，当前触发断供窝工的时间红线为：
     $$T_{\text{trigger}} = T_{\text{curve}}[n_{\text{done}}] + \delta_{\text{buf}}$$
   * 仅当塔吊空闲（$\neg \text{crane\_busy}$）时，结算该跨度内的有效断供窝工时长与费用：
     $$\Delta t_{\text{starve}} = \mathbb{I}(\neg \text{crane\_busy}) \cdot \max\Big(0.0,\; t_{\text{next}} - \max\big(t_{\text{now}},\; T_{\text{trigger}}\big)\Big)$$
     $$\Delta C_{\text{crane\_starve}} = c_{\text{starve}} \cdot \Delta t_{\text{starve}}$$

   **核心机理优势**：
   * **完全置换不变**：同层并行构件无论先吊哪一块，只要按节奏完工 1 块，$n_{\text{done}}$ 加 1，$T_{\text{trigger}}$ 自动推进至下一档，彻底释放换模重排优化空间；
   * **零物理死罚金与基准自洽**：批间 $72\text{h}$ 养护间隔天然编码在相邻 $T_{\text{curve}}$ 差值中，正常养护期自动停表；基准策略自身在 $\delta_{\text{buf}} \ge 0$ 时窝工恒为 0；
   * **质检报废单调自洽**：`n_done` 仅在吊装完工时递增，上游报废回池不会导致 `n_done` 倒退，延迟会精准转化为下游断供窝工。

3. **真实工程费率标定与代码契约对齐**：
   * 标定 $c_{\text{starve}} = \mathbf{350\text{ 元/h}}$（含塔吊小时分摊约 $100\text{ 元/h}$ + 4~6 人 PC 吊装班组等待人工约 $250\text{ 元/h}$），紧凑缓冲 $\delta_{\text{buf}} \in [0, 8]\text{ h}$（默认 $4.0\text{ h}$）；阶段四补跑 $\{200, 350, 600\}\text{ 元/h}$ 敏感性分析。
   * **键名零修改兼容**：引擎内部继续写入 `cost_breakdown["crane_idle"]`（仅在论文与图例中标注为 *Crane Starvation Cost*），确保 `logger.py`、`plotter.py`、`test_reward_conservation.py` 零修改兼容。
   * **可叠加 Mixin 架构**：在 `env_wrappers/starvation_engine.py` 中实现 `StarvationCostMixin` + `StarvationObsMixin`，通过 `make_omw_env(..., crane_billing_mode="s_curve")` 统一组装，无缝叠加于确定性 `DESEngine` 与 `StochasticDESEngine`（质检报废/交通延误/外单）。
   * **极简接口兼容**：动作空间零改动（PA `Discrete(K+1)`、TA `Discrete(3)`、AA `Discrete(4)`，`meta_decoder.py` 保持 $N+8$ 维）；观测通过动态 `obs_spec` 仅补 1 维 `pc_window_slack_norm = clip((T_trigger - t_now) / S_ref, -1.0, 1.0)`。

---

### 支柱二：分布级泛化底座 + 尺度无关表征 + 轻量结构注意力
1. **严格隔离的分布级数据集（Train / Val / Test 三集分离）**：
   * `base_26` 定位为**真实工程案例剖析（Real-world Case Study）**；
   * **训练集（Train Pool）**：基于 `utils/scenario_generator.py` 预生成 **500 个**多样化算例池（$N \in [20, 50]$、DAG 层数/支线/模具紧缺度/交期松紧度变化），缓存各自 `T_curve`，每次 `reset()` 随机抽取算例并叠加独立扰动种子；
   * **验证集（Val Set）**：固定 **20 个**未参与训练的算例，**专门用于挑选 `best_tpc.pt`**（根治挑模与终评同种子泄露）；
   * **测试集（Test Set，严格不可见）**：**30 个**同分布未见算例 + **60 / 100 / 150 块**跨规模外推算例。
2. **观测与奖励尺度无关化（对齐 `Post-Eval Gate`）**：
   * 消除 `C_INV_REF=15`、`REFERENCE_CORE_COST=10000` 等针对 26 块的写死常量，观测比率按当前算例动态容量归一化；
   * 多规模奖励定标直接在 `env_wrappers/` 中按算例规模动态缩放 `reference_core_cost`：
     $$c_{\text{ref}}(N) = 10000.0 \times \frac{N}{26}$$
     并**同步更新 `env_cfg.reference_core_cost` 与 `info["reference_core_cost"]`**，既对齐多规模回报与 PBRS 势能比例，又确保 `alpha=0` 下 `test_reward_conservation.py` 与 `Post-Eval Gate` 100% 精确守恒。
3. **轻量结构注意力（零破坏现有 Buffer）**：
   * 保持标准固定步长折扣 $\gamma = 0.99$（避免与 PBRS 势能差及无折扣 TPC 目标冲突）；
   * 将 PA 候选槽位特征由 4 维扩充至 7 维（补充下游关键路径松弛度、后继节点扇出度、对应模具释放倒计时），在 $K$ 个候选槽位上叠加一层轻量 **Cross-Attention**；
   * 同步核查 `env_wrappers/omw_aec_env.py`（含 `mode_a` 中间插入切片）、`models/twin_q_nets.py` 与 `algo/off_policy_buffer.py` 均从 `obs_spec["pa_slot_dim"]` 动态读取，零硬编码。

---

### 支柱三：推理期“状态驱动的滚动时间窗规划器（RollingTimeWindowPlanner）”
训练期维持离散事件原子动作（保障收敛稳定），推理期叠加数字孪生前瞻规划层：
* **无副作用环境快照接口**：为引擎补齐 `save_state() / clone_from_snapshot(seed)`，确保推演副本独立 RNG 隔离且不污染 `wait_locked` / `acc_cost`；
* **毫秒级工程输出**：任意时刻输入现场状态快照 $S_{\text{now}}$（台位、模具、在途车、压车、堆场、突发报废/延误），毫秒级运行确定性单轨 + $N=50$ 蒙特卡洛影子推演，自动聚合输出**《下一轮三方协同执行时间窗与塔吊 PC 专项吊装班组预约计划表》**（含 **P50 期望窗** 与 **P90 抗风险缓冲窗**），直接指导高层项目部协调 PC 班组与钢筋/模板班组错峰用钩。

---

## 第三部分：审计问题（P0 / P1 / P2）逐项闭环对照表

| 问题编号 | 原有问题摘要 | v2.2 最终闭环处理方案 |
| :--- | :--- | :--- |
| **P0-1** | 确定性场景 GA 定位错配 | 确定性场景下将离线 GA/ALNS 明确定位为**“离线参照上界（Offline Upper Bound）”**，报告 MARL 的 Optimality Gap (%) 与 3~4 个数量级的在线速度优势。 |
| **P0-2** | 扰动场景 GA 仅静态重放，不公平 | 补齐公平对比矩阵：① 静态重放 GA；② **限时滚动重搜 Rolling GA/ALNS**（确定性未来假设、单次重调度限时 $\le 5\text{s}$）；③ **事后全知 Oracle**（`base_26` 100 局 CRN 并行求解，用于核算 Regret）。 |
| **P0-3** | 扰动评测协议与种子不统一 | 统一 CRN 评测：**`base_26` 案例跑满 5 种子 × 100 局 CRN**（全套基线含 Rolling GA 与 Oracle）；**30 个未见算例跑 5 种子 × 10 局 CRN（共 300 局）**；两层聚合（Mean±Std + CVaR95）+ 配对 Wilcoxon 符号秩检验（$p<0.05$）。 |
| **P0-4** | 仅训 `base_26`，泛化缺失 | 转向 500 算例预生成池（$N \in [20, 50]$）分布级训练，在 30 局同分布未见算例 + 60/100/150 块外推算例上做零样本泛化评测。 |
| **P0-5** | 吊机空闲费占 97% | 采用 **高层固定共享塔吊 S 曲线断供归责计费（$c_{\text{starve}}=350\text{ 元/h}, \delta_{\text{buf}}=4\text{h}$）**，确定性下窝工 `< 50%`、强扰动下 `20%~45%`，并补做 $\{200, 350, 600\}\text{ 元/h}$ 费率敏感性分析。 |
| **P1-1** | 消融结果自相矛盾 | 在“**新 S 曲线断供账本 + 分布级多算例 + 强随机扰动**”主场上重做 4 组消融（Full vs. w/o Attention/Pointer vs. w/o PopArt vs. w/o PBRS Annealing vs. Mode A）。 |
| **P1-2** | TA 扣车率 0.98~1.0，算法行为趋同 | 阶段一通过 S 曲线新账本打破憋车套利，并核查 `mappo` 与 `happo` 种子/日志隔离，确认策略真实分化。 |
| **P1-3 ~ P1-7** | 预算不足、选模泄露、缺算法、风控更差、按时率低 | ① 足额分配分布级训练预算；② 严守 Train/Val/Test 隔离选模；③ 跨流派主表聚焦高价值代表（`Best-Rule / Static GA / Rolling GA(限时) / IPPO / MAPPO / HAPPO / MASAC / QMIX`）；④ 先稳固基础分布级 MARL，再增量叠加 GRU 与平滑 CVaR-Lagrangian。 |
| **P2** | 缺关键图表与可复现性漏洞 | 补齐方案总表、MARL vs. Rolling GA 同扰动配对差值图、在线耗时-成本帕累托图与时间窗甘特图；日志强制记录 `git commit hash`，主表写入改为按 `(algo, scenario, perturbation, seed)` 幂等覆盖去重。 |

---

## 第四部分：分阶段实施路线与硬性 Go/No-Go 门禁

全流程划分为 **4 个严格串联的阶段**，严守 `env/` 只读冻结红线；**前一阶段门禁未全部通过前，严禁开启下一阶段代码。**

### 阶段一：底层止血与 S 曲线断供归责账本验证（预计 2~3 天）
* **核心任务**：
  1. 在 `env_wrappers/starvation_engine.py` 中实现 `StarvationCostMixin` + `StarvationObsMixin` 与 `Heuristic (EDD/JIT)` 基准 S 曲线预计算/缓存器；在 `make_omw_env(..., crane_billing_mode="s_curve")` 统一组装（零改动 `env/` 与动作空间，沿用 `crane_idle` 键名，动态 `obs_spec` 补入 `pc_window_slack_norm`）。
  2. 补齐 `n_done >= N` 越界防护、基准策略零窝工校验及 5 大守恒/账本守恒单测。
  3. 在 `base_26`（确定性 + 强扰动）上快速跑通 `Heuristic`、`Static GA`、基础 `MAPPO` 与 `HAPPO`。
* **Go/No-Go 门禁**：
  * 5 大物理守恒断言、基准零窝工与 `alpha=0` 账本守恒单测 100% 通过；
  * 确定性下塔吊窝工不再垄断（**`< 50%`**，优解可低至 `0%~15%`），强扰动下稳定落入 **`20%~45%`**，运输/滞期/换模/堆场/窝工呈现真实权衡；
  * TA 扣车率彻底解除 $0.98 \sim 1.0$ 锁死，完工率均为 $100\%$；
  * `MAPPO`、`HAPPO` 与 `Heuristic` 行为及工期出现真实分化。

### 阶段二：分布级泛化底座与结构注意力升级（预计 7~10 天）
* **核心任务**：
  1. 完善 `utils/scenario_generator.py`，生成并冻结 **Train Pool（500 局，缓存 `T_curve`）**、**Val（20 局）** 与 **Test（30 局同分布 + 60/100/150 块外推）**；落地尺度无关观测归一化与 `c_ref(N)` 动态定标（同步对齐 `Post-Eval Gate`）。
  2. 扩展 PA 槽位特征（4→7 维），升级 `models/pa_network.py` 为轻量槽位 Cross-Attention，同步检查 `omw_aec_env.py` / `twin_q_nets.py` / `off_policy_buffer.py` 动态读取 `pa_slot_dim`。
  3. 仅用基础 **分布级 `MAPPO` / `HAPPO`**（暂不叠 GRU/CVaR），在 500 算例池 + 强扰动分布上训练，Val 集选模、Test 集验证。
* **Go/No-Go 门禁**：
  * 30 局同分布未见算例与 60/100 块外推算例完工率达标（目标 $\ge 95\%$）；
  * 强扰动未见算例上，分布级主模型稳定击败 `Best-Rule` 与 `Static GA`；
  * 消融对照（vs. 无结构注意力普通 MLP）呈现清晰、统计显著的正向收益。

### 阶段三：公平强基线、滚动时间窗规划器与风控增强（预计 10~14 天）
* **核心任务**：
  1. 实现无副作用 `save_state() / clone_from_snapshot(seed)` 接口。
  2. 实现 **限时滚动重搜 `Rolling GA / ALNS`**（单次触发限时 $\le 5\text{s}$）及 `base_26` **事后全知 Oracle**（多进程并行 + 单局限时）。
  3. 实现推理期 **`planner/rolling_window_planner.py`**，打通“输入现场快照 $S_{\text{now}}$ $\to$ 毫秒级输出 P50/P90 三方执行与塔吊 PC 专项吊装时间窗”闭环演示。
  4. 在阶段二稳固底座上增量叠加 **轻量 GRU 记忆层 + 平滑滑窗 CVaR + 拉格朗日工期约束**，验证尾部风险（CVaR95）与按时履约率提升。
* **Go/No-Go 门禁**：
  * 强扰动场景下，主方法成本持平或优于限时 `Rolling GA`，且单次重规划耗时快 **3~4 个数量级（$<50\text{ ms}$ vs. $5\text{ s}$）**；
  * 滚动时间窗规划器在突发质检报废/堵车注入测试中稳定输出无冲突、可执行的 P50/P90 预约计划。

### 阶段四：全量论文级评测、显著性检验与图表封版（预计 7~10 天）
* **核心任务**：
  1. 在远端 `mmarl` 按 **`base_26`（5 种子 × 100 局 CRN）+ 30 未见算例（5 种子 × 10 局 CRN）** 跑完主对比矩阵（`Best-Rule / Static GA / Rolling GA(限时) / Oracle / IPPO / MAPPO / HAPPO / MASAC / QMIX` + 风控完全体）及 4 组正式消融。
  2. 补跑 **塔吊窝工费率敏感性分析**（$c_{\text{starve}} \in \{200, 350, 600\}\text{ 元/h}$）。
  3. 修复日志幂等去重与 `git commit hash` 自动记录，生成全套论文级独立高清图（方案总表、配对差值图、耗时-成本帕累托图、多规模泛化图、CVaR 尾部风险图、动态时间窗重排甘特图）并完成 Wilcoxon 检验。
