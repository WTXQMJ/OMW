# PRD: OMW 第一阶段收尾、算例解耦与双元启发式基准定标（Final v1.0）

## 1. 目标与边界锁定 (Goal, Scope & Guardrails)
* **核心目标**：在彻底解耦算例规模（外部 JSON 算例文件驱动，禁止硬编码 $N=26$）的前提下，修复 `omw_env.py` 终局掩码缺口，落地两套共享物理编码的现代元启发式求解器（**Memetic GA** 与 **ALNS**），在统一物理账本下完成自动化闭环验收与出图定标。
* **运行环境**：Python / NumPy / PyTorch；兼容 Windows `spawn` 多进程模式；远端实测环境为 `conda activate mmarl`。
* **严格边界（Forbidden）**：
  * 严禁修改已验收的物理状态转移规则、7 项费用积分公式、Action Mask 核心逻辑与 `utils/plotter.py` 既定绘图样式；
  * 本 PRD 不涉及第二阶段 MARL 算法训练与随机扰动（本阶段评测强制 `alpha=0, soft_mask=False, qc_fail_prob=0, T_transit=0`）；
  * **角色与执行纪律**：严格按 `Checkpoint 01 -> 02 -> 03` 顺序单步推进。每个 Checkpoint 必须执行 **“编写代码 -> 运行自动化校验 -> 读取失败堆栈/诊断日志并修正 -> 重测直至门禁全绿”** 闭环；当前门禁未通过前，禁止进入下一节点。

---

## 2. 算例解耦与统一接口规范 (Inputs & Outputs)

### 2.1 外部 JSON 算例解耦规范
* **存放路径与格式**：统一采用 JSON 格式存放在 `configs/scenarios/` 目录下，字段直接复用现有 `scenario_schema.py`（构件属性列表、模具套数、台位配置、DAG 边、时变堆场表、`T_deadline`、7 项费率）。
* **本阶段必须产出两份标准算例文件**：
  * `configs/scenarios/mini_6.json`（5~6 块构件极小确定性自证算例）；
  * `configs/scenarios/base_26.json`（当前 26 块标准基准算例）。
* **严禁硬编码**：环境、求解器与 `eval_runner.py` 必须通过 `--scenario <path.json>` 动态加载算例并派生 `N`、`max_time = 1.8 * T_deadline`、`max_steps = max(2000, 10 * N)` 及染色体/解结构维度。

### 2.2 统一求解器接口与纯物理解码器
* **共享解表示（选项 A 锁定）**：Memetic GA 与 ALNS 共享同一套长度为 `N + 8`、归一化至 `[0, 1]` 的连续解向量：
  * `g[0:N]`：$N$ 块构件的全局生产优先级（Random-Key，天然兼容多产线/多塔吊事件触发）；
  * `g[N]`：PA 模具等待阈值 `pa_wait_thresh`；
  * `g[N+1:N+5]`：TA 物理决策阈值（急件装载率、凑整装载率、堆场安全余量、急件强制发车松弛度）；
  * `g[N+5:N+8]`：AA 物理决策阈值（直吊偏置、压车卸货时长阈值、待机保护阈值）。
* **纯物理脱钩铁律**：共享解码器 (`agents/meta_decoder.py`) 只能读取 `omw_env.py` 的原始物理状态比例与合法 `mask`，**严禁读取或依赖 RL 归一化观测向量 (`obs_PA/TA/AA`)**；所有分支提供确定性合法动作回退链，确保 0 非法动作。
* **统一返回结构**：`agents/base_metaheuristic.py` 定义基类与 `SolveResult(best_policy, best_tpc, completion_rate, convergence_history, search_time_s, inference_time_s)`。
* **绝对可行性罚项**：确定性黑盒评估 `omw_env.py`，目标为最小化真实 `TPC`；若 `completion_rate < 1.0`，适应度附加不可跨越罚项 `TPC + 1e9`。
* **双停止条件（锁定）**：两套求解器均同时支持 **迭代/代数上限** 与 **单种子时间上限 (`time_limit_s`)**，先到先停并安全返回当前最优解（默认建议：`mini_6` 限 `30s`，`base_26` 限 `180s`，大算例可通过 CLI 覆盖）。

---

## 3. 双现代元启发式求解器规格

### 3.1 现代模因遗传算法 (`agents/memetic_ga.py`)
* **全局进化**：采用精英偏置随机键架构（精英池 Top 20%、随机移民池 Bottom 15%、偏置交叉继承概率 $\rho_e = 0.7$）；第 0 代注入 1 个 `Heuristic (EDD)` 等价热启动个体 + 其余随机个体。
* **局部精修（Memetic）**：每代对 Top-2 精英执行轻量邻域搜索（PA 邻域对调/前移 + 单维阈值微调），按模拟退火准则接收改进解。
* **停滞唤醒与并行**：连续 10 代 `best_tpc` 无改进则临时提升移民比例至 30%；种群评估支持 `ProcessPoolExecutor(max_workers=n_workers)` 并加 Windows `spawn` 保护。

### 3.2 面向多产线/多塔吊扩展的 ALNS (`agents/alns_solver.py`)
* **动态破坏规模**：每次破坏件数 $q \sim \mathcal{U}(\max(2, \lfloor 0.05N \rfloor),\, \min(30, \lfloor 0.25N \rfloor))$。
* **4 个破坏算子 (Destroy)**：
  1. `random_destroy`：随机打乱 $q$ 个构件优先级；
  2. `shaw_related_destroy`：按“同模具族”或“同一 DAG 支线/相近交期”成块抽出 $q$ 个构件；
  3. `changeover_hotspot_destroy`：提取当前解中引发换模的构件段；
  4. `bottleneck_slack_destroy`：提取交期松弛度最差或引发压车/断供的构件段。
* **3 个修复算子 (Repair)**：
  1. `mold_cluster_repair`：按模具族聚拢重新赋予连续优先级（促进多产线批量生产）；
  2. `critical_branch_repair`：按 DAG 下游解锁权重与紧迫度重排（均衡多支线供应）；
  3. `noisy_greedy_repair`：在关键路径排序基础上注入可控随机扰动以防早熟。
* **独立阈值微调与自适应机制**：
  * TA/AA 物理阈值独立于上述 4+3 轮盘赌，以独立概率 $p_{\text{thresh}}=0.25$ 执行单维高斯微调；
  * 采用经典 ALNS 分段得分统计（全局最优 / 优于当前 / SA 接收 / 拒绝）动态更新算子轮盘赌权重，并采用模拟退火（SA）准则接收劣解；支持多初始解/批评估并行（`n_workers`）。

---

## 4. 分阶段检查点与自动化闭环验收 (Checkpoints)

### Checkpoint 01：底层掩码修复、算例解耦与环境硬验收
* **改动文件**：`env/omw_env.py`、`algo/async_buffer.py`、`config/env_config.py`、`configs/scenarios/mini_6.json`、`configs/scenarios/base_26.json`。
* **核心任务**：
  1. `omw_env.py` 终局步（`terminated/truncated`）返回的 `next_mask` 由 `None` 改为对应智能体动作维度的全 1 掩码（PA: `K+1`, TA: `3`, AA: `4`）；核查 `async_buffer.py` 兼容 5 元组解包。
  2. 彻底剥离硬编码的 26 块与 1008h，实现 `--scenario` JSON 加载与动态派生。
* **自动化验收门禁**：
  * 运行 `test_random_mask.py`、`test_heuristic_baseline.py`、`test_reward_conservation.py`，以及加载 `mini_6.json` 与 `base_26.json` 的双算例切换测试。
  * **放行条件**：死锁率 `== 0%`、5 大守恒与三方总账误差 `== 0`、0 次 `NaN/Inf`、终局 `next_mask` 维度与全 1 断言全绿。

### Checkpoint 02：双求解器实现与 `mini_6.json` 极小算例自证
* **改动文件**：`agents/base_metaheuristic.py`、`agents/meta_decoder.py`、`agents/memetic_ga.py`、`agents/alns_solver.py`、`tests/test_metaheuristics_mini.py`。
* **自动化验收门禁**：
  * 在 `configs/scenarios/mini_6.json` 上运行 `tests/test_metaheuristics_mini.py` 分别测试 Memetic GA 与 ALNS。
  * **放行条件**：① 两者 `completion_rate == 1.0`；② 两者 `best_tpc <= Heuristic_tpc`；③ 两者 `convergence_history` 末段 20% 迭代趋稳（波动收敛），且双停止条件（`time_limit_s` 与迭代上限）均验证生效。未达标则自动打印诊断并修正算子/解码边界后重跑。

### Checkpoint 03：`base_26.json` 四级标尺自动门禁与出图验收
* **改动文件**：`eval_runner.py`。
* **核心任务**：
  1. 通过 `--scenario configs/scenarios/base_26.json` 统一运行四级基准：`Random+Mask`（5 seeds）、`Heuristic`、`Memetic GA`（5 进化 seeds）、`ALNS`（5 搜索 seeds）。
  2. 全部结果写入 `results/benchmark_raw.csv` 并自动聚合 `results/benchmark_summary.csv`（含 `scenario_name`、7 项费用、TPC 均值±标准差、工期、完工率、搜索耗时与单局推理耗时）。
  3. 分别为 `Heuristic`、最优 `Memetic GA`、最优 `ALNS` 各导出 1 份 `best_trace.json`（及元启发式 `convergence_curve.csv`）。
* **自动化验收门禁**：
  * `eval_runner.py` 内置硬断言：① `Heuristic`、`Memetic GA`、`ALNS` 的 `completion_rate == 1.0`；② `min(GA_tpc_mean, ALNS_tpc_mean) < Heuristic_tpc_mean < Random_tpc_mean` 且两者均不劣于 `Heuristic`；③ 7 项费用无负值或 `NaN`。
  * 门禁通过后自动触发 `utils/plotter.py`（单跑 + `--compare`），断言 `cost_breakdown_stacked.png`、`multi_seed_boxplot.png`、`pta_synchronized_gantt.png`、`physical_state_trajectory.png` 全部非空生成且零报错。

---

## 5. 交付汇报格式
每完成一个 Checkpoint，请仅汇报：① 修改/新增文件清单；② 自动验收命令与关键指标输出（TPC、完工率、耗时、门禁状态）；③ 若遇到门禁失败，简述自动定位的根因与修复措施。