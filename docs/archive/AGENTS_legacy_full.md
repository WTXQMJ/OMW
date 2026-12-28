# AGENTS.md

## 1. 项目定位
- 面向装配式/模块化建筑“生产(PA)-运输(TA)-装配(AA)”三级供应链，基于离散事件仿真（DES）与 CTDE 多智能体协同架构，在保留三方商业边界与局部视野隔离下最小化 **7 项真实工程总成本（TPC）** 并控制工期；在同一物理账本下系统对比工程规则网格（36 组穷举定标 `Best-Rule`）、元启发式（`Memetic GA` / `ALNS`）、`IPPO` 及跨流派 MARL（`MAPPO` / `Async-HAPPO` / `Discrete MASAC` / `Discrete MATD3` / `Async-QMIX`）与 4 组核心消融，并在三方质检报废回拨、在途交通波动与随机外单扰动下验证 `26` 及 `~30–180` 块（允许按标准层个位数浮动）多规模自愈能力、尾部风险控制（`CVaR95`）与泛化求解优势。

## 2. 核心目录地图（5 层纯净科研架构）
- **第 1 层：`env/`（100% 零改动只读冻结物理内核，[已实现]）**
  - `state_arrays.py`：SoA 状态数组、DAG 滚动视窗、装车预试算（`discrete_rules` / `knapsack`）、5 大守恒断言。
  - `des_engine.py`：5 元组 FEL 最小堆、动作落地、事件结算、7 项成本账本、终局罚金与 Trace。
  - `action_masker.py`：PA/TA/AA 动作掩码与尾单/最后 1 辆车防死锁规则。
  - `obs_builder.py`：原生 `mode_b` 局部观测与 25/28 维全局 Critic 状态。
  - `omw_env.py`：异步环境 `OMWEnv`（`reset`/`step`），含 Wait 锁定、Auto-skip、PBRS 奖励与终局广播。
- **第 2 层：`env_wrappers/`（通用适配与无侵入扩展层，[规划新增]）**
  - `omw_aec_env.py`：零重依赖 PettingZoo AEC 鸭子协议封装、动态 `obs_spec`、区分 `terminated`（全 1 掩码）与 `truncated`（真实硬掩码）、`mode_a` 中间插入拼接。
  - `joint_cache_wrapper.py`：离策略非活跃两方上步物理事实 `(last_obs, last_action, has_acted)` 只读缓存。
  - `stochastic_engine.py`：子类继承扩展三方独立质检原地回拨、交通时延与随机外单（`det.json` 直接透传原 `OMWEnv`）。
  - `external_lib_adapter.py`：面向外部标准 MARL 库的 Flat-Box 空间桥接器。
- **第 3 层：`config/`（[已实现]）与 `configs/`（[规划新增]）**
  - `config/env_config.py`：物理/费率/归一化/奖励常量、`EnvConfig`、`create_run_dir`、`save_config_snapshot`。
  - `config/scenario_schema.py`：Pydantic 算例模型 `ScenarioConfig` 与 26 块基准构造器（`CP-1A.1` 扩展 JSON 加载与可选 `cost_rates`）。
  - `config/train_config.py`：`TrainConfig` 超参、网络/PopArt 与消融开关。
  - `configs/scenarios/` & `configs/perturbations/`：正交解耦的多规模算例 JSON（`mini_6`, `base_26`, `scale_{N}`）与 6 档随机扰动 JSON。
- **第 4 层：`agents/`、`models/`、`algo/`（一算法一独立文件 + `[FILE_MANIFEST]` 头）**
  - `agents/`：[已实现] `base_policy.py`、`heuristic_agent.py`；[规划新增] `rule_baselines.py`（36 组规则网格预筛）、`base_metaheuristic.py`、`meta_decoder.py`、`memetic_ga.py`、`alns_solver.py`。
  - `models/`：[已实现] `pa_network.py`（PA Pointer Head）、`mlp_actor.py`、`central_critic.py`（含 PopArt）、`__init__.py`；[规划新增] `local_critic.py`、`twin_q_nets.py`、`joint_twin_critic.py`、`qmix_mixer.py`、`recurrent_nets.py`。
  - `algo/`：[已实现] `async_buffer.py`、`mappo_trainer.py`；[规划新增] `registry.py`、`base_trainer.py`、`ippo_trainer.py`、`mappo_unified_trainer.py`、`happo_trainer.py`、`off_policy_buffer.py`、`masac_trainer.py`、`matd3_trainer.py`、`qmix_trainer.py` 及 Phase 3 风控三档 Trainer。
- **第 5 层：`utils/`、`tests/` 与根目录统一入口**
  - `utils/`：[已实现] `dag_utils.py`、`logger.py`、`plot_config.py`、`plotter.py`；[规划新增] `scenario_generator.py`、`runtime_guard.py`。
  - `tests/`：[已实现] `test_random_mask.py`、`test_heuristic_baseline.py`、`test_reward_conservation.py`、`test_mappo_sanity.py`。
  - 入口：[已实现] `train_mappo.py`、`eval_runner.py`；[规划新增] `train_marl.py`、`scripts/run_multiscale_bench.py`。

## 3. 归档、评测落盘、绘图与测试机制
- **结果归档**
  - 单次运行目录：`results/{algo_name}_{YYYYMMDD_HHMMSS}/`，下设 `checkpoints/`（`best_tpc.pt` / `latest.pt` / `best_genome.npy`）、`logs/`（`train_metrics.csv` / `{run_name}_train.jsonl` / `best_trace.json`）、`figures/` 及 `config_snapshot.json`。
  - 主表防污染规范：训练中途定期 `train_eval` 必须设 `write_csv=False`（仅写 `train_metrics.csv`），**仅正式终评 `best_tpc.pt` 或独立 `eval_runner.py` 写入 `results/benchmark_raw.csv`（1 行/seed）**（注：现有 `train_mappo.py` 将在 `CP-1B.1` 收紧该开关）。
  - 聚合与蒙特卡洛分流：`results/benchmark_summary.csv` 当前按 `(algo_name, scenario_name)` 聚合（Phase 3 `CP-3.4` 升级为 `(algo_name, scenario_name, perturbation_name)` 三元组，并将 CRN 单局明细独立分流至 `results/benchmark_mc_raw.csv` 供第 13 号图绘制真实经验 CDF）。
- **绘图调用（13 类主题，分智能体拆分为 15+ 张独立无标题 PNG）**
  - 单次运行：`python -m utils.plotter --run_dir results/<run_dir> --dpi 600`。
  - 横向对比：`python -m utils.plotter --compare --results_dir results --out_dir results/comparison_figures --dpi 600`。
- **现有基线测试命令（仅限同步至远程服务器 `mmarl` 环境执行，本地严禁运行）**
  - `python -m tests.test_random_mask`
  - `python -m tests.test_heuristic_baseline`
  - `python -m tests.test_reward_conservation`
  - `python -m tests.test_mappo_sanity`

## 4. 开发红线（强约束执行协议）
- **单关点名执行（One-CP-Only）**：严格按主计划每次仅执行用户明确点名的**单个 `CP-X.Y`**，完成后按 4 项模板汇报并立即停顿等待确认与 Git Commit；严禁跨关抢跑，严禁在 `Gate-M` 通过前触碰 Phase 2–4 代码。
- **冻结区与文件隔离**：`env/` 为 100% 零改动只读冻结区，所有接口适配、掩码补齐、`mode_a` 拼接与随机扰动物理扩展必须在 `env_wrappers/` 下实现；新增算法必须在 `agents/`、`algo/`、`models/` 下新建独立文件并附 `[FILE_MANIFEST]` 头，严禁破坏已有基线代码。
- **只读与测试数据防污染**：严禁扫描或修改 `results/`、`logs/` 历史实验数据；所有单测与冒烟脚本必须将输出重定向至 `results/_smoke_tmp/` 或临时目录，严禁污染正式 `benchmark_raw.csv` / `benchmark_summary.csv`。
- **本地零运行红线（Pure Coding Only）与依赖纪律**：本地仅负责代码编写与静态审查，**永远严禁在本地环境运行任何单元测试、冒烟脚本、`python` 命令或任何需要运行环境的测试**（所有验证、生成、训练与评测命令仅在汇报中输出，由用户手动同步至远端服务器 `mmarl` 运行）；所有文件读写显式指定 `encoding="utf-8"`，严禁擅自执行 `pip install`（可选库如 `openpyxl` 缺失时优雅降级 CSV）。

## 5. 代码注释规范
- 仅写简短的中文功能性注释（新增算法主文件顶部额外保留标准 `[FILE_MANIFEST]` 块）：
  - 模块顶部 1 句话说明用途。
  - 类/函数 1~2 句说明功能。
  - 核心代码块 1 句说明“做什么”。

## 6. 核心数据流与控制流链路
- **输入配置 → 环境与 Wrapper 组装**
  - `ScenarioConfig`（`configs/scenarios/*.json`，`base_26` 用 `discrete_rules`，通用算例用 `knapsack`）+ `PerturbationConfig`（Phase 3 `configs/perturbations/*.json`）+ `EnvConfig` + `TrainConfig` → 实例化冻结内核 `OMWEnv`（或 `det` 透传的 `StochasticOMWEnv`）→ 外套 `OMWAECEnv`（及离策略 `JointActionCacheWrapper`）。
- **物理步进 → 观测/掩码 → 异步结算**
  - `StateArrays`（SoA 数组、滚动视窗、预装箱）→ `DESEngine`（5 元组 FEL 最小堆、动作落地、事件结算、7 项费用连续积分与终局罚金、Trace）→ `ActionMasker` + `ObsBuilder` → `OMWEnv.step`（Wait 锁定、Auto-skip、三方 `acc_cost` 与 PBRS 奖励、终局三方广播）→ `OMWAECEnv`（补齐终局掩码、可选 `mode_a` 中间插入 `s_global`）。
- **算法训练/求解 → 护栏体检 → 确定性/CRN 评测**
  - 规则/元启发式：`rule_baselines.py`（36 组网格预筛锁定 `Best-Rule`）与 `memetic_ga.py` / `alns_solver.py`（通过 `bind_env` 只读解码 $N+8$ 物理向量）。
  - MARL 训练：`collect_rollout` / 异步采样 → 分轨 GAE（`AsyncMAPPOBuffer`）或离策略物理事实池（`OffPolicyAsyncBuffer`）→ 策略/价值更新（挂接 `Runtime Guard` 数值回滚自愈与 `Degeneracy Monitor` 退化诊断）→ `eval_runner.py`（强制 `alpha=0, soft_mask=False` + `Post-Eval Gate` 账本门禁）。
- **统计落盘 → 出版级独立出图**
  - `BenchmarkLogger` 写训练曲线至 `{run_dir}/logs/train_metrics.csv`，仅在终评写 `results/benchmark_raw.csv`（及 Phase 3 `benchmark_mc_raw.csv`）并重建 `results/benchmark_summary.csv` → `utils/plotter.py` 只读生成 13 类（15+ 张）独立无标题 PNG。

## 7. 高频变更目标联动矩阵
| 变更目标 | 首改文件/位置（严守 `env/` 只读） | 必须联动检查的下游模块 | 验收/回归检查 |
| :--- | :--- | :--- | :--- |
| **问题规模 / 算例与扰动输入定义**（构件数 $N$、工期/费率、JSON/Excel 导入、正交扰动） | `config/scenario_schema.py`、`utils/scenario_generator.py`、`config/perturbation_schema.py`、`env_wrappers/stochastic_engine.py` | 通用算例锁定 `packing_mode="knapsack"`；费率经 `apply_scenario_cost_rates` 注入 `EnvConfig`；任何质检回池必须清除 `wait_locked["PA"]`；`train_mappo.py` / `train_marl.py` / `eval_runner.py`（`--scenario`、`--perturbation`）；`plotter.py`（`_parse_scale_size` 动态提取 `scale_{N}` 真实块数） | `test_random_mask`、`test_aec_wrapper`、`test_stochastic_resilience` |
| **奖励 / 成本 / 终止结算 / 训练护栏**（PBRS 退火、多规模梯度定标、CVaR/拉格朗日、防刷步 Bootstrap） | `config/env_config.py`、`config/train_config.py`、`utils/runtime_guard.py`、`env_wrappers/omw_aec_env.py` | `async_buffer.py` 与 `off_policy_buffer.py`（严格统一 `done_mask = 1.0 - float(terminated)`，保留 `truncated` 步数保险丝的 Critic Bootstrap）；`OMWAECEnv`（`terminated` 全 1 掩码 vs `truncated` 真实硬掩码）；`finetune_mode` 锁死 `alpha=0, soft_mask=False`；`Post-Eval Gate` 断言 7 项费用守恒 | `test_reward_conservation`（`alpha=0` 误差 `< 1e-6`）、`test_mappo_sanity` |
| **观测模式 / 网络结构 / 跨流派新算法**（`mode_a`、在途扩展特征、消融开关、新 MARL/元启发式） | `env_wrappers/omw_aec_env.py`（`obs_spec`）、`models/`（独立新文件）、`algo/` 或 `agents/`（独立新文件 + `[FILE_MANIFEST]`） | `mode_a` 必须在 PA `context` 与 `slots` **中间插入** `s_global`（严禁尾拼）；网络维度一律动态读 `obs_spec`；Phase 3 热启动使用安全列扩展加载器（TA $8\to 11$, AA $8\to 9$, Critic $25\to 29$ / $28\to 32$）；同步注册 `algo/registry.py` 与 `eval_runner.py` | `test_aec_wrapper`、`test_multiscale_zeroshot`（输出隔离至 `results/_smoke_tmp/`） |
| **输出表结构 / 指标字段 / 绘图途径**（新增统计列、三元组聚合、CRN 单局表、图表微调） | `utils/logger.py`（列名常量、`rebuild_benchmark_summary`） | 训练期中间 `train_eval` 强制 `write_csv=False`；Phase 3 种子级写 `benchmark_raw.csv`、单局级写 `benchmark_mc_raw.csv`；`utils/plotter.py`（对应 `plot_*` 读列与 `[SKIP]` 防御，严守零算法耦合、无大标题、分智能体拆图规范） | `python -m utils.plotter --run_dir ...` 与 `--compare` 零 `KeyError` |

## 8. 契约与不变量清单（修改前必须守住）
- **底层环境原生交互契约（`env/omw_env.py`）**
  - `reset(seed, progress) -> (active_agent, obs, mask, info)`（4 元组）；`step(active_agent, action) -> (next_agent, transitions, info)`（3 元组，`TransitionTuple = (reward, next_obs, next_mask, terminated, truncated)`）。
  - `alpha` 与 `soft_mask_on` 仅在 `reset()` 按 `progress` 刷新；`sum(mask) == 1` 由底层 Auto-skip，不返回给策略；终局步向所有曾参与决策方广播闭合轨迹。
- **张量维度与数值契约（基线 vs Wrapper 动态 `obs_spec`）**
  - 动作空间恒定不变：PA `Discrete(K+1)`（默认 6）、TA `Discrete(3)`、AA `Discrete(4)`，Action `0` 统一为 `Wait/Hold/Idle`，任意决策点 `sum(mask) >= 1`，非法动作掩码填 `-1e9`。
  - 原生 `mode_b` 基线观测维度：PA `7 + 4*K`（27 维）、TA `8` 维、AA `8` 维、Critic `s_global` `25` 维（`shared_onehot` 为 `28` 维）。
  - `env_wrappers/` 受控扩展维度（网络严禁写死常数，统一读 `obs_spec`）：① `obs_mode="mode_a"` 中间插入后 PA 为 `(7 + global_dim) + 4*K`（52 维）、TA/AA 为 `8 + global_dim`（33 维）；② Phase 3 开启 `enable_transit_obs_ext=True` 后 TA 为 `11` 维、AA 为 `9` 维、Critic 为 `29` 维（`shared_onehot` 为 `32` 维）。所有观测值域 `[-1.0, 1.0]`，零 `NaN/Inf`，严禁泄露未来随机抽样值。
- **物理、终止与账本不变量**
  - 5 大物理守恒（`StateArrays.check_invariants()`）：构件总数与车厢绑定守恒、车队 `V_total` 守恒、台位 `M` 与模具组锁 DRC 守恒、堆场上限（缩容只出不进）与单调时钟守恒、DAG `in_degree >= 0` 守恒。
  - 终止与 Bootstrap 解耦：完工与 `max_time` 超时失败（含 `trunc_fail_penalty`）均为 `terminated=True, truncated=False`（`bootstrap = 0`）；`max_steps` 步数保险丝（无罚金）为 `terminated=False, truncated=True`（**必须保留 Critic Bootstrap**，`done_mask = 1.0 - float(terminated)`）。
  - 账本与评测公平门禁：`sum(cost_breakdown.values()) + trunc_fail_penalty == total_cost`；`alpha == 0` 时三方累计奖励还原与 `total_cost` 误差 `< 1e-6`；所有正式 Eval 强制锁定 `alpha=0, soft_mask=False` 与确定性动作选择。
- **策略、日志与绘图解耦契约**
  - 所有策略兼容 `BasePolicy.select_action(agent_id, obs, mask, deterministic=False, **kwargs) -> int`、`reset_episode()`（及可选只读物理绑定钩子 `bind_env(env)`）。
  - `utils/plotter.py` 与 `env/`、`algo/`、`models/` 保持零导入耦合，遵守全独立单图（仅 `scale_runtime_dual_axis.png` 允许 `twinx`；Actor Loss 按智能体拆分为独立 PNG）、无顶部大标题、缺数据打印 `[SKIP]` 铁律。
