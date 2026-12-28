请先阅读项目根目录的 `OMW_Integrated_Spec.md`、`AGENTS.md`（若存在），以及当前的 `algo/mappo_trainer.py`、`algo/async_buffer.py`、`models/`、`config/train_config.py`、`eval_runner.py` 和 `configs/scenarios/`。

本次任务为【第二阶段（上）：公共训练护栏、On-Policy 横向对比与 4 组消融开关】：
**红线要求：① 严禁修改已冻结的 `env/` 物理仿真规则、7 项费用公式、动作掩码逻辑及 `utils/plotter.py` 既定样式；② 严禁自动运行全量 2000 回合训练或远端批量评测（代码改完后由我同步至远端 `mmarl` 实测）。**

### 任务 1：多规模算例入口解耦与公共训练护栏（`algo/base_trainer.py` 或 `utils/runtime_guard.py`）
1. **彻底去硬编码**：统一通过 `--scenario <path_to_json>` 注入算例（默认 `configs/scenarios/base_26.json`），核查所有训练/评测代码严禁写死 `26` 或 `1008h`，确保动态读取 `max_time = 1.8 * T_deadline` 与 `max_steps = max(2000, 10 * N)`；同时预留 `--scenario_list` 接口供后续多规模联合训练扩展。
2. **统一训练预算与退火驱动**：按完整回合数对齐预算（默认 `total_episodes = 2000`，默认支持 5 个随机种子 `seeds = [0, 1, 2, 3, 4]`）；软掩码（0%–20%）与 PBRS 退火（40%–80%）进度 `p = completed_episodes / total_episodes`，仅在 `reset()` 时刷新。
3. **内置 3 道自动体检与工程自愈护栏（客观对比铁律：只做底层工程自愈，绝不篡改算法核心超参重试）**：
   - **Runtime Guard（数值自愈）**：每次更新检查 Loss、梯度范数与 Critic 输出；一旦出现 `NaN/Inf`，自动回滚至上一个健康 `latest.pt` 并将学习率减半后继续（单次运行最多触发 3 次，超限则中止并打印精确病变模块/参数名）。
   - **Degeneracy Monitor（退化诊断）**：训练进度超过 40% 后，若定期 Eval 出现 `completion_rate < 1.0` 或任一方 `Wait/Hold/Idle` 占比 > 85%，如实记录数据并在日志打印 `[DIAGNOSIS]`（标明退化主体、异常费用项与当前策略熵），严禁自动改超参重跑。
   - **Post-Eval Gate（账本公平门禁）**：所有 Eval 强制断言 `alpha == 0`、`soft_mask == False` 及 `|sum(7项分项费用) - TPC| < 1e-3`，不满足直接抛出异常阻断脏数据写入 `benchmark_raw.csv` / `benchmark_summary.csv`。

### 任务 2：实现 IPPO 与 HAPPO（统一 PA Pointer Head 底座）
1. **公平性铁律**：`IPPO`、`MAPPO`、`HAPPO` 的生产智能体 PA 必须**100% 复用同一个 `Pointer Head` 底座**与 `algo/async_buffer.py`；三方按完整回合打包 Rollout，统一使用固定 `num_mini_batches = 4`（按各自样本量动态切分）、`ppo_epochs = 5`、`target_kl = 0.02` 早停，确保三方梯度更新步数严格对齐。
2. **IPPO (`algo/ippo_trainer.py`)**：去掉 25 维全局 `Centralized Critic`，PA/TA/AA 各自使用局部观测输入独立 Critic（保留 PopArt），作为去中心化控制变量。
3. **HAPPO (`algo/happo_trainer.py`)**：实现异构多智能体顺序更新（每轮随机打乱 PA/TA/AA 更新顺序，按重要性采样比累积更新因子 `M_factor` 依次更新各智能体策略，共享全局 Critic + PopArt）。
4. 统一接入标准批次目录归档（`results/{algo}_{timestamp}/`）、双轨权重（`latest.pt` / `best_tpc.pt`）、`train_metrics.csv`、`best_trace.json` 以及双表 Benchmark 落盘。

### 任务 3：4 组核心模块消融开关（写入 `config/train_config.py` 并支持任意 On-Policy 底座）
通过 CLI/配置开关控制，全部默认支持 5 个随机种子（seeds 0–4），且在 `benchmark_raw.csv` 中以清晰 `algo_name` 区分（如 `{base}_wo_pointer` 等）：
1. `use_pointer_head: bool = True`：设为 `False` 时，PA 退化为将上下文与视窗展平后的普通 MLP 离散输出头（`w/o Pointer Head`）。
2. `use_popart: bool = True`：设为 `False` 时关闭 Critic 侧 PopArt 价值归一化（`w/o PopArt`）。
3. `use_pbrs_annealing: bool = True`：设为 `False` 时关闭 PBRS 势能引导/退火（`alpha_init = 0.0` 或固定不退火，通过独立参数 `pbrs_mode` 区分，默认对照无退火/无引导）。
4. `obs_mode: str = "mode_b"`：设为 `"mode_a"` 时，零侵入物理引擎，直接在网络输入层将 25 维 `s_global` 拼接到 PA 全局上下文（变 32 维）、TA Actor（变 33 维）和 AA Actor（变 33 维），作为全透明上帝视角上限。

### 任务 4：多规模零样本冒烟门禁脚本（`tests/test_multiscale_zeroshot.py`）
编写轻量验收脚本：加载任意 26 块算例训练产出的 `best_tpc.pt`（或随机初始化权重），直接零样本加载 1 份更大规模算例（例如脚本自动生成或读取 `configs/scenarios/smoke_60.json`），在确定性 Eval 口径下跑通 1 局完整推理，断言：**观测/动作张量维度 0 报错、0 非法动作、0 NaN、正常完结或步进无崩溃**。

完成后请仅汇报：① 新增/修改的文件清单；② 3 个 On-Policy 算法与 4 组消融开关的 CLI 启动命令；③ 多规模冒烟测试运行命令，然后停止等待我验收。