# AGENTS.md

## 1. 项目定位
面向装配式建筑“生产(PA)-运输(TA)-装配(AA)”三级供应链，基于离散事件仿真（DES）与 CTDE 多智能体协同，在三方商业边界与局部视野隔离下最小化真实工程总成本（TPC）并控制工期与尾部风险。

## 2. 架构边界与只读冻结区
- `env/`：**100% 零改动只读冻结内核**。所有接口适配、掩码补齐、观测扩展、随机扰动与计费扩展必须在 `env_wrappers/` 下通过子类或封装实现。
- `agents/`、`models/`、`algo/`：一算法一独立文件，新增算法主文件顶部附标准 `[FILE_MANIFEST]` 头，严禁破坏已有基线。
- `utils/plotter.py`：与 `env/`、`algo/`、`models/` 保持零导入耦合；单图独立、无顶部大标题、缺数据打印 `[SKIP]`。

## 3. 开发红线（强约束）
- **本地零运行**：本地仅做代码编写与静态审查，**严禁在本地运行任何 `python` 命令、单元测试或冒烟脚本**；所有验证与训练命令仅在汇报中输出，由用户同步至远端服务器 `mmarl` 执行。
- **数据防污染**：严禁扫描或修改 `results/`、`logs/` 历史实验数据；测试输出必须重定向至 `results/_smoke_tmp/`；训练中途 `train_eval` 必须 `write_csv=False`，仅终评或独立 `eval_runner.py` 写入 `results/benchmark_raw.csv`。
- **单关执行**：按用户明确点名的单个任务/检查点执行，不跨步抢跑。
- **编码与依赖**：文件读写显式指定 `encoding="utf-8"`；严禁擅自 `pip install`（可选依赖缺失时优雅降级）。

## 4. 代码注释规范
- 仅写简短中文功能性注释：模块顶部 1 句说明用途，类/函数 1–2 句说明功能，核心代码块 1 句说明“做什么”。

## 5. 核心契约与不变量（修改前必须守住）
- **动态维度**：动作空间恒为 PA `Discrete(K+1)`、TA `Discrete(3)`、AA `Discrete(4)`（Action `0` 为 Wait/Hold/Idle，非法掩码 `-1e9`）。所有网络与 Wrapper **严禁硬编码观测/Critic 维度**，统一动态读取 `OMWAECEnv.obs_spec`；观测值域 `[-1.0, 1.0]`，零 `NaN/Inf`，严禁泄露未来随机抽样值。
- **物理与账本守恒**：通过 `StateArrays.check_invariants()` 5 大守恒；`sum(cost_breakdown.values()) + trunc_fail_penalty == total_cost`；`alpha == 0` 时三方累计奖励还原与 `total_cost` 误差 `< 1e-6`。
- **主线默认口径**：正式训练统一使用 `train_marl.py`（`train_mappo.py` 仅作历史回归基线）；塔吊计费默认 `s_curve`（断供窝工费复用 `crane_idle` 账本键），多规模默认 `scale_ref_cost=True`（严禁与 `use_scale_grad_norm=True` 叠加），`enable_slot_dag_ext` 默认 `False`。
- **终止与 Bootstrap 解耦**：完工与 `max_time` 超时为 `terminated=True, truncated=False`（`bootstrap=0`，终局掩码全 1）；`max_steps` 截断为 `terminated=False, truncated=True`（**必须保留 Critic Bootstrap**，`done_mask = 1.0 - float(terminated)`，保留真实硬掩码）。
- **评测公平门禁**：所有正式 Eval 强制锁定 `alpha=0, soft_mask=False` 与确定性动作选择。
- **策略接口**：所有策略实现 `BasePolicy.select_action(agent_id, obs, mask, deterministic=False, **kwargs) -> int` 与 `reset_episode()`（可选 `bind_env(env)`）。
