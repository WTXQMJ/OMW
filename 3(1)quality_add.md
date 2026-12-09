请先阅读项目根目录的 `OMW_Integrated_Spec.md`、`env/state_arrays.py`、`env/des_engine.py`、`env/omw_env.py`、`env/obs_builder.py`、`algo/base_trainer.py`、`eval_runner.py` 以及 `utils/plotter.py`。

本次任务为【第三阶段：三方独立质检与随机扰动、风险敏感算法增强及蒙特卡洛尾部风险评测】：
**红线要求：① 严禁破坏确定性基线（当扰动配置为 `det.json` 时，所有行为与第一、二阶段 100% 位级等价）；② 严禁改动冻结的 PA/TA/AA 动作空间维度（`Discrete(K+1)` / `Discrete(3)` / `Discrete(4)`）；③ 所有随机抽样必须且只能使用环境私有 `self.np_random`；④ 严禁自动运行全量训练或蒙特卡洛批测。**

### 任务 1：正交扰动配置文件体系 (`configs/perturbations/`)
实现 `Scenario × Perturbation` 完全正交解耦（CLI 统一支持 `--scenario <path> --perturbation <path>`），新增以下 6 份标准 JSON 配置：
1. `det.json`：全确定性基线（所有失效率=0，`T_transit_std=0`，外单确定）。
2. `qc_only.json`：纯三方独立质检失效（`p_qc_pa=0.05`, `p_qc_ta=0.02`, `p_qc_aa=0.02`，其余确定）。
3. `qc_upstream_slack.json`：上游偷懒漏检对照工况（`p_qc_pa=0.01`, `p_qc_ta=0.02`, `p_qc_aa=0.06`，用于量化上游漏检把缺陷留给工地爆雷的额外成本损失）。
4. `transit_ext_only.json`：纯交通时延波动（对数正态/截断正态抽样，含偶发拥堵长尾）+ Mode B 随机外部订单（`ext_order_stochastic=True`），三方质检失效率=0。
5. `full_stochastic_mild.json` 与 `full_stochastic_severe.json`：三方质检 + 交通波动 + 随机外单全开（中度与重度两档）。

### 任务 2：底层物理引擎随机扰动与原子回拨自愈 (`env/`)
1. **三方独立质检与原子回拨**：
   - 在脱模/PA 完工刻按 `p_qc_pa`、装卸交接/TA 发车刻按 `p_qc_ta`、进场验收/AA 吊装前按 `p_qc_aa` 独立抽样判定是否报废。
   - 触发报废时执行严格原子回拨：构件 `status[i]` 回退至 `0`（待产池），正确释放对应台位/车厢/堆场占用，累计 `info["rework_count"] += 1`，且 `check_invariants()` 5 大物质/车队守恒误差恒为 0；单件设置合理最大返工熔断上限（如 3 次）防极端无限循环。
2. **交通时延波动与防泄露红线**：
   - `T_transit > 0` 时从 `self.np_random` 抽样实际在途时长；观测层严禁泄露真实堵车时长，仅暴露标准期望 ETA（Nominal ETA）。
   - 若启用 `T_transit > 0` 对应的扩展观测特征（TA 的在途/压车/Nominal ETA 3 维与 AA 的最快到达 ETA 1 维），必须在网络权重加载器中实现**安全扩展热启动**：从第二阶段 8 维 `best_tpc.pt` 加载时，自动将旧权重拷入输入层前 8 列、新增列零初始化，确保无缝热启动。
3. **Mode B 随机外部订单**：开启 `ext_order_stochastic=True` 时，工厂外部负荷按随机过程动态切入，观测端 `next_ext_window_dt` 恒置 `1.0` 防未来剧透。

### 任务 3：风险敏感与记忆增强算法 (`algo/`)
基于第二阶段胜出的最强 On-Policy 底座（通过 `--base_algo` 可配置，如 `happo` / `mappo`），支持通过 `--pretrained_ckpt <best_tpc.pt>` 进行课程热启动微调，新增 3 档递进开关/变体：
1. `Base-Stoch`：风险中性原生底座在随机扰动下微调。
2. `R-Base`：在 Actor 与 Critic 的特征编码后插入轻量 GRU 记忆层（`use_gru=True`），支持按完整回合切分序列并维护隐藏状态 `h_t`（回合结束清零），应对部分可观测随机扰动。
3. `CVaR-R-Base-L`（最终完全体）：在 `R-Base` 基础上叠加两项风险控制开关：
   - **Batch 级 CVaR 尾部风险重加权 (`use_cvar=True, cvar_beta=0.90/0.95`)**：按本批完整回合的真实 TPC 排序，对处于最差尾部（超分位阈值）的回合赋予更高优势函数权重（兼顾期望与尾部风险平滑混合，避免丢弃全部正常样本导致高方差）。
   - **拉格朗日工期约束 (`use_lagrangian=True`)**：针对超期违约/未按期完工指标维护对偶乘子 $\lambda \ge 0$（带上限截断与独立小学习率），动态调节超期惩罚权重，守住按期完工率红线。

### 任务 4：共享随机数（CRN）蒙特卡洛评测、尾部指标落盘与 13 号图对接
1. **CRN 蒙特卡洛评测 (`eval_runner.py`)**：
   - 支持 `--mc_episodes 50`（或 100），使用固定共享扰动种子池（如 `eval_seeds = 1000..1049`），保证所有算法面对完全一致的报废与堵车序列。
   - **静态元启发式对照口径**：支持将确定性下搜出的 `Memetic GA` / `ALNS` 最优静态基因（`best_genome`）直接加载到随机蒙特卡洛环境中执行（遇报废由底层解码器被动补产兜底），并与在线 `Heuristic` 及 MARL 算法同场对比。
2. **双表扩展与第 13 号图 (`utils/plotter.py`)**：
   - `benchmark_raw.csv` 与 `benchmark_summary.csv` 新增 `perturbation_name` 聚合键（按 `(algo_name, scenario_name, perturbation_name)` 聚合），并新增 `tpc_cvar95`、`makespan_cvar95`、`rework_count_mean` 列。
   - 核查并打通 `utils/plotter.py` 中的第 13 号独立图 `disturbance_tail_risk.png`（基于 `benchmark_raw.csv` 的蒙特卡洛多局数据绘制 CDF 累积分布与 CVaR95 对比，遵守无大标题与高清规范）。

### 任务 5：随机扰动与防泄露单元测试 (`tests/test_stochastic_resilience.py`)
编写独立单测，在 `base_26.json` 与 `scale_60.json` 上加载 `full_stochastic_severe.json` 各跑 100 局随机+掩码压测，断言：① 死锁率 = 0%；② 5 大守恒与三方总账误差 = 0；③ 触发真实报废回拨（`rework_count > 0`）且系统自愈完结；④ 开启 `T_transit > 0` 与随机外单时观测严格无未来信息泄露、无 NaN。

完成后请仅汇报：① 新增/修改的文件清单；② `CVaR-R-Base-L` 的热启动微调命令与 CRN 蒙特卡洛评测命令；③ 单测运行命令，然后停止等待我验收。