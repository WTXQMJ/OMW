# 需求规格说明书：OMW 跨算法复用出版级绘图模块 (`utils/plot_config.py` & `utils/plotter.py`)

## 1. 目标与边界锁定 (Scope & Assumptions)

* **核心目标 (Goal)**：构建一个**与具体算法完全解耦、数据与绘图分离、样式参数集中可调**的独立可视化模块，仅通过读取标准落盘数据（CSV/JSON），即可自动化输出**5 大类全独立出版级单图**（含 12 张固定主题图 + $N$ 张按智能体动态拆分的 Actor Loss 独立图，3 智能体下共 15 张），同时支持单次运行自动出图与跨算法横向对比重绘。
* **运行环境与假设**：
  * Python 3.11.15（`mmarl` 虚拟环境），核心依赖 `matplotlib==3.10.8`、`numpy==2.3.5`、`pandas`。
  * 假设前置数据落盘模块（`train_metrics.csv`、`best_trace.json`、`benchmark_raw.csv`、`benchmark_summary.csv`）已按既定表头字段写入 `results/` 目录。
* **严格边界与禁止事项 (Out of Scope & Redlines)**：
  * **只读隔离**：严禁修改 `env/`、`algo/`、`models/` 及任何训练、Checkpoint 或数据保存代码；`utils/plotter.py` 严禁导入任何算法或模型模块。
  * **全单图铁律（严禁拼叠）**：严禁使用 `plt.subplots(1, 2)` 或 `plt.subplots(2, 1)` 将多张图拼在同一张画布中（唯一例外：`scale_runtime_dual_axis.png` 允许单图双 Y 轴 `ax.twinx()`）。**特别要求：Actor Loss 必须按智能体彻底拆分，严禁将多个智能体的 Actor Loss 曲线画在同一张 PNG 中。**
  * **无大标题铁律**：严禁调用 `set_title` 或 `suptitle` 添加顶部大标题，仅保留带物理单位的英文 X/Y 轴标签。
  * **防御性兼容**：读取任何文件或非核心列前必须校验存在性；若数据或列缺失（如 Heuristic/GA 无训练日志，或尚未跑消融/大规模/扰动实验），打印 `[SKIP] <reason>` 安全跳过，严禁抛出 `KeyError` 或 `FileNotFoundError` 中断其余图表生成。

---

## 2. 输入、输出与接口契约 (Inputs, Outputs & Style Contract)

### 2.1 输入数据源（只读标准文件）

| 文件路径 | 用途 | 关键依赖字段 |
| :--- | :--- | :--- |
| `{run_dir}/logs/train_metrics.csv` | 单次/多算法训练收敛与诊断曲线 | `update_iter`, `total_episodes`/`progress`, `alpha`, `soft_mask_on`, `mean_ep_return`, `eval_tpc`, `*_actor_loss`（如 `pa_actor_loss`, `ta_actor_loss`, `aa_actor_loss` 等动态匹配）, `critic_loss`, `entropy`, `pa_wait_ratio`, `ta_hold_ratio`, `aa_idle_ratio` |
| `{run_dir}/logs/best_trace.json` | 最优解物理机理与排程可视化 | 事件流中的 `t_now`, `dt`, 事件/动作类型, 实体 ID（台位/货车/构件/模具）, `status_counts[0..6]`, `is_cured`, `truck_counts[0..2]`, `site_cap` |
| `results/benchmark_raw.csv` | 多种子分布、帕累托与尾部风险 | `algo_name`, `scenario_name`, `seed`, `tpc`, `makespan`, `pa_wait_ratio`, `ta_hold_ratio`, `aa_idle_ratio` 等 |
| `results/benchmark_summary.csv` | 多算法成本拆解、消融与规模对比 | `algo_name`, `scenario_name`, 7 项费用均值（`cost_setup_mean` 至 `cost_deadline_mean`）, `tpc_mean`, `tpc_std`, `makespan_mean`, `makespan_std`, `inference_time_s_mean` |

### 2.2 全局样式契约 (`utils/plot_config.py`)

所有样式集中定义并支持通过 `style_overrides: dict | None` 动态覆盖：
* **字体与字号**：优先 `Times New Roman`，缺失自动回退 `Arial`；全局字号 `12 pt`。
* **坐标轴与刻度**：轴线/边框粗细 `0.8 pt`；刻度线长度默认 `4.5 pt`（可调区间 `4~5 pt`）；轴标题间距（`labelpad`）默认 `12 pt`（可调区间 `10~15 pt`）。
* **曲线线宽**：主曲线默认 `2.2 pt`（可调 `2.0~2.5 pt`）；次曲线/警戒参考线默认 `1.7 pt`（可调 `1.5~2.0 pt`）。
* **输出规格**：默认分辨率 `dpi = 600`（支持 `600~1200`）；`figsize` 可按图类单独覆盖；统一导出 `.png`（可选扩展 `.pdf`/`.svg`）。

### 2.3 公开接口与 CLI 签名

* **Python API**：
  * `plot_run_figures(run_dir: str | Path, style_overrides: dict | None = None) -> list[Path]`：读取 `{run_dir}/logs/` 输出单次运行适用图表至 `{run_dir}/figures/`。
  * `plot_benchmark_comparison(results_dir: str | Path = "results", out_dir: str | Path = "results/comparison_figures", run_dirs: list[str | Path] | None = None, style_overrides: dict | None = None) -> list[Path]`：读取对比表与指定 `run_dirs`，输出跨算法横向对比图。
* **命令行入口 (`python -m utils.plotter`)**：
  * 单次重绘：`python -m utils.plotter --run_dir results/MAPPO_20261205_101500 --dpi 1200`
  * 横向对比：`python -m utils.plotter --compare --results_dir results --out_dir results/comparison_figures --dpi 600`

### 2.4 输出图表全量清单（5 大类，3 智能体下共 15 张独立图）

| 类别 | 输出文件名 | 核心内容与坐标轴要求 |
| :--- | :--- | :--- |
| **一、训练收敛与稳定性** | 1. `convergence_return.png`<br>*(可选附 `convergence_tpc.png`)* | 归一化总回报收敛曲线（Mean ± Std），标出 Soft Mask Off（20%）与 PBRS 退火（40%–80%）节点，可选叠加 Heuristic 参考线。 |
| | 2. `actor_loss_{agent}.png`<br>*(动态：$N$ 个智能体出 $N$ 张)* | **按智能体独立出图**：自动扫描 `train_metrics.csv` 中所有以 `_actor_loss` 结尾的列（如 PA、TA、AA 则分别输出 `actor_loss_pa.png`、`actor_loss_ta.png`、`actor_loss_aa.png`；若未来扩展至更多智能体，有几个智能体就输出几张独立图）。 |
| | 3. `critic_value_loss.png` | 全局 Critic / PopArt 价值损失变化曲线。 |
| | 4. `policy_entropy.png` | 策略熵演化曲线（监控收敛与探索坍缩）。 |
| **二、横向对比与成本分析** | 5. `cost_breakdown_stacked.png` | 多算法 7 项工程费用堆叠柱状图（换模、运费、厂内仓储、现场堆场、压车滞期、塔吊窝工、超期违约）。 |
| | 6. `multi_seed_boxplot.png` | 多随机种子下各算法 TPC 分布箱线图。 |
| | 7. `cost_makespan_pareto.png` | 成本-工期帕累托权衡散点图（含误差线与 `T_deadline` 垂直警戒线）。 |
| **三、物理机理与排程** | 8. `pta_synchronized_gantt.png` | 三阶段联动甘特图（工厂台位/换模/72h 养护、发车、塔吊直吊/卸车/堆场吊装与窝工）。 |
| | 9. `physical_state_trajectory.png` | 厂内库存水位、现场堆场占用（含 `C_site_max` 红线）与在场压车数随时间 `h` 演化图。 |
| **四、消融与行为解释** | 10. `ablation_comparison.png` | 核心模块消融对比柱状图/收敛图（Full vs w/o Pointer Head / PopArt / PBRS Annealing / Mode A）。 |
| | 11. `action_distribution.png` | PA / TA / AA 三方动作占比分布或演化图（验证无 Wait/Idle 躺平退化）。 |
| **五、泛化与抗扰动** | 12. `scale_runtime_dual_axis.png` | 多规模（26/30/60/120/180 块）相对成本降幅与单局求解耗时双 Y 轴图（`ax.twinx()`）。 |
| | 13. `disturbance_tail_risk.png` | 扰动/质检失效场景下的成本分布与尾部风险图（CDF 或箱线图，标注 95% CVaR）。 |

---

## 3. 独立子任务拆解与闭环验收标准 (Decomposed Sub-Tasks & Verification)

实施阶段（Implementer）必须严格按以下 **6 个子任务** 顺序推进，**每完成 1 个子任务立即执行对应的 Verifier 检查**，全部通过后再进入下一个。

### Sub-Task 1：样式配置中心 (`utils/plot_config.py`)
* **职责**：定义全局出版级默认样式字典、字体自动探测与回退逻辑（Times New Roman → Arial）、`apply_plot_style(style_overrides)` 上下文或配置应用函数、以及禁止顶部标题的统一辅助保存函数 `save_figure(fig, out_path, dpi)`。
* **依赖**：无。
* **闭环验收 (Verifier)**：
  ```bash
  python -c "from utils.plot_config import get_plot_style, apply_plot_style; s=apply_plot_style({'dpi': 1200, 'tick_length': 5.0}); assert s['dpi']==1200 and s['font_size']==12 and s['axes_linewidth']==0.8"
  ```

### Sub-Task 2：防御性数据加载与校验层 (`utils/plotter.py` 基础设施)
* **职责**：编写安全读取 `train_metrics.csv`、`best_trace.json`、`benchmark_raw.csv`、`benchmark_summary.csv` 的辅助函数；实现缺失文件/缺失列时打印 `[SKIP]` 并返回 `None` 的统一保护机制；完成 7 项费用列名映射表。
* **依赖**：Sub-Task 1。
* **闭环验收 (Verifier)**：
  * 构造一个缺少 `approx_kl` 和不存在路径的测试调用，运行断言：函数安全返回且打印 `[SKIP]`，退出码为 0，无任何 `KeyError` / `FileNotFoundError`。

### Sub-Task 3：第 1 类——训练收敛与诊断独立图（含动态多智能体 Actor Loss）
* **职责**：在 `utils/plotter.py` 中实现 `plot_convergence_return`（含可选 `plot_convergence_tpc`）、`plot_actor_losses`（**动态检测所有 `*_actor_loss` 列，循环为每个智能体单独创建 `fig, ax = plt.subplots()` 并分别输出为 `actor_loss_{agent}.png`**）、`plot_critic_value_loss`、`plot_policy_entropy`。严格保证每张图无顶部大标题，X/Y 轴带英文及物理单位。
* **依赖**：Sub-Task 2。
* **闭环验收 (Verifier)**：
  * 使用包含 `pa_actor_loss`、`ta_actor_loss`、`aa_actor_loss` 的 `train_metrics.csv` 调用上述函数，检查输出目录生成了 `convergence_return.png`、`actor_loss_pa.png`、`actor_loss_ta.png`、`actor_loss_aa.png`、`critic_value_loss.png`、`policy_entropy.png` 共 6 个独立 PNG 文件（文件大小 > 0，无合并图），且所有 `ax.get_title()` 均为空字符串 `""`；额外 mock 一个第 4 个智能体列 `ext_actor_loss`，验证能自动多生成 `actor_loss_ext.png`。

### Sub-Task 4：第 2 类与第 4 类——横向对比、消融与行为 5 张独立图
* **职责**：实现 `plot_cost_breakdown_stacked`、`plot_multi_seed_boxplot`、`plot_cost_makespan_pareto`（含 `T_deadline` 竖线）、`plot_ablation_comparison`、`plot_action_distribution`。
* **依赖**：Sub-Task 2。
* **闭环验收 (Verifier)**：
  * 分别传入完整 `benchmark_summary.csv`/`benchmark_raw.csv` 及“无消融数据”的裁剪数据运行，验证：有数据时正确生成对应 PNG；缺少消融场景时 `ablation_comparison.png` 打印 `[SKIP]` 且其余 4 张图正常落盘。

### Sub-Task 5：第 3 类与第 5 类——物理机理与泛化抗扰动 4 张独立图
* **职责**：实现 `plot_pta_synchronized_gantt`、`plot_physical_state_trajectory`（含 `C_site_max` 红线）、`plot_scale_runtime_dual_axis`（唯一允许 `ax.twinx()`）、`plot_disturbance_tail_risk`。
* **依赖**：Sub-Task 2。
* **闭环验收 (Verifier)**：
  * 用已有的 `best_trace.json` 运行甘特图与时序图函数，确认 `pta_synchronized_gantt.png` 与 `physical_state_trajectory.png` 作为两张独立文件输出；在尚未跑多规模/扰动数据时调用后两张图，确认安全 `[SKIP]` 不报错。

### Sub-Task 6：双入口聚合 (`plot_run_figures` / `plot_benchmark_comparison`) 与 CLI 封装
* **职责**：整合全部绘图函数至两个主入口并编写 `if __name__ == "__main__":` 的 `argparse` CLI；验证对无 `train_metrics.csv` 的传统算法（如 Heuristic / GA）能自动跳过训练图并正常画出其余图片。
* **依赖**：Sub-Task 3, 4, 5。
* **闭环验收 (Verifier)**：
  ```bash
  python -m utils.plotter --run_dir <已有MAPPO批次目录> --dpi 600
  python -m utils.plotter --compare --results_dir results --out_dir results/comparison_figures --dpi 600
  ```
  检查：两行命令均返回 Exit Code 0，目标 `figures/` 目录生成全套可用独立图且无异常报错。