请先阅读项目根目录的 `OMW_Integrated_Spec.md`、`config/scenario_schema.py`、`config/env_config.py` 以及 `configs/scenarios/base_26.json`。

本次任务为【独立工具模块：双模式算例导入与参数化生成器】：
**红线要求：① 仅新增 `utils/scenario_generator.py` 及对应模板/算例文件，严禁修改 `env/`、`algo/`、`models/` 与 `utils/plotter.py`；② 严禁自动运行任何训练或评测脚本。**

### 任务 1：实现 `utils/scenario_generator.py`（支持 CLI 双模式运行）
严格对齐 `scenario_schema.py` 的 JSON 结构，提供两套独立入口：
1. **标准表格导入模式 (`--import_excel <path.xlsx> --out <path.json>`)**：
   - 读取包含 3 个 Sheet 的 Excel 文件（同步支持同结构的 CSV 目录导入）：
     - `components`（构件清单）：必填 `item_id`, `mold_type`, `proc_time`, `cure_time`, `volume`, `weight`, `predecessors`（分号分隔）；选填 `due_date`（留空时自动按 DAG 关键路径 CPM 与 `t_deadline` 反推 `latest_start` 与 `due_date`）。
     - `project_config`（全局配置键值对）：必填 `scenario_name`, `t_deadline`, `num_beds`, `mold_inventory`；选填 `num_trucks`, `truck_max_weight`, `truck_max_vol`, `nominal_transit_time`, `site_cap_schedule`, `ext_load_windows`（留空则继承 `base_26.json` 默认值）。
     - `cost_rates`（经济费率表，可选）：整表留空或缺失某项时自动继承 `base_26.json` 基准费率。
   - **导入硬校验**：自动检查 DAG 严格无环（Kahn 拓扑排序）、所有被引用模具库存 >= 1、构件重量/体积不超单车上限、动态派生 `max_time = 1.8 * t_deadline` 与 `max_steps = max(2000, 10 * N)`；校验失败直接打印精确行号与错误原因。
2. **参数化工程算例生成模式 (`--generate --n_items <N> --name <name> --seed <seed> --out <path.json>`)**：
   - 支持生成任意规模（如 30 / 60 / 100 / 180 / 220 块）的装配式建筑算例，按真实“标准层 × 柱→梁→板/楼梯”分层分跨 DAG 拓扑生成依赖边，按合理工程比例自动配置模具套数、工期 `t_deadline`（支持 `--deadline_tightness` 参数调节松紧）、时变堆场缩容表与外部负荷窗口，确保生成结果 100% 通过上述导入硬校验。

### 任务 2：生成空白导入模板与第三阶段中规模算例
编写轻量初始化命令（由我或脚本一键触发生成）：
1. 生成带完整表头、字段注释与 6 块示例构件的空白标准模板：`configs/scenarios/scenario_template.xlsx`（依赖 `openpyxl` 或 `pandas`），方便我后续直接填写真实工程数据。
2. 用参数化生成模式生成 1 份第三阶段中规模独立验证算例：`configs/scenarios/scale_60.json`（60 块构件，合理匹配台位/模具/工期）。

完成后请仅汇报：① 新增文件清单；② 导入模式与生成模式的 CLI 调用命令；③ 模板与 `scale_60.json` 的生成命令，然后停止等待我验收。