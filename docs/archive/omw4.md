# **第四阶段技术规格书：状态转移与动力学保真度规范 (Spec v4.0)**

# **1\. 规格书元数据与核心设计准则**

* **系统定位**：装配式建筑三级供应链（生产 PA \- 运输 TA \- 装配 AA）多智能体协同调度系统的离散事件仿真引擎（DES）与状态转移动力学规范 \$P(s\_{t+1} \\mid s\_t, a\_t)\$。  
* **仿真范式锁定（纯白盒机理模型）**：底层物理规则完全透明且计算轻量，100% 采用基于机理方程与确定性规则的白盒仿真，不引入神经网络代理模型（World Model）。  
* **步进吞吐量优先准则**：  
  * 全程采用纯内存 **SoA（Structure of Arrays）** 矢量化 NumPy 数组运算替代 Python 嵌套对象循环。  
  * `step()` 与 `reset()` 内部严禁任何磁盘 I/O（写文件/打印日志）、数据库查询或区块链交互。  
* **与前三阶段对齐的基线物理常数**：  
  * **物理台位数量**：基线固定 \$M \= 2\$（数据结构天然支持任意 \$M\$ 泛化）。  
  * **车队编制上限**：\$V\_{\\text{total}} \= 10\$ 辆。  
  * **运输在途时延**：基线设定 \$T\_{\\text{transit}} \= 0.0\$（走标准事件入堆流程，不写特判捷径）。  
  * **换模成本与外部负荷**：统一固定换模成本 \$C\_{\\text{setup}}\$；外部负荷采用模式 A（确定性排程窗口）。  
  * **冷启动塔吊计费模式**：锁定 `crane_start_mode = "from_first_arrival"`（首辆货车抵达工地后才激活塔吊台班计费）。  
  * **质量风险开关**：基线设定 `qc_fail_prob = 0.0`（确定性无报废基线，保留原子自愈接口）。  
* **阶段职责边界**：第四阶段仅负责精确状态演化与真实原始经济成本账本（单位：元）的分项核算；奖励的线性定标缩放、势能塑形与终止/截断条件归入第五阶段规范。

# **2\. 矢量化内存数据结构规范（SoA 架构）**

废弃旧版将构件分散在 6 个独立池数组的易漏损写法，采用"单一状态码数组 \+ 定长资源数组"的连续内存布局，从数据结构层面杜绝重复计数与物质泄露。

## **2.1 构件全景数组（长度 N，支持任意订单规模）**

| 数组标识 | Dtype | 属性性质 | 物理含义与向量化用途 |
| :---- | :---- | :---- | :---- |
| **mold\_type** | int32 | 静态 | 所需专用模具型号索引 |
| **proc\_time / cure\_time** | float32 | 静态 | 加工工时与不可打断的混凝土静停养护时长 |
| **volume / weight** | float32 | 静态 | 构件体积与重量（供 TA 底层预装箱试算） |
| **due\_date / latest\_start** | float32 | 静态 | 最晚交期与最晚开工时间（用于松弛度与紧迫度计算） |
| **descendants** | int32 | 静态 | BIM/DAG 下游后继节点总数 \$N\_{\\text{descendants}}(i)\$ |
| **status** | int8 | 动态 | 唯一生命周期状态码：0:待产池, 1:在产/养护, 2:工厂成品库, 3:在途, 4:工地车上待卸, 5:现场堆场, 6:已完工 |
| **in\_degree** | int32 | 动态 | 当前未完成的 DAG 前置依赖数（归 0 方可吊装） |
| **truck\_id** | int32 | 动态 | 绑定货车编号（-1 表示不在车上，0..V-1 表示位于对应车厢） |

## **2.2 资源实体与拓扑数组（全定长，零动态内存分配）**

* **物理台位数组（长度 M）**：  
  * `bed_state[M]` (int8)：0:空闲, 1:在产/养护, 2:外部负荷占用。  
  * `bed_mold[M]` (int32)：当前挂载模具型号（-1 表示无本项目模具）。  
  * `bed_item[M]` (int32)：当前占用该台位的构件索引（空闲为 \-1）。  
  * `bed_free_t[M]` (float64)：预计完工/释放时间戳。  
* **专用模具池（长度 M\_types）**：  
  * `mold_total[M_types]` (int32) 与 `mold_locked[M_types]` (int32)；实时空闲套数直接由向量差 `mold_total - mold_locked` 得出。  
* **车队状态数组（长度 V\_total）**：  
  * `truck_state[V]` (int8)：0:厂内空车, 1:在途, 2:工地滞留压车。  
  * `truck_arrive_t[V]` (float64)：抵达工地时间戳（用于核算队首压车时长）。  
* **现场塔吊与时变堆场标量**：  
  * `crane_busy` (bool)、`crane_free_t` (float64)、`crane_activated` (bool，首车到场置 True)。  
  * **塔吊作业锁定句柄**：`crane_target_item` (int32，空闲为 \-1) 与 `crane_task_type` (int8，0:无, 1:车板直吊, 2:卸车入堆场, 3:堆场吊装)。  
  * `site_cap_max` (int32)：当前施工阶段堆场容量硬上限 \$C\_{\\text{site\_max}}(t)\$。  
* **静态 DAG 邻接表**：`dag_children[i]` 存储构件 \$i\$ 的直接下游索引数组，完工核销入度采用 NumPy 花式索引 `in_degree[dag_children[i]] -= 1`。

# **3\. 离散事件引擎（DES）与全局未来事件表（FEL）**

## **3.1 全局最小堆与确定性 5 元组结构**

全环境共享一个 `heapq` 最小堆优先队列（FEL），每条事件严格存储为 5 元组：  
`Event = (timestamp, priority, seq_id, event_type, entity_id)`

* **seq\_id**：全局单调递增整数，彻底消除同时间戳、同优先级事件的排序不确定性。  
* **同时间戳结算优先级 priority（数值越小越先执行）**：  
  1. **P1 环境边界变更**：`PA_EXT_WINDOW`（外部窗口开启/结束）、`SITE_CAP_CHANGE`（工地堆场扩容/缩容）。  
  2. **P2 资源完工释放**：`PA_BED_READY`（台位脱模）、`AA_CRANE_READY`（塔吊完工）、`TA_TRUCK_RETURN`（空车回厂）。  
  3. **P3 物流抵达触发**：`AA_TRUCK_ARRIVE`（发运货车抵达工地，含 \$T\_{\\text{transit}} \= 0\$ 时的同刻抵达）。

## **3.2 step() 推进主循环（四步协议）**

1. **动作落地**：按状态转移矩阵修改 SoA 数组、扣除瞬时成本、向 FEL 注册未来结束事件。  
2. **同刻多智能体轮询**：时钟不前进（\$\\Delta t \= 0\$），按固定顺序 **PA → TA → AA** 扫描当前时刻 \$t\_{\\text{now}}\$ 其余处于就绪态的智能体。  
3. **弹堆跳跃与跨度积分**：当 \$t\_{\\text{now}}\$ 所有就绪智能体均表态完毕后，从 FEL 弹出最早事件 \$t\_{\\text{next}}\$，计算 \$\\Delta t \= t\_{\\text{next}} \- t\_{\\text{now}}\$，执行跨度成本积分，将时钟推进至 \$t\_{\\text{next}}\$，并一次性结算同一时间戳下的全部并发事件。  
4. **单合法动作自动快进（Auto-skip）**：当唤醒某智能体且检测到 `sum(mask) == 1` 时，底层引擎在循环内直接代执行该唯一合法动作并继续推进，不返回给神经网络、不写入 Replay Buffer，直至遇到 `sum(mask) >= 2` 的真实多选决策点或项目完工（`terminated = True`）。  
5. **三方异步成本累加器与结算机制**：由于引擎采用单点异步唤醒（同一时刻仅唤醒 PA、TA、AA 之一），环境内部为三方分别维护独立的原始成本累加器（覆盖 PA、TA、AA）。在常规推进期间，每一笔瞬时成本与跨度连续积分成本（包括 Auto-skip 自动快进区间产生的费用）均同步累加进全部三个智能体的累加器中；当某一智能体被唤醒进行多选决策时，提取其对应累加器中的金额作为该智能体上一动作的原始经济成本，随后立即将该智能体的累加器清零。

# **4\. 实体生命周期闭环与精确状态转移规范**

## **4.1 状态转移矩阵**

| 触发源 / 动作 | 瞬时状态更新（当前 t\_now） | 未来事件注册与瞬时扣费 |
| :---- | :---- | :---- |
| *PA 选件 k（台位 m）*\* | `status[k]`: 0 → 1；`bed_state[m*]`: 0 → 1；`bed_item[m*] = k`；`mold_locked[j] += 1`；若 `bed_mold[m*] ≠ j` 则更新模具型号并计入换模工时 \$\\Delta t\_{\\text{setup}}\$ | 若换模则瞬时扣 \$C\_{\\text{setup}}\$；Push `(t_now + setup + proc + cure, P2, PA_BED_READY, m*)` |
| **事件 PA\_BED\_READY** | `status[k]`: 1 → 2（入成品库）；`bed_state[m*]`: 1 → 0；`bed_item[m*] = -1`；`mold_locked[j] -= 1`（模具保留在台位但解锁） | 若 `qc_fail_prob > 0` 且抽中报废，执行原子回拨 `status[k] = 0` |
| **事件 PA\_EXT\_WINDOW** | 开启：`bed_state[m]`: 0 → 2；结束：`bed_state[m]`: 2 → 0 且强制复位 `bed_mold[m] = -1` | 外单使用外部模具，窗口结束后本项目首次投产需重新装模 |
| **TA 选发车（1 或 2）** | 锁定装车批次 `items`：`truck_id[items] = v`；`status[items]`: 2 → 3；`truck_state[v]`: 0 → 1 | 瞬时扣单趟运费 \$C\_{\\text{trip}}\$；Push `(t_now + T_transit, P3, AA_TRUCK_ARRIVE, v)` |
| **事件 AA\_TRUCK\_ARRIVE** | `status[items]`: 3 → 4；`truck_state[v]`: 1 → 2；`truck_arrive_t[v] = t_now`；首次触发时置 `crane_activated = True` | 若开启进场质检报废，原子回拨并检查是否放车 |
| **AA 选直吊 (1) / 堆场吊 (3)** | 自动锁定紧迫度 \$U\_i(t)\$ 最高合法件 \$i\$；`crane_busy = True`；记录 `crane_target_item = i` 与 `crane_task_type = 1/3`（作业期锁定隔离） | Push `(t_now + T_jit_hoist / T_buffer_hoist, P2, AA_CRANE_READY, i)`（满足 \$T\_{\\text{buffer\_hoist}} \> T\_{\\text{jit\_hoist}}\$） |
| **AA 选卸车入堆场 (2)** | 锁定队首车上 1 块目标构件 \$i\$（优先选 InDegree \> 0 非急需件，次选紧迫度最低者）；`crane_busy = True`；记录锁定句柄 | Push `(t_now + T_unload, P2, AA_CRANE_READY, i)` |
| **事件 AA\_CRANE\_READY** | `crane_busy = False`；释放句柄。**吊装完工**：`status[i]`: 4/5 → 6，`truck_id[i] = -1`，`in_degree[dag_children[i]] -= 1`；**卸车完工**：`status[i]`: 4 → 5，`truck_id[i] = -1`。若原货车 \$v\$ 剩余载件数为 0，立即释放货车并 Push `TA_TRUCK_RETURN` | 若全部 `status == 6`，置 `terminated = True` 并结算终局违约金 **终局三方强制广播机制**：无论触发正常完工终止（terminated），还是触发超时或超步截断（truncated / max\_time 失败终止），引擎在结算完终局费用后，必须立即向 PA、TA、AA 全部三个智能体强制广播一次最终状态与各自累加器中残留的原始经济成本，用于闭合三方各自最后一条未封口的转移轨迹（不塞入任何假动作），随后将全部累加器清零，确保每个智能体的累计经济成本与项目真实总成本严格守恒。 |

## **4.2 关键物理建模边界锁定**

1. **单件卸车粒度与车厢无遮挡假设**：Action 2 每次严格卸载 1 块构件，耗时 \$T\_{\\text{unload}}\$，作业期间塔吊保持忙碌且货车继续计提压车费；采用工业立式插槽架/按需倒序装车假设，不引入车厢内部遮挡入度，保证 AA 观测与动作的马尔可夫闭环。  
2. **堆场硬上限退化（不设路边爆仓罚金）**：严格执行 \$\\Delta C\_{\\text{site}}(t) \\le 0\$ 屏蔽 Action 2。当 \$C\_{\\text{site\_max}}(t) \= 0\$ 时，车辆仅保留车板直吊（JIT）或原地充当移动仓库（计提真实压车滞期费）两条出路，避免虚拟爆仓罚金破坏财务真实性与车队瓶颈反压。

# **5\. 物理守恒不变式与极端防死锁兜底规则**

## **5.1 五大硬性物理守恒不变式（check\_invariants()）**

开发、单元测试与压测阶段每步强制断言（触发即抛出 `AssertionError`）；正式大规模 RL 训练期通过配置开关关闭以保极限吞吐：

1. **构件与车厢绑定守恒**：\$\\sum\_{s=0}^{6} \\text{count}(status \== s) \== N\_{\\text{total}}\$；且 \$status \\in {0,1,2,5,6}\$ 时 `truck_id == -1`，\$status \\in {3,4}\$ 时 `truck_id` 必须指向 `truck_state` \$\\in {1,2}\$ 的货车。  
2. **车队编制守恒**：\$\\sum\_{c=0}^{2} \\text{count}(truck\_state \== c) \== V\_{\\text{total}}\$。  
3. **台位与模具 DRC 双重守恒**：\$\\sum\_{b=0}^{2} \\text{count}(bed\_state \== b) \== M\$；对所有模具型号 \$j\$ 满足 \$0 \\le mold\_locked\[j\] \\le mold\_total\[j\]\$，且 \$\\sum mold\_locked \== \\text{count}(bed\_state \== 1)\$。  
4. **堆场容量与时钟单调守恒**：无缩容超载时 \$\\text{count}(status \== 5\) \\le C\_{\\text{site\_max}}(t)\$（发生阶段缩容导致存量暂超新上限时，掩码锁死 Action 2 实现"只出不进"）；且每步满足 \$t\_{\\text{next}} \\ge t\_{\\text{now}}\$。  
5. **DAG 拓扑不可逆守恒**：所有 `in_degree` 元素 \$\\ge 0\$；任意 \$status \== 6\$ 的完工构件，其 `in_degree` 必须严格为 0。

## **5.2 四项极端场景防死锁兜底补丁**

在第二阶段既有防线（全局空堆铁律、防空车与因果去重补丁、零堆场 JIT 退化）基础上，强制增补以下 4 条底线补丁：

1. **最后 1 辆车防饿死规则（Last-Truck Reservation）**：当厂内仅剩最后 1 辆可用空车（\$N\_{\\text{truck\_avail}} \== 1\$）且项目未完工时，若拟发车批次中不包含任何 `DAG_InDegree == 0` 的当前可解锁构件，强制屏蔽 Action 1 与 Action 2（仅允许 Hold），防止 10 辆车全部装满后置件堵死零堆场工地。  
2. **TA 尾单规则范围修正**：将尾单强制发车（置 \$M\_{\\text{TA}}\[0\] \= 0\$）的触发前提修正为包含在产/养护构件——仅当 \$\\text{count}(status \== 0\) \+ \\text{count}(status \== 1\) \== 0\$（全厂不再有新构件下线）时生效，防止台位尚有关键前置件在养护时误将后置件提前发往工地压车。  
3. **同刻轮询推进协议**：同时间戳下必须按 PA → TA → AA 轮询完所有就绪智能体后再弹出 FEL；一旦任意智能体向 FEL 注册新事件，同刻后续智能体的"空堆硬约束"自动解除；若整轮扫描完后 FEL 仍空且未完工，立即抛出 `DeadlockError`。  
4. **前置可行性校验与原子质检回拨**：`reset()` 启动时断言所有构件所需模具 `mold_total >= 1` 且总工时小于外部窗口最大连续可用间隔；未来开启质检报废时，回拨函数以原子操作同步执行 `status[i] = 0`、解绑 `truck_id` 及空车释放检查。

# **6\. 原始经济成本账本（Cost Integrator）**

引擎底层维护分项独立的真实货币账本（单位：元），通过 `info["cost_breakdown"]` 逐项暴露给上层：

* **瞬时成本（动作触发即刻累加）**：  
  * **换模费**：\$C\_{\\text{setup}} \\times \\mathbb{I}(bed\_mold\[m^\*\] \\neq mold\_type\[k\])\$（含初始 \-1 及外单结束后首次装模）。  
  * **单趟运费**：\$C\_{\\text{trip}}\$（每次 TA 执行 Action 1 或 Action 2 固定扣除）。  
* **跨度连续积分成本（每次时钟推进 \$\\Delta t \> 0\$ 时累加）**：  
  \$\$\\Delta C\_{\\text{cont}} \= \\Delta t \\times (c\_{\\text{hold}} \\times N\_{\\text{inv}} \+ c\_{\\text{demurrage}} \\times N\_{\\text{wait\_truck}} \+ c\_{\\text{site\_occ}} \\times N\_{\\text{site}} \+ c\_{\\text{crane\_idle}} \\times \\mathbb{I}*{\\text{crane\_idle}})\$\$*  
  *其中 \$\\mathbb{I}*{\\text{crane\_idle}} \= \\mathbb{I}(crane\_activated \\text{ 且 } \\mathbf{not } crane\_busy)\$，严格执行 `from_first_arrival` 冷启动规则（首车抵达工地前为 0，抵达后塔吊闲置即计提台班损失）。  
* **终局工期违约金（terminated \= True 时一次性结算）**：  
  \$\$C\_{\\text{deadline}} \= c\_{\\text{late}} \\times \\max(0.0, t\_{\\text{now}} \- T\_{\\text{deadline}})\$\$  
* **禁止非线性篡改红线**：底层账本严格保持时间与分项的线性可加性；严禁在此阶段对单步成本做对数压缩（如 \$\\ln(1 \+ \\Delta C)\$），防止破坏可加性诱发"攒大雷"式 Reward Hacking 及扭曲违约金与换模费的真实量级比例。  
* **失败终局未完工惩罚原始账本接口（单位：元）**：当仿真时钟达到最大容忍工期上限（max\_time）仍未全部完工时，底层账本在货币层一次性结算失败惩罚原始金额。该金额由三部分线性相加构成：（1）截至当前截断时刻已实际产生的超期违约金；（2）按剩余未完工构件数量乘以保守单件补救成本上限（含分摊换模、运费及滞留预估）；（3）一笔固定的未完工违约边际惩罚（默认取基线总成本的 15% 至 20%）。该原始惩罚金额同步写入三方累加器后，由第五阶段统一做线性定标缩放。

# **7\. 确定性复现、可控随机性与零开销可追溯日志（Trace）**

## **7.1 绝对确定性三铁律**

1. **私有随机数流**：`reset(seed=...)` 仅初始化环境私有 `self.np_random = np.random.default_rng(seed)`，严禁调用全局 `random` 或 `np.random`。  
2. **有序索引遍历**：所有装车与选件筛选均基于有序 NumPy 数组（如 `np.flatnonzero`），严禁遍历无序 `set`。  
3. **5 元组堆排序**：FEL 依靠 `seq_id` 彻底锁死并发事件结算顺序。

## **7.2 开关式可追溯日志（enable\_trace）**

* **训练模式（enable\_trace \= False）**：完全旁路日志逻辑，零内存分配与零 I/O。  
* **核账/排障模式（enable\_trace \= True）**：在内存中记录轻量事件流列表 `self.trace_log`，每步包含 `step_idx`、`t_now`、`dt`、`active_agent`、`action`、`mask`、`is_auto_skip`、`status_counts[0..6]`、`truck_counts[0..2]`、`site_cap` 及全部 7 项分项费用与累计总成本，Episode 结束后按需一次性导出用于人工核账。

# **8\. 模块划分与二期前沿演进预留接口**

## **8.1 代码落盘模块划分（对齐 OMW/ 目录规范）**

* `env/state_arrays.py`：SoA 矢量化数组、DAG 邻接表、预装箱试算（`preview_load`）与 5 大不变式断言 `check_invariants()`。  
* `env/des_engine.py`：5 元组 FEL 最小堆、事件结算器、成本积分账本、同刻轮询与 Auto-skip 主循环、`enable_trace` 日志。  
* `env/omw_env.py`：标准多智能体交互接口封装，衔接 Spec v2.0 掩码与 Spec v3.1 观测归一化。

## **8.2 二期前沿扩展接口预留矩阵（基线期关闭，零重构平滑接入）**

| 前沿扩展方向 | 基线设定（Spec v4.0） | 二期接入方式与设计要点 |
| :---- | :---- | :---- |
| **随机路况运输时延** | \$T\_{\\text{transit}} \= 0.0\$ | 将发车入堆的 0.0 替换为 `self.np_random` 分布抽样；观测端仅暴露标准 Nominal ETA（严禁泄露真实随机堵车值） |
| **风险约束 RL（CVaR / CMDP）+ 蒙特卡洛微调** | `qc_fail_prob = 0.0`（确定性基线） | 打开 `qc_fail_prob > 0` 触发原子回拨自愈；借助 `info` 分项账单与工期违约标记接入拉格朗日约束或 CVaR，基于预训练权重做蒙特卡洛尾部风险微调 |
| **真实昼夜工作制时间窗** | 全天候连续作业 | 物理层为塔吊挂载周期性不可用窗口事件（与 `PA_EXT_WINDOW` 同构）；观测层采用 \$\[\\sin(2\\pi(t \\bmod 24)/24), \\cos(2\\pi(t \\bmod 24)/24)\]\$ 周期编码，规避 \$t \\bmod 24\$ 午夜数值断崖 |

# **9\. 第四阶段量化验收基准与锁定标准 (Sign-off Criteria)**

引擎编码完成后、接入强化学习算法前，必须依次通过以下 6 项硬性 Benchmark（通过 `test_random_mask.py`、`test_heuristic_baseline.py` 及 1 局极简订单 enable\_trace=True 人工核账完成验收）：

| 验收维度 | 量化 Benchmark（合格红线） | 验证手段 |
| :---- | :---- | :---- |
| **1\. 物理守恒与零死锁** | 连续 100 个 Episode：死锁率 \= 0%，5 大守恒不变式报错 \= 0 | `test_random_mask.py`（开启 `check_invariants`） |
| **2\. 数值与观测边界健康** | 连续运行 10,000 步：0 次 NaN / Inf，全部观测值严格落在 \[-1.0, 1.0\] | `test_random_mask.py` |
| **3\. 步进吞吐量 (SPS)** | 单核 CPU 纯引擎推进（关 Trace 与断言）：\>= 1,000 steps/s | 基准计时脚本 |
| **4\. 确定性复现** | 相同 seed \+ 相同动作序列重复运行：状态、账单、工期误差 \= 0 | 确定性单元测试 |
| **5\. 规模泛化与防作弊** | 订单 26 → 260 块：观测张量 Shape 变动 \= 0；换未来随机种子：当前帧观测变动 \= 0 | 泛化与防泄露单元测试 |
| **6\. 因果有效性验证** | 极简规则基线 100% 完工，总经济成本显著低于纯随机掩码策略；极简 5\~6 件订单 Trace 账单与人工手算 0 误差 | `test_heuristic_baseline.py` \+ `enable_trace=True` 人工核账 |

