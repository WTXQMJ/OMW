请先阅读项目根目录的 `OMW_Integrated_Spec.md`、`algo/base_trainer.py`、`env/omw_env.py`（重点确认终局 5 元组 `next_mask` 全 1 约定）及 `models/` 中的 PA `Pointer Head` 模块。

本次任务为【第二阶段（下）：异步离策略经验池与跨范式强基线接入】：
**红线要求：① 严禁改动已验证的 `algo/async_buffer.py`、`env/` 物理引擎及 `IPPO/MAPPO/HAPPO` 代码；② 所有 3 个新算法必须 100% 复用同一个 PA `Pointer Head` 底座与文档 2-1 建立的公共护栏（Runtime Guard / Degeneracy Monitor / Post-Eval Gate）及标准化落盘格式；③ 严禁自动运行全量 2000 回合训练。**

### 任务 1：异步离策略经验池（`algo/off_policy_buffer.py`）
1. 专门承接 `omw_env.py` 的 5 元组转移 `(obs, global_state, action, mask, reward, next_obs, next_global_state, next_mask, terminated, truncated)`，同时记录每个决策刻非活跃两方的**上一步生效动作 One-Hot 占位**与**上一步目标 Q 值缓存索引**，解决异步 DES 单点唤醒下的联合估值对齐问题。
2. 统一默认稳态超参（写入 `config/train_config.py`）：`buffer_capacity = 100_000`、`warmup_episodes = 50`、`batch_size = 256`、`updates_per_episode = 32`、软更新 `tau = 0.005`、总预算对齐 `total_episodes = 2000`（5 seeds: 0–4）。

### 任务 2：实现 3 套跨范式离策略/值分解强基线
1. **Discrete MASAC (`algo/masac_trainer.py`)**：
   - 离散最大熵双 Critic（Twin Q-Network）架构，PA 复用 `Pointer Head` 输出动作 logits 与 Q 值，使用 `-1e9` 掩码计算合法概率分布 $\pi(a|o)$ 与 $\log\pi$；支持自适应熵温度 $\alpha_{\text{ent}}$ 调节；利用终局全 1 `next_mask` 与 `(1 - terminated)` 彻底避免 `0 * NaN`；Critic 侧接入与 MAPPO 一致的价值量级稳态处理（PopArt 或固定奖励缩放）。
2. **Discrete MATD3 (`algo/matd3_trainer.py`)**：
   - 采用 Straight-Through `Gumbel-Softmax`（仅在合法掩码 `mask == 1` 内采样）输出离散可微动作；双集中式联合 Critic 输入 $Q(s_{\text{global}}, a_{\text{PA}}, a_{\text{TA}}, a_{\text{AA}})$，其中非活跃两方填入经验池保存的上一步生效动作 One-Hot 占位；采用延迟策略更新（`policy_delay = 2`）。
3. **Async-QMIX (`algo/qmix_trainer.py`)**：
   - 各智能体输出个体 $Q_i(o_i, a_i)$（PA 复用 `Pointer Head` 输出 $K+1$ 个槽位 Q 值），采用单调混合网络（Hypernetwork 权重经 `abs()` 保证非负）混合输出 $Q_{\text{tot}}$。
   - **异步更新红线**：在单个异步转移样本更新时，Mixing Network **仅对当前活跃智能体 $i$ 的 $Q_i$ 反传梯度**，其余两名非活跃智能体的输入使用其上一步冻结（`.detach()`）的目标 Q 值；探索策略采用带合法掩码的 $\epsilon$-greedy 线性衰减。

### 任务 3：统一接入评测、落盘与多规模冒烟测试
1. 全部 3 个算法统一接入 `--scenario` 入口、批次目录归档、`train_metrics.csv`、`best_trace.json`、`benchmark_raw.csv` / `benchmark_summary.csv` 自动聚合（Eval 强制确定性 argmax 且 `alpha=0, soft_mask=False`）。
2. 将 `Discrete MASAC`、`Discrete MATD3`、`Async-QMIX` 全部纳入 `tests/test_multiscale_zeroshot.py`，确保 3 个算法在 60 块零样本算例上 1 局推理零报错通过。

完成后请仅汇报：① 新增/修改的文件清单；② 3 个算法的 CLI 启动命令；③ 多规模冒烟测试覆盖确认，然后停止等待我验收。