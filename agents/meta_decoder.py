"""Memetic GA 与 ALNS 共享的 N+8 连续解向量纯物理解码器（严禁依赖 RL 归一化观测）。"""

from pathlib import Path
from typing import Any, List, Optional, Sequence, Union
import numpy as np

from agents.base_policy import BasePolicy
from config.scenario_schema import ScenarioConfig
from env.state_arrays import BED_BUSY


NUM_THRESH_GENES: int = 8


def _fallback_legal(mask: np.ndarray, preferred: Sequence[int]) -> int:
    """按给定优先级返回首个合法动作，确保所有分支 0 非法动作。"""
    for act in preferred:
        if 0 <= act < len(mask) and int(mask[act]) == 1:
            return int(act)
    legal = np.flatnonzero(mask == 1)
    if len(legal) == 0:
        raise ValueError(f"检测到全 0 非法动作掩码: {mask}")
    return int(legal[0])


class MetaHeuristicPolicy(BasePolicy):
    """共享 N+8 连续解向量 [0, 1] 的纯物理解码策略，直接读取底层 StateArrays 物理态与 mask。"""

    def __init__(
        self,
        genome: np.ndarray,
        n_items: int,
        k_window: int = 5,
    ) -> None:
        arr = np.asarray(genome, dtype=np.float64).reshape(-1)
        expected_len = int(n_items) + NUM_THRESH_GENES
        if arr.shape[0] != expected_len:
            raise ValueError(
                f"解向量长度必须为 N+8={expected_len}，实际收到 {arr.shape[0]}"
            )
        self.n_items = int(n_items)
        self.k_window = int(k_window)
        self.genome = np.clip(arr, 0.0, 1.0).copy()
        self._env_ref: Optional[Any] = None

    def bind_env(self, env: Any) -> None:
        """绑定只读环境引用（支持 OMWEnv 或 OMWAECEnv），解码时仅读取物理 StateArrays。"""
        self._env_ref = env

    def _get_base_env(self) -> Any:
        """获取底层 OMWEnv 只读引用。"""
        if self._env_ref is None:
            raise RuntimeError(
                "MetaHeuristicPolicy 使用前必须先调用 policy.bind_env(env) 绑定只读物理环境"
            )
        return getattr(self._env_ref, "unwrapped", self._env_ref)

    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = True,
        **kwargs: Any,
    ) -> int:
        """忽略 RL 观测向量 obs，纯基于底层物理状态比例与合法 mask 解码动作。"""
        del obs, deterministic, kwargs  # 严守纯物理脱钩铁律，不触碰 RL 观测向量
        base_env = self._get_base_env()
        if agent_id == "PA":
            return self._decode_pa(base_env, mask)
        if agent_id == "TA":
            return self._decode_ta(base_env, mask)
        if agent_id == "AA":
            return self._decode_aa(base_env, mask)
        raise ValueError(f"Unknown agent_id: {agent_id}")

    def _decode_pa(self, base_env: Any, mask: np.ndarray) -> int:
        """PA 纯物理解码：g[0:N] 构件优先级 + g[N] 模具等待阈值。"""
        st = base_env.engine.state
        cfg = base_env.cfg
        bed_id = int(base_env.current_eid)
        cur_mold = int(st.bed_mold[bed_id])
        window = st.get_rolling_window(self.k_window)

        valid_slots: List[tuple[int, int]] = []
        has_same_mold = False
        for k in range(self.k_window):
            if int(mask[k + 1]) != 1:
                continue
            item_id = int(window[k])
            if 0 <= item_id < self.n_items:
                valid_slots.append((k, item_id))
                if int(st.mold_type[item_id]) == cur_mold:
                    has_same_mold = True

        if not valid_slots:
            return _fallback_legal(mask, (0,))

        # 无同模合法件且允许等待时，按 g[N] 模具等待阈值判断是否短等紧缺模具释放
        pa_wait_thresh = float(self.genome[self.n_items])
        if not has_same_mold and int(mask[0]) == 1 and pa_wait_thresh > 0.05:
            busy_beds = np.flatnonzero(st.bed_state == BED_BUSY)
            if len(busy_beds) > 0:
                min_rem_h = float(np.min(st.bed_free_t[busy_beds] - st.t_now))
                cand_ids = np.array([it for _, it in valid_slots], dtype=np.int32)
                min_slack = float(
                    np.min(
                        st.due_date[cand_ids]
                        - st.t_now
                        - st.proc_time[cand_ids]
                        - st.cure_time[cand_ids]
                        - st.hoist_time[cand_ids]
                    )
                )
                # 剩余释放时长落在等待阈值窗口内且交期松弛充裕时等待同模释放
                if min_rem_h <= pa_wait_thresh * 36.0 and min_slack > 24.0:
                    return 0

        # 按 g[item_id] 降序选择最高优先级合法槽位，同分按 item_id 升序确定性破平
        best_k, _ = max(
            valid_slots,
            key=lambda pair: (float(self.genome[pair[1]]), -pair[1]),
        )
        return best_k + 1

    def _decode_ta(self, base_env: Any, mask: np.ndarray) -> int:
        """TA 纯物理解码：g[N+1..N+4] 对应急件装载率、凑整装载率、堆场余量与急件松弛度阈值。"""
        st = base_env.engine.state
        cfg = base_env.cfg
        _, urgent_ratio = st.preview_load("urgent")
        _, consol_ratio = st.preview_load("consol")

        cap_denom = float(max(st.site_cap_max, 1))
        site_free_ratio = (
            float(st.site_buffer_free()) / cap_denom if st.site_cap_max > 0 else 0.0
        )

        urgent_idx, _ = st.classify_factory_ready()
        if len(urgent_idx) > 0:
            slacks = (
                st.due_date[urgent_idx]
                - st.t_now
                - st.hoist_time[urgent_idx]
                - cfg.t_transit
            )
            urgent_min_slack_norm = float(np.clip(np.min(slacks) / cfg.s_ref, -1.0, 1.0))
        else:
            urgent_min_slack_norm = 1.0

        urgent_load_th = float(self.genome[self.n_items + 1])
        consol_load_th = float(self.genome[self.n_items + 2])
        site_margin_th = float(self.genome[self.n_items + 3])
        urgent_slack_th = float(self.genome[self.n_items + 4]) - 0.5  # 映射至 [-0.5, 0.5]

        # 急件交期逼近强制发车阈值，防断供与工期违约
        if urgent_min_slack_norm <= urgent_slack_th:
            if site_free_ratio >= site_margin_th and int(mask[2]) == 1 and consol_ratio >= consol_load_th:
                return 2
            return _fallback_legal(mask, (1, 2, 0))

        # 堆场余量充裕时按凑整装载率阈值优先满载发车，否则按急件装载率阈值精益发车
        if site_free_ratio >= site_margin_th:
            if int(mask[2]) == 1 and consol_ratio >= consol_load_th:
                return 2
            if int(mask[1]) == 1 and urgent_ratio >= urgent_load_th:
                return 1
            return _fallback_legal(mask, (0, 1, 2))

        # 堆场余量紧绷时抑制携带常规件，仅在急件满足装载阈值时精益发车
        if int(mask[1]) == 1 and urgent_ratio >= urgent_load_th:
            return 1
        return _fallback_legal(mask, (0, 1, 2))

    def _decode_aa(self, base_env: Any, mask: np.ndarray) -> int:
        """AA 纯物理解码：g[N+5..N+7] 对应直吊偏置、压车卸货时长阈值与待机保护阈值。"""
        st = base_env.engine.state
        jit_bias = float(self.genome[self.n_items + 5]) - 0.5  # 映射至 [-0.5, 0.5]
        unload_wait_th_h = float(self.genome[self.n_items + 6]) * 2.0  # 映射至 [0.0h, 2.0h]
        idle_protect_th = float(self.genome[self.n_items + 7])

        head_truck = st.get_head_site_truck()
        head_wait_h = (
            max(0.0, float(st.t_now) - float(st.truck_arrive_t[head_truck]))
            if head_truck != -1
            else 0.0
        )

        best_jit = st.select_best_jit_item()
        best_buf = st.select_best_buf_item()
        u_jit = (
            float(st.compute_urgency(np.array([best_jit], dtype=np.int32))[0])
            if best_jit != -1
            else -1.0
        )
        u_buf = (
            float(st.compute_urgency(np.array([best_buf], dtype=np.int32))[0])
            if best_buf != -1
            else -1.0
        )

        # 1. 若车板直吊与堆场吊均合法，依据直吊偏置权衡紧迫度
        if int(mask[1]) == 1 and int(mask[3]) == 1:
            if u_jit + jit_bias >= u_buf:
                return 1
            return 3

        # 2. 存在超时压车风险且堆场可卸时，按压车卸货时长阈值优先释放货车
        if (
            int(mask[2]) == 1
            and head_truck != -1
            and head_wait_h >= unload_wait_th_h
            and int(mask[1]) == 0
        ):
            return 2

        if int(mask[1]) == 1:
            return 1
        if int(mask[3]) == 1:
            return 3
        if int(mask[2]) == 1:
            # 若队首等待尚短且待机保护阈值极高（>0.85），允许短暂待机避免过早占用堆场
            if int(mask[0]) == 1 and head_wait_h < unload_wait_th_h and idle_protect_th > 0.85:
                return 0
            return 2
        return _fallback_legal(mask, (0, 1, 3, 2))

    def save(self, path: Union[str, Path]) -> None:
        """保存解向量到 .npy 文件。"""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, self.genome)

    def load(self, path: Union[str, Path]) -> None:
        """从 .npy 文件重新加载解向量。"""
        loaded = np.asarray(np.load(Path(path)), dtype=np.float64).reshape(-1)
        if loaded.shape[0] != self.n_items + NUM_THRESH_GENES:
            raise ValueError(
                f"加载解向量长度不匹配: 期望 {self.n_items + NUM_THRESH_GENES}, 实际 {loaded.shape[0]}"
            )
        self.genome = np.clip(loaded, 0.0, 1.0).copy()


def _ranks_to_keys(order_indices: Sequence[int], n_items: int) -> np.ndarray:
    """将构件优先排序索引转换为 [0.05, 0.95] 区间内严格单调的 Random-Key 优先级。"""
    keys = np.full(n_items, 0.5, dtype=np.float64)
    if n_items <= 1:
        return keys
    for rank, item_id in enumerate(order_indices):
        keys[int(item_id)] = 0.95 - 0.90 * (float(rank) / float(n_items - 1))
    return keys


def build_heuristic_seed_genomes(scenario: ScenarioConfig) -> List[np.ndarray]:
    """构造 3 组确定性工程热启动 N+8 解向量（EDD 交期优先 / SPT 最短工时 / 同模成组）。"""
    n = scenario.n_items
    items = scenario.items
    # 均衡默认物理阈值：[pa_wait, ta_urg_load, ta_con_load, ta_buf_margin, ta_slack, aa_jit_bias, aa_unload_h, aa_idle]
    default_thresh = np.array(
        [0.02, 0.65, 0.70, 0.25, 0.60, 0.65, 0.50, 0.10], dtype=np.float64
    )

    # 1. EDD 热启动：按 due_date 升序（同交期按 mold_type 与 item_id 排序）
    edd_order = sorted(
        range(n),
        key=lambda i: (float(items[i].due_date), int(items[i].mold_type), i),
    )
    g_edd = np.concatenate([_ranks_to_keys(edd_order, n), default_thresh])

    # 2. SPT 热启动：按加工时长 proc_time 升序
    spt_order = sorted(
        range(n),
        key=lambda i: (float(items[i].proc_time), float(items[i].due_date), i),
    )
    g_spt = np.concatenate([_ranks_to_keys(spt_order, n), default_thresh])

    # 3. 同模成组热启动：按 (交期分桶, mold_type, due_date) 聚合以大幅降低换模次数
    bucket_h = max(48.0, float(scenario.t_deadline) / 6.0)
    mold_order = sorted(
        range(n),
        key=lambda i: (
            int(float(items[i].due_date) // bucket_h),
            int(items[i].mold_type),
            float(items[i].due_date),
            i,
        ),
    )
    g_mold = np.concatenate([_ranks_to_keys(mold_order, n), default_thresh])

    return [g_edd, g_spt, g_mold]
