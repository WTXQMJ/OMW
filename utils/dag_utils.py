"""DAG topology validation, descendant counting, and CPM scheduling utilities."""

from collections import deque
from typing import List, Sequence, Tuple
import numpy as np


def validate_dag(num_nodes: int, edges: Sequence[Tuple[int, int]]) -> List[int]:
    """Validate edge bounds and acyclicity, returning a deterministic topological order.

    Args:
        num_nodes: Total number of items (nodes) in the project DAG.
        edges: Directed edges (u, v) meaning item u must complete before item v.

    Returns:
        Deterministic topological ordering of node indices [0..num_nodes-1].

    Raises:
        ValueError: If any node index is out of range, self-looped, or forms a cycle.
    """
    if num_nodes < 0:
        raise ValueError(f"num_nodes must be non-negative, got {num_nodes}")
    if num_nodes == 0:
        return []

    adj: List[List[int]] = [[] for _ in range(num_nodes)]
    in_deg = [0] * num_nodes
    seen = set()

    for u, v in edges:
        if not (0 <= u < num_nodes and 0 <= v < num_nodes):
            raise ValueError(f"Edge ({u}, {v}) out of bounds for num_nodes={num_nodes}")
        if u == v:
            raise ValueError(f"Self-loop detected on node {u}")
        if (u, v) not in seen:
            seen.add((u, v))
            adj[u].append(v)
            in_deg[v] += 1

    for u in range(num_nodes):
        adj[u].sort()

    queue = deque(i for i in range(num_nodes) if in_deg[i] == 0)
    topo_order: List[int] = []

    while queue:
        u = queue.popleft()
        topo_order.append(u)
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)

    if len(topo_order) != num_nodes:
        raise ValueError("DAG contains at least one cycle; topological sort failed")
    return topo_order


def build_dag_arrays(
    num_nodes: int, edges: Sequence[Tuple[int, int]]
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Build SoA-ready DAG adjacency arrays, initial in-degrees, and descendant counts.

    Uses exact bitset reachability in reverse topological order so diamond DAGs
    never double-count shared downstream descendants.
    """
    topo_order = validate_dag(num_nodes, edges)

    children_lists: List[List[int]] = [[] for _ in range(num_nodes)]
    in_degree = np.zeros(num_nodes, dtype=np.int32)
    seen = set()

    for u, v in sorted(edges):
        if (u, v) not in seen:
            seen.add((u, v))
            children_lists[u].append(v)
            in_degree[v] += 1

    dag_children: List[np.ndarray] = [
        np.array(ch, dtype=np.int32) for ch in children_lists
    ]

    reach = [0] * num_nodes
    descendants = np.zeros(num_nodes, dtype=np.int32)
    for u in reversed(topo_order):
        mask = 0
        for v in children_lists[u]:
            mask |= (1 << v) | reach[v]
        reach[u] = mask
        descendants[u] = mask.bit_count()

    return dag_children, in_degree, descendants


def compute_cpm_latest_start(
    num_nodes: int,
    dag_children: Sequence[np.ndarray],
    item_durations: np.ndarray,
    due_dates: np.ndarray,
    edges: Sequence[Tuple[int, int]],
) -> np.ndarray:
    """Compute backward-pass CPM latest start times (in hours) for all items.

    Args:
        num_nodes: Number of items in the DAG.
        dag_children: Direct downstream child index arrays per node.
        item_durations: Total minimum duration per item (e.g. proc + cure + hoist).
        due_dates: Per-item latest allowed completion timestamp.
        edges: Directed edges (u, v) for topological ordering.

    Returns:
        Array of latest_start timestamps (float32).
    """
    if num_nodes == 0:
        return np.zeros(0, dtype=np.float32)

    topo_order = validate_dag(num_nodes, edges)
    latest_finish = np.asarray(due_dates, dtype=np.float64).copy()
    latest_start = np.zeros(num_nodes, dtype=np.float64)
    durations = np.asarray(item_durations, dtype=np.float64)

    for u in reversed(topo_order):
        children = dag_children[u]
        if len(children) > 0:
            min_child_start = float(np.min(latest_start[children]))
            latest_finish[u] = min(latest_finish[u], min_child_start)
        latest_start[u] = latest_finish[u] - durations[u]

    return latest_start.astype(np.float32)


def compute_critical_path_weights(
    num_nodes: int, descendants: np.ndarray
) -> np.ndarray:
    """Normalize descendant counts into [0, 1] critical-path priority weights."""
    if num_nodes == 0:
        return np.zeros(0, dtype=np.float32)
    return (descendants.astype(np.float32) / float(max(num_nodes, 1)))
