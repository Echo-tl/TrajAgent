"""Read road-network trajectories and build leakage-free MobilityGPT Road Connectivity Matrix (RCM)."""
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


MAX_SEQ_LEN = 128
MAX_RCM_NEIGHBORS = 16


def read_trajectories(
    path: Path,
    *,
    allowed_ids: Optional[Iterable[int]] = None,
    limit: Optional[int] = None,
) -> List[Tuple[int, List[int], int, int]]:
    """Return list of (journey_id, link_ids, day_of_week, half_hour_slot [0..47])."""
    rows = np.load(path, allow_pickle=True)
    if rows.ndim != 2 or rows.shape[1] < 5:
        raise ValueError(f"Expected road-network trajectory archive at {path}, got shape {rows.shape}.")
    allowed = set(int(x) for x in allowed_ids) if allowed_ids is not None else None
    trajs: List[Tuple[int, List[int], int, int]] = []
    for row in rows:
        jid = int(row[0])
        if allowed is not None and jid not in allowed:
            continue
        links = [int(x) for x in row[1]][:MAX_SEQ_LEN]
        if len(links) < 2:
            continue
        day = int(row[2]) % 7
        minute = int(row[4])
        slot = max(0, min(47, minute // 30))
        trajs.append((jid, links, day, slot))
        if limit is not None and len(trajs) >= limit:
            break
    if not trajs:
        raise ValueError(f"No valid MobilityGPT trajectories (len>=2) found in {path}")
    return trajs


def build_rcm_state(
    edges_path: Path,
    train_trajs: Sequence[Tuple[int, List[int], int, int]],
) -> Dict[str, object]:
    """Build sparse Road Connectivity Matrix (RCM) neighbor table strictly from road network + train trajectories."""
    with Path(edges_path).open("rb") as stream:
        edges = pickle.load(stream)
    if not edges:
        raise ValueError(f"Empty road network edge table: {edges_path}")

    max_raw_edge = max(int(k) for k in edges.keys())
    num_links = max_raw_edge + 1  # 1..num_links = road segments, 0 = pad

    out_by_node: Dict[str, List[int]] = defaultdict(list)
    for raw_id, info in edges.items():
        idx = int(raw_id) + 1
        u_node = str(info[2]) if len(info) > 2 else ""
        if u_node:
            out_by_node[u_node].append(idx)

    # Topological connectivity from road network (end_node(u) == start_node(v))
    topo_out: Dict[int, List[int]] = {}
    for raw_id, info in edges.items():
        idx = int(raw_id) + 1
        v_node = str(info[3]) if len(info) > 3 else ""
        topo_out[idx] = [nbr for nbr in out_by_node.get(v_node, ()) if nbr != idx]

    # Augment with empirical transitions observed strictly in training trajectories
    emp_out: Dict[int, Counter] = defaultdict(Counter)
    for _, links, _, _ in train_trajs:
        shifted = [x + 1 for x in links if 0 <= x < num_links]
        for u, v in zip(shifted[:-1], shifted[1:]):
            emp_out[u][v] += 1

    rcm_neighbors = np.zeros((num_links + 1, MAX_RCM_NEIGHBORS), dtype=np.int64)
    out_degree = np.zeros(num_links + 1, dtype=np.int64)
    for idx in range(1, num_links + 1):
        ordered: List[int] = []
        seen = set()
        # Prioritize topologically connected outgoing road segments first
        for nbr in topo_out.get(idx, ()):
            if nbr not in seen:
                ordered.append(nbr)
                seen.add(nbr)
                if len(ordered) >= MAX_RCM_NEIGHBORS:
                    break
        if len(ordered) < MAX_RCM_NEIGHBORS and idx in emp_out:
            for nbr, _ in emp_out[idx].most_common(MAX_RCM_NEIGHBORS):
                if nbr not in seen:
                    ordered.append(nbr)
                    seen.add(nbr)
                    if len(ordered) >= MAX_RCM_NEIGHBORS:
                        break
        out_degree[idx] = len(ordered)
        for k, nbr in enumerate(ordered):
            rcm_neighbors[idx, k] = nbr

    return {
        "num_links": num_links,
        "rcm_neighbors": rcm_neighbors,
        "out_degree": out_degree,
    }


def encode_trajectories(
    trajs: Sequence[Tuple[int, List[int], int, int]],
    num_links: int,
) -> List[Tuple[List[int], List[int], int, int]]:
    """Encode into autoregressive (in_links, out_links, day, slot)."""
    encoded = []
    for _, links, day, slot in trajs:
        shifted = [x + 1 for x in links if 0 <= x < num_links]
        if len(shifted) < 2:
            continue
        encoded.append((shifted[:-1], shifted[1:], day, slot))
    return encoded
