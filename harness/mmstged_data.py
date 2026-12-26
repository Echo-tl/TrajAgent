"""Read road-network trajectories and build leakage-free MM-STGED recovery graphs & macro priors."""
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .sthr_data import HIGHWAY_MAP, NUM_HIGHWAYS


MAX_ROUTE_LEN = 128
MAX_NEIGHBORS = 4
MAX_MACRO_CAND = 15
KEEP_STRIDE = 16  # Keep endpoints + every 16th segment (~6.25% keep ratio, matching official Porto setting)


def read_routes(
    path: Path,
    *,
    allowed_ids: Optional[Iterable[int]] = None,
    limit: Optional[int] = None,
) -> List[Tuple[int, List[int], int, int]]:
    """Return list of (journey_id, link_ids, day_of_week, half_hour_slot [0..47])."""
    rows = np.load(path, allow_pickle=True)
    if rows.ndim != 2 or rows.shape[1] < 5:
        raise ValueError(f"Expected TTE/road-network journey archive at {path}, got shape {rows.shape}.")
    allowed = set(int(x) for x in allowed_ids) if allowed_ids is not None else None
    routes: List[Tuple[int, List[int], int, int]] = []
    for row in rows:
        jid = int(row[0])
        if allowed is not None and jid not in allowed:
            continue
        links = [int(x) for x in row[1]][:MAX_ROUTE_LEN]
        if len(links) < 3:
            continue
        day = int(row[2]) % 7
        minute = int(row[4])
        slot = max(0, min(47, minute // 30))
        routes.append((jid, links, day, slot))
        if limit is not None and len(routes) >= limit:
            break
    if not routes:
        raise ValueError(f"No valid MM-STGED routes (len>=3) found in {path}")
    return routes


def build_recovery_graph_state(
    edges_path: Path,
    nodes_path: Path,
    train_routes: Sequence[Tuple[int, List[int], int, int]],
) -> Dict[str, object]:
    """Build static LCG neighbors, link midpoints, and train-only macro transition candidates."""
    with Path(edges_path).open("rb") as stream:
        edges = pickle.load(stream)
    with Path(nodes_path).open("rb") as stream:
        nodes = pickle.load(stream)

    if not edges:
        raise ValueError(f"Empty road network edge table: {edges_path}")

    max_raw_edge = max(int(k) for k in edges.keys())
    num_links = max_raw_edge + 1  # 1..num_links = real links, 0 = pad, num_links+1 = [MASK]

    highway_ids = np.zeros(num_links + 2, dtype=np.int64)
    raw_lengths = np.zeros(num_links + 2, dtype=np.float32)
    mid_lonlat = np.zeros((num_links + 2, 2), dtype=np.float32)

    out_by_node: Dict[str, List[int]] = defaultdict(list)
    in_by_node: Dict[str, List[int]] = defaultdict(list)
    out_links: Dict[int, List[int]] = defaultdict(list)

    for raw_id, info in edges.items():
        idx = int(raw_id) + 1
        hw_name = str(info[0]) if len(info) > 0 else ""
        length = float(info[1]) if len(info) > 1 else 0.0
        u_node = str(info[2]) if len(info) > 2 else ""
        v_node = str(info[3]) if len(info) > 3 else ""
        highway_ids[idx] = HIGHWAY_MAP.get(hw_name, 0)
        raw_lengths[idx] = max(length, 1.0)
        u_pos = nodes.get(u_node) or nodes.get(info[2])
        v_pos = nodes.get(v_node) or nodes.get(info[3])
        if u_pos is not None and v_pos is not None:
            mid_lonlat[idx, 0] = 0.5 * (float(u_pos[0]) + float(v_pos[0]))
            mid_lonlat[idx, 1] = 0.5 * (float(u_pos[1]) + float(v_pos[1]))
        if u_node:
            out_by_node[u_node].append(idx)
        if v_node:
            in_by_node[v_node].append(idx)

    valid_mask = raw_lengths[1 : num_links + 1] > 0
    log_len = np.zeros_like(raw_lengths)
    log_len[1 : num_links + 1] = np.log1p(raw_lengths[1 : num_links + 1])
    len_mean = float(log_len[1 : num_links + 1][valid_mask].mean()) if valid_mask.any() else 0.0
    len_std = max(float(log_len[1 : num_links + 1][valid_mask].std()) if valid_mask.any() else 1.0, 1e-6)

    coord_mean = (
        mid_lonlat[1 : num_links + 1][valid_mask].mean(axis=0, keepdims=True)
        if valid_mask.any()
        else np.zeros((1, 2), dtype=np.float32)
    )
    coord_std = (
        mid_lonlat[1 : num_links + 1][valid_mask].std(axis=0, keepdims=True)
        if valid_mask.any()
        else np.ones((1, 2), dtype=np.float32)
    )
    coord_std = np.where(coord_std < 1e-6, 1.0, coord_std)

    # Static features per link: [norm_log_length, norm_mid_lon, norm_mid_lat]
    # Note: index 0 (pad) and num_links+1 ([MASK]) stay zero vectors.
    link_static = np.zeros((num_links + 2, 3), dtype=np.float32)
    link_static[1 : num_links + 1, 0] = (log_len[1 : num_links + 1] - len_mean) / len_std
    link_static[1 : num_links + 1, 1:3] = (mid_lonlat[1 : num_links + 1] - coord_mean) / coord_std

    # Static LCG neighbor table (up to MAX_NEIGHBORS)
    nbr_ids = np.zeros((num_links + 2, MAX_NEIGHBORS), dtype=np.int64)
    for raw_id, info in edges.items():
        idx = int(raw_id) + 1
        u_node = str(info[2]) if len(info) > 2 else ""
        v_node = str(info[3]) if len(info) > 3 else ""
        cands = []
        for nbr in out_by_node.get(v_node, ()):
            if nbr != idx:
                out_links[idx].append(nbr)
                if len(cands) < MAX_NEIGHBORS:
                    cands.append(nbr)
        if len(cands) < MAX_NEIGHBORS:
            for nbr in in_by_node.get(u_node, ()):
                if nbr != idx and nbr not in cands:
                    cands.append(nbr)
                    if len(cands) >= MAX_NEIGHBORS:
                        break
        for k, nbr in enumerate(cands):
            nbr_ids[idx, k] = nbr

    # Strictly train-only macro transition table: for each observed anchor u, track links reachable within 1..8 hops
    trans_counts: Dict[int, Counter] = defaultdict(Counter)
    for _, links, _, _ in train_routes:
        shifted = [x + 1 for x in links if 0 <= x < num_links]
        for i, src in enumerate(shifted):
            for offset in range(1, 9):
                if i + offset < len(shifted):
                    trans_counts[src][shifted[i + offset]] += 1.0 / offset

    macro_cand_ids = np.zeros((num_links + 2, MAX_MACRO_CAND), dtype=np.int64)
    macro_cand_scores = np.zeros((num_links + 2, MAX_MACRO_CAND), dtype=np.float32)
    for idx in range(1, num_links + 1):
        counts = trans_counts.get(idx)
        merged: Dict[int, float] = {}
        if counts:
            for dst, cnt in counts.most_common(MAX_MACRO_CAND):
                merged[dst] = float(cnt)
        # Backfill with road-network outgoing neighbors if fewer than MAX_MACRO_CAND
        for nbr in out_links.get(idx, ()):
            if len(merged) >= MAX_MACRO_CAND:
                break
            merged.setdefault(nbr, 0.25)
        if merged:
            items = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_MACRO_CAND]
            total = sum(v for _, v in items)
            for k, (dst, val) in enumerate(items):
                macro_cand_ids[idx, k] = dst
                macro_cand_scores[idx, k] = float(val / total)

    mean_lat = float(coord_mean[0, 1])
    meters_per_deg_lat = 111320.0
    meters_per_deg_lon = 111320.0 * max(0.1, math.cos(math.radians(mean_lat)))

    return {
        "num_links": num_links,
        "num_highways": NUM_HIGHWAYS,
        "mask_token_id": num_links + 1,
        "highway_ids": highway_ids,
        "link_static": link_static,
        "mid_lonlat": mid_lonlat,
        "coord_mean": coord_mean[0].astype(np.float32),
        "coord_std": coord_std[0].astype(np.float32),
        "meters_per_deg": np.array([meters_per_deg_lon, meters_per_deg_lat], dtype=np.float32),
        "nbr_ids": nbr_ids,
        "macro_cand_ids": macro_cand_ids,
        "macro_cand_scores": macro_cand_scores,
    }


def encode_sparse_routes(
    routes: Sequence[Tuple[int, List[int], int, int]],
    state: Dict[str, object],
) -> List[Tuple[List[int], List[int], List[int], List[int], int, int]]:
    """Return list of (masked_links, obs_flags, prev_anchors, target_links, day, slot)."""
    num_links = int(state["num_links"])
    mask_token = int(state["mask_token_id"])
    encoded = []
    for _, links, day, slot in routes:
        shifted = [x + 1 for x in links if 0 <= x < num_links]
        if len(shifted) < 3:
            continue
        seq_len = len(shifted)
        masked = []
        obs_flags = []
        prev_anchors = []
        targets = []
        last_obs = shifted[0]
        has_masked = False
        for pos, link_id in enumerate(shifted):
            is_obs = (pos == 0) or (pos == seq_len - 1) or (pos % KEEP_STRIDE == 0)
            if is_obs:
                masked.append(link_id)
                obs_flags.append(1)
                last_obs = link_id
                prev_anchors.append(link_id)
                targets.append(0)  # ignore_index=0 in CE loss
            else:
                masked.append(mask_token)
                obs_flags.append(0)
                prev_anchors.append(last_obs)
                targets.append(link_id)
                has_masked = True
        if has_masked:
            encoded.append((masked, obs_flags, prev_anchors, targets, day, slot))
    return encoded
