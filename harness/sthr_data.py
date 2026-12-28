"""Read road-network TTE archives and build leakage-free STHR graph & speed-histogram tables."""
import ast
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


HIGHWAY_MAP = {
    "living_street": 1,
    "motorway": 2,
    "morotway": 2,
    "motorway_link": 3,
    "planned": 4,
    "plannned": 4,
    "trunk": 5,
    "secondary": 6,
    "trunk_link": 7,
    "tertiary_link": 8,
    "primary": 9,
    "residential": 10,
    "primary_link": 11,
    "unclassified": 12,
    "road": 12,
    "tertiary": 13,
    "secondary_link": 14,
}
NUM_HIGHWAYS = 14
SLOT_SIZE_MINUTES = 5
SLOTS_PER_DAY = 1440 // SLOT_SIZE_MINUTES  # 288
COARSE_SLOTS = 48  # 30-minute per-link buckets (288 / 6)
PRE_SLOT_NUM = 12  # past 12 x 5-min slots = 1 hour
HIST_BINS = 5      # 20 * split_scale (0.25) = 5 speed bins
MAX_NEIGHBORS = 4
SPEED_BIN_EDGES = np.array([3.0, 6.0, 10.0, 15.0], dtype=np.float32)  # fallback m/s edges


def parse_highway_id(raw_hw) -> int:
    """Map single or composite OSM highway labels (e.g. \"['residential', 'living_street']\") to 1..NUM_HIGHWAYS."""
    if isinstance(raw_hw, (list, tuple)):
        candidates = [str(item).strip() for item in raw_hw]
    else:
        text = str(raw_hw).strip()
        if not text:
            return 0
        if text in HIGHWAY_MAP:
            return HIGHWAY_MAP[text]
        candidates = [text]
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, (list, tuple)):
                    candidates = [str(item).strip() for item in parsed]
            except (ValueError, SyntaxError):
                candidates = [tok.strip(" []'\"") for tok in text.split(",")]
    for name in candidates:
        hid = HIGHWAY_MAP.get(name)
        if hid is not None:
            return hid
    return 0


def training_profile(path, limit=None):
    """Summarize the same journey subset as the trainer, before graph encoding."""
    from collections import Counter
    journeys = read_journeys(path, limit=limit)
    links = Counter(link for _, route, _, _, _ in journeys for link in route)
    lengths = [len(route) for _, route, _, _, _ in journeys]
    times = [seconds for _, _, _, _, seconds in journeys]
    return dict(journeys=len(journeys), distinct_links=len(links),
                singleton_link_fraction=sum(n == 1 for n in links.values()) / len(links),
                median_links_per_journey=float(np.median(lengths)),
                p90_links_per_journey=float(np.percentile(lengths, 90)),
                median_travel_seconds=float(np.median(times)), p90_travel_seconds=float(np.percentile(times, 90)),
                mean_travel_seconds=float(np.mean(times)), travel_seconds_std=float(np.std(times)),
                observed_5min_slots=len({slot for _, _, _, slot, _ in journeys}))


def read_journeys(
    path: Path,
    *,
    allowed_ids: Optional[Iterable[int]] = None,
    limit: Optional[int] = None,
) -> List[Tuple[int, List[int], int, int, float]]:
    """Return list of (journey_id, link_ids, day_of_week, slot_5min, travel_time_sec)."""
    rows = np.load(path, allow_pickle=True)
    if rows.ndim != 2 or rows.shape[1] < 6:
        raise ValueError(f"Expected 6-column TTE journey archive at {path}, got shape {rows.shape}.")
    allowed = set(int(x) for x in allowed_ids) if allowed_ids is not None else None
    journeys: List[Tuple[int, List[int], int, int, float]] = []
    for row in rows:
        jid = int(row[0])
        if allowed is not None and jid not in allowed:
            continue
        links = [int(x) for x in row[1]]
        if not links:
            continue
        day = int(row[2]) % 7
        minute = int(row[4])
        slot = max(0, min(SLOTS_PER_DAY - 1, minute // SLOT_SIZE_MINUTES))
        travel_time = float(row[5])
        if not np.isfinite(travel_time) or travel_time <= 0:
            continue
        journeys.append((jid, links, day, slot, travel_time))
        if limit is not None and len(journeys) >= limit:
            break
    if not journeys:
        raise ValueError(f"No valid STHR journeys found in {path}")
    return journeys


def build_road_and_traffic_state(
    edges_path: Path,
    nodes_path: Path,
    train_journeys: Sequence[Tuple[int, List[int], int, int, float]],
) -> Dict[str, object]:
    """Build static Link-Connection Graph (LCG) tables and train-only speed histograms."""
    with Path(edges_path).open("rb") as stream:
        edges = pickle.load(stream)
    with Path(nodes_path).open("rb") as stream:
        nodes = pickle.load(stream)

    if not edges:
        raise ValueError(f"Empty road network edge table: {edges_path}")

    max_raw_edge = max(int(k) for k in edges.keys())
    num_links = max_raw_edge + 1  # 1-based indexing in model: raw_id + 1 (0 is padding)

    highway_ids = np.zeros(num_links + 1, dtype=np.int64)
    raw_lengths = np.zeros(num_links + 1, dtype=np.float32)
    raw_coords = np.zeros((num_links + 1, 4), dtype=np.float32)

    out_by_node: Dict[str, List[int]] = defaultdict(list)
    in_by_node: Dict[str, List[int]] = defaultdict(list)

    for raw_id, info in edges.items():
        idx = int(raw_id) + 1
        hw_val = info[0] if len(info) > 0 else ""
        length = float(info[1]) if len(info) > 1 else 0.0
        u_node = str(info[2]) if len(info) > 2 else ""
        v_node = str(info[3]) if len(info) > 3 else ""
        highway_ids[idx] = parse_highway_id(hw_val)
        raw_lengths[idx] = max(length, 1.0)
        u_pos = nodes.get(u_node) or nodes.get(info[2])
        v_pos = nodes.get(v_node) or nodes.get(info[3])
        if u_pos is not None and v_pos is not None:
            raw_coords[idx, 0] = float(u_pos[0])
            raw_coords[idx, 1] = float(u_pos[1])
            raw_coords[idx, 2] = float(v_pos[0])
            raw_coords[idx, 3] = float(v_pos[1])
        if u_node:
            out_by_node[u_node].append(idx)
        if v_node:
            in_by_node[v_node].append(idx)

    # Normalize static features strictly on valid links
    valid_mask = raw_lengths[1:] > 0
    log_len = np.zeros_like(raw_lengths)
    log_len[1:] = np.log1p(raw_lengths[1:])
    len_mean = float(log_len[1:][valid_mask].mean()) if valid_mask.any() else 0.0
    len_std = float(log_len[1:][valid_mask].std()) if valid_mask.any() else 1.0
    len_std = max(len_std, 1e-6)

    coord_mean = raw_coords[1:][valid_mask].mean(axis=0, keepdims=True) if valid_mask.any() else np.zeros((1, 4), dtype=np.float32)
    coord_std = raw_coords[1:][valid_mask].std(axis=0, keepdims=True) if valid_mask.any() else np.ones((1, 4), dtype=np.float32)
    coord_std = np.where(coord_std < 1e-6, 1.0, coord_std)

    link_static = np.zeros((num_links + 1, 5), dtype=np.float32)
    link_static[1:, 0] = (log_len[1:] - len_mean) / len_std
    link_static[1:, 1:5] = (raw_coords[1:] - coord_mean) / coord_std

    # Build Link-Connection Graph (LCG) neighbor table: neighbors share an endpoint node
    nbr_ids = np.zeros((num_links + 1, MAX_NEIGHBORS), dtype=np.int64)
    for raw_id, info in edges.items():
        idx = int(raw_id) + 1
        u_node = str(info[2]) if len(info) > 2 else ""
        v_node = str(info[3]) if len(info) > 3 else ""
        candidates = []
        for nbr in out_by_node.get(v_node, ()):
            if nbr != idx:
                candidates.append(nbr)
                if len(candidates) >= MAX_NEIGHBORS:
                    break
        if len(candidates) < MAX_NEIGHBORS:
            for nbr in in_by_node.get(u_node, ()):
                if nbr != idx and nbr not in candidates:
                    candidates.append(nbr)
                    if len(candidates) >= MAX_NEIGHBORS:
                        break
        for k, nbr in enumerate(candidates):
            nbr_ids[idx, k] = nbr

    # Strictly train-only speed histograms:
    # 1) Fit adaptive 5-bin quantile edges on training journey speeds so no bin stays empty.
    # 2) Build fine-grained 5-min highway dynamic histogram shrunk toward each highway's global train prior
    #    (avoids uniform noise in unobserved overnight slots such as Chengdu 00:00-05:59).
    # 3) Build link-specific 30-min speed histogram.
    parsed_train = []
    route_lengths = []
    route_lens = []
    train_speeds = []

    for _, links, _, slot, travel_time in train_journeys:
        shifted = [x + 1 for x in links if 0 <= x < num_links]
        if not shifted:
            continue
        total_len = float(raw_lengths[shifted].sum())
        speed = total_len / max(travel_time, 1.0)
        route_lengths.append(total_len)
        route_lens.append(len(shifted))
        train_speeds.append(speed)
        parsed_train.append((shifted, slot, speed))

    speed_edges = SPEED_BIN_EDGES
    if len(train_speeds) >= HIST_BINS:
        q_edges = np.quantile(
            np.asarray(train_speeds, dtype=np.float32),
            np.linspace(0.0, 1.0, HIST_BINS + 1)[1:-1],
        ).astype(np.float32)
        if np.all(np.isfinite(q_edges)) and np.all(np.diff(q_edges) > 1e-4):
            speed_edges = q_edges

    hw_counts = np.zeros((NUM_HIGHWAYS + 1, SLOTS_PER_DAY, HIST_BINS), dtype=np.float32)
    link_counts = np.zeros((num_links + 1, COARSE_SLOTS, HIST_BINS), dtype=np.float32)
    for shifted, slot, speed in parsed_train:
        speed_bin = int(np.searchsorted(speed_edges, speed))
        coarse = slot // 6
        for idx in shifted:
            hw = highway_ids[idx]
            hw_counts[hw, slot, speed_bin] += 1.0
            link_counts[idx, coarse, speed_bin] += 1.0

    # Global per-highway train prior (fallback to overall train distribution if a highway has 0 obs)
    overall_counts = hw_counts.sum(axis=(0, 1)) + 1e-3
    overall_prior = overall_counts / overall_counts.sum()
    hw_global_counts = hw_counts.sum(axis=1)  # (NUM_HIGHWAYS + 1, HIST_BINS)
    hw_global_tot = hw_global_counts.sum(axis=-1, keepdims=True)
    hw_global_prior = (hw_global_counts + overall_prior[None, :]) / (hw_global_tot + 1.0)
    hw_hist = (hw_counts + hw_global_prior[:, None, :]) / (hw_counts.sum(axis=-1, keepdims=True) + 1.0)
    link_totals = link_counts.sum(axis=-1, keepdims=True)
    link_obs_weight = (link_totals / (link_totals + 3.0)).astype(np.float16)  # smooth shrinkage to highway prior
    safe_totals = np.where(link_totals > 0, link_totals, 1.0)
    link_hist = (link_counts / safe_totals).astype(np.float16)

    route_len_arr = np.log1p(np.asarray(route_lengths, dtype=np.float32))
    route_cnt_arr = np.asarray(route_lens, dtype=np.float32)
    rlen_mean = float(route_len_arr.mean()) if len(route_len_arr) else 0.0
    rlen_std = max(float(route_len_arr.std()) if len(route_len_arr) else 1.0, 1e-6)
    rcnt_mean = float(route_cnt_arr.mean()) if len(route_cnt_arr) else 0.0
    rcnt_std = max(float(route_cnt_arr.std()) if len(route_cnt_arr) else 1.0, 1e-6)

    return {
        "num_links": num_links,
        "num_highways": NUM_HIGHWAYS,
        "highway_ids": highway_ids,
        "raw_lengths": raw_lengths,
        "link_static": link_static,
        "nbr_ids": nbr_ids,
        "hw_hist": hw_hist,
        "link_hist": link_hist,
        "link_obs_weight": link_obs_weight,
        "route_len_mean": rlen_mean,
        "route_len_std": rlen_std,
        "route_cnt_mean": rcnt_mean,
        "route_cnt_std": rcnt_std,
    }


def encode_journeys(
    journeys: Sequence[Tuple[int, List[int], int, int, float]],
    state: Dict[str, object],
) -> List[Tuple[List[int], int, int, float, float, float]]:
    """Encode journeys into (shifted_links, day, slot, route_len_norm, route_cnt_norm, travel_time)."""
    num_links = int(state["num_links"])
    raw_lengths = state["raw_lengths"]
    rlen_mean = float(state["route_len_mean"])
    rlen_std = float(state["route_len_std"])
    rcnt_mean = float(state["route_cnt_mean"])
    rcnt_std = float(state["route_cnt_std"])

    encoded = []
    for _, links, day, slot, travel_time in journeys:
        shifted = [x + 1 for x in links if 0 <= x < num_links]
        if not shifted:
            continue
        total_len = float(raw_lengths[shifted].sum())
        rlen_norm = (float(np.log1p(total_len)) - rlen_mean) / rlen_std
        rcnt_norm = (float(len(shifted)) - rcnt_mean) / rcnt_std
        encoded.append((shifted, day, slot, rlen_norm, rcnt_norm, travel_time))
    return encoded
