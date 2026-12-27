"""Read road-network journeys and build leakage-free discrete + continuous MMTEC multi-view inputs."""
import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .sthr_data import NUM_HIGHWAYS, parse_highway_id


MAX_SEQ_LEN = 128
TIME_SLOTS = 48


def read_trips(
    path: Path,
    *,
    allowed_ids: Optional[Iterable[int]] = None,
    limit: Optional[int] = None,
) -> List[Tuple[int, List[int], int, int, float]]:
    """Return list of (journey_id, link_ids, day_of_week [0..6], start_minute [0..1439], travel_time_sec)."""
    rows = np.load(path, allow_pickle=True)
    if rows.ndim != 2 or rows.shape[1] < 6:
        raise ValueError(f"Expected road-network journey archive at {path}, got shape {rows.shape}.")
    allowed = set(int(x) for x in allowed_ids) if allowed_ids is not None else None
    trips: List[Tuple[int, List[int], int, int, float]] = []
    for row in rows:
        jid = int(row[0])
        if allowed is not None and jid not in allowed:
            continue
        links = [int(x) for x in row[1]]
        if len(links) < 2:
            continue
        day = int(row[2]) % 7
        start_minute = max(0, min(1439, int(row[4])))
        travel_time = max(1.0, float(row[5]))
        trips.append((jid, links, day, start_minute, travel_time))
        if limit is not None and len(trips) >= limit:
            break
    if not trips:
        raise ValueError(f"No valid MMTEC trips (len>=2) found in {path}")
    return trips


def build_road_state(
    edges_path: Path,
    nodes_path: Path,
    train_trips: Sequence[Tuple[int, List[int], int, int, float]],
) -> Dict[str, object]:
    """Fit road static features and coordinate normalization strictly from road network + training trips."""
    with Path(edges_path).open("rb") as stream:
        edges = pickle.load(stream)
    with Path(nodes_path).open("rb") as stream:
        nodes = pickle.load(stream)

    if not edges:
        raise ValueError(f"Empty road network edge table: {edges_path}")

    max_raw_edge = max(int(k) for k in edges.keys())
    num_links = max_raw_edge + 1  # 0 = pad, 1..num_links = real links

    highway_ids = np.zeros(num_links + 1, dtype=np.int64)
    raw_lengths = np.ones(num_links + 1, dtype=np.float32)
    raw_lengths[0] = 0.0
    mid_lonlat = np.zeros((num_links + 1, 2), dtype=np.float32)
    has_coord = np.zeros(num_links + 1, dtype=bool)

    for raw_id, info in edges.items():
        idx = int(raw_id) + 1
        hw_val = info[0] if len(info) > 0 else ""
        length = float(info[1]) if len(info) > 1 else 1.0
        u_node = str(info[2]) if len(info) > 2 else ""
        v_node = str(info[3]) if len(info) > 3 else ""
        highway_ids[idx] = parse_highway_id(hw_val)
        raw_lengths[idx] = max(length, 1.0)
        u_pos = nodes.get(u_node) or nodes.get(info[2])
        v_pos = nodes.get(v_node) or nodes.get(info[3])
        if u_pos is not None and v_pos is not None:
            mid_lonlat[idx, 0] = 0.5 * (float(u_pos[0]) + float(v_pos[0]))
            mid_lonlat[idx, 1] = 0.5 * (float(u_pos[1]) + float(v_pos[1]))
            has_coord[idx] = True

    # Fit normalization strictly on links observed in training trips (fallback to all valid network links)
    train_link_set = sorted({x + 1 for _, links, _, _, _ in train_trips for x in links[:-1] if 0 <= x < num_links})
    fit_indices = np.array([i for i in train_link_set if has_coord[i]], dtype=np.int64)
    if len(fit_indices) == 0:
        fit_indices = np.where(has_coord)[0]

    log_len = np.zeros(num_links + 1, dtype=np.float32)
    log_len[1:] = np.log1p(raw_lengths[1:])
    if len(fit_indices) > 0:
        len_mean = float(log_len[fit_indices].mean())
        len_std = max(float(log_len[fit_indices].std()), 1e-6)
        coord_mean = mid_lonlat[fit_indices].mean(axis=0).astype(np.float32)
        coord_std = np.maximum(mid_lonlat[fit_indices].std(axis=0), 1e-6).astype(np.float32)
    else:
        len_mean, len_std = 0.0, 1.0
        coord_mean = np.zeros(2, dtype=np.float32)
        coord_std = np.ones(2, dtype=np.float32)

    norm_lonlat = np.zeros((num_links + 1, 2), dtype=np.float32)
    norm_lonlat[1:] = (mid_lonlat[1:] - coord_mean) / coord_std
    link_static = np.zeros((num_links + 1, 3), dtype=np.float32)
    link_static[1:, 0] = (log_len[1:] - len_mean) / len_std
    link_static[1:, 1:3] = norm_lonlat[1:]

    # Estimate city average road speed strictly on training trips (meters/sec) for leakage-free prefix tod
    speed_samples = []
    for _, links, _, _, tt_sec in train_trips:
        valid_links = [x + 1 for x in links if 0 <= x < num_links]
        if valid_links and tt_sec > 0:
            dist_m = float(raw_lengths[valid_links].sum())
            if dist_m > 0:
                speed_samples.append(dist_m / tt_sec)
    mean_speed_mps = float(np.clip(np.median(speed_samples), 2.0, 25.0)) if speed_samples else 8.0

    return {
        "num_links": num_links,
        "num_highways": NUM_HIGHWAYS,
        "highway_ids": highway_ids,
        "raw_lengths": raw_lengths,
        "norm_lonlat": norm_lonlat,
        "link_static": link_static,
        "mean_speed_mps": mean_speed_mps,
    }


def encode_trips(
    trips: Sequence[Tuple[int, List[int], int, int, float]],
    state: Dict[str, object],
) -> List[Tuple[List[int], List[int], int, np.ndarray, int]]:
    """Encode trips into (prefix_links, prefix_slots, weekday, cont_path (L, 4), target_link_id).

    Discrete view uses prefix road segments + highway + static + tod slot + weekday.
    Continuous view uses 4D path [norm_lng, norm_lat, norm_tod, log1p_cum_km] for Neural CDE integration.
    Target is the final road segment links[-1] (1..num_links), strictly excluded from prefix & continuous path
    (neither target length nor full-trip travel_time is used in prefix features).
    """
    num_links = int(state["num_links"])
    raw_lengths = state["raw_lengths"]
    norm_lonlat = state["norm_lonlat"]
    mean_speed_mps = float(state.get("mean_speed_mps", 8.0))

    encoded = []
    for _, links, day, start_minute, _ in trips:
        if len(links) < 2 or not 0 <= links[-1] < num_links:
            continue
        # Keep the real destination and the original start time on long journeys.
        target = links[-1] + 1
        prefix = [x + 1 for x in links[:-1] if 0 <= x < num_links][:MAX_SEQ_LEN - 1]
        if not prefix:
            continue

        prefix_lens = raw_lengths[prefix].astype(np.float64)
        cum_m = np.cumsum(prefix_lens)
        # Estimate elapsed minutes along the prefix strictly from prefix segment lengths and train-only speed.
        elapsed_min = (cum_m / mean_speed_mps) / 60.0
        step_minutes = (float(start_minute) + elapsed_min) % 1440.0
        slots = [max(0, min(TIME_SLOTS - 1, int(m // 30))) for m in step_minutes]

        coords = norm_lonlat[prefix]  # (L, 2)
        tod_norm = (step_minutes / 1440.0).astype(np.float32)[:, None]
        cum_km_norm = np.log1p(cum_m / 1000.0).astype(np.float32)[:, None]
        cont_path = np.concatenate([coords, tod_norm, cum_km_norm], axis=1).astype(np.float32)
        encoded.append((prefix, slots, int(day), cont_path, int(target)))
    return encoded
