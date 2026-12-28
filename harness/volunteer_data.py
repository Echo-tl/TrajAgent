"""Read check-in sessions, fit train-only VOLUNTEER state, and compute JSD evaluation metrics."""
import csv
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


REQUIRED_COLUMNS = ("user_id", "session_id", "utc_time", "poi_id", "longitude", "latitude", "category")
UNKNOWN_CATEGORY = "<UNK_CAT>"
MAX_SEQ_LEN = 64
TIME_SLOTS = 48
GRID_BINS = 16
INTERVAL_EDGES_MIN = np.array([0.0, 5.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 1440.0, np.inf], dtype=np.float64)
DISTANCE_EDGES_KM = np.array([0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, np.inf], dtype=np.float64)


def parse_timestamp(timestamp: str) -> Tuple[float, int, int]:
    """Return (unix_seconds, half_hour_slot [0..47], weekday [0..6])."""
    text = timestamp.strip()
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    slot = max(0, min(TIME_SLOTS - 1, (dt.hour * 60 + dt.minute) // 30))
    return dt.timestamp(), slot, dt.weekday()


def haversine_km(lon1, lat1, lon2, lat2):
    """Great-circle distance of scalars or arrays, in degrees."""
    r_lat1, r_lon1 = np.radians(lat1), np.radians(lon1)
    r_lat2, r_lon2 = np.radians(lat2), np.radians(lon2)
    a = (np.sin((r_lat2 - r_lat1) / 2.0) ** 2
         + np.cos(r_lat1) * np.cos(r_lat2) * np.sin((r_lon2 - r_lon1) / 2.0) ** 2)
    return 12742.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def read_validation_users(path: Path) -> List[int]:
    users: Set[int] = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "user_id" not in reader.fieldnames:
            raise ValueError(f"VOLUNTEER check-in file is missing user_id column: {path}")
        for row in reader:
            users.add(int(row["user_id"]))
    if not users:
        raise ValueError(f"VOLUNTEER validation split has no users: {path}")
    return sorted(users)


def read_sessions(
    path: Path,
    *,
    allowed_users: Optional[Iterable[int]] = None,
    limit: Optional[int] = None,
) -> List[Tuple[int, str, List[Tuple[float, str, int, int, float, float, str]]]]:
    """Return [(user_id, session_id, [(ts_sec, poi_id, slot, weekday, lon, lat, category), ...])]."""
    allowed = set(int(u) for u in allowed_users) if allowed_users is not None else None
    grouped: Dict[Tuple[int, str], List[Tuple[float, str, int, int, float, float, str]]] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(col not in reader.fieldnames for col in REQUIRED_COLUMNS):
            raise ValueError(f"VOLUNTEER check-in file is missing required columns {REQUIRED_COLUMNS}: {path}")
        for row in reader:
            user_id = int(row["user_id"])
            if allowed is not None and user_id not in allowed:
                continue
            session_id = row["session_id"].strip()
            poi_id = row["poi_id"].strip()
            utc_time = row["utc_time"].strip()
            if not session_id or not poi_id or not utc_time:
                raise ValueError(f"VOLUNTEER check-in row has empty identifier/timestamp in {path}")
            lon = float(row["longitude"])
            lat = float(row["latitude"])
            if not (np.isfinite(lon) and np.isfinite(lat)):
                raise ValueError(f"VOLUNTEER check-in row has non-finite coordinates in {path}")
            ts_sec, slot, weekday = parse_timestamp(utc_time)
            cat = (row.get("category") or "").strip() or UNKNOWN_CATEGORY
            key = (user_id, session_id)
            if key not in grouped:
                if limit is not None and len(grouped) >= limit:
                    continue
                grouped[key] = []
            grouped[key].append((ts_sec, poi_id, slot, weekday, lon, lat, cat))

    sessions: List[Tuple[int, str, List[Tuple[float, str, int, int, float, float, str]]]] = []
    for (user_id, session_id), events in grouped.items():
        if len(events) < 2:
            continue
        events.sort(key=lambda item: item[0])
        sessions.append((user_id, session_id, events[-MAX_SEQ_LEN:]))
    if not sessions:
        raise ValueError(f"No valid VOLUNTEER check-in sessions with >=2 visits found in {path}")
    return sessions


def build_training_state(
    train_sessions: Sequence[Tuple[int, str, List[Tuple[float, str, int, int, float, float, str]]]],
) -> Dict[str, object]:
    """Fit vocabularies, spatial grid bounds, and per-user profiles strictly on training sessions."""
    users = sorted({user_id for user_id, _, _ in train_sessions})
    user2idx = {u: i for i, u in enumerate(users)}

    poi_coords_acc: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    poi_cat_counts: Dict[str, Counter] = defaultdict(Counter)
    cats_set: Set[str] = set()

    for _, _, events in train_sessions:
        for _, poi_id, _, _, lon, lat, cat in events:
            poi_coords_acc[poi_id].append((lon, lat))
            poi_cat_counts[poi_id][cat] += 1
            cats_set.add(cat)

    pois = sorted(poi_coords_acc.keys())
    cats = sorted(cats_set)
    # 0 is reserved for padding in embeddings; real POIs are 1..num_pois, categories 1..num_cats
    poi2idx = {p: i + 1 for i, p in enumerate(pois)}
    cat2idx = {c: i + 1 for i, c in enumerate(cats)}

    num_pois = len(pois)
    num_cats = len(cats)
    poi2cat = np.zeros(num_pois + 1, dtype=np.int64)
    poi_coords = np.zeros((num_pois + 1, 2), dtype=np.float32)

    for p, idx in poi2idx.items():
        pts = poi_coords_acc[p]
        poi_coords[idx, 0] = float(np.mean([pt[0] for pt in pts]))
        poi_coords[idx, 1] = float(np.mean([pt[1] for pt in pts]))
        top_cat = poi_cat_counts[p].most_common(1)[0][0]
        poi2cat[idx] = cat2idx[top_cat]

    # Spatial grid bounds fitted strictly on training POIs (for consistent real-vs-gen JSD)
    lons = poi_coords[1:, 0]
    lats = poi_coords[1:, 1]
    lon_min, lon_max = float(lons.min()), float(lons.max())
    lat_min, lat_max = float(lats.min()), float(lats.max())
    if lon_max - lon_min < 1e-6:
        lon_min -= 0.01
        lon_max += 0.01
    if lat_max - lat_min < 1e-6:
        lat_min -= 0.01
        lat_max += 0.01

    poi_grid = np.zeros(num_pois + 1, dtype=np.int64)
    gx = np.clip(((poi_coords[1:, 0] - lon_min) / (lon_max - lon_min) * GRID_BINS).astype(np.int64), 0, GRID_BINS - 1)
    gy = np.clip(((poi_coords[1:, 1] - lat_min) / (lat_max - lat_min) * GRID_BINS).astype(np.int64), 0, GRID_BINS - 1)
    poi_grid[1:] = gx * GRID_BINS + gy

    # User-level aggregate profile strictly from training sessions:
    # [mean_norm_lon, mean_norm_lat, std_norm_lon, std_norm_lat, mean_slot_sin, mean_slot_cos, mean_len_log, mean_gap_log]
    lon_mean, lon_std = float(lons.mean()), max(float(lons.std()), 1e-6)
    lat_mean, lat_std = float(lats.mean()), max(float(lats.std()), 1e-6)
    user_profiles = np.zeros((len(users), 8), dtype=np.float32)
    user_events: Dict[int, List[Tuple[float, float, int]]] = defaultdict(list)
    user_lens: Dict[int, List[int]] = defaultdict(list)
    user_gaps: Dict[int, List[float]] = defaultdict(list)
    user_start_pools: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)

    for user_id, _, events in train_sessions:
        uidx = user2idx[user_id]
        user_lens[uidx].append(len(events))
        first_poi = poi2idx[events[0][1]]
        user_start_pools[uidx].append((first_poi, events[0][2], events[0][3]))
        prev_ts = None
        for ts_sec, _, slot, _, lon, lat, _ in events:
            user_events[uidx].append((lon, lat, slot))
            if prev_ts is not None:
                user_gaps[uidx].append(math.log1p(max(0.0, (ts_sec - prev_ts) / 60.0)))
            prev_ts = ts_sec

    for uidx in range(len(users)):
        ev = user_events[uidx]
        u_lons = np.array([(x[0] - lon_mean) / lon_std for x in ev], dtype=np.float32)
        u_lats = np.array([(x[1] - lat_mean) / lat_std for x in ev], dtype=np.float32)
        angles = np.array([2.0 * math.pi * x[2] / TIME_SLOTS for x in ev], dtype=np.float32)
        user_profiles[uidx, 0] = float(u_lons.mean())
        user_profiles[uidx, 1] = float(u_lats.mean())
        user_profiles[uidx, 2] = float(u_lons.std())
        user_profiles[uidx, 3] = float(u_lats.std())
        user_profiles[uidx, 4] = float(np.sin(angles).mean())
        user_profiles[uidx, 5] = float(np.cos(angles).mean())
        user_profiles[uidx, 6] = float(np.mean([math.log1p(n) for n in user_lens[uidx]]))
        user_profiles[uidx, 7] = float(np.mean(user_gaps[uidx])) if user_gaps[uidx] else 0.0

    return {
        "user2idx": user2idx,
        "poi2idx": poi2idx,
        "cat2idx": cat2idx,
        "poi2cat": poi2cat,
        "poi_coords": poi_coords,
        "poi_grid": poi_grid,
        "user_profiles": user_profiles,
        "user_start_pools": dict(user_start_pools),
        "num_users": len(users),
        "num_pois": num_pois,
        "num_cats": num_cats,
        "num_grid_cells": GRID_BINS * GRID_BINS,
    }


def encode_sessions(
    sessions: Sequence[Tuple[int, str, List[Tuple[float, str, int, int, float, float, str]]]],
    state: Dict[str, object],
    *,
    strict_train: bool = False,
) -> List[Tuple[int, List[int], List[int], List[int], List[int], List[float]]]:
    """Encode sessions into (user_idx, loc_ids, time_slots, weekdays, cat_ids, log_delta_mins)."""
    user2idx = state["user2idx"]
    poi2idx = state["poi2idx"]
    poi2cat = state["poi2cat"]

    encoded = []
    for user_id, _, events in sessions:
        if user_id not in user2idx:
            if strict_train:
                raise ValueError(f"Training user {user_id} missing from vocabulary.")
            continue
        uidx = user2idx[user_id]
        filtered = []
        for ts_sec, poi_id, slot, weekday, _, _, _ in events:
            pidx = poi2idx.get(poi_id)
            if pidx is None:
                if strict_train:
                    raise ValueError(f"Training POI {poi_id} missing from vocabulary.")
                continue
            filtered.append((ts_sec, pidx, slot, weekday, int(poi2cat[pidx])))
        if len(filtered) < 2:
            continue
        locs = [item[1] for item in filtered]
        slots = [item[2] for item in filtered]
        weekdays = [item[3] for item in filtered]
        cats = [item[4] for item in filtered]
        log_deltas = [0.0]
        for prev, cur in zip(filtered[:-1], filtered[1:]):
            dt_min = max(0.0, min(1440.0, (cur[0] - prev[0]) / 60.0))
            log_deltas.append(math.log1p(dt_min))
        encoded.append((uidx, locs, slots, weekdays, cats, log_deltas))
    return encoded


def _js_divergence(counts_p: np.ndarray, counts_q: np.ndarray) -> float:
    """Compute Jensen-Shannon divergence (natural log, bounded in [0, ln(2)]) with identical normalization."""
    p = np.asarray(counts_p, dtype=np.float64)
    q = np.asarray(counts_q, dtype=np.float64)
    p_sum = p.sum()
    q_sum = q.sum()
    if p_sum <= 0.0 and q_sum <= 0.0:
        return 0.0
    eps = 1e-12
    p = (p + eps) / (p_sum + eps * len(p))
    q = (q + eps) / (q_sum + eps * len(q))
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    val = 0.5 * (kl_pm + kl_qm)
    return float(max(0.0, val))


def _extract_distributions(
    sequences: Sequence[Tuple[Sequence[int], Sequence[int], Sequence[float]]],
    poi_grid: np.ndarray,
    poi_coords: np.ndarray,
    poi2cat: np.ndarray,
    num_grid_cells: int,
    num_cats: int,
) -> Dict[str, np.ndarray]:
    lengths = np.array([len(item[0]) for item in sequences], dtype=np.int64)
    locs = np.concatenate([np.asarray(item[0], dtype=np.int64) for item in sequences])
    slots = np.concatenate([np.asarray(item[1], dtype=np.int64) for item in sequences])
    log_deltas = np.concatenate([np.asarray(item[2], dtype=np.float64) for item in sequences])
    known = (locs >= 1) & (locs < len(poi_grid))
    grid_hist = np.bincount(poi_grid[locs[known]], minlength=num_grid_cells).astype(np.float64)
    cat_hist = np.bincount(poi2cat[locs[known]], minlength=num_cats + 1).astype(np.float64)
    time_hist = np.bincount(slots % TIME_SLOTS, minlength=TIME_SLOTS).astype(np.float64)

    # Steps that continue a sequence, i.e. every position except each sequence's first.
    later = np.ones(len(locs), dtype=bool)
    later[np.cumsum(lengths) - lengths] = False
    later = np.flatnonzero(later)
    intervals = np.maximum(0.0, np.expm1(log_deltas[later]))
    later = later[known[later] & known[later - 1]]
    start, end = (poi_coords[locs[i]].astype(np.float64) for i in (later - 1, later))
    distances = haversine_km(start[:, 0], start[:, 1], end[:, 0], end[:, 1])

    int_hist, _ = np.histogram(intervals, bins=INTERVAL_EDGES_MIN)
    dist_hist, _ = np.histogram(distances, bins=DISTANCE_EDGES_KM)
    return {
        "loc": grid_hist,
        "time": time_hist,
        "interval": int_hist.astype(np.float64),
        "distance": dist_hist.astype(np.float64),
        "cat": cat_hist[1:],
    }


def real_distributions(real_sequences, state) -> Dict[str, np.ndarray]:
    return _extract_distributions(real_sequences, state["poi_grid"], state["poi_coords"], state["poi2cat"],
                                  state["num_grid_cells"], state["num_cats"])


def compute_jsd_metrics(
    real_sequences: Sequence[Tuple[Sequence[int], Sequence[int], Sequence[float]]],
    gen_sequences: Sequence[Tuple[Sequence[int], Sequence[int], Sequence[float]]],
    state: Dict[str, object],
    real_dist: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, float]:
    """Compare real vs generated activity trajectories with identical binning and normalization.

    Pass real_dist from real_distributions to avoid recounting the same real trajectories."""
    if real_dist is None:
        real_dist = real_distributions(real_sequences, state)
    gen_dist = _extract_distributions(
        gen_sequences,
        state["poi_grid"],
        state["poi_coords"],
        state["poi2cat"],
        state["num_grid_cells"],
        state["num_cats"],
    )
    jsd_loc = _js_divergence(real_dist["loc"], gen_dist["loc"])
    jsd_time = _js_divergence(real_dist["time"], gen_dist["time"])
    jsd_interval = _js_divergence(real_dist["interval"], gen_dist["interval"])
    jsd_distance = _js_divergence(real_dist["distance"], gen_dist["distance"])
    jsd_cat = _js_divergence(real_dist["cat"], gen_dist["cat"])
    jsd_mean = 0.25 * (jsd_loc + jsd_time + jsd_interval + jsd_distance)
    return {
        "JSD": jsd_mean,
        "JSD_loc": jsd_loc,
        "JSD_time": jsd_time,
        "JSD_interval": jsd_interval,
        "JSD_distance": jsd_distance,
        "JSD_cat": jsd_cat,
    }


def select_training_users(sessions, count):
    """Use a stable, nested sample independent of training seed and CSV order."""
    import hashlib
    users = {row[0] for row in sessions}
    return set(sorted(users, key=lambda uid: hashlib.sha256(f"volunteer-nyc:{uid}".encode()).digest())[:count])
