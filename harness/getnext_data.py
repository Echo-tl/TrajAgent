"""Read prepared check-in sessions and build leakage-free GETNext graphs without importing torch."""
import csv
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


REQUIRED_COLUMNS = ("user_id", "session_id", "utc_time", "poi_id", "longitude", "latitude", "category")
UNKNOWN_CATEGORY = "<UNK_CAT>"
MAX_SEQ_LEN = 500


def parse_norm_in_day_time(timestamp: str) -> float:
    text = timestamp.strip()
    if len(text) >= 19 and text[10] in ("T", " ") and text[13] == ":" and text[16] == ":":
        hour = int(text[11:13])
        minute = int(text[14:16])
        second = int(text[17:19])
        return (hour * 3600 + minute * 60 + second) / 86400.0
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return (parsed.hour * 3600 + parsed.minute * 60 + parsed.second) / 86400.0


def read_validation_users(path: Path) -> List[int]:
    users: Set[int] = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "user_id" not in reader.fieldnames:
            raise ValueError(f"GETNext check-in file is missing user_id column: {path}")
        for row in reader:
            users.add(int(row["user_id"]))
    if not users:
        raise ValueError(f"GETNext validation split has no users: {path}")
    return sorted(users)


def read_sessions(
    path: Path,
    *,
    allowed_users: Optional[Iterable[int]] = None,
    limit: Optional[int] = None,
) -> List[Tuple[int, str, List[Tuple[str, float, float, float, str]]]]:
    """Return ordered list of (user_id, session_id, [(poi_id, norm_time, lon, lat, category), ...])."""
    allowed = set(int(u) for u in allowed_users) if allowed_users is not None else None
    grouped: Dict[str, Tuple[int, List[Tuple[str, str, float, float, float, str]]]] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(col not in reader.fieldnames for col in REQUIRED_COLUMNS):
            raise ValueError(f"GETNext check-in file is missing required columns {REQUIRED_COLUMNS}: {path}")
        for row in reader:
            user_id = int(row["user_id"])
            if allowed is not None and user_id not in allowed:
                continue
            session_id = row["session_id"].strip()
            poi_id = row["poi_id"].strip()
            utc_time = row["utc_time"].strip()
            if not session_id or not poi_id or not utc_time:
                raise ValueError(f"GETNext check-in row has empty identifier/timestamp in {path}")
            lon = float(row["longitude"])
            lat = float(row["latitude"])
            if not (np.isfinite(lon) and np.isfinite(lat)):
                raise ValueError(f"GETNext check-in row has non-finite coordinates in {path}")
            norm_time = parse_norm_in_day_time(utc_time)
            cat = (row.get("category") or "").strip() or UNKNOWN_CATEGORY
            if session_id not in grouped:
                if limit is not None and len(grouped) >= limit:
                    continue
                grouped[session_id] = (user_id, [])
            grouped[session_id][1].append((utc_time, poi_id, norm_time, lon, lat, cat))

    sessions: List[Tuple[int, str, List[Tuple[str, float, float, float, str]]]] = []
    for session_id, (user_id, events) in grouped.items():
        if len(events) < 2:
            continue
        events.sort(key=lambda item: item[0])
        trimmed = events[-MAX_SEQ_LEN:]
        sessions.append((user_id, session_id, [(p, t, x, y, c) for _, p, t, x, y, c in trimmed]))
    if not sessions:
        raise ValueError(f"No valid GETNext sessions with >=2 check-ins found in {path}")
    return sessions


def build_training_graph(
    train_sessions: Sequence[Tuple[int, str, List[Tuple[str, float, float, float, str]]]],
) -> Dict[str, object]:
    """Fit vocabularies, node features, and random-walk normalized graph strictly on training sessions."""
    users = sorted({user_id for user_id, _, _ in train_sessions})
    user2idx = {user_id: idx for idx, user_id in enumerate(users)}

    poi_counts: Counter = Counter()
    poi_meta: Dict[str, Tuple[str, float, float]] = {}
    edge_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    cats_set: Set[str] = set()

    for _, _, events in train_sessions:
        prev_poi: Optional[str] = None
        for poi_id, _, lon, lat, cat in events:
            poi_counts[poi_id] += 1
            if poi_id not in poi_meta:
                poi_meta[poi_id] = (cat, lat, lon)
            cats_set.add(cat)
            if prev_poi is not None:
                edge_counts[(prev_poi, poi_id)] += 1
            prev_poi = poi_id

    pois = sorted(poi_counts.keys())
    cats = sorted(cats_set)
    poi2idx = {poi_id: idx for idx, poi_id in enumerate(pois)}
    cat2idx = {cat: idx for idx, cat in enumerate(cats)}

    num_pois = len(pois)
    num_cats = len(cats)
    poi2cat = np.zeros(num_pois, dtype=np.int64)
    raw_numeric = np.zeros((num_pois, 3), dtype=np.float32)  # checkin_cnt, lat, lon

    for idx, poi_id in enumerate(pois):
        cat, lat, lon = poi_meta[poi_id]
        poi2cat[idx] = cat2idx[cat]
        raw_numeric[idx, 0] = float(poi_counts[poi_id])
        raw_numeric[idx, 1] = float(lat)
        raw_numeric[idx, 2] = float(lon)

    means = raw_numeric.mean(axis=0, keepdims=True)
    stds = raw_numeric.std(axis=0, keepdims=True)
    stds = np.where(stds < 1e-6, 1.0, stds)
    norm_numeric = (raw_numeric - means) / stds

    # Feature layout matches upstream GETNext: [checkin_cnt, one_hot(cat), latitude, longitude]
    node_features = np.zeros((num_pois, num_cats + 3), dtype=np.float32)
    node_features[:, 0] = norm_numeric[:, 0]
    node_features[np.arange(num_pois), 1 + poi2cat] = 1.0
    node_features[:, 1 + num_cats:] = norm_numeric[:, 1:]

    # Build hat_rw_normd_lap_mat = (D + I)^{-1} (A + I) in sparse COO + CSR form.
    row_edges: List[Dict[int, float]] = [{i: 1.0} for i in range(num_pois)]
    for (src_poi, dst_poi), weight in edge_counts.items():
        u = poi2idx[src_poi]
        v = poi2idx[dst_poi]
        row_edges[u][v] = row_edges[u].get(v, 0.0) + float(weight)

    row_ptr = np.zeros(num_pois + 1, dtype=np.int64)
    col_list: List[int] = []
    val_list: List[float] = []
    row_list: List[int] = []

    for u in range(num_pois):
        nbrs = row_edges[u]
        deg = sum(nbrs.values())
        inv_deg = 1.0 / deg
        for v in sorted(nbrs.keys()):
            row_list.append(u)
            col_list.append(v)
            val_list.append(nbrs[v] * inv_deg)
        row_ptr[u + 1] = len(col_list)

    return {
        "user2idx": user2idx,
        "poi2idx": poi2idx,
        "cat2idx": cat2idx,
        "poi2cat": poi2cat,
        "node_features": node_features,
        "adj_rows": np.asarray(row_list, dtype=np.int64),
        "adj_cols": np.asarray(col_list, dtype=np.int64),
        "adj_vals": np.asarray(val_list, dtype=np.float32),
        "csr_row_ptr": row_ptr,
        "num_users": len(users),
        "num_pois": num_pois,
        "num_cats": num_cats,
        "num_edges": len(edge_counts),
    }


def encode_sessions(
    sessions: Sequence[Tuple[int, str, List[Tuple[str, float, float, float, str]]]],
    user2idx: Dict[int, int],
    poi2idx: Dict[str, int],
    poi2cat: np.ndarray,
    *,
    strict_train: bool = False,
) -> List[Tuple[int, List[int], List[float], List[int], List[int], List[float], List[int]]]:
    """Encode sessions into (user_idx, in_poi, in_time, in_cat, out_poi, out_time, out_cat)."""
    encoded = []
    for user_id, _, events in sessions:
        if user_id not in user2idx:
            if strict_train:
                raise ValueError(f"Training user {user_id} missing from vocabulary.")
            continue
        user_idx = user2idx[user_id]
        filtered = []
        for poi_id, norm_time, _, _, _ in events:
            poi_idx = poi2idx.get(poi_id)
            if poi_idx is None:
                if strict_train:
                    raise ValueError(f"Training POI {poi_id} missing from vocabulary.")
                continue
            filtered.append((poi_idx, norm_time, int(poi2cat[poi_idx])))
        if len(filtered) < 2:
            continue
        in_poi = [x[0] for x in filtered[:-1]]
        in_time = [x[1] for x in filtered[:-1]]
        in_cat = [x[2] for x in filtered[:-1]]
        out_poi = [x[0] for x in filtered[1:]]
        out_time = [x[1] for x in filtered[1:]]
        out_cat = [x[2] for x in filtered[1:]]
        encoded.append((user_idx, in_poi, in_time, in_cat, out_poi, out_time, out_cat))
    return encoded
