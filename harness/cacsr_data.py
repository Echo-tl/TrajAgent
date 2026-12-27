"""Read check-in sessions, build leakage-free CACSR inputs, prepare Gowalla cohorts, and run train-only DA."""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .schemas import LEGACY_DA_OPERATOR_NAMES, PAPER_DA_OPERATOR_NAMES, ToolResult
from .splits import digest, inputs_at


REQUIRED_COLUMNS = ("user_id", "session_id", "utc_time", "poi_id", "longitude", "latitude", "category")
PAD_IDX = 0
MASK_IDX = 1
MASK_POI_TOKEN = "<MASK_POI>"
TIME_SLOTS = 48
MAX_SEQ_LEN = 200


def parse_timestamp(timestamp: str) -> Tuple[float, int, int]:
    """Return (unix_seconds, half_hour_slot [0..47], weekday [0..6])."""
    text = timestamp.strip()
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    slot = max(0, min(TIME_SLOTS - 1, (dt.hour * 60 + dt.minute) // 30))
    return dt.timestamp(), slot, dt.weekday()


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r_lat1, r_lon1 = math.radians(lat1), math.radians(lon1)
    r_lat2, r_lon2 = math.radians(lat2), math.radians(lon2)
    dlat = r_lat2 - r_lat1
    dlon = r_lon2 - r_lon1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(r_lat1) * math.cos(r_lat2) * math.sin(dlon / 2.0) ** 2
    return 12742.0 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def read_validation_users(path: Path) -> List[int]:
    users: Set[int] = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "user_id" not in reader.fieldnames:
            raise ValueError(f"CACSR check-in file is missing user_id column: {path}")
        for row in reader:
            users.add(int(row["user_id"]))
    if not users:
        raise ValueError(f"CACSR validation split has no users: {path}")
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
            raise ValueError(f"CACSR check-in file is missing required columns {REQUIRED_COLUMNS}: {path}")
        for row in reader:
            user_id = int(row["user_id"])
            if allowed is not None and user_id not in allowed:
                continue
            session_id = row["session_id"].strip()
            poi_id = row["poi_id"].strip()
            utc_time = row["utc_time"].strip()
            if not session_id or not poi_id or not utc_time:
                raise ValueError(f"CACSR check-in row has empty identifier/timestamp in {path}")
            lon = float(row["longitude"])
            lat = float(row["latitude"])
            if not (np.isfinite(lon) and np.isfinite(lat)):
                raise ValueError(f"CACSR check-in row has non-finite coordinates in {path}")
            ts_sec, slot, weekday = parse_timestamp(utc_time)
            cat = (row.get("category") or "").strip()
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
        raise ValueError(f"No valid CACSR check-in sessions with >=2 visits found in {path}")
    return sessions


def compute_training_profile(
    train_sessions: Sequence[Tuple[int, str, List[Tuple[float, str, int, int, float, float, str]]]],
) -> Dict[str, Optional[float]]:
    """Aggregate train-only statistics matching TrajRSI data_summary for the DA/PO Agent."""
    lengths: List[int] = []
    gaps: List[float] = []
    distances: List[float] = []
    visits: Counter = Counter()
    seen_by_user: Dict[int, Set[str]] = defaultdict(set)
    repeats = 0
    for user_id, _, events in train_sessions:
        lengths.append(len(events))
        seen = seen_by_user[user_id]
        for _, poi_id, _, _, _, _, _ in events:
            visits[poi_id] += 1
            if poi_id in seen:
                repeats += 1
            seen.add(poi_id)
        for prev, cur in zip(events[:-1], events[1:]):
            gap = cur[0] - prev[0]
            if gap >= 0:
                gaps.append(gap)
            distances.append(haversine_km(prev[4], prev[5], cur[4], cur[5]))
    total = sum(lengths)
    num_users = len(seen_by_user)
    return {
        "users": num_users,
        "sessions": len(lengths),
        "visits": total,
        "unique_pois": len(visits),
        "median_session_length": median(lengths) if lengths else None,
        "visits_per_user": total / num_users if num_users else None,
        "repeat_visit_rate": repeats / total if total else None,
        "singleton_poi_fraction": sum(v == 1 for v in visits.values()) / len(visits) if visits else None,
        "gap_count": len(gaps),
        "mean_gap_seconds": mean(gaps) if gaps else None,
        "std_gap_seconds": pstdev(gaps) if gaps else None,
        "median_step_km": median(distances) if distances else None,
    }


def build_vocabularies(
    train_sessions: Sequence[Tuple[int, str, List[Tuple[float, str, int, int, float, float, str]]]],
) -> Dict[str, object]:
    """Fit user and POI vocabularies strictly on original training sessions (0=pad, 1=mask, 2..N+1=POIs)."""
    users = sorted({user_id for user_id, _, _ in train_sessions})
    user2idx = {u: i for i, u in enumerate(users)}
    pois = sorted({poi_id for _, _, events in train_sessions for _, poi_id, _, _, _, _, _ in events if poi_id != MASK_POI_TOKEN})
    poi2idx = {MASK_POI_TOKEN: MASK_IDX}
    for i, poi_id in enumerate(pois):
        poi2idx[poi_id] = i + 2
    return {
        "user2idx": user2idx,
        "poi2idx": poi2idx,
        "num_users": len(users),
        "num_pois": len(pois),
        "vocab_size": len(pois) + 2,  # 0=pad, 1=mask, 2..num_pois+1=real POIs
    }


def encode_sessions(
    sessions: Sequence[Tuple[int, str, List[Tuple[float, str, int, int, float, float, str]]]],
    vocab: Dict[str, object],
    *,
    strict_train: bool = False,
) -> List[Tuple[int, List[int], List[int], List[int], List[float], List[float], int]]:
    """Encode sessions into (user_idx, prefix_locs, prefix_slots, prefix_weekdays, log_dt, log_dist, target_poi_cls).

    Target class is 0..num_pois-1 (i.e. poi_idx - 2), strictly excluded from the Bi-LSTM input prefix.
    """
    user2idx = vocab["user2idx"]
    poi2idx = vocab["poi2idx"]
    encoded = []
    for user_id, _, events in sessions:
        if user_id not in user2idx:
            if strict_train:
                raise ValueError(f"Training user {user_id} missing from vocabulary.")
            continue
        uidx = user2idx[user_id]
        # An unseen destination cannot be replaced by an earlier known POI.
        if not strict_train and (not events or events[-1][1] not in poi2idx):
            continue
        filtered = []
        for ts_sec, poi_id, slot, weekday, lon, lat, _ in events:
            pidx = poi2idx.get(poi_id)
            if pidx is None:
                if strict_train:
                    raise ValueError(f"Training POI {poi_id} missing from vocabulary.")
                continue
            filtered.append((ts_sec, pidx, slot, weekday, lon, lat))
        if len(filtered) < 2:
            continue
        # Target must be a real POI (not PAD or MASK)
        target_pidx = filtered[-1][1]
        if target_pidx < 2:
            continue
        prefix = filtered[:-1]
        locs = [item[1] for item in prefix]
        slots = [item[2] for item in prefix]
        weekdays = [item[3] for item in prefix]
        log_dts = [0.0]
        log_dists = [0.0]
        for prev, cur in zip(prefix[:-1], prefix[1:]):
            dt_min = max(0.0, min(1440.0, (cur[0] - prev[0]) / 60.0))
            dist_km = haversine_km(prev[4], prev[5], cur[4], cur[5])
            log_dts.append(math.log1p(dt_min))
            log_dists.append(math.log1p(min(dist_km, 200.0)))
        encoded.append((uidx, locs, slots, weekdays, log_dts, log_dists, target_pidx - 2))
    return encoded


def _pick_gap_indices(times: Sequence[float], count: int, time_sort: str) -> List[int]:
    if len(times) <= 1 or count <= 0:
        return []
    gaps = [(abs(times[i + 1] - times[i]), i) for i in range(len(times) - 1)]
    gaps.sort(key=lambda item: (item[0], item[1]), reverse=(time_sort == "maximum"))
    return [idx for _, idx in gaps[:count]]


def _format_utc(ts_sec: float) -> str:
    return datetime.fromtimestamp(int(round(ts_sec)), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def augment_checkin_csv(
    source_csv: Path,
    dest_csv: Path,
    action,
    *,
    seed: int = 0,
) -> ToolResult:
    """Apply a deterministic, train-only check-in DA operator to a CACSR training CSV."""
    operator_name = getattr(action, "operator", "Ti-crop")
    if operator_name not in LEGACY_DA_OPERATOR_NAMES and operator_name not in PAPER_DA_OPERATOR_NAMES:
        raise ValueError(f"Unsupported DA operator: {operator_name}")

    sessions = read_sessions(source_csv)
    rng = random.Random(seed)
    length = int(getattr(action, "length", 3))
    ratio = float(getattr(action, "ratio", 0.2))
    time_sort = str(getattr(action, "time_sort", "minimum"))
    subset_n_times = int(getattr(action, "subset_split_n_times", None) or 2)

    # Build train-only POI pool, coordinates, and co-occurrence metadata (never touches val/test).
    train_pois: List[str] = []
    seen_pois: Set[str] = set()
    poi_meta: Dict[str, Tuple[float, float, str]] = {}
    poi_sessions: Dict[str, List[Set[str]]] = defaultdict(list)
    visited: Dict[int, Set[str]] = defaultdict(set)
    sampling = operator_name.partition("_")[2]

    for user_id, _, events in sessions:
        if sampling == "memorybased":
            s_pois = {e[1] for e in events}
            for p in s_pois:
                poi_sessions[p].append(s_pois)
        for _, poi_id, _, _, lon, lat, cat in events:
            if sampling == "unvisited":
                visited[user_id].add(poi_id)
            if poi_id not in seen_pois:
                seen_pois.add(poi_id)
                train_pois.append(poi_id)
                poi_meta[poi_id] = (lon, lat, cat)

    @lru_cache(maxsize=None)
    def nearest_pois(anchor: str) -> List[str]:
        counts = Counter(p for s_pois in poi_sessions[anchor] for p in s_pois if p != anchor)
        maximum = max(counts.values(), default=0)
        return sorted(p for p, c in counts.items() if c == maximum)

    def choose_poi(anchor: str, pool: Sequence[str], replace: bool) -> Optional[str]:
        candidates = nearest_pois(anchor) if sampling == "memorybased" else pool
        if not candidates:
            return None
        chosen = rng.choice(candidates)
        if replace and chosen == anchor:
            return candidates[(candidates.index(chosen) + 1) % len(candidates)] if len(candidates) > 1 else None
        return chosen

    output_sessions: List[Tuple[int, str, List[Tuple[float, str, float, float, str]]]] = []
    changed = 0
    extra_views = 0

    for user_id, session_id, events in sessions:
        raw_events = [(e[0], e[1], e[4], e[5], e[6]) for e in events]
        seq_len = len(raw_events)
        times = [e[0] for e in raw_events]

        if operator_name == "subset-split":
            output_sessions.append((user_id, session_id, raw_events))
            max_drop = seq_len - 2
            if max_drop > 0:
                changed += 1
                for view_idx in range(subset_n_times):
                    # Keep the last check-in (prediction target) and drop from prefix positions.
                    prefix_len = seq_len - 1
                    dropped = [pos for pos in range(prefix_len) if rng.random() < ratio]
                    if not dropped:
                        dropped = [rng.randrange(prefix_len)]
                    removed = set(rng.sample(dropped, max_drop) if len(dropped) > max_drop else dropped)
                    sub = [pt for pos, pt in enumerate(raw_events) if pos not in removed]
                    if len(sub) >= 2:
                        output_sessions.append((user_id, f"{session_id}__sub{view_idx}", sub))
                        extra_views += 1
            continue

        if operator_name == "Ti-crop":
            if seq_len > length:
                windows = []
                for start in range(seq_len - length + 1):
                    w_times = times[start : start + length]
                    diffs = [w_times[i + 1] - w_times[i] for i in range(len(w_times) - 1)]
                    var = float(np.var(diffs)) if diffs else 0.0
                    windows.append((var, start))
                windows.sort(key=lambda item: (item[0], item[1]), reverse=(time_sort == "maximum"))
                start = windows[0][1]
                cropped = raw_events[start : start + length]
                output_sessions.append((user_id, session_id, cropped))
                changed += 1
            else:
                output_sessions.append((user_id, session_id, raw_events))
            continue

        if operator_name == "Ti-delete":
            max_rem = seq_len - 2
            if max_rem > 0:
                n_del = max(1, min(max_rem, int(round(seq_len * ratio))))
                drop = set(_pick_gap_indices(times[:-1], n_del, time_sort))
                if not drop:
                    drop = {0}
                kept = [pt for i, pt in enumerate(raw_events) if i not in drop]
                if len(kept) >= 2 and kept != raw_events:
                    output_sessions.append((user_id, session_id, kept))
                    changed += 1
                    continue
            output_sessions.append((user_id, session_id, raw_events))
            continue

        if operator_name == "Ti-reorder":
            prefix = list(raw_events[:-1])
            target = raw_events[-1]
            p_len = len(prefix)
            sub_len = max(2, min(p_len, int(round(p_len * ratio))))
            if p_len >= 2 and sub_len >= 2:
                p_times = times[:-1]
                windows = [
                    (abs(p_times[start + sub_len - 1] - p_times[start]), start)
                    for start in range(p_len - sub_len + 1)
                ]
                windows.sort(key=lambda item: (item[0], item[1]), reverse=(time_sort == "maximum"))
                start = windows[0][1]
                sub = prefix[start : start + sub_len]
                shuffled = list(sub)
                rng.shuffle(shuffled)
                if shuffled == sub:
                    shuffled = list(reversed(sub))
                if shuffled != sub:
                    reordered = [(orig[0], moved[1], moved[2], moved[3], moved[4]) for orig, moved in zip(sub, shuffled)]
                    output_sessions.append((user_id, session_id, prefix[:start] + reordered + prefix[start + sub_len :] + [target]))
                    changed += 1
                    continue
            output_sessions.append((user_id, session_id, raw_events))
            continue

        if operator_name == "Ti-mask":
            prefix = list(raw_events[:-1])
            target = raw_events[-1]
            p_len = len(prefix)
            n_mask = max(1, min(p_len, int(round(p_len * ratio))))
            targets = _pick_gap_indices(times[:-1], n_mask, time_sort) if p_len > 1 else [0]
            if targets:
                for idx in targets:
                    ts, _, lon, lat, cat = prefix[idx]
                    prefix[idx] = (ts, MASK_POI_TOKEN, lon, lat, cat)
                output_sessions.append((user_id, session_id, prefix + [target]))
                changed += 1
                continue
            output_sessions.append((user_id, session_id, raw_events))
            continue

        choices = [p for p in train_pois if p not in visited[user_id]] if sampling == "unvisited" else train_pois
        if operator_name.startswith("Ti-replace"):
            prefix = list(raw_events[:-1])
            target = raw_events[-1]
            p_len = len(prefix)
            n_rep = max(1, min(p_len, int(round(p_len * ratio))))
            targets = _pick_gap_indices(times[:-1], n_rep, time_sort) if p_len > 1 else [0]
            did_change = False
            for idx in targets:
                alt = choose_poi(prefix[idx][1], choices, replace=True)
                if alt is not None:
                    lon, lat, cat = poi_meta[alt]
                    prefix[idx] = (prefix[idx][0], alt, lon, lat, cat)
                    did_change = True
            output_sessions.append((user_id, session_id, prefix + [target]))
            if did_change:
                changed += 1
            continue

        if operator_name.startswith("Ti-insert"):
            room = MAX_SEQ_LEN - seq_len
            if room > 0 and seq_len >= 2:
                n_ins = max(1, min(room, int(round(seq_len * ratio))))
                positions = sorted(_pick_gap_indices(times, n_ins, time_sort), reverse=True)
                new_events = list(raw_events)
                inserted_any = False
                for pos in positions:
                    alt = choose_poi(raw_events[pos][1], choices, replace=False)
                    if alt is None:
                        continue
                    lon, lat, cat = poi_meta[alt]
                    ts = 0.5 * (times[pos] + times[pos + 1]) if sampling else times[pos]
                    new_events.insert(pos + 1, (ts, alt, lon, lat, cat))
                    inserted_any = True
                output_sessions.append((user_id, session_id, new_events))
                if inserted_any:
                    changed += 1
                continue
            output_sessions.append((user_id, session_id, raw_events))

    if changed == 0:
        raise ValueError(f"{operator_name} produced no modified training sessions.")

    dest_csv.parent.mkdir(parents=True, exist_ok=True)
    with dest_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(REQUIRED_COLUMNS)
        for user_id, session_id, evs in output_sessions:
            for ts_sec, poi_id, lon, lat, cat in evs:
                writer.writerow([user_id, session_id, _format_utc(ts_sec), poi_id, lon, lat, cat])

    data = {"operator": operator_name, "changed_sessions": changed, "total_sessions": len(output_sessions)}
    if extra_views:
        data["training_views"] = extra_views
    return ToolResult(
        summary=f"{operator_name} augmented {changed} training sessions ({len(output_sessions)} total).",
        data=data,
    )


def prepare_gowalla(
    root: Path,
    *,
    threshold_users: int = 500,
    user_freq: int = 10,
    loc_freq: int = 10,
    min_session_len: int = 2,
) -> Dict[str, object]:
    """Build frozen 500-user Gowalla cohort & _splits_v2/gowalla_CACSR.json strictly from train.csv."""
    inputs = inputs_at(root)
    original = inputs / "gowalla/global"
    source = inputs / "_splits_v2/input_format/gowalla/CACSR"
    source.mkdir(parents=True, exist_ok=True)

    train_user_counts: Counter = Counter()
    train_sessions: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    with (original / "train.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            u = row["user_id"].strip()
            s = row["session_id"].strip()
            p = row["poi_id"].strip()
            train_user_counts[u] += 1
            train_sessions[(u, s)].append(p)

    selected_users = {
        u
        for u, cnt in sorted(train_user_counts.items(), key=lambda kv: (-kv[1], int(kv[0])))[:threshold_users]
        if cnt >= user_freq
    }
    poi_counts: Counter = Counter(
        p for (u, _), visits in train_sessions.items() if u in selected_users for p in visits
    )
    good_pois = {p for p, cnt in poi_counts.items() if cnt >= loc_freq}
    active_users = {
        u
        for (u, _), visits in train_sessions.items()
        if u in selected_users and sum(p in good_pois for p in visits) >= min_session_len
    }

    split_stats: Dict[str, Dict[str, int]] = {}
    session_keys_by_role: Dict[str, Set[Tuple[str, str]]] = {}

    for role in ("train", "val", "test"):
        grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
        with (original / f"{role}.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fieldnames = list(reader.fieldnames or REQUIRED_COLUMNS)
            for row in reader:
                u = row["user_id"].strip()
                p = row["poi_id"].strip()
                if u in active_users and p in good_pois:
                    grouped[(u, row["session_id"].strip())].append(row)

        kept_keys: Set[Tuple[str, str]] = set()
        kept_users: Set[int] = set()
        kept_pois: Set[str] = set()
        kept_rows = 0
        with (source / f"{role}.csv").open("w", encoding="utf-8", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            for key, rows in grouped.items():
                if len(rows) < min_session_len:
                    continue
                writer.writerows(rows)
                kept_keys.add(key)
                kept_users.add(int(key[0]))
                kept_rows += len(rows)
                for row in rows:
                    kept_pois.add(row["poi_id"].strip())
        session_keys_by_role[role] = kept_keys
        split_stats[role] = {
            "users": len(kept_users),
            "sessions": len(kept_keys),
            "rows": kept_rows,
            **({"pois": len(kept_pois)} if role == "train" else {}),
        }

    if session_keys_by_role["train"] & session_keys_by_role["val"]:
        raise ValueError("Gowalla train and val sessions overlap.")
    if session_keys_by_role["train"] & session_keys_by_role["test"]:
        raise ValueError("Gowalla train and test sessions overlap.")
    if session_keys_by_role["val"] & session_keys_by_role["test"]:
        raise ValueError("Gowalla val and test sessions overlap.")

    val_users = read_validation_users(source / "val.csv")
    perm = np.random.default_rng(42).permutation(val_users).tolist()
    cut = len(perm) * 6 // 10
    if cut < 1 or cut >= len(perm):
        raise ValueError("Need at least two validation users for Gowalla inner/evolve split.")
    inner_users = sorted(int(u) for u in perm[:cut])
    evolve_users = sorted(int(u) for u in perm[cut:])

    files = {role: f"{role}.csv" for role in ("train", "val", "test")}
    document = {
        "inner": inner_users,
        "evolve": [evolve_users],
        "sha256": {role: digest(source / name) for role, name in files.items()},
    }
    raw = json.dumps(document, separators=(",", ":")).encode("utf-8")
    manifest_sha = hashlib.sha256(raw).hexdigest()
    manifest_name = "gowalla_CACSR.json"
    target = inputs / "_splits_v2" / manifest_name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)

    inner_set = set(inner_users)
    evolve_set = set(evolve_users)
    val_sessions = read_sessions(source / "val.csv")
    inner_sessions = [s for s in val_sessions if s[0] in inner_set]
    evolve_sessions = [s for s in val_sessions if s[0] in evolve_set]
    split_stats["val"].update(
        {
            "inner_users": len(inner_users),
            "inner_sessions": len(inner_sessions),
            "inner_rows": sum(len(s[2]) for s in inner_sessions),
            "evolve_users": len(evolve_users),
            "evolve_sessions": len(evolve_sessions),
            "evolve_rows": sum(len(s[2]) for s in evolve_sessions),
        }
    )
    meta = {
        "source": "gowalla/global",
        "rule": {
            "threshold_users": threshold_users,
            "user_freq": user_freq,
            "loc_freq": loc_freq,
            "min_session_len": min_session_len,
            "fit_scope": "train_only",
        },
        **split_stats,
        "manifest": manifest_name,
        "manifest_sha256": manifest_sha,
    }
    (source / "filter_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "source": source.relative_to(inputs).as_posix(),
        "manifest": manifest_name,
        "sha256": manifest_sha,
        "files": files,
        "unit": "user_id",
        "meta": meta,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--prepare-gowalla", action="store_true")
    args = parser.parse_args()
    if args.prepare_gowalla:
        print(json.dumps(prepare_gowalla(args.data_root), indent=2, ensure_ascii=False))
