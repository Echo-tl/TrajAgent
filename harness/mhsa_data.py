"""Read GeoLife stay-point or check-in sessions and build leakage-free MHSA vocabularies."""
import csv
import math
from statistics import mean, median
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


CHECKIN_COLUMNS = ("user_id", "session_id", "utc_time", "poi_id", "longitude", "latitude", "category")
STAYPOINT_COLUMNS = ("sequence_id", "region_id", "x", "y", "arrival_time", "departure_time")
UNKNOWN_CATEGORY = "<UNK_CAT>"
UNKNOWN_LOCATION = "<UNK_LOC>"
UNKNOWN_USER = "<UNK_USER>"
MAX_SEQ_LEN = 500
STAYPOINT_WINDOW = 128
STAYPOINT_STRIDE = 8
BEIJING_TZ = timezone(timedelta(hours=8))
TIME_SLOTS = 48
DURATION_SLOTS = 48


def training_profile(path, limit=None):
    """Count each source visit once, before overlapping training windows."""
    stay = detect_format(path) == "staypoint"
    sessions = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            sid = row["sequence_id" if stay else "session_id"].strip()
            if limit is not None and sid not in sessions and len(sessions) >= limit:
                continue
            if stay:
                user, poi = sid.split("-")[0], row["region_id"].strip()
                time = float(row["arrival_time"])
                point = float(row["x"]), float(row["y"])
            else:
                user, poi = str(int(row["user_id"])), row["poi_id"].strip()
                stamp = datetime.fromisoformat(row["utc_time"].strip().replace("Z", "+00:00"))
                time = (stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)).timestamp()
                point = math.radians(float(row["latitude"])), math.radians(float(row["longitude"]))
            sessions.setdefault(sid, (user, []))[1].append((time, poi, point))
    users, places, lengths, gaps, distances = {}, Counter(), [], [], []
    for user, events in sessions.values():
        if len(events) < 2:
            continue
        events.sort(key=lambda t: t[0])
        if not stay:
            events = events[-MAX_SEQ_LEN:]
        lengths.append(len(events))
        for _, poi, _ in events:
            users.setdefault(user, set()).add(poi)
            places[poi] += 1
        for (t, _, a), (u, _, b) in zip(events, events[1:]):
            gaps.append(u - t)
            if stay:
                distances.append(math.dist(a, b))
            else:
                h = math.sin((a[0]-b[0])/2)**2 + math.cos(a[0])*math.cos(b[0])*math.sin((a[1]-b[1])/2)**2
                distances.append(12742000 * math.asin(min(1, math.sqrt(h))))
    if not lengths:
        return {}
    return dict(users=len(users), locations=len(places), visits=sum(lengths), source_sessions=len(lengths),
                median_length=median(lengths), mean_length=mean(lengths),
                repeat_visit_fraction=1-sum(map(len, users.values()))/sum(lengths),
                singleton_location_fraction=sum(n == 1 for n in places.values())/len(places),
                median_gap_seconds=median(gaps), median_distance=median(distances),
                distance_unit="source_xy" if stay else "meters")


def geolife_validation_groups(path):
    """Reproduce MHSA's frozen GeoLife indices from val.csv only, in first-seen sequence order."""
    sequences = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            seq = row["sequence_id"].strip()
            sequences.setdefault(seq, []).append(float(row["arrival_time"]))
    users = {}
    for index, (seq, times) in enumerate(sequences.items()):
        if len(times) < 2 or max(times) != times[-1]:
            raise ValueError(f"Invalid MHSA prediction target in {seq}")
        users.setdefault(seq.split("-")[0], []).append((times[-1], index))
    inner, outer = [], []
    for user, targets in users.items():
        targets.sort()
        cut = max(1, min(len(targets) - 1, round(len(targets) * 0.6)))
        if len(targets) < 2 or targets[cut - 1][0] >= targets[cut][0]:
            raise ValueError(f"No strictly chronological split for {user}")
        inner.extend(i for _, i in targets[:cut])
        outer.extend(i for _, i in targets[cut:])
    # Continue rotating across user boundaries to balance both users and shard sizes.
    return dict(inner=inner, evolve=[outer[i::4] for i in range(4)])


def detect_format(path: Path) -> str:
    """Detect whether a CSV is stay-point ('staypoint', e.g. GeoLife) or check-in ('checkin', e.g. Foursquare)."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
    fields = set(header)
    if set(STAYPOINT_COLUMNS).issubset(fields):
        return "staypoint"
    if set(CHECKIN_COLUMNS).issubset(fields):
        return "checkin"
    raise ValueError(f"Unsupported MHSA CSV header in {path}: {header}")


def parse_time_features(timestamp: str) -> Tuple[int, int]:
    """Return (half_hour_slot [0..47], weekday [0..6]) from an ISO-8601 UTC timestamp."""
    text = timestamp.strip()
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    slot = (parsed.hour * 60 + parsed.minute) // 30
    return max(0, min(TIME_SLOTS - 1, slot)), parsed.weekday()


def parse_unix_time_features(arrival_sec: float, departure_sec: float) -> Tuple[int, int, int]:
    """Return (half_hour_slot [0..47], weekday [0..6], duration_30min_bucket [0..47]) in Beijing local time (UTC+8)."""
    dt = datetime.fromtimestamp(arrival_sec, tz=BEIJING_TZ)
    slot = max(0, min(TIME_SLOTS - 1, (dt.hour * 60 + dt.minute) // 30))
    weekday = dt.weekday()
    duration_sec = max(0.0, departure_sec - arrival_sec)
    dur_bucket = max(0, min(DURATION_SLOTS - 1, int(duration_sec // 1800)))
    return slot, weekday, dur_bucket


def read_validation_users(path: Path) -> List[int]:
    users: Set[int] = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "user_id" not in reader.fieldnames:
            raise ValueError(f"MHSA check-in file is missing user_id column: {path}")
        for row in reader:
            users.add(int(row["user_id"]))
    if not users:
        raise ValueError(f"MHSA validation split has no users: {path}")
    return sorted(users)


def read_sessions(
    path: Path,
    *,
    allowed_users: Optional[Iterable[int]] = None,
    allowed_indices: Optional[Iterable[int]] = None,
    limit: Optional[int] = None,
    window_long: bool = False,
) -> Tuple[str, List[Tuple[str, str, List[Tuple[str, int, int, int, str]]]]]:
    """Return (schema, [(user_key, session_id, [(loc_id, slot, weekday, dur_bucket, cat), ...])])."""
    schema = detect_format(path)
    if schema == "staypoint":
        return schema, _read_staypoint_sessions(
            path, allowed_indices=allowed_indices, limit=limit, window_long=window_long
        )
    return schema, _read_checkin_sessions(path, allowed_users=allowed_users, limit=limit)


def _read_checkin_sessions(
    path: Path,
    *,
    allowed_users: Optional[Iterable[int]] = None,
    limit: Optional[int] = None,
) -> List[Tuple[str, str, List[Tuple[str, int, int, int, str]]]]:
    allowed = set(int(u) for u in allowed_users) if allowed_users is not None else None
    grouped: Dict[str, Tuple[str, List[Tuple[str, str, int, int, int, str]]]] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(col not in reader.fieldnames for col in CHECKIN_COLUMNS):
            raise ValueError(f"MHSA check-in file is missing required columns {CHECKIN_COLUMNS}: {path}")
        for row in reader:
            user_int = int(row["user_id"])
            if allowed is not None and user_int not in allowed:
                continue
            session_id = row["session_id"].strip()
            poi_id = row["poi_id"].strip()
            utc_time = row["utc_time"].strip()
            if not session_id or not poi_id or not utc_time:
                raise ValueError(f"MHSA check-in row has empty identifier/timestamp in {path}")
            slot, weekday = parse_time_features(utc_time)
            cat = (row.get("category") or "").strip() or UNKNOWN_CATEGORY
            if session_id not in grouped:
                if limit is not None and len(grouped) >= limit:
                    continue
                grouped[session_id] = (str(user_int), [])
            grouped[session_id][1].append((utc_time, poi_id, slot, weekday, 0, cat))

    sessions: List[Tuple[str, str, List[Tuple[str, int, int, int, str]]]] = []
    for session_id, (user_key, events) in grouped.items():
        if len(events) < 2:
            continue
        events.sort(key=lambda item: item[0])
        trimmed = events[-MAX_SEQ_LEN:]
        sessions.append((user_key, session_id, [(p, s, w, d, c) for _, p, s, w, d, c in trimmed]))
    if not sessions:
        raise ValueError(f"No valid MHSA check-in sessions with >=2 visits found in {path}")
    return sessions


def _read_staypoint_sessions(
    path: Path,
    *,
    allowed_indices: Optional[Iterable[int]] = None,
    limit: Optional[int] = None,
    window_long: bool = False,
) -> List[Tuple[str, str, List[Tuple[str, int, int, int, str]]]]:
    ordered: Dict[str, List[Tuple[str, int, int, int, str]]] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(col not in reader.fieldnames for col in STAYPOINT_COLUMNS):
            raise ValueError(f"MHSA stay-point file is missing required columns {STAYPOINT_COLUMNS}: {path}")
        for row in reader:
            seq_id = row["sequence_id"].strip()
            region_id = row["region_id"].strip()
            if not seq_id or not region_id:
                raise ValueError(f"MHSA stay-point row has empty sequence_id/region_id in {path}")
            arrival = float(row["arrival_time"])
            departure = float(row["departure_time"])
            slot, weekday, dur_bucket = parse_unix_time_features(arrival, departure)
            ordered.setdefault(seq_id, []).append((region_id, slot, weekday, dur_bucket, UNKNOWN_CATEGORY))

    items = list(ordered.items())
    if allowed_indices is not None:
        items = [items[int(idx)] for idx in allowed_indices]
    elif limit is not None:
        items = items[:limit]

    sessions: List[Tuple[str, str, List[Tuple[str, int, int, int, str]]]] = []
    for seq_id, events in items:
        if len(events) < 2:
            continue
        user_key = seq_id.split("-")[0] if "-" in seq_id else seq_id
        if window_long and len(events) > STAYPOINT_WINDOW:
            starts = list(range(0, len(events) - STAYPOINT_WINDOW, STAYPOINT_STRIDE))
            starts.append(len(events) - STAYPOINT_WINDOW)
            for idx, start in enumerate(starts):
                sessions.append((user_key, f"{seq_id}_w{idx}", events[start:start + STAYPOINT_WINDOW]))
        else:
            sessions.append((user_key, seq_id, events[-STAYPOINT_WINDOW:]))
    if not sessions:
        raise ValueError(f"No valid MHSA stay-point sequences with >=2 visits found in {path}")
    return sessions


def build_vocabularies(
    train_sessions: Sequence[Tuple[str, str, List[Tuple[str, int, int, int, str]]]],
    *,
    include_unknown: bool = False,
) -> Dict[str, object]:
    """Fit user, location/POI, and category vocabularies strictly on training sessions."""
    users = sorted({user_key for user_key, _, _ in train_sessions})
    poi_counts: Counter = Counter()
    cats_set: Set[str] = set()
    poi_cat_map: Dict[str, str] = {}

    for _, _, events in train_sessions:
        for loc_id, _, _, _, cat in events:
            poi_counts[loc_id] += 1
            cats_set.add(cat)
            if loc_id not in poi_cat_map:
                poi_cat_map[loc_id] = cat

    pois = sorted(poi_counts.keys())
    cats = sorted(cats_set)
    if include_unknown:
        users = [UNKNOWN_USER, *users]
        pois = [UNKNOWN_LOCATION, *pois]
        if UNKNOWN_CATEGORY not in cats:
            cats = [UNKNOWN_CATEGORY, *cats]

    user2idx = {u: i for i, u in enumerate(users)}
    poi2idx = {p: i for i, p in enumerate(pois)}
    cat2idx = {c: i for i, c in enumerate(cats)}
    poi2cat = [cat2idx[poi_cat_map.get(p, UNKNOWN_CATEGORY)] for p in pois]

    return {
        "user2idx": user2idx,
        "poi2idx": poi2idx,
        "cat2idx": cat2idx,
        "poi2cat": poi2cat,
        "num_users": len(users),
        "num_pois": len(pois),
        "num_cats": len(cats),
        "unk_loc_idx": poi2idx.get(UNKNOWN_LOCATION),
        "unk_user_idx": user2idx.get(UNKNOWN_USER),
    }


def encode_sessions(
    sessions: Sequence[Tuple[str, str, List[Tuple[str, int, int, int, str]]]],
    user2idx: Dict[str, int],
    poi2idx: Dict[str, int],
    poi2cat: Sequence[int],
    *,
    strict_train: bool = False,
    unk_loc_idx: Optional[int] = None,
    unk_user_idx: Optional[int] = None,
) -> List[Tuple[int, List[int], List[int], List[int], List[int], List[int], List[int]]]:
    """Encode sessions into (user_idx, in_loc, in_slot, in_weekday, in_cat, in_dur, out_loc)."""
    encoded = []
    for user_key, _, events in sessions:
        user_idx = user2idx.get(user_key, unk_user_idx)
        if user_idx is None:
            if strict_train:
                raise ValueError(f"Training user {user_key} missing from vocabulary.")
            continue
        filtered = []
        for loc_id, slot, weekday, dur_bucket, _ in events:
            loc_idx = poi2idx.get(loc_id, unk_loc_idx)
            if loc_idx is None:
                if strict_train:
                    raise ValueError(f"Training location {loc_id} missing from vocabulary.")
                continue
            filtered.append((loc_idx, slot, weekday, int(poi2cat[loc_idx]), dur_bucket))
        if len(filtered) < 2:
            continue
        in_loc = [x[0] for x in filtered[:-1]]
        in_slot = [x[1] for x in filtered[:-1]]
        in_weekday = [x[2] for x in filtered[:-1]]
        in_cat = [x[3] for x in filtered[:-1]]
        in_dur = [x[4] for x in filtered[:-1]]
        out_loc = [x[0] for x in filtered[1:]]
        encoded.append((user_idx, in_loc, in_slot, in_weekday, in_cat, in_dur, out_loc))
    return encoded
