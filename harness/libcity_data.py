from collections import Counter
from statistics import mean, median, pstdev

import copy
import csv
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

from .schemas import LEGACY_DA_OPERATOR_NAMES, PAPER_DA_OPERATOR_NAMES, ToolResult
from .state import write_json


BASELINE = "1000_1000"


def stage_formatted_csv(source, destination):
    expected = (
        ("city",), ("user", "user id"), ("time", "time offset"),
        ("venue id", "venue_id", "venue id(foursquare)"), ("utc_time", "utc time"),
        ("lon", "longitude"), ("lat", "latitude"), ("venue_cat_name", "venue category name"),
    )
    with source.open(encoding="latin-1", newline="") as stream:
        reader = csv.reader(stream)
        headers = [name.strip().lower() for name in next(reader, [])]
        if len(headers) != len(expected) or any(name not in names for name, names in zip(headers, expected)):
            raise ValueError("Expected formatted check-ins in city, user, offset, venue, UTC, lon, lat, category order.")
        first = next(reader, [])
        if len(first) != len(expected):
            raise ValueError("Formatted CSV contains no complete check-in row.")
        datetime.strptime(first[4], "%a %b %d %H:%M:%S %z %Y")
        if not all(math.isfinite(float(value)) for value in first[5:7]):
            raise ValueError("Invalid coordinates in formatted check-ins.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, destination)


def split_sessions(sessions, config):
    # Match TrajectoryDataset.divide_data for the trajectory backend's supported datasets.
    valid = [session for session in sessions if config["min_session_len"] <= len(session) <= config["max_session_len"]]
    if len(sessions) < config["min_sessions"]:
        valid = []
    train_end = math.ceil(len(valid) * config["train_rate"])
    validation_end = math.ceil(len(valid) * (config["train_rate"] + config["eval_rate"]))
    test = [session for session in valid[validation_end:]
            if config["min_session_len_test"] <= len(session) <= config["max_session_len_test"]]
    return valid[:train_end], valid[train_end:validation_end], test


def partition_fingerprint(sessions, split_config, mapping):
    payload = {
        "splits": {user: split_sessions(trajectories, split_config) for user, trajectories in sessions.items()},
        "split_config": split_config,
        "coordinates": {key: [float(poi["lon"]), float(poi["lat"])] for key, poi in mapping.items()},
    }
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(data).hexdigest()


def prepare_sessions(source, mapping_file, output, geo_dir, split_config, sample_users, fixed_partition=None):
    sessions = json.loads(source.read_text(encoding="utf-8"))
    if fixed_partition is not None:
        users = tuple(map(str, fixed_partition.user_ids))
        if sample_users is not None or len(set(users)) != len(users) or not set(users) <= sessions.keys():
            raise ValueError("Invalid fixed partition or missing user in the preprocessed data.")
        sessions = {user: sessions[user] for user in users}
        if split_config["sample_one_traj_of_user"] or len(users) > split_config["prompt_num"]:
            raise ValueError("Fixed partitions require the full per-user test split.")
        for user, trajectories in sessions.items():
            train, _, test = split_sessions(trajectories, split_config)
            if len(train) < 2 or not test:
                raise ValueError(f"Fixed partition user {user} lacks trainable or retained sessions.")
    elif sample_users is not None:
        eligible = [
            (sum(map(len, trajectories)), int(user), trajectories)
            for user, trajectories in sessions.items()
            if all(len(split) >= 2 for split in split_sessions(trajectories, split_config))
        ]
        if len(eligible) < sample_users:
            raise ValueError(f"Requested {sample_users} testable users, found {len(eligible)}.")
        sessions = {str(user): trajectories for _, user, trajectories in sorted(eligible)[:sample_users]}
    counts = [0, 0, 0]
    for index, trajectories in enumerate(sorted(sessions.items(), key=lambda item: int(item[0]))):
        train, validation, test = split_sessions(trajectories[1], split_config)
        # The original evaluator considers only the first prompt_num users for test.
        if test and index < split_config["prompt_num"]:
            for i, split in enumerate((train, validation, test)):
                counts[i] += sum(len(session) - 1 for session in split[1:])
    if not all(counts):
        raise ValueError(f"Preprocessing left one or more empty splits: {counts}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, sessions)
    mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
    if fixed_partition is not None:
        partition_sha256 = partition_fingerprint(sessions, split_config, mapping)
        if partition_sha256 != fixed_partition.sha256:
            raise ValueError(f"Fixed partition fingerprint changed: {partition_sha256}.")
    ids = {str(point[4]) for trajectories in sessions.values() for session in trajectories for point in session}
    if not ids <= mapping.keys():
        raise ValueError("POI coordinates are missing for generated trajectory points.")
    geo_dir.mkdir(parents=True, exist_ok=True)
    with (geo_dir / (geo_dir.name + ".geo")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["geo_id", "type", "coordinates"])
        for key in sorted(mapping, key=int):
            coordinates = [float(mapping[key][field]) for field in ("lon", "lat")]
            if not all(map(math.isfinite, coordinates)):
                raise ValueError(f"Invalid coordinates for POI {key}.")
            writer.writerow([key, "Point", json.dumps(coordinates)])
    return {"users": len(sessions), "sessions": sum(map(len, sessions.values())),
            "training_profile": training_profile(sessions, split_config, mapping),
            "samples": dict(zip(("train", "validation", "test"), counts))}


def training_profile(sessions, config, mapping):
    """Aggregate original training visits only, including each user's history session."""
    lengths, gaps, distances = [], [], []
    visits = Counter()
    users = repeats = 0
    for trajectories in sessions.values():
        train, _, _ = split_sessions(trajectories, config)
        if not train:
            continue
        users += 1
        seen = set()
        for session in train:
            lengths.append(len(session))
            ids = [str(point[4]) for point in session]
            visits.update(ids)
            for key in ids:
                repeats += key in seen
                seen.add(key)
            try:
                times = _session_timestamps(session)
            except (ValueError, TypeError, AttributeError, OverflowError, OSError):
                times = []
            gaps.extend(b - a for a, b in zip(times, times[1:]) if b >= a)
            coords = [(math.radians(float(mapping[k]["lat"])), math.radians(float(mapping[k]["lon"])))
                      for k in ids]
            for (lat, lon), (y, x) in zip(coords, coords[1:]):
                h = math.sin((y-lat)/2)**2 + math.cos(lat)*math.cos(y)*math.sin((x-lon)/2)**2
                distances.append(12742 * math.asin(math.sqrt(min(1, max(0, h)))))
    total = sum(lengths)
    return {
        "users": users, "sessions": len(lengths), "visits": total, "unique_pois": len(visits),
        "median_session_length": median(lengths) if lengths else None,
        "visits_per_user": total / users if users else None,
        "repeat_visit_rate": repeats / total if total else None,
        "singleton_poi_fraction": sum(v == 1 for v in visits.values()) / len(visits) if visits else None,
        "gap_count": len(gaps), "mean_gap_seconds": mean(gaps) if gaps else None,
        "std_gap_seconds": pstdev(gaps) if gaps else None,
        "median_step_km": median(distances) if distances else None,
    }


def _session_timestamps(session):
    return [int(datetime.fromisoformat(point[2].replace("Z", "+00:00")).timestamp()) for point in session]


def _pick_gap_indices(times, count, time_sort):
    if len(times) <= 1 or count <= 0:
        return []
    gaps = [(abs(times[i + 1] - times[i]), i) for i in range(len(times) - 1)]
    gaps.sort(key=lambda item: (item[0], item[1]), reverse=(time_sort == "maximum"))
    return [idx for _, idx in gaps[:count]]


def _add_training_subsets(sessions, destination, action, split_config, rng, min_len):
    additions = {}
    for user, trajectories in sorted(sessions.items(), key=lambda entry: int(entry[0])):
        train, _, test = split_sessions(trajectories, split_config)
        if not test:
            continue
        # The first session supplies history and does not produce prediction examples.
        for index, session in enumerate(train[1:], start=1):
            size = len(session)
            max_drop = size - min_len
            if max_drop <= 0:
                continue
            views = []
            for _ in range(action.subset_split_n_times):
                dropped = [pos for pos in range(size) if rng.random() < action.ratio]
                if not dropped:
                    dropped = [rng.randrange(size)]
                removed = set(rng.sample(dropped, max_drop) if len(dropped) > max_drop else dropped)
                views.append([point for pos, point in enumerate(session) if pos not in removed])
            additions.setdefault(user, {})[str(index)] = views
    if not additions:
        raise ValueError("subset-split found no eligible training sessions.")
    count = sum(len(views) for user in additions.values() for views in user.values())
    changed = sum(len(user) for user in additions.values())
    # Keep the original split input and generated training views in one hashed artifact.
    write_json(destination, {"sessions": sessions, "training_subsets": additions})
    return ToolResult(summary=f"subset-split generated {count} training views.",
                      data={"operator": "subset-split", "changed_sessions": changed, "training_views": count})


def augment_training_sessions(source: Path, destination: Path, action, split_config, seed: int = 0):
    """Apply a deterministic, train-split-only trajectory DA operator while guaranteeing val/test invariance."""
    operator_name = getattr(action, "operator", "Ti-crop")
    if operator_name not in LEGACY_DA_OPERATOR_NAMES and operator_name not in PAPER_DA_OPERATOR_NAMES:
        raise ValueError(f"Unsupported DA operator: {operator_name}")
    if operator_name == "Ti-crop":
        return crop_training_sessions(source, destination, action, split_config)

    sessions = json.loads(source.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    min_len = max(2, int(split_config.get("min_session_len", 2)))
    max_len = int(split_config.get("max_session_len", 100))
    ratio = float(getattr(action, "ratio", 0.2))
    time_sort = getattr(action, "time_sort", "minimum")
    if operator_name == "subset-split":
        return _add_training_subsets(sessions, destination, action, split_config, rng, min_len)

    # Build a train-only POI pool so Ti-replace / Ti-insert never leak validation or test POIs.
    train_pois = []
    seen_pois = set()
    poi_sessions = defaultdict(list)
    visited = defaultdict(set)
    sampling = operator_name.partition("_")[2]
    for user in sorted(sessions.keys(), key=int):
        orig_train, _, orig_test = split_sessions(sessions[user], split_config)
        if not orig_test:
            continue
        for sess in orig_train:
            if sampling == "memorybased":
                pois = {point[4] for point in sess}
                for poi in pois:
                    poi_sessions[poi].append(pois)
            for point in sess:
                poi = point[4]
                if sampling == "unvisited":
                    visited[user].add(poi)
                if poi not in seen_pois:
                    seen_pois.add(poi)
                    train_pois.append(poi)

    @lru_cache(maxsize=None)
    def nearest_pois(anchor):
        counts = Counter(poi for pois in poi_sessions[anchor] for poi in pois if poi != anchor)
        maximum = max(counts.values(), default=0)
        return sorted(poi for poi, count in counts.items() if count == maximum)

    def choose_poi(anchor, pool, replace):
        candidates = nearest_pois(anchor) if sampling == "memorybased" else pool
        if not candidates:
            return None
        chosen = rng.choice(candidates)
        if replace and chosen == anchor:
            return candidates[(candidates.index(chosen) + 1) % len(candidates)] if len(candidates) > 1 else None
        return chosen

    changed = 0
    for user in sorted(sessions.keys(), key=int):
        trajectories = sessions[user]
        original = split_sessions(trajectories, split_config)
        if not original[2]:
            continue
        choices = [poi for poi in train_pois if poi not in visited[user]] if sampling == "unvisited" else train_pois
        train_ids = {id(session) for session in original[0]}
        for index, session in enumerate(trajectories):
            if id(session) not in train_ids:
                continue
            seq_len = len(session)
            if operator_name == "Ti-delete":
                max_removable = seq_len - min_len
                if max_removable <= 0:
                    continue
                n_del = max(1, min(max_removable, int(round(seq_len * ratio))))
                times = _session_timestamps(session)
                drop = set(_pick_gap_indices(times, n_del, time_sort))
                new_session = [pt for i, pt in enumerate(session) if i not in drop]
                if len(new_session) >= min_len and new_session != session:
                    trajectories[index] = new_session
                    changed += 1
            elif operator_name == "Ti-reorder":
                sub_len = max(2, min(seq_len, int(round(seq_len * ratio))))
                if seq_len < 2 or sub_len < 2:
                    continue
                times = _session_timestamps(session)
                windows = [
                    (abs(times[start + sub_len - 1] - times[start]), start)
                    for start in range(seq_len - sub_len + 1)
                ]
                windows.sort(key=lambda item: (item[0], item[1]), reverse=(time_sort == "maximum"))
                start = windows[0][1]
                sub = copy.deepcopy(session[start:start + sub_len])
                shuffled = list(sub)
                rng.shuffle(shuffled)
                if shuffled == sub and len(shuffled) >= 2:
                    shuffled = list(reversed(sub))
                if shuffled != sub:
                    # Keep chronological timestamps at each slot while reordering POI visits.
                    reordered = []
                    for orig_pt, moved_pt in zip(sub, shuffled):
                        pt = copy.deepcopy(orig_pt)
                        pt[4] = moved_pt[4]
                        reordered.append(pt)
                    trajectories[index] = session[:start] + reordered + session[start + sub_len:]
                    changed += 1
            elif operator_name == "Ti-mask":
                n_mask = max(1, round(seq_len * ratio))
                targets = _pick_gap_indices(_session_timestamps(session), n_mask, time_sort)
                if targets:
                    new_session = copy.deepcopy(session)
                    for idx in targets:
                        new_session[idx].append({"mask_input": True})
                    trajectories[index] = new_session
                    changed += 1
            elif operator_name.startswith("Ti-replace"):
                if operator_name == "Ti-replace" and len(train_pois) < 2:
                    continue
                n_rep = max(1, min(seq_len, int(round(seq_len * ratio))))
                times = _session_timestamps(session)
                targets = _pick_gap_indices(times, n_rep, time_sort)
                new_session = copy.deepcopy(session)
                did_change = False
                for idx in targets:
                    cur_poi = new_session[idx][4]
                    alt = choose_poi(cur_poi, choices, replace=True)
                    if alt is not None:
                        new_session[idx][4] = alt
                        did_change = True
                if did_change:
                    trajectories[index] = new_session
                    changed += 1
            elif operator_name.startswith("Ti-insert"):
                room = max_len - seq_len
                if room <= 0:
                    continue
                n_ins = max(1, min(room, int(round(seq_len * ratio))))
                times = _session_timestamps(session)
                positions = sorted(_pick_gap_indices(times, n_ins, time_sort), reverse=True)
                new_session = copy.deepcopy(session)
                for pos in positions:
                    poi = choose_poi(session[pos][4], choices, replace=False)
                    if poi is None:
                        continue
                    inserted = copy.deepcopy(new_session[pos])
                    inserted[4] = poi
                    if sampling:
                        midpoint = (times[pos] + times[pos + 1]) // 2
                        inserted[2] = datetime.fromtimestamp(midpoint, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    new_session.insert(pos + 1, inserted)
                if len(new_session) <= max_len and new_session != session:
                    trajectories[index] = new_session
                    changed += 1
        modified = split_sessions(trajectories, split_config)
        if len(modified[0]) != len(original[0]) or modified[1:] != original[1:]:
            raise RuntimeError(f"{operator_name} changed a held-out split for user {user}.")

    if not changed:
        raise ValueError(f"{operator_name} changed no training sessions. Try adjusting parameters.")
    write_json(destination, sessions)
    return ToolResult(
        summary=f"{operator_name} augmented {changed} training sessions.",
        data={"operator": operator_name, "changed_sessions": changed},
    )


def crop_training_sessions(source: Path, destination: Path, action, split_config):
    from data_augmentation.da_operator.croper import Croper

    sessions = json.loads(source.read_text(encoding="utf-8"))
    operator = Croper([])
    sampling = SimpleNamespace(item_sample="random", time_sample=action.time_sort)
    operator.init(sampling, None, None, None, None, pos="time")
    changed = 0
    for user, trajectories in sessions.items():
        original = split_sessions(trajectories, split_config)
        if not original[2]:
            continue
        train_ids = {id(session) for session in original[0]}
        for index, session in enumerate(trajectories):
            if id(session) in train_ids and len(session) > action.length:
                times = [int(datetime.fromisoformat(point[2].replace("Z", "+00:00")).timestamp()) for point in session]
                crops, _, _ = operator.forward(
                    sampling, session, times, start_pos=0, end_pos=-1, crop_ratio=0,
                    crop_nums=action.length, crop_n_times=1, ti_crop_n_times=1,
                    ti_threshold=action.length, operation_type="Ti-crop",
                )
                trajectories[index] = crops[0]
                changed += 1
        modified = split_sessions(trajectories, split_config)
        if len(modified[0]) != len(original[0]) or modified[1:] != original[1:]:
            raise RuntimeError(f"Cropping changed a held-out split for user {user}.")
    if not changed:
        raise ValueError("Ti-crop changed no training sessions. Try a smaller crop length.")
    write_json(destination, sessions)
    return ToolResult(summary=f"Ti-crop shortened {changed} training sessions.", data={"changed_sessions": changed})
