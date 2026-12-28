"""Prepare existing Foursquare/Brightkite CSV sessions without splitting a trajectory."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .splits import inputs_at, digest


def sessions(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        u, s, p = [header.index(field) for field in ("user_id", "session_id", "poi_id")]
        groups = {}
        for row in rows:
            if not row[u] or not row[s] or not row[p]:
                raise ValueError("Empty user, session or POI")
            groups.setdefault((row[u], row[s]), []).append(row[p])
    if not groups:
        raise ValueError("No check-in sessions")
    return groups


def training_sessions(path, limit=None):
    rows = sessions(path)
    if limit:
        keys = random.Random(42).sample(list(rows), min(limit, len(rows)))
        return {key: rows[key] for key in keys}
    return rows


def training_profile(path, limit=None):
    from statistics import median
    rows = training_sessions(path, limit)
    counts = Counter(user for user, _ in rows)
    locations = Counter()
    seen = {}
    for (user, _), visits in rows.items():
        locations.update(visits)
        seen.setdefault(user, set()).update(visits)
    visits = sum(locations.values())
    return dict(users=len(counts), sessions=len(rows), locations=len(locations), visits=visits,
                median_session_length=median(map(len, rows.values())),
                median_sessions_per_user=median(counts.values()),
                largest_user_session_fraction=max(counts.values()) / len(rows),
                repeat_visit_fraction=1 - sum(map(len, seen.values())) / visits,
                singleton_location_fraction=sum(n == 1 for n in locations.values()) / len(locations))


def prepare(root, dataset):
    inputs = inputs_at(root)
    original = inputs / dataset / ("NYC" if dataset == "foursquare" else "global")
    source = inputs / "_splits_v2/input_format" / dataset / "S2TUL"
    source.mkdir(parents=True, exist_ok=True)
    if dataset == "foursquare" and (source.parent / "GETNext/train.csv").is_file():
        # Reuse the exact GETNext cohort and prepared POIs.
        import shutil
        for role in ("train", "val", "test"):
            shutil.copyfile(source.parent / "GETNext" / (role + ".csv"), source / (role + ".csv"))
    else:
        train_rows = sessions(original / "train.csv")
        users = Counter()
        for (user, _), visits in train_rows.items():
            users[user] += len(visits)
        selected = {u for u, n in sorted(users.items(), key=lambda item: (-item[1], item[0]))[:500] if n >= 10}
        pois = Counter(poi for (u, _), visits in train_rows.items() if u in selected for poi in visits)
        retained = {key for key, visits in train_rows.items() if key[0] in selected
                    and sum(pois[p] >= 10 for p in visits) >= 2}
        known = {u for u, _ in retained}
        for role in ("train", "val", "test"):
            with (original / (role + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                groups = {}
                for row in reader:
                    if row["user_id"] in known and pois[row["poi_id"]] >= 10:
                        groups.setdefault((row["user_id"], row["session_id"]), []).append(row)
                with (source / (role + ".csv")).open("w", encoding="utf8", newline="") as dest:
                    writer = csv.DictWriter(dest, fieldnames=reader.fieldnames, lineterminator="\n")
                    writer.writeheader()
                    for rows in groups.values():
                        if len(rows) >= 2:
                            writer.writerows(rows)
    train = sessions(source / "train.csv")
    val = sessions(source / "val.csv")
    if train.keys() & val.keys() or {u for u, _ in val} - {u for u, _ in train}:
        raise ValueError("Overlapping sessions or unknown validation users")
    ids = list(range(len(val)))
    random.Random(42).shuffle(ids)
    cut = len(ids) * 3 // 5
    if not cut:
        raise ValueError("Need at least two validation sessions")
    files = {role: role + ".csv" for role in ("train", "val", "test")}
    document = dict(inner=sorted(ids[:cut]), evolve=[sorted(ids[cut:])],
                    sha256={k: digest(source / name) for k, name in files.items()})
    raw = json.dumps(document, separators=(",", ":")).encode()
    spec = dict(source=source.relative_to(inputs).as_posix(), manifest=dataset + "_S2TUL_500.json",
                sha256=hashlib.sha256(raw).hexdigest(), files=files, unit="sequence")
    target = inputs / "_splits_v2" / spec["manifest"]
    target.parent.mkdir(exist_ok=True)
    if target.exists() and target.read_bytes() != raw:
        raise ValueError(f"Refusing to replace a different split: {target}")
    target.write_bytes(raw)
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--dataset", choices=["foursquare", "brightkite"], required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.data_root, args.dataset)))
