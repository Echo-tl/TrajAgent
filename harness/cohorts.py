"""Deterministic subsampling within each verified source split."""
import csv
import hashlib
from pathlib import Path

ROAD = {"STHR", "MM-STGED", "MobilityGPT", "MMTEC"}
USERS = {"MHSA", "CACSR", "S2TUL"}


def priority(key):
    return hashlib.sha256(f"cohort-v1:{key}".encode()).digest()


def user_id(row):
    return row["user_id"] if "user_id" in row else row["sequence_id"].split("-")[0]


def filter_users(source, dest, users):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Path(source).open(encoding="utf-8-sig", newline="") as src, dest.open("w", encoding="utf8", newline="") as out:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(out, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(row for row in reader if user_id(row) in users)
    return dest.resolve()


def user_budget(dataset):
    return 48 if dataset == "geolife" else 250


def training_subset(model, dataset, files, folder, limit, user_limit=None):
    path = files["train"]
    if model in USERS:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            users = {user_id(row) for row in csv.DictReader(stream)}
        count = min(user_limit or len(users), user_budget(dataset))
        chosen = sorted(users, key=priority)[:count]
        files["train"] = filter_users(path, folder / "train_subset.csv", set(chosen))
        return dict(training_users=chosen)
    if model == "TrajCL":
        csv.field_size_limit(20_000_000)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            rows = sorted(reader, key=lambda row: priority(row[0]))
        target = folder / "train_subset.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows[:limit])
        files["train"] = target.resolve()
        return dict(training_rows=len(rows[:limit]))
    if model in ROAD:
        import numpy as np
        rows = np.load(path, allow_pickle=True)
        order = sorted(range(len(rows)), key=lambda i: priority(int(rows[i, 0])))
        selected = rows[order[:limit]]
        target = folder / "train_subset.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, selected)
        files["train"] = target.resolve()
        return dict(training_rows=len(selected))
    return {}


def sealed_subset(data, folder):
    """Called only after the final scorer has attached the verified test files."""
    files = data["files"]
    if "training_users" in data:
        files["test"] = str(filter_users(files["test"], folder / "test_subset.csv", set(data["training_users"])))
    elif data["model"] in ROAD:
        import numpy as np
        rows = np.load(files["test"], allow_pickle=True)
        order = sorted(range(len(rows)), key=lambda i: priority(int(rows[i, 0])))
        path = folder / "test_subset.npy"
        np.save(path, rows[order[:2000]])
        files["test"] = str(path.resolve())
    elif data["model"] == "TrajCL":
        from .trajcl_data import read_validation_query_ids
        ids = read_validation_query_ids(Path(files["test_queries"]))
        data["test_query_ids"] = sorted(ids, key=priority)[:1000]
