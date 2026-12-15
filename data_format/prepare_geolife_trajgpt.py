"""Prepare GeoLife 1.3 staypoint sequences for TrajGPT next-visit prediction."""
import argparse
import csv
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Beijing centroid for local metric projection (WGS84 -> meters)
BEIJING_LAT = 39.95
BEIJING_LON = 116.35
METERS_PER_DEG_LAT = 111195.0
METERS_PER_DEG_LON = METERS_PER_DEG_LAT * math.cos(math.radians(BEIJING_LAT))
RAW_SEQ_LEN = 128
# GeoLife column 5 is days since 1899-12-30 00:00:00 UTC; 1970-01-01 is day 25569.
OLE_EPOCH_DAYS = 25569.0


def project(lat, lon):
    return (lon - BEIJING_LON) * METERS_PER_DEG_LON, (lat - BEIJING_LAT) * METERS_PER_DEG_LAT


def read_user_points(user_dir, min_year=2007, max_year=2012, max_coord_m=100_000.0):
    traj_dir = user_dir / "Trajectory"
    if not traj_dir.is_dir():
        return []
    min_ts = int(datetime(min_year, 1, 1, tzinfo=timezone.utc).timestamp())
    max_ts = int(datetime(max_year, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp())
    lat_scale = METERS_PER_DEG_LAT
    lon_scale = METERS_PER_DEG_LON
    points = []
    for plt_file in sorted(traj_dir.glob("*.plt")):
        with plt_file.open("r", encoding="utf-8", errors="ignore") as stream:
            for _ in range(6):
                next(stream, None)
            for line in stream:
                parts = line.split(",")
                if len(parts) < 5:
                    continue
                try:
                    lat = float(parts[0])
                    lon = float(parts[1])
                    ts = int(round((float(parts[4]) - OLE_EPOCH_DAYS) * 86400.0))
                except ValueError:
                    continue
                if ts < min_ts or ts > max_ts:
                    continue
                x = (lon - BEIJING_LON) * lon_scale
                y = (lat - BEIJING_LAT) * lat_scale
                if -max_coord_m < x < max_coord_m and -max_coord_m < y < max_coord_m:
                    points.append((ts, x, y))
    if not points:
        return []
    points.sort(key=lambda item: item[0])
    # Deduplicate identical timestamps
    dedup = [points[0]]
    last_ts = points[0][0]
    for pt in points[1:]:
        if pt[0] > last_ts:
            dedup.append(pt)
            last_ts = pt[0]
    return dedup


def extract_staypoints(points, dist_threshold=200.0, time_threshold=1200, gap_threshold=86400):
    """Extract non-overlapping staypoints following Zheng et al. (GeoLife, WWW 2009) in O(N)."""
    n = len(points)
    if n < 2:
        return []
    ts = np.fromiter((p[0] for p in points), dtype=np.int64, count=n)
    xs = np.fromiter((p[1] for p in points), dtype=np.float64, count=n)
    ys = np.fromiter((p[2] for p in points), dtype=np.float64, count=n)
    dist2_limit = dist_threshold * dist_threshold

    stays = []
    i = 0
    while i < n - 1:
        t0 = ts[i]
        x0 = xs[i]
        y0 = ys[i]
        j = i + 1
        while j < n:
            if ts[j] - ts[j - 1] > gap_threshold:
                break
            dx = xs[j] - x0
            dy = ys[j] - y0
            if dx * dx + dy * dy > dist2_limit:
                break
            j += 1
        end = j - 1
        if ts[end] - t0 >= time_threshold:
            cx = float(np.median(xs[i:j]))
            cy = float(np.median(ys[i:j]))
            stays.append((cx, cy, int(t0), int(ts[end])))
        i = j
    return stays


def prepare(source, output, *, grid_size=1000.0, min_visits=20, min_year=2007, max_year=2012,
            dist_threshold=200.0, time_threshold=1200, gap_threshold=86400):
    data_dir = source / "Data" if (source / "Data").is_dir() else source
    if not data_dir.is_dir():
        raise ValueError(f"GeoLife Data directory not found at {source}.")

    user_stays = {}
    total_users = 0
    total_stays = 0
    for user_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        total_users += 1
        points = read_user_points(user_dir, min_year=min_year, max_year=max_year)
        stays = extract_staypoints(points, dist_threshold=dist_threshold,
                                   time_threshold=time_threshold, gap_threshold=gap_threshold)
        total_stays += len(stays)
        if len(stays) >= min_visits:
            user_stays[user_dir.name] = stays

    if not user_stays:
        raise ValueError("No GeoLife users met the minimum staypoint threshold.")

    def region_of(x, y):
        return f"{int(math.floor(x / grid_size))}_{int(math.floor(y / grid_size))}"

    # Per-user chronological 80/10/10 split with causal history windows (no future leakage).
    train_seqs = []
    val_seqs = []
    test_seqs = []
    for user, stays in sorted(user_stays.items()):
        n = len(stays)
        t1 = int(n * 0.8)
        t2 = int(n * 0.9)
        if t1 < 2 or t2 <= t1 or n <= t2:
            continue
        train_seqs.append((f"{user}-train", stays[:t1]))
        for idx in range(t1, t2):
            start = max(0, idx - (RAW_SEQ_LEN - 1))
            val_seqs.append((f"{user}-val-{idx}", stays[start:idx + 1]))
        for idx in range(t2, n):
            start = max(0, idx - (RAW_SEQ_LEN - 1))
            test_seqs.append((f"{user}-test-{idx}", stays[start:idx + 1]))

    output.mkdir(parents=True, exist_ok=True)
    for split, sequences in (("train", train_seqs), ("val", val_seqs), ("test", test_seqs)):
        rows = 0
        with (output / f"{split}.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sequence_id", "region_id", "x", "y", "arrival_time", "departure_time"])
            for seq_id, stops in sequences:
                for x, y, arrival, departure in stops:
                    writer.writerow([seq_id, region_of(x, y), round(x, 2), round(y, 2), arrival, departure])
                    rows += 1
        print(f"{split}: sequences={len(sequences)}, rows={rows}")

    # Summary diagnostics
    train_regions = Counter(region_of(x, y) for _, stops in train_seqs for x, y, _, _ in stops)
    top5 = {r for r, _ in train_regions.most_common(5)}
    val_targets = [region_of(*stops[-1][:2]) for _, stops in val_seqs]
    test_targets = [region_of(*stops[-1][:2]) for _, stops in test_seqs]
    val_unseen = sum(1 for r in val_targets if r not in train_regions) / len(val_targets)
    test_unseen = sum(1 for r in test_targets if r not in train_regions) / len(test_targets)
    val_top5 = sum(1 for r in val_targets if r in top5) / len(val_targets)
    test_top5 = sum(1 for r in test_targets if r in top5) / len(test_targets)
    print(f"users: scanned={total_users}, kept(>= {min_visits} stays)={len(user_stays)}, total_stays={total_stays}")
    print(f"train_vocab={len(train_regions)}, val_unseen={val_unseen:.4f}, test_unseen={test_unseen:.4f}")
    print(f"global_top5_acc5: val={val_top5:.4f}, test={test_top5:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to GeoLife 1.3 root or Data directory.")
    parser.add_argument("output", type=Path, help="Output directory for train/val/test CSV files.")
    parser.add_argument("--grid-size", type=float, default=1000.0)
    parser.add_argument("--min-visits", type=int, default=20)
    parser.add_argument("--min-year", type=int, default=2007)
    parser.add_argument("--max-year", type=int, default=2012)
    args = parser.parse_args()
    prepare(args.source, args.output, grid_size=args.grid_size, min_visits=args.min_visits,
            min_year=args.min_year, max_year=args.max_year)
