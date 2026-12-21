"""Read prepared GPS trajectories and retrieval pairs for TrajCL without importing torch."""
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


MAX_TRAJ_LEN = 200
CELL_SIZE = 100.0
CELLSPACE_BUFFER = 500.0
LOCAL_MASK_SIDELEN = CELL_SIZE * 11.0


def lonlat2meters(lon: float, lat: float) -> Tuple[float, float]:
    semimajoraxis = 6378137.0
    east = lon * 0.017453292519943295
    north = max(-85.0, min(85.0, lat)) * 0.017453292519943295
    t = math.sin(north)
    return semimajoraxis * east, 3189068.5 * math.log((1.0 + t) / (1.0 - t))


def read_validation_query_ids(path: Path) -> List[int]:
    ids: List[int] = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            ids.append(int(item[0]))
    if not ids:
        raise ValueError(f"TrajCL validation queries file is empty: {path}")
    return ids


def _coords_to_mercator(coords: Sequence[Sequence[float]]) -> List[List[float]]:
    points = []
    for pair in coords[:MAX_TRAJ_LEN]:
        lon, lat = float(pair[0]), float(pair[1])
        if not (math.isfinite(lon) and math.isfinite(lat)):
            raise ValueError("Non-finite GPS coordinate in TrajCL input.")
        x, y = lonlat2meters(lon, lat)
        points.append([x, y])
    if len(points) < 2:
        raise ValueError("TrajCL trajectory must contain at least 2 points.")
    return points


def read_train_trajectories(path: Path, limit: Optional[int] = None) -> List[List[List[float]]]:
    """Read GPS training trajectories from CSV and project to Web Mercator coordinates."""
    csv.field_size_limit(20_000_000)
    trajs: List[List[List[float]]] = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "POLYLINE" not in reader.fieldnames:
            raise ValueError(f"TrajCL training CSV missing POLYLINE column: {path}")
        for row in reader:
            coords = json.loads(row["POLYLINE"])
            if len(coords) < 2:
                continue
            trajs.append(_coords_to_mercator(coords))
            if limit is not None and len(trajs) >= limit:
                break
    if not trajs:
        raise ValueError(f"No valid training trajectories found in {path}")
    return trajs


def read_retrieval_split(
    queries_path: Path,
    gallery_path: Path,
    pairs_path: Path,
    *,
    allowed_query_ids: Optional[Iterable[int]] = None,
    limit: Optional[int] = None,
) -> Tuple[List[List[List[float]]], List[List[List[float]]], List[int]]:
    """Return (queries_merc, gallery_merc, positive_gallery_indices)."""
    allowed = set(int(q) for q in allowed_query_ids) if allowed_query_ids is not None else None

    gallery_map: Dict[int, List[List[float]]] = {}
    with Path(gallery_path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            gid, coords = json.loads(line)
            gallery_map[int(gid)] = _coords_to_mercator(coords)
    if not gallery_map:
        raise ValueError(f"Empty TrajCL gallery file: {gallery_path}")

    gallery_ids = sorted(gallery_map.keys())
    gid_to_pos = {gid: idx for idx, gid in enumerate(gallery_ids)}
    gallery = [gallery_map[gid] for gid in gallery_ids]

    pair_map: Dict[int, int] = {}
    with Path(pairs_path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"query", "positive"}.issubset(reader.fieldnames):
            raise ValueError(f"TrajCL pairs CSV missing query/positive columns: {pairs_path}")
        for row in reader:
            q = int(row["query"])
            p = int(row["positive"])
            if p not in gid_to_pos:
                raise ValueError(f"Positive gallery ID {p} missing from {gallery_path}")
            pair_map[q] = gid_to_pos[p]

    queries: List[List[List[float]]] = []
    positives: List[int] = []
    with Path(queries_path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            qid, coords = json.loads(line)
            qid = int(qid)
            if allowed is not None and qid not in allowed:
                continue
            if qid not in pair_map:
                raise ValueError(f"Query ID {qid} missing positive mapping in {pairs_path}")
            queries.append(_coords_to_mercator(coords))
            positives.append(pair_map[qid])
            if allowed is None and limit is not None and len(queries) >= limit:
                break

    if not queries:
        raise ValueError(f"No matching TrajCL queries found in {queries_path}")
    return queries, gallery, positives


def fit_cellspace_bounds(train_trajs: Sequence[Sequence[Sequence[float]]]) -> Tuple[float, float, float, float]:
    """Compute Mercator bounding box strictly from training trajectories."""
    xs = [pt[0] for traj in train_trajs for pt in traj]
    ys = [pt[1] for traj in train_trajs for pt in traj]
    x_min = min(xs) - CELLSPACE_BUFFER
    y_min = min(ys) - CELLSPACE_BUFFER
    x_max = max(xs) + CELLSPACE_BUFFER
    y_max = max(ys) + CELLSPACE_BUFFER
    return x_min, y_min, x_max, y_max


def merc2cell_clamped(src: Sequence[Sequence[float]], cellspace) -> Tuple[List[int], List[List[float]]]:
    """Project Mercator trajectory to deduplicated cell IDs and coordinates with safe boundary clamping."""
    eps_x = max(1e-6, (cellspace.x_max - cellspace.x_min) * 1e-9)
    eps_y = max(1e-6, (cellspace.y_max - cellspace.y_min) * 1e-9)
    x_hi = cellspace.x_max - eps_x
    y_hi = cellspace.y_max - eps_y

    cells: List[int] = []
    pts: List[List[float]] = []
    prev_cid: Optional[int] = None
    for p in src:
        cx = min(max(p[0], cellspace.x_min), x_hi)
        cy = min(max(p[1], cellspace.y_min), y_hi)
        cid = int(cellspace.get_cellid_by_point(cx, cy))
        if prev_cid is None or cid != prev_cid:
            cells.append(cid)
            pts.append([cx, cy])
            prev_cid = cid
    return cells, pts


def generate_spatial_features(src: Sequence[Sequence[float]], cellspace) -> np.ndarray:
    """Compute 4D spatial features [norm_x, norm_y, norm_dist, norm_radian] matching upstream TrajCL."""
    n = len(src)
    x_span = max(1e-6, cellspace.x_max - cellspace.x_min)
    y_span = max(1e-6, cellspace.y_max - cellspace.y_min)
    feats = np.zeros((n, 4), dtype=np.float32)

    for i in range(n):
        feats[i, 0] = (src[i][0] - cellspace.x_min) / x_span
        feats[i, 1] = (src[i][1] - cellspace.y_min) / y_span

    if n >= 3:
        lens = [
            math.hypot(src[i + 1][0] - src[i][0], src[i + 1][1] - src[i][1])
            for i in range(n - 1)
        ]
        dist_scale = LOCAL_MASK_SIDELEN / 1.414
        for i in range(1, n - 1):
            dist = 0.5 * (lens[i - 1] + lens[i]) / dist_scale
            radian = (
                math.pi
                - math.atan2(src[i - 1][0] - src[i][0], src[i - 1][1] - src[i][1])
                + math.atan2(src[i + 1][0] - src[i][0], src[i + 1][1] - src[i][1])
            )
            feats[i, 2] = dist
            feats[i, 3] = 1.0 - abs(radian) / math.pi
    return feats


def build_cell_vocab(
    train_trajs: Sequence[Sequence[Sequence[float]]], cellspace
) -> Tuple[Dict[int, int], np.ndarray]:
    """Build compact cell vocabulary strictly on training trajectories and return normalized 2D cell coordinates."""
    seen = set()
    for traj in train_trajs:
        cells, _ = merc2cell_clamped(traj, cellspace)
        seen.update(cells)
    ordered = sorted(seen)
    cell2idx = {cid: idx for idx, cid in enumerate(ordered)}
    coords = np.zeros((len(ordered) + 1, 2), dtype=np.float32)
    x_denom = max(1.0, float(cellspace.x_size - 1))
    y_denom = max(1.0, float(cellspace.y_size - 1))
    for idx, cid in enumerate(ordered):
        ix, iy = cellspace.get_xyidx_by_cellid(cid)
        coords[idx, 0] = ix / x_denom
        coords[idx, 1] = iy / y_denom
    coords[-1] = 0.5
    return cell2idx, coords
