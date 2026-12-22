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


def _coords_to_mercator(coords: Sequence[Sequence[float]]) -> np.ndarray:
    """lonlat2meters for a whole trajectory."""
    pairs = np.array([pair[:2] for pair in coords[:MAX_TRAJ_LEN]], dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(pairs).all():
        raise ValueError("Non-finite GPS coordinate in TrajCL input.")
    if len(pairs) < 2:
        raise ValueError("TrajCL trajectory must contain at least 2 points.")
    sine = np.sin(np.clip(pairs[:, 1], -85.0, 85.0) * 0.017453292519943295)
    return np.stack([6378137.0 * (pairs[:, 0] * 0.017453292519943295),
                     3189068.5 * np.log((1.0 + sine) / (1.0 - sine))], axis=1)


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
    low = np.min([np.min(traj, axis=0) for traj in train_trajs], axis=0)
    high = np.max([np.max(traj, axis=0) for traj in train_trajs], axis=0)
    x_min, y_min = (float(v) - CELLSPACE_BUFFER for v in low)
    x_max, y_max = (float(v) + CELLSPACE_BUFFER for v in high)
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


def clamped_cells(src, cellspace) -> Tuple[np.ndarray, np.ndarray]:
    """Clamped points and the cell of every point."""
    eps_x = max(1e-6, (cellspace.x_max - cellspace.x_min) * 1e-9)
    eps_y = max(1e-6, (cellspace.y_max - cellspace.y_min) * 1e-9)
    xy = np.asarray(src, dtype=np.float64)
    x = np.minimum(np.maximum(xy[:, 0], cellspace.x_min), cellspace.x_max - eps_x)
    y = np.minimum(np.maximum(xy[:, 1], cellspace.y_min), cellspace.y_max - eps_y)
    ix = (x - cellspace.x_min).astype(np.int64) // cellspace.x_unit
    iy = (y - cellspace.y_min).astype(np.int64) // cellspace.y_unit
    return np.stack([x, y], axis=1), ix * cellspace.y_size + iy


class PreparedTrajectory:
    """Clamped points and their cells. Both depend on single points, so any subset of a trajectory can reuse them."""
    __slots__ = ("points", "cells", "vocab")

    def __init__(self, src, cellspace, cell2idx, unk_idx):
        self.points, self.cells = clamped_cells(src, cellspace)
        self.vocab = np.fromiter((cell2idx.get(int(c), unk_idx) for c in self.cells), np.int64, len(self.cells))


def encode_batch(items, cellspace, unk_idx):
    """Encode (PreparedTrajectory, kept point indices or None) pairs into padded (L, B) cells and (L, B, 4) features.

    Same values as merc2cell_clamped followed by generate_spatial_features, computed for the whole batch at once.
    """
    points, cells, vocab, sizes = [], [], [], []
    for item, keep in items:
        points.append(item.points if keep is None else item.points[keep])
        cells.append(item.cells if keep is None else item.cells[keep])
        vocab.append(item.vocab if keep is None else item.vocab[keep])
        sizes.append(len(cells[-1]))
    points, cells, vocab = map(np.concatenate, (points, cells, vocab))
    batch = np.repeat(np.arange(len(sizes)), sizes)
    # Consecutive points in the same cell collapse into the first one.
    fresh = np.ones(len(cells), dtype=bool)
    fresh[1:] = (cells[1:] != cells[:-1]) | (batch[1:] != batch[:-1])
    points, vocab, batch = points[fresh], vocab[fresh], batch[fresh]
    lengths = np.bincount(batch, minlength=len(sizes))
    row = np.arange(len(batch)) - np.repeat(np.cumsum(lengths) - lengths, lengths)

    feats = np.zeros((len(batch), 4), dtype=np.float32)
    feats[:, 0] = (points[:, 0] - cellspace.x_min) / max(1e-6, cellspace.x_max - cellspace.x_min)
    feats[:, 1] = (points[:, 1] - cellspace.y_min) / max(1e-6, cellspace.y_max - cellspace.y_min)
    inner = np.flatnonzero((row > 0) & (row < lengths[batch] - 1))
    if len(inner):
        before, after = points[inner - 1] - points[inner], points[inner + 1] - points[inner]
        dist = 0.5 * (np.hypot(before[:, 0], before[:, 1]) + np.hypot(after[:, 0], after[:, 1]))
        radian = math.pi - np.arctan2(before[:, 0], before[:, 1]) + np.arctan2(after[:, 0], after[:, 1])
        feats[inner, 2] = dist / (LOCAL_MASK_SIDELEN / 1.414)
        feats[inner, 3] = 1.0 - np.abs(radian) / math.pi

    keep = row < MAX_TRAJ_LEN
    lengths = np.minimum(lengths, MAX_TRAJ_LEN)
    padded = np.full((int(lengths.max()), len(sizes)), unk_idx, dtype=np.int64)
    spatial = np.zeros((*padded.shape, 4), dtype=np.float32)
    padded[row[keep], batch[keep]] = vocab[keep]
    spatial[row[keep], batch[keep]] = feats[keep]
    return padded, spatial, lengths.astype(np.int64)


def build_cell_vocab(
    train_trajs: Sequence[Sequence[Sequence[float]]], cellspace
) -> Tuple[Dict[int, int], np.ndarray]:
    """Build compact cell vocabulary strictly on training trajectories and return normalized 2D cell coordinates."""
    ordered = np.unique(np.concatenate([clamped_cells(traj, cellspace)[1] for traj in train_trajs])).tolist()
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
