"""Contrastive GPS trajectory retrieval training using the official TrajCL DualSTB + MoCo modules."""
import importlib.util
import math
import os
import queue
import random
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .sequence_train import save, step
from .trajcl_data import (
    CELL_SIZE,
    PreparedTrajectory,
    build_cell_vocab,
    encode_batch,
    fit_cellspace_bounds,
    read_retrieval_split,
    read_train_trajectories,
)


TRANS_HIDDEN_DIM = 2048
TRANS_POS_DROPOUT = 0.1
MOCO_QUEUE_SIZE = 2048
MOCO_TEMPERATURE = 0.05
TRAJCL_BATCH_SIZE = 128
TRAJCL_LR = 0.001
TRAJCL_WEIGHT_DECAY = 1e-4
TRAJCL_LR_STEP = 5
TRAJCL_LR_GAMMA = 0.5
TRAJ_MASK_RATIO = 0.3
TRAJ_SUBSET_RATIO = 0.7
PREFETCH_BATCHES = 8


def _load_module(name: str, path: Path):
    if not path.is_file():
        raise ValueError(f"Missing TrajCL upstream file: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load TrajCL module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_upstream_modules():
    default = Path(__file__).resolve().parents[1] / "UniEnv/model_lib/TrajCL"
    upstream = Path(os.environ.get("TRAJCL_SOURCE", default)).resolve()
    dual_attn = _load_module("trajcl_upstream_dual_attention", upstream / "model/dual_attention.py")
    moco = _load_module("trajcl_upstream_moco", upstream / "model/moco.py")
    cellspace = _load_module("trajcl_upstream_cellspace", upstream / "utils/cellspace.py")
    return dual_attn, moco, cellspace


def _aug_mask(length):
    """Indices kept after random point masking. None keeps every point."""
    drop = int(length * TRAJ_MASK_RATIO)
    if length - drop < 2:
        drop = max(0, length - 2)
    if drop == 0:
        return None
    keep = np.ones(length, dtype=bool)
    keep[random.sample(range(length), drop)] = False
    return np.flatnonzero(keep)


def _aug_subset(length):
    """A random contiguous part of the trajectory. None keeps every point."""
    keep = max(2, int(length * TRAJ_SUBSET_RATIO))
    if keep >= length:
        return None
    start = random.randint(0, length - keep)
    return slice(start, start + keep)


def _init_2d_sinusoidal_embeddings(cell_coords: np.ndarray, dim: int) -> torch.Tensor:
    """Initialize cell embeddings smoothly in 2D space without requiring PyG Node2Vec."""
    n = cell_coords.shape[0]
    half = dim // 2
    quarter = max(1, half // 2)
    freqs = np.exp(np.arange(quarter, dtype=np.float32) * (-math.log(1000.0) / max(1, quarter)))
    x = cell_coords[:, 0:1] * 100.0 * freqs[None, :]
    y = cell_coords[:, 1:2] * 100.0 * freqs[None, :]
    emb = np.zeros((n, dim), dtype=np.float32)
    emb[:, 0:quarter] = np.sin(x)
    emb[:, quarter : 2 * quarter] = np.cos(x)
    emb[:, half : half + quarter] = np.sin(y)
    emb[:, half + quarter : half + 2 * quarter] = np.cos(y)
    norm = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.where(norm < 1e-6, 1.0, norm)
    return torch.from_numpy(emb)


def _to_device(arrays, dev):
    return [torch.from_numpy(a).to(dev) for a in arrays]


def _prefetch(make, items):
    """Yield make(item) in order. One background thread prepares the next batches while the GPU works."""
    ready, stop = queue.Queue(PREFETCH_BATCHES), threading.Event()

    def put(value):
        while not stop.is_set():
            try:
                return ready.put(value, timeout=0.1)
            except queue.Full:
                pass

    def work():
        try:
            for item in items:
                if stop.is_set():
                    return
                put((make(item), None))
            put((None, StopIteration))
        except BaseException as error:  # handed to the training loop
            put((None, error))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        while True:
            value, error = ready.get()
            if error is StopIteration:
                return
            if error is not None:
                raise error
            yield value
    finally:
        stop.set()
        thread.join()


class TrajCLWrapper(nn.Module):
    """Device-agnostic wrapper around upstream DualSTB + MoCo with spatial-prior Cell Embeddings."""

    def __init__(self, dual_attn_mod, moco_mod, cell_coords: np.ndarray, cfg, queue_size: int):
        super().__init__()
        emb_dim = int(cfg["embedding_dim"])
        nhead = int(cfg["trans_attention_head"])
        nlayer = int(cfg["trans_attention_layer"])
        attn_drop = float(cfg["trans_attention_dropout"])
        if emb_dim % nhead != 0:
            raise ValueError(f"embedding_dim ({emb_dim}) must be divisible by trans_attention_head ({nhead}).")

        self.cell_embedding = nn.Embedding(cell_coords.shape[0], emb_dim)
        with torch.no_grad():
            self.cell_embedding.weight.copy_(_init_2d_sinusoidal_embeddings(cell_coords, emb_dim))

        encoder_q = dual_attn_mod.DualSTB(emb_dim, TRANS_HIDDEN_DIM, nhead, nlayer, attn_drop, TRANS_POS_DROPOUT)
        encoder_k = dual_attn_mod.DualSTB(emb_dim, TRANS_HIDDEN_DIM, nhead, nlayer, attn_drop, TRANS_POS_DROPOUT)
        self.clmodel = moco_mod.MoCo(
            encoder_q,
            encoder_k,
            emb_dim,
            max(16, emb_dim // 2),
            queue_size,
            temperature=MOCO_TEMPERATURE,
        )

    def _padding_mask(self, lens: torch.Tensor, max_len: int) -> torch.Tensor:
        return torch.arange(max_len, device=lens.device)[None, :] >= lens[:, None]

    def encode(self, cells: torch.Tensor, spatial: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        src = self.cell_embedding(cells)
        pad_mask = self._padding_mask(lens, cells.shape[0])
        embs = self.clmodel.encoder_q(
            src=src, attn_mask=None, src_padding_mask=pad_mask, src_len=lens, srcspatial=spatial
        )
        return F.normalize(embs, dim=1)

    def forward_contrastive(self, c1, sp1, l1, c2, sp2, l2):
        src1 = self.cell_embedding(c1)
        pad1 = self._padding_mask(l1, c1.shape[0])
        q = self.clmodel.mlp_q(
            self.clmodel.encoder_q(src=src1, attn_mask=None, src_padding_mask=pad1, src_len=l1, srcspatial=sp1)
        )
        q = F.normalize(q, dim=1)

        with torch.no_grad():
            self.clmodel._momentum_update_key_encoder()
            src2 = self.cell_embedding(c2)
            pad2 = self._padding_mask(l2, c2.shape[0])
            k = self.clmodel.mlp_k(
                self.clmodel.encoder_k(src=src2, attn_mask=None, src_padding_mask=pad2, src_len=l2, srcspatial=sp2)
            )
            k = F.normalize(k, dim=1)

        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        l_neg = torch.einsum("nc,ck->nk", [q, self.clmodel.queue.clone().detach()])
        logits = torch.cat([l_pos, l_neg], dim=1) / self.clmodel.temperature
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        self.clmodel._dequeue_and_enqueue(k)
        return logits, labels


def train(data, cfg, device, weights, *, checkpoint=None, final=False):
    dual_attn_mod, moco_mod, cellspace_mod = _load_upstream_modules()
    files = {key: Path(path) for key, path in data["files"].items()}
    limit = data.get("sample_sequences")

    train_trajs = read_train_trajectories(files["train"], limit=limit)
    x_min, y_min, x_max, y_max = fit_cellspace_bounds(train_trajs)
    cellspace = cellspace_mod.CellSpace(int(CELL_SIZE), int(CELL_SIZE), x_min, y_min, x_max, y_max)
    cell2idx, cell_coords = build_cell_vocab(train_trajs, cellspace)
    unk_idx = len(cell2idx)

    dev = torch.device(device)
    batch_size = min(TRAJCL_BATCH_SIZE, len(train_trajs))
    queue_size = max(batch_size, min(MOCO_QUEUE_SIZE, len(train_trajs)))
    model = TrajCLWrapper(dual_attn_mod, moco_mod, cell_coords, cfg, queue_size=queue_size).to(dev)

    def prepare(trajs):
        return [PreparedTrajectory(traj, cellspace, cell2idx, unk_idx) for traj in trajs]

    encoded = {}

    def collection_batches(trajs, eval_bs=128):
        """Evaluation inputs never change, so they are encoded once per collection."""
        if id(trajs) not in encoded:
            items = [(item, None) for item in prepare(trajs)]
            encoded[id(trajs)] = trajs, [
                _to_device(encode_batch(items[start : start + eval_bs], cellspace, unk_idx), dev)
                for start in range(0, len(items), eval_bs)]
        return encoded[id(trajs)][1]

    @torch.no_grad()
    def encode_collection(trajs):
        model.eval()
        return torch.cat([model.encode(*batch) for batch in collection_batches(trajs)], dim=0)

    @torch.no_grad()
    def evaluate_retrieval(queries, gallery, positives):
        q_embs = encode_collection(queries)
        g_embs = encode_collection(gallery)
        sim = torch.matmul(q_embs, g_embs.T)  # (Q, G)
        pos_idx = torch.tensor(positives, dtype=torch.long, device=dev)
        pos_sim = sim.gather(1, pos_idx.unsqueeze(1))
        ranks = (sim > pos_sim).sum(dim=1).float() + 1.0
        hit1 = (ranks <= 1.0).float().mean().item()
        hit5 = (ranks <= 5.0).float().mean().item()
        hit10 = (ranks <= 10.0).float().mean().item()
        mrr = (1.0 / ranks).mean().item()
        mean_rank = ranks.mean().item()
        return {
            "Hit@5": hit5,
            "Hit@1": hit1,
            "Hit@10": hit10,
            "MRR": mrr,
            "MeanRank": mean_rank,
        }

    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if final:
            test_q, test_g, test_pos = read_retrieval_split(
                files["test_queries"], files["test_gallery"], files["test_pairs"], allowed_query_ids=data.get("test_query_ids"), limit=limit
            )
            return evaluate_retrieval(test_q, test_g, test_pos)
        val_q, val_g, val_pos = read_retrieval_split(
            files["val_queries"],
            files["val_gallery"],
            files["val_pairs"],
            allowed_query_ids=data.get("validation_ids"),
            limit=limit,
        )
        return evaluate_retrieval(val_q, val_g, val_pos)

    val_q, val_g, val_pos = read_retrieval_split(
        files["val_queries"],
        files["val_gallery"],
        files["val_pairs"],
        allowed_query_ids=data.get("validation_ids"),
        limit=limit,
    )

    prepared = prepare(train_trajs)

    def make_batch(indices):
        # Runs in the prefetch thread, the only user of the random module during training.
        items = [prepared[i] for i in indices]
        v1 = [(item, _aug_mask(len(item.cells))) for item in items]
        v2 = [(item, _aug_subset(len(item.cells))) for item in items]
        return encode_batch(v1, cellspace, unk_idx) + encode_batch(v2, cellspace, unk_idx)

    drop_last = len(train_trajs) > batch_size
    train_loader = DataLoader(
        range(len(prepared)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
        collate_fn=list,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=TRAJCL_LR, weight_decay=TRAJCL_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=TRAJCL_LR_STEP, gamma=TRAJCL_LR_GAMMA)

    epochs = int(cfg["epochs"])
    patience = cfg.get("early_stopping_patience")
    best_score = -1.0
    best_epoch = 0
    best_metrics = None
    best_weights = None
    history = []

    for epoch in range(epochs):
        model.train()
        # The order is drawn here, so the thread never touches the torch generator.
        for batch in _prefetch(make_batch, list(train_loader)):
            logits, labels = model.forward_contrastive(*_to_device(batch, dev))
            loss = model.clmodel.loss(logits, labels)
            step(optimizer, loss)
        scheduler.step()

        metrics = evaluate_retrieval(val_q, val_g, val_pos)
        history.append(metrics)
        if metrics["Hit@5"] > best_score:
            best_score = metrics["Hit@5"]
            best_epoch = epoch
            best_metrics = metrics
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch + 1}/{epochs}: validation {metrics}", flush=True)
        if patience is not None and (epoch - best_epoch) >= patience:
            break

    if best_weights is None or best_metrics is None:
        raise ValueError("TrajCL training produced no valid validation metrics.")

    save("validation", best_metrics)
    model.load_state_dict(best_weights)
    if weights:
        torch.save(best_weights, "weights.pt")
    if "test_queries" in files:
        test_q, test_g, test_pos = read_retrieval_split(
            files["test_queries"], files["test_gallery"], files["test_pairs"], allowed_query_ids=data.get("test_query_ids"), limit=limit
        )
        save("test", evaluate_retrieval(test_q, test_g, test_pos))
    save(
        "split_info",
        {
            "train": len(train_trajs),
            "validation": len(val_q),
            "gallery": len(val_g),
            "num_cells": len(cell2idx),
            "best_epoch": best_epoch + 1,
            "epochs_run": len(history),
            "epochs_budgeted": epochs,
            "steps_per_epoch": len(train_loader),
            "history": history,
            "early_stopped": len(history) < epochs,
        },
    )
