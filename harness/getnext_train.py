"""Next-POI prediction training with the official GETNext network modules."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import torch
from . import training_actions as actions
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .getnext_data import build_training_graph, encode_sessions, read_sessions
from .sequence_train import save, step


GCN_NHID = [32, 64]
GCN_DROPOUT = 0.3
NODE_ATTN_NHID = 128
TRANSFORMER_NHEAD = 2
TRANSFORMER_NHID = 1024
TRANSFORMER_NLAYERS = 2
TIME_LOSS_WEIGHT = 10.0


def _load_upstream_model_module():
    default = Path(__file__).resolve().parents[1] / "UniEnv/model_lib/GETNext"
    upstream = Path(os.environ.get("GETNEXT_SOURCE", default)).resolve()
    model_file = upstream / "model.py"
    if not model_file.is_file():
        raise ValueError(f"GETNext checkout missing at {upstream}. Set GETNEXT_SOURCE to its root.")
    spec = importlib.util.spec_from_file_location("getnext_upstream_model", model_file)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load GETNext model module from {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SessionTensors:
    """All sessions padded once on the training device, so a batch is only an index operation."""

    def __init__(self, sessions, device):
        self.lengths = [len(item[1]) for item in sessions]
        shape = (len(sessions), max(self.lengths, default=0))
        row = np.repeat(np.arange(len(sessions)), self.lengths)
        column = np.concatenate([np.arange(n) for n in self.lengths]) if sessions else row
        self.columns = []
        for field, dtype, padding in ((1, np.int64, 0), (2, np.float32, 0), (3, np.int64, 0),
                                      (4, np.int64, -1), (5, np.float32, -1), (6, np.int64, -1)):
            values = np.full(shape, padding, dtype=dtype)
            if sessions:
                values[row, column] = np.concatenate([np.asarray(item[field], dtype=dtype) for item in sessions])
            self.columns.append(torch.from_numpy(values).to(device))
        self.users = torch.tensor([item[0] for item in sessions], dtype=torch.long, device=device)
        self.last = torch.tensor(self.lengths, dtype=torch.long, device=device) - 1

    def batch(self, indices):
        """User index, six (B, L) columns padded to the longest session of the batch, last positions."""
        longest = max(self.lengths[i] for i in indices)
        index = torch.tensor(indices, dtype=torch.long, device=self.users.device)
        return self.users[index], *(c[index, :longest] for c in self.columns), self.last[index]


class GETNextWrapper(nn.Module):
    """Wraps upstream GETNext modules with sparse GCN and exact row-wise NodeAttnMap."""

    def __init__(self, upstream, num_pois, num_users, num_cats, nfeat, cfg):
        super().__init__()
        poi_dim = int(cfg["poi-embed-dim"])
        user_dim = int(cfg["user-embed-dim"])
        time_dim = int(cfg["time-embed-dim"])
        cat_dim = int(cfg["cat-embed-dim"])
        embed_size = poi_dim + user_dim + time_dim + cat_dim
        if embed_size % TRANSFORMER_NHEAD != 0:
            raise ValueError(
                f"GETNext combined embedding size ({embed_size}) must be divisible by {TRANSFORMER_NHEAD}."
            )
        self.num_pois = num_pois
        self.masks = {}
        self.poi_embed_model = upstream.GCN(ninput=nfeat, nhid=GCN_NHID, noutput=poi_dim, dropout=GCN_DROPOUT)
        self.node_attn_model = upstream.NodeAttnMap(in_features=nfeat, nhid=NODE_ATTN_NHID, use_mask=False)
        self.user_embed_model = upstream.UserEmbeddings(num_users, user_dim)
        self.time_embed_model = upstream.Time2Vec("sin", out_dim=time_dim)
        self.cat_embed_model = upstream.CategoryEmbeddings(num_cats, cat_dim)
        self.embed_fuse_model1 = upstream.FuseEmbeddings(user_dim, poi_dim)
        self.embed_fuse_model2 = upstream.FuseEmbeddings(time_dim, cat_dim)
        self.seq_model = upstream.TransformerModel(
            num_poi=num_pois,
            num_cat=num_cats,
            embed_size=embed_size,
            nhead=TRANSFORMER_NHEAD,
            nhid=TRANSFORMER_NHID,
            nlayers=TRANSFORMER_NLAYERS,
            dropout=float(cfg["transformer-dropout"]),
        )

    def encode_graph(self, node_x, adj_sparse):
        poi_embeddings = self.poi_embed_model(node_x, adj_sparse)
        wh = torch.mm(node_x, self.node_attn_model.W)
        nhid = self.node_attn_model.out_features
        wh1 = torch.matmul(wh, self.node_attn_model.a[:nhid, :])
        wh2 = torch.matmul(wh, self.node_attn_model.a[nhid:, :])
        return poi_embeddings, wh1, wh2

    def graph_attention_rows(self, src_pois, wh1, wh2, row_ptr, adj_cols, adj_vals):
        """Exact equivalent of NodeAttnMap(X, A)[src_pois, :] without materializing the N x N matrix."""
        m = src_pois.shape[0]
        e = self.node_attn_model.leakyrelu(wh1[src_pois] + wh2.T)  # (M, num_pois)
        a_rows = torch.ones((m, self.num_pois), dtype=e.dtype, device=e.device)
        start = row_ptr[src_pois]
        counts = row_ptr[src_pois + 1] - start
        rows = torch.repeat_interleave(counts)
        # Position of every edge in the CSR arrays: row start plus the offset inside the row.
        edges = torch.arange(len(rows), device=e.device) + (start - counts.cumsum(0) + counts)[rows]
        a_rows.index_put_((rows, adj_cols[edges]), adj_vals[edges].to(e.dtype), accumulate=True)
        return e * a_rows

    def forward_sequence(self, user_idx, in_poi, in_time, in_cat, poi_embeddings):
        bs, seq_len = in_poi.shape
        p_emb = poi_embeddings[in_poi]  # (B, L, poi_dim)
        u_emb = self.user_embed_model(user_idx).unsqueeze(1).expand(-1, seq_len, -1)  # (B, L, user_dim)
        f1 = self.embed_fuse_model1.leaky_relu(
            self.embed_fuse_model1.fuse_embed(torch.cat((u_emb, p_emb), dim=-1))
        )
        t_emb = self.time_embed_model(in_time.reshape(-1, 1)).reshape(bs, seq_len, -1)
        c_emb = self.cat_embed_model(in_cat)
        f2 = self.embed_fuse_model2.leaky_relu(
            self.embed_fuse_model2.fuse_embed(torch.cat((t_emb, c_emb), dim=-1))
        )
        src = torch.cat((f1, f2), dim=-1).transpose(0, 1)  # (L, B, D)
        if seq_len not in self.masks:
            self.masks[seq_len] = self.seq_model.generate_square_subsequent_mask(seq_len).to(src.device)
        src_mask = self.masks[seq_len]
        out_poi, out_time, out_cat = self.seq_model(src, src_mask)
        return out_poi.transpose(0, 1), out_time.transpose(0, 1), out_cat.transpose(0, 1)


def train(data, cfg, device, weights, *, checkpoint=None, final=False):
    upstream = _load_upstream_model_module()
    files = {key: Path(path) for key, path in data["files"].items()}
    limit = data.get("sample_sequences")
    train_sessions = read_sessions(files["train"], limit=limit)
    graph = build_training_graph(train_sessions)

    encoded_train = encode_sessions(
        train_sessions, graph["user2idx"], graph["poi2idx"], graph["poi2cat"], strict_train=True
    )
    if not encoded_train:
        raise ValueError("GETNext training set produced no valid transition sequences.")

    validation_users = data.get("validation_ids")
    val_sessions = read_sessions(files["val"], allowed_users=validation_users, limit=None if validation_users is not None else limit)
    encoded_val = encode_sessions(val_sessions, graph["user2idx"], graph["poi2idx"], graph["poi2cat"], strict_train=False)
    if not encoded_val and not final:
        raise ValueError("GETNext validation split has no sequences covered by training users and POIs.")

    dev = torch.device(device)
    node_x = torch.from_numpy(graph["node_features"]).to(device=dev, dtype=torch.float32)
    indices = torch.from_numpy(np.vstack([graph["adj_rows"], graph["adj_cols"]])).to(device=dev, dtype=torch.long)
    values = torch.from_numpy(graph["adj_vals"]).to(device=dev, dtype=torch.float32)
    adj_sparse = torch.sparse_coo_tensor(
        indices, values, size=(graph["num_pois"], graph["num_pois"]), device=dev, dtype=torch.float32
    ).coalesce()
    csr_row_ptr, adj_cols, adj_vals = (torch.from_numpy(graph[k]).to(dev) for k in ("csr_row_ptr", "adj_cols", "adj_vals"))

    model = GETNextWrapper(
        upstream,
        num_pois=graph["num_pois"],
        num_users=graph["num_users"],
        num_cats=graph["num_cats"],
        nfeat=graph["node_features"].shape[1],
        cfg=cfg,
    ).to(dev)

    batch_size = int(cfg["batch"])
    train_tensors, val_tensors = SessionTensors(encoded_train, dev), SessionTensors(encoded_val, dev)
    # The loader only draws the order.
    train_loader = DataLoader(range(len(encoded_train)), batch_size=batch_size, shuffle=True, collate_fn=list)

    @torch.no_grad()
    def evaluate(sessions):
        model.eval()
        poi_embeddings, wh1, wh2 = model.encode_graph(node_x, adj_sparse)
        results = []
        total = len(sessions.lengths)
        top_k = min(10, graph["num_pois"])
        # A DataLoader also draws one number from the global generator, which later shuffles depend on.
        for indices in DataLoader(range(total), batch_size=batch_size, collate_fn=list):
            user_idx, in_poi, in_time, in_cat, out_poi, _, _, last_pos = sessions.batch(indices)
            out_poi_logits, _, _ = model.forward_sequence(user_idx, in_poi, in_time, in_cat, poi_embeddings)
            b_idx = torch.arange(len(indices), device=dev)
            last_src_pois = in_poi[b_idx, last_pos]
            last_targets = out_poi[b_idx, last_pos]
            last_logits = out_poi_logits[b_idx, last_pos] + model.graph_attention_rows(
                last_src_pois, wh1, wh2, csr_row_ptr, adj_cols, adj_vals
            )
            top_indices = last_logits.topk(top_k, dim=-1).indices
            target_col = last_targets.unsqueeze(1)
            hits = top_indices == target_col
            target_scores = last_logits.gather(1, target_col)
            ranks = (last_logits > target_scores).sum(dim=1).float() + 1.0
            results.append(torch.stack([hits[:, :1].sum().float(), hits[:, :5].sum().float(), hits.sum().float(),
                                        (1.0 / ranks).sum()]))
        if total == 0:
            raise ValueError("GETNext evaluation split has zero valid samples.")
        # One transfer for the whole pass instead of four per batch.
        hit1, hit5, hit10, mrr_sum = (sum(column) for column in zip(*torch.stack(results).tolist()))
        acc5 = hit5 / total
        return {
            "Acc@5": acc5,
            "Recall@5": acc5,
            "Acc@1": hit1 / total,
            "Acc@10": hit10 / total,
            "MRR": mrr_sum / total,
        }

    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if final:
            test_sessions = read_sessions(files["test"], limit=limit)
            encoded_test = encode_sessions(
                test_sessions, graph["user2idx"], graph["poi2idx"], graph["poi2cat"], strict_train=False
            )
            if not encoded_test:
                raise ValueError("GETNext test split has no sequences covered by training users and POIs.")
            return evaluate(SessionTensors(encoded_test, dev))
        return evaluate(val_tensors)

    optimizer = actions.optimizer(cfg, model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    schedule = actions.schedule(cfg, optimizer, 0.1)

    epochs = int(cfg["epochs"])
    patience = cfg.get("early_stopping_patience")
    best_score = -1.0
    best_epoch = 0
    best_metrics = None
    best_weights = None
    history = []
    balance, balance_history = {}, []

    for epoch in range(epochs):
        model.train()
        for indices in train_loader:
            user_idx, in_poi, in_time, in_cat, out_poi, out_time, out_cat, _ = train_tensors.batch(indices)
            poi_embeddings, wh1, wh2 = model.encode_graph(node_x, adj_sparse)
            out_poi_logits, out_time_pred, out_cat_logits = model.forward_sequence(
                user_idx, in_poi, in_time, in_cat, poi_embeddings
            )
            valid = (out_poi != -1).nonzero(as_tuple=True)
            src_pois_valid = in_poi[valid]
            adj_logits = out_poi_logits[valid] + model.graph_attention_rows(
                src_pois_valid, wh1, wh2, csr_row_ptr, adj_cols, adj_vals
            )
            loss_poi = actions.classification(cfg, adj_logits, out_poi[valid])
            loss_time = F.mse_loss(out_time_pred[valid].squeeze(-1), out_time[valid])
            loss_cat = F.cross_entropy(out_cat_logits[valid], out_cat[valid])
            loss = actions.multitask(cfg, loss_poi, loss_time, loss_cat, TIME_LOSS_WEIGHT, ema=balance)
            step(optimizer, loss)
        if balance:
            balance_history.append({k: float(v) for k, v in balance.items()})

        metrics = evaluate(val_tensors)
        schedule(metrics["Acc@5"])
        history.append(metrics)
        if metrics["Acc@5"] > best_score:
            best_score = metrics["Acc@5"]
            best_epoch = epoch
            best_metrics = metrics
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"Epoch {epoch + 1}/{epochs}: validation {metrics}", flush=True)
        if patience is not None and (epoch - best_epoch) >= patience:
            break

    if best_weights is None or best_metrics is None:
        raise ValueError("GETNext training produced no valid validation metrics.")

    save("validation", best_metrics)
    model.load_state_dict(best_weights)
    if weights:
        torch.save(best_weights, "weights.pt")
    if "test" in files:
        test_sessions = read_sessions(files["test"], limit=limit)
        encoded_test = encode_sessions(
            test_sessions, graph["user2idx"], graph["poi2idx"], graph["poi2cat"], strict_train=False
        )
        save("test", evaluate(SessionTensors(encoded_test, dev)))
    save(
        "split_info",
        {
            **actions.lr_info(schedule),
            **({"balance_epoch_end": balance_history} if balance_history else {}),
            "train": len(encoded_train),
            "validation": len(encoded_val),
            "num_users": graph["num_users"],
            "num_pois": graph["num_pois"],
            "num_cats": graph["num_cats"],
            "num_edges": graph["num_edges"],
            "best_epoch": best_epoch + 1,
            "epochs_run": len(history),
            "epochs_budgeted": epochs,
            "steps_per_epoch": len(train_loader),
            "history": history,
            "early_stopped": len(history) < epochs,
        },
    )
