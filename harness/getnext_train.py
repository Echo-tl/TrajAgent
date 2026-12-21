"""Next-POI prediction training with the official GETNext network modules."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import torch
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
    default = Path(__file__).resolve().parents[2] / "GETNext-upstream"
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


def _collate_sessions(batch):
    bs = len(batch)
    lengths = [len(item[1]) for item in batch]
    max_len = max(lengths)
    user_idx = torch.tensor([item[0] for item in batch], dtype=torch.long)
    in_poi = torch.zeros((bs, max_len), dtype=torch.long)
    in_time = torch.zeros((bs, max_len), dtype=torch.float32)
    in_cat = torch.zeros((bs, max_len), dtype=torch.long)
    out_poi = torch.full((bs, max_len), -1, dtype=torch.long)
    out_time = torch.full((bs, max_len), -1.0, dtype=torch.float32)
    out_cat = torch.full((bs, max_len), -1, dtype=torch.long)
    seq_lens = torch.tensor(lengths, dtype=torch.long)

    for i, item in enumerate(batch):
        length = lengths[i]
        in_poi[i, :length] = torch.tensor(item[1], dtype=torch.long)
        in_time[i, :length] = torch.tensor(item[2], dtype=torch.float32)
        in_cat[i, :length] = torch.tensor(item[3], dtype=torch.long)
        out_poi[i, :length] = torch.tensor(item[4], dtype=torch.long)
        out_time[i, :length] = torch.tensor(item[5], dtype=torch.float32)
        out_cat[i, :length] = torch.tensor(item[6], dtype=torch.long)
    return user_idx, in_poi, in_time, in_cat, out_poi, out_time, out_cat, seq_lens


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

    def graph_attention_rows(self, src_pois, wh1, wh2, csr_row_ptr, adj_cols, adj_vals):
        """Exact equivalent of NodeAttnMap(X, A)[src_pois, :] without materializing the N x N matrix."""
        m = src_pois.shape[0]
        device = wh1.device
        e = self.node_attn_model.leakyrelu(wh1[src_pois] + wh2.T)  # (M, num_pois)
        a_rows = torch.ones((m, self.num_pois), dtype=e.dtype, device=device)
        src_cpu = src_pois.detach().cpu().numpy()
        row_ids = []
        col_ids = []
        vals = []
        for idx, u in enumerate(src_cpu):
            start = int(csr_row_ptr[u])
            end = int(csr_row_ptr[u + 1])
            if end > start:
                row_ids.append(np.full(end - start, idx, dtype=np.int64))
                col_ids.append(adj_cols[start:end])
                vals.append(adj_vals[start:end])
        if row_ids:
            r_t = torch.from_numpy(np.concatenate(row_ids)).to(device=device, dtype=torch.long)
            c_t = torch.from_numpy(np.concatenate(col_ids)).to(device=device, dtype=torch.long)
            v_t = torch.from_numpy(np.concatenate(vals)).to(device=device, dtype=e.dtype)
            a_rows.index_put_((r_t, c_t), v_t, accumulate=True)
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
        src_mask = self.seq_model.generate_square_subsequent_mask(seq_len).to(src.device)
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
    csr_row_ptr = graph["csr_row_ptr"]
    adj_cols = graph["adj_cols"]
    adj_vals = graph["adj_vals"]

    model = GETNextWrapper(
        upstream,
        num_pois=graph["num_pois"],
        num_users=graph["num_users"],
        num_cats=graph["num_cats"],
        nfeat=graph["node_features"].shape[1],
        cfg=cfg,
    ).to(dev)

    batch_size = int(cfg["batch"])
    train_loader = DataLoader(encoded_train, batch_size=batch_size, shuffle=True, collate_fn=_collate_sessions)
    val_loader = DataLoader(encoded_val, batch_size=batch_size, shuffle=False, collate_fn=_collate_sessions)

    @torch.no_grad()
    def evaluate(loader):
        model.eval()
        poi_embeddings, wh1, wh2 = model.encode_graph(node_x, adj_sparse)
        hit1 = hit5 = hit10 = 0
        mrr_sum = 0.0
        total = 0
        top_k = min(10, graph["num_pois"])
        for user_idx, in_poi, in_time, in_cat, out_poi, _, _, seq_lens in loader:
            user_idx = user_idx.to(dev)
            in_poi = in_poi.to(dev)
            in_time = in_time.to(dev)
            in_cat = in_cat.to(dev)
            out_poi = out_poi.to(dev)
            seq_lens = seq_lens.to(dev)

            out_poi_logits, _, _ = model.forward_sequence(user_idx, in_poi, in_time, in_cat, poi_embeddings)
            b_idx = torch.arange(len(seq_lens), device=dev)
            last_pos = seq_lens - 1
            last_src_pois = in_poi[b_idx, last_pos]
            last_targets = out_poi[b_idx, last_pos]
            last_logits = out_poi_logits[b_idx, last_pos] + model.graph_attention_rows(
                last_src_pois, wh1, wh2, csr_row_ptr, adj_cols, adj_vals
            )
            top_indices = last_logits.topk(top_k, dim=-1).indices
            target_col = last_targets.unsqueeze(1)
            hit1 += (top_indices[:, :1] == target_col).any(dim=1).sum().item()
            hit5 += (top_indices[:, :min(5, top_k)] == target_col).any(dim=1).sum().item()
            hit10 += (top_indices == target_col).any(dim=1).sum().item()

            target_scores = last_logits.gather(1, target_col)
            ranks = (last_logits > target_scores).sum(dim=1).float() + 1.0
            mrr_sum += (1.0 / ranks).sum().item()
            total += len(seq_lens)
        if total == 0:
            raise ValueError("GETNext evaluation split has zero valid samples.")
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
            test_loader = DataLoader(encoded_test, batch_size=batch_size, shuffle=False, collate_fn=_collate_sessions)
            return evaluate(test_loader)
        return evaluate(val_loader)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.1, patience=2)

    epochs = int(cfg["epochs"])
    patience = cfg.get("early_stopping_patience")
    best_score = -1.0
    best_epoch = 0
    best_metrics = None
    best_weights = None
    history = []

    for epoch in range(epochs):
        model.train()
        for user_idx, in_poi, in_time, in_cat, out_poi, out_time, out_cat, _ in train_loader:
            user_idx = user_idx.to(dev)
            in_poi = in_poi.to(dev)
            in_time = in_time.to(dev)
            in_cat = in_cat.to(dev)
            out_poi = out_poi.to(dev)
            out_time = out_time.to(dev)
            out_cat = out_cat.to(dev)

            poi_embeddings, wh1, wh2 = model.encode_graph(node_x, adj_sparse)
            out_poi_logits, out_time_pred, out_cat_logits = model.forward_sequence(
                user_idx, in_poi, in_time, in_cat, poi_embeddings
            )
            valid = out_poi != -1
            src_pois_valid = in_poi[valid]
            adj_logits = out_poi_logits[valid] + model.graph_attention_rows(
                src_pois_valid, wh1, wh2, csr_row_ptr, adj_cols, adj_vals
            )
            loss_poi = F.cross_entropy(adj_logits, out_poi[valid])
            loss_time = F.mse_loss(out_time_pred[valid].squeeze(-1), out_time[valid])
            loss_cat = F.cross_entropy(out_cat_logits[valid], out_cat[valid])
            loss = loss_poi + TIME_LOSS_WEIGHT * loss_time + loss_cat
            step(optimizer, loss)

        metrics = evaluate(val_loader)
        scheduler.step(metrics["Acc@5"])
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
        test_loader = DataLoader(encoded_test, batch_size=batch_size, shuffle=False, collate_fn=_collate_sessions)
        save("test", evaluate(test_loader))
    save(
        "split_info",
        {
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
