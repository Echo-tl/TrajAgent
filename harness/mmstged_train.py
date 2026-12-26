"""Map-constrained sparse trajectory recovery training with pure-PyTorch MM-STGED (IEEE TKDE 2024)."""
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .mmstged_data import build_recovery_graph_state, encode_sparse_routes, read_routes
from .sequence_train import save, step


def _load_mmstged_module():
    model_file = Path(__file__).resolve().parents[1] / "UniEnv/model_lib/MM-STGED/model.py"
    if not model_file.is_file():
        raise ValueError(f"MM-STGED model file missing at {model_file}")
    spec = importlib.util.spec_from_file_location("mmstged_model_module", model_file)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load MM-STGED module from {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MMSTGEDRouteTensors:
    """All sparse recovery routes padded once on the training device for fast batch indexing."""

    def __init__(self, routes, device):
        self.lengths = [len(item[0]) for item in routes]
        shape = (len(routes), max(self.lengths, default=0))
        row = np.repeat(np.arange(len(routes)), self.lengths)
        col = np.concatenate([np.arange(n) for n in self.lengths]) if routes else row
        cols = []
        for field in (0, 1, 2, 3):
            values = np.zeros(shape, dtype=np.int64)
            if routes:
                values[row, col] = np.concatenate([np.asarray(item[field], dtype=np.int64) for item in routes])
            cols.append(torch.from_numpy(values).to(device))
        self.masked, self.obs, self.anchors, self.targets = cols
        self.days = torch.tensor([item[4] for item in routes], dtype=torch.long, device=device)
        self.slots = torch.tensor([item[5] for item in routes], dtype=torch.long, device=device)

    def batch(self, indices):
        longest = max(self.lengths[i] for i in indices)
        idx = torch.tensor(indices, dtype=torch.long, device=self.masked.device)
        masked = self.masked[idx, :longest]
        obs = self.obs[idx, :longest]
        anchors = self.anchors[idx, :longest]
        targets = self.targets[idx, :longest]
        pad_mask = masked == 0
        return masked, obs, anchors, targets, pad_mask, self.days[idx], self.slots[idx]


def _build_device_tables(state, device):
    return {
        "highway_ids": torch.from_numpy(state["highway_ids"]).to(device),
        "link_static": torch.from_numpy(state["link_static"]).to(device),
        "mid_lonlat": torch.from_numpy(state["mid_lonlat"]).to(device),
        "coord_mean": torch.from_numpy(state["coord_mean"]).to(device),
        "coord_std": torch.from_numpy(state["coord_std"]).to(device),
        "meters_per_deg": torch.from_numpy(state["meters_per_deg"]).to(device),
        "nbr_ids": torch.from_numpy(state["nbr_ids"]).to(device),
        "macro_cand_ids": torch.from_numpy(state["macro_cand_ids"]).to(device),
        "macro_cand_scores": torch.from_numpy(state["macro_cand_scores"]).to(device),
    }


def train(data, cfg, device, weights, *, checkpoint=None, final=False):
    mmstged_mod = _load_mmstged_module()
    MMSTGEDModel = mmstged_mod.MMSTGEDModel

    files = {key: Path(path) for key, path in data["files"].items()}
    limit = data.get("sample_sequences")
    train_routes = read_routes(files["train"], limit=limit)
    state = build_recovery_graph_state(files["edges"], files["nodes"], train_routes)
    encoded_train = encode_sparse_routes(train_routes, state)
    if not encoded_train:
        raise ValueError("MM-STGED training set produced no valid sparse recovery routes.")

    validation_ids = data.get("validation_ids")
    val_routes = read_routes(
        files["val"], allowed_ids=validation_ids, limit=None if validation_ids is not None else limit
    )
    encoded_val = encode_sparse_routes(val_routes, state)
    if not encoded_val and not final:
        raise ValueError("MM-STGED validation split produced no valid sparse recovery routes.")

    dev = torch.device(device)
    tables = _build_device_tables(state, dev)
    top_k_macro = min(int(cfg["top_K"]), tables["macro_cand_ids"].size(1))
    coord_loss_weight = float(cfg["coord_loss_weight"])

    model = MMSTGEDModel(
        num_links=state["num_links"],
        num_highways=state["num_highways"],
        link_static_dim=state["link_static"].shape[1],
        hidden_dim=int(cfg["hidden_dim"]),
        num_layers=int(cfg["num_layers"]),
        num_heads=int(cfg["num_heads"]),
        dropout=float(cfg["dropout"]),
    ).to(dev)

    batch_size = int(cfg["batch_size"])
    train_tensors = MMSTGEDRouteTensors(encoded_train, dev)
    val_tensors = MMSTGEDRouteTensors(encoded_val, dev)
    train_loader = DataLoader(range(len(encoded_train)), batch_size=batch_size, shuffle=True, collate_fn=list)

    def forward_batch(masked, obs, anchors, pad_mask, days, slots):
        hw_ids = tables["highway_ids"][masked]
        link_static = tables["link_static"][masked]
        nbr_ids = tables["nbr_ids"][masked]
        nbr_hw = tables["highway_ids"][nbr_ids]
        nbr_static = tables["link_static"][nbr_ids]
        nbr_mask = nbr_ids != 0
        cand_ids = tables["macro_cand_ids"][anchors, :top_k_macro]
        cand_scores = tables["macro_cand_scores"][anchors, :top_k_macro]
        return model(
            masked,
            hw_ids,
            link_static,
            obs.float(),
            nbr_ids,
            nbr_hw,
            nbr_static,
            nbr_mask,
            days,
            slots,
            pad_mask,
            cand_ids=cand_ids,
            cand_scores=cand_scores,
        )

    @torch.no_grad()
    def evaluate(routes):
        model.eval()
        if not routes.lengths:
            raise ValueError("MM-STGED evaluation split has zero valid routes.")
        top_k = min(5, state["num_links"])
        hit1_sum = 0.0
        hit5_sum = 0.0
        dist_m_sum = 0.0
        masked_count = 0
        recall_sum = 0.0
        precision_sum = 0.0
        route_count = 0
        for indices in DataLoader(range(len(routes.lengths)), batch_size=batch_size, collate_fn=list):
            masked, obs, anchors, targets, pad_mask, days, slots = routes.batch(indices)
            seg_logits, _ = forward_batch(masked, obs, anchors, pad_mask, days, slots)
            seg_logits[:, :, 0] = -1e9
            valid = targets != 0
            pred_full = seg_logits.argmax(dim=-1)
            valid_logits = seg_logits[valid]
            valid_targets = targets[valid]
            if valid_targets.numel() == 0:
                continue
            topk_idx = valid_logits.topk(top_k, dim=-1).indices
            pred1 = topk_idx[:, 0]
            hit1_sum += (pred1 == valid_targets).float().sum().item()
            hit5_sum += (topk_idx == valid_targets.unsqueeze(1)).any(dim=1).float().sum().item()
            pred_xy = tables["mid_lonlat"][pred1]
            true_xy = tables["mid_lonlat"][valid_targets]
            diff_m = (pred_xy - true_xy) * tables["meters_per_deg"]
            dist_m_sum += torch.linalg.norm(diff_m, dim=-1).sum().item()
            masked_count += int(valid_targets.numel())
            # Route-level set Recall / Precision over masked road segments
            valid_cpu = valid.cpu().numpy()
            pred_cpu = pred_full.cpu().numpy()
            targ_cpu = targets.cpu().numpy()
            for row_v, row_p, row_t in zip(valid_cpu, pred_cpu, targ_cpu):
                if not row_v.any():
                    continue
                true_set = set(row_t[row_v].tolist())
                pred_set = set(row_p[row_v].tolist())
                inter = len(true_set & pred_set)
                recall_sum += inter / len(true_set)
                precision_sum += inter / max(1, len(pred_set))
                route_count += 1
        if masked_count == 0 or route_count == 0:
            raise ValueError("MM-STGED evaluation split has zero masked recovery points.")
        acc1 = hit1_sum / masked_count
        recall = recall_sum / route_count
        precision = precision_sum / route_count
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        return {
            "Acc@1": acc1,
            "Recall": recall,
            "Precision": precision,
            "F1": f1,
            "Acc@5": hit5_sum / masked_count,
            "MAE": dist_m_sum / masked_count,
        }

    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if final:
            test_routes = read_routes(files["test"], limit=limit)
            encoded_test = encode_sparse_routes(test_routes, state)
            if not encoded_test:
                raise ValueError("MM-STGED test split produced no valid sparse recovery routes.")
            return evaluate(MMSTGEDRouteTensors(encoded_test, dev))
        return evaluate(val_tensors)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    epochs = int(cfg["epochs"])
    patience = cfg.get("early_stopping_patience")
    best_score = -1.0
    best_epoch = 0
    best_metrics = None
    best_weights = None
    history = []

    for epoch in range(epochs):
        model.train()
        for indices in train_loader:
            masked, obs, anchors, targets, pad_mask, days, slots = train_tensors.batch(indices)
            seg_logits, coord_pred = forward_batch(masked, obs, anchors, pad_mask, days, slots)
            loss_seg = F.cross_entropy(seg_logits.reshape(-1, seg_logits.size(-1)), targets.reshape(-1), ignore_index=0)
            valid = targets != 0
            if coord_loss_weight > 0.0 and valid.any():
                true_norm_xy = (tables["mid_lonlat"][targets[valid]] - tables["coord_mean"]) / tables["coord_std"]
                loss_coord = F.smooth_l1_loss(coord_pred[valid], true_norm_xy)
                loss = loss_seg + coord_loss_weight * loss_coord
            else:
                loss = loss_seg
            step(optimizer, loss)

        metrics = evaluate(val_tensors)
        scheduler.step(metrics["Acc@1"])
        history.append(metrics)
        if metrics["Acc@1"] > best_score:
            best_score = metrics["Acc@1"]
            best_epoch = epoch
            best_metrics = metrics
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"Epoch {epoch + 1}/{epochs}: validation {metrics}", flush=True)
        if patience is not None and (epoch - best_epoch) >= patience:
            break

    if best_weights is None or best_metrics is None:
        raise ValueError("MM-STGED training produced no valid validation metrics.")

    save("validation", best_metrics)
    model.load_state_dict(best_weights)
    if weights:
        torch.save(best_weights, "weights.pt")
    if "test" in files:
        test_routes = read_routes(files["test"], limit=limit)
        encoded_test = encode_sparse_routes(test_routes, state)
        save("test", evaluate(MMSTGEDRouteTensors(encoded_test, dev)))
    save(
        "split_info",
        {
            "train": len(encoded_train),
            "validation": len(encoded_val),
            "num_links": state["num_links"],
            "best_epoch": best_epoch + 1,
            "epochs_run": len(history),
            "epochs_budgeted": epochs,
            "steps_per_epoch": len(train_loader),
            "history": history,
            "early_stopped": len(history) < epochs,
        },
    )
