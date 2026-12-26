"""Road-network-constrained autoregressive trajectory generation training with MobilityGPT (2024)."""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .mobilitygpt_data import build_rcm_state, encode_trajectories, read_trajectories
from .sequence_train import save, step

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "UniEnv/model_lib"))


class MobilityGPTTensors:
    """All autoregressive sequences padded once on device for fast batch slicing."""

    def __init__(self, sequences, device):
        self.lengths = [len(item[0]) for item in sequences]
        shape = (len(sequences), max(self.lengths, default=0))
        row = np.repeat(np.arange(len(sequences)), self.lengths)
        col = np.concatenate([np.arange(n) for n in self.lengths]) if sequences else row
        in_arr = np.zeros(shape, dtype=np.int64)
        out_arr = np.zeros(shape, dtype=np.int64)
        if sequences:
            in_arr[row, col] = np.concatenate([np.asarray(item[0], dtype=np.int64) for item in sequences])
            out_arr[row, col] = np.concatenate([np.asarray(item[1], dtype=np.int64) for item in sequences])
        self.in_links = torch.from_numpy(in_arr).to(device)
        self.out_links = torch.from_numpy(out_arr).to(device)
        self.days = torch.tensor([item[2] for item in sequences], dtype=torch.long, device=device)
        self.slots = torch.tensor([item[3] for item in sequences], dtype=torch.long, device=device)

    def batch(self, indices):
        longest = max(self.lengths[i] for i in indices)
        idx = torch.tensor(indices, dtype=torch.long, device=self.in_links.device)
        in_l = self.in_links[idx, :longest]
        out_l = self.out_links[idx, :longest]
        pad_mask = in_l == 0
        return in_l, out_l, pad_mask, self.days[idx], self.slots[idx]


def train(data, cfg, device, weights, *, checkpoint=None, final=False):
    from MobilityGPT.model import MobilityGPTModel

    files = {key: Path(path) for key, path in data["files"].items()}
    limit = data.get("sample_sequences")
    train_trajs = read_trajectories(files["train"], limit=limit)
    state = build_rcm_state(files["edges"], train_trajs)
    encoded_train = encode_trajectories(train_trajs, state["num_links"])
    if not encoded_train:
        raise ValueError("MobilityGPT training set produced no valid trajectories.")

    validation_ids = data.get("validation_ids")
    val_trajs = read_trajectories(
        files["val"], allowed_ids=validation_ids, limit=None if validation_ids is not None else limit
    )
    encoded_val = encode_trajectories(val_trajs, state["num_links"])
    if not encoded_val and not final:
        raise ValueError("MobilityGPT validation split produced no valid trajectories.")

    dev = torch.device(device)
    rcm_table = torch.from_numpy(state["rcm_neighbors"]).to(dev)
    out_degree = torch.from_numpy(state["out_degree"]).to(dev)
    model = MobilityGPTModel(
        num_links=state["num_links"],
        n_embd=int(cfg["n_embd"]),
        n_head=int(cfg["n_head"]),
        n_layer=int(cfg["n_layer"]),
        dropout=float(cfg["dropout"]),
    ).to(dev)

    batch_size = int(cfg["batch_size"])
    train_tensors = MobilityGPTTensors(encoded_train, dev)
    val_tensors = MobilityGPTTensors(encoded_val, dev)
    train_loader = DataLoader(range(len(encoded_train)), batch_size=batch_size, shuffle=True, collate_fn=list)

    @torch.no_grad()
    def evaluate(sequences):
        model.eval()
        if not sequences.lengths:
            raise ValueError("MobilityGPT evaluation split has zero valid trajectories.")
        top_k = min(5, state["num_links"])
        hit1_sum = 0.0
        hit5_sum = 0.0
        branch_hit1_sum = 0.0
        branch_count = 0
        valid_conn_sum = 0.0
        nll_sum = 0.0
        token_count = 0
        for indices in DataLoader(range(len(sequences.lengths)), batch_size=batch_size, collate_fn=list):
            in_l, out_l, pad_mask, days, slots = sequences.batch(indices)
            rcm_nbrs = rcm_table[in_l]
            deg = out_degree[in_l]
            logits = model(in_l, days, slots, pad_mask=pad_mask)
            # Suppress padding token 0 during scoring
            logits[:, :, 0] = -1e9
            valid = out_l != 0
            valid_logits = logits[valid]
            valid_targets = out_l[valid]
            valid_rcm = rcm_nbrs[valid]
            valid_deg = deg[valid]
            if valid_targets.numel() == 0:
                continue
            nll_sum += F.cross_entropy(valid_logits, valid_targets, reduction="sum").item()
            top5 = valid_logits.topk(top_k, dim=-1).indices
            pred1 = top5[:, 0]
            correct1 = pred1 == valid_targets
            hit1_sum += correct1.float().sum().item()
            hit5_sum += (top5 == valid_targets.unsqueeze(1)).any(dim=1).float().sum().item()
            branch_mask = valid_deg >= 2
            if branch_mask.any():
                branch_hit1_sum += correct1[branch_mask].float().sum().item()
                branch_count += int(branch_mask.sum().item())
            is_connected = (valid_rcm == pred1.unsqueeze(1)).any(dim=1)
            valid_conn_sum += is_connected.float().sum().item()
            token_count += int(valid_targets.numel())
        if token_count == 0:
            raise ValueError("MobilityGPT evaluation split has zero valid tokens.")
        acc1 = hit1_sum / token_count
        branch_acc1 = (branch_hit1_sum / branch_count) if branch_count > 0 else acc1
        nll = nll_sum / token_count
        return {
            "Acc@1": acc1,
            "BranchAcc@1": branch_acc1,
            "Acc@5": hit5_sum / token_count,
            "ValidRate": valid_conn_sum / token_count,
            "NLL": nll,
            "Perplexity": math.exp(min(nll, 20.0)),
        }

    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if final:
            test_trajs = read_trajectories(files["test"], limit=limit)
            encoded_test = encode_trajectories(test_trajs, state["num_links"])
            if not encoded_test:
                raise ValueError("MobilityGPT test split produced no valid trajectories.")
            return evaluate(MobilityGPTTensors(encoded_test, dev))
        return evaluate(val_tensors)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )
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
            in_l, out_l, pad_mask, days, slots = train_tensors.batch(indices)
            logits = model(in_l, days, slots, pad_mask=pad_mask)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), out_l.reshape(-1), ignore_index=0)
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
        raise ValueError("MobilityGPT training produced no valid validation metrics.")

    save("validation", best_metrics)
    model.load_state_dict(best_weights)
    if weights:
        torch.save(best_weights, "weights.pt")
    if "test" in files:
        test_trajs = read_trajectories(files["test"], limit=limit)
        encoded_test = encode_trajectories(test_trajs, state["num_links"])
        save("test", evaluate(MobilityGPTTensors(encoded_test, dev)))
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
