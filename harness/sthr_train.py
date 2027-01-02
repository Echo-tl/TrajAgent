"""Route Travel Time Estimation training with pure-PyTorch STHR (PVLDB 2023)."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import training_actions as actions
from .sequence_train import save, step
from .sthr_data import (
    HIST_BINS,
    PRE_SLOT_NUM,
    SLOTS_PER_DAY,
    build_road_and_traffic_state,
    encode_journeys,
    read_journeys,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "UniEnv/model_lib"))

TIME_SCALE_SEC = 60.0  # Predict in minutes internally for numerical stability, evaluate in seconds


class STHRJourneyTensors:
    """Pre-padded journey tensors on device with fast vectorized graph & speed-histogram lookup."""

    def __init__(self, journeys, device):
        self.lengths = [len(item[0]) for item in journeys]
        shape = (len(journeys), max(self.lengths, default=0))
        row = np.repeat(np.arange(len(journeys)), self.lengths)
        col = np.concatenate([np.arange(n) for n in self.lengths]) if journeys else row
        links = np.zeros(shape, dtype=np.int64)
        if journeys:
            links[row, col] = np.concatenate([np.asarray(item[0], dtype=np.int64) for item in journeys])
        self.links = torch.from_numpy(links).to(device)
        self.days = torch.tensor([item[1] for item in journeys], dtype=torch.long, device=device)
        self.slots = torch.tensor([item[2] for item in journeys], dtype=torch.long, device=device)
        self.rlen_norm = torch.tensor([item[3] for item in journeys], dtype=torch.float32, device=device)
        self.rcnt_norm = torch.tensor([item[4] for item in journeys], dtype=torch.float32, device=device)
        self.targets = torch.tensor([item[5] for item in journeys], dtype=torch.float32, device=device)

    def batch(self, indices):
        longest = max(self.lengths[i] for i in indices)
        idx = torch.tensor(indices, dtype=torch.long, device=self.links.device)
        links = self.links[idx, :longest]
        mask = links != 0
        return (
            links,
            mask,
            self.days[idx],
            self.slots[idx],
            self.rlen_norm[idx],
            self.rcnt_norm[idx],
            self.targets[idx],
        )


def _build_device_tables(state, device):
    return {
        "highway_ids": torch.from_numpy(state["highway_ids"]).to(device),
        "link_static": torch.from_numpy(state["link_static"]).to(device),
        "nbr_ids": torch.from_numpy(state["nbr_ids"]).to(device),
        "hw_hist": torch.from_numpy(state["hw_hist"]).to(device),
        "link_hist": torch.from_numpy(state["link_hist"]).to(device),
        "link_obs_weight": torch.from_numpy(state["link_obs_weight"]).to(device),
        "slot_offsets": torch.arange(-PRE_SLOT_NUM, 0, dtype=torch.long, device=device),
    }


def _lookup_speed_history(links, slots, mask, tables):
    """Past-12-slot speed histograms of the N visited links in a batch: (N, T, HIST_BINS)."""
    visited = links[mask]
    row = mask.nonzero(as_tuple=True)[0]
    # Past PRE_SLOT_NUM 5-minute slots: (N, T)
    past_slots = ((slots.unsqueeze(1) + tables["slot_offsets"].unsqueeze(0)) % SLOTS_PER_DAY)[row]
    past_coarse = past_slots // 6

    # Link 30-min empirical histogram blended with highway 5-min dynamic curve
    hw_h = tables["hw_hist"][tables["highway_ids"][visited].unsqueeze(1), past_slots]
    link_h = tables["link_hist"][visited.unsqueeze(1), past_coarse].to(hw_h.dtype)
    w = tables["link_obs_weight"][visited.unsqueeze(1), past_coarse].to(hw_h.dtype)
    return w * link_h + (1.0 - w) * hw_h


def train(data, cfg, device, weights, *, checkpoint=None, final=False):
    from STHR.model import STHRModel

    files = {key: Path(path) for key, path in data["files"].items()}
    limit = data.get("sample_sequences")
    train_journeys = read_journeys(files["train"], limit=limit)
    state = build_road_and_traffic_state(files["edges"], files["nodes"], train_journeys)
    encoded_train = encode_journeys(train_journeys, state)
    if not encoded_train:
        raise ValueError("STHR training set produced no valid journeys.")

    validation_ids = data.get("validation_ids")
    val_journeys = read_journeys(
        files["val"], allowed_ids=validation_ids, limit=None if validation_ids is not None else limit
    )
    encoded_val = encode_journeys(val_journeys, state)
    if not encoded_val and not final:
        raise ValueError("STHR validation split produced no valid journeys.")

    dev = torch.device(device)
    tables = _build_device_tables(state, dev)
    model = STHRModel(
        num_links=state["num_links"],
        num_highways=state["num_highways"],
        link_static_dim=state["link_static"].shape[1],
        hist_bins=HIST_BINS,
        node_feature_dim=int(cfg["node_feature_dim"]),
        local_num_hidden=int(cfg["local_num_hidden"]),
        st_hidden_size=int(cfg["st_hidden_size"]),
        st_total_key_depth=int(cfg["st_total_key_depth"]),
        st_total_value_depth=int(cfg["st_total_value_depth"]),
        global_num_hidden=int(cfg["global_num_hidden"]),
        day_embedding_dim=int(cfg["day_embedding_dim"]),
        time_embedding_dim=int(cfg["time_embedding_dim"]),
    ).to(dev)

    batch_size = int(cfg["train_batch_size"])
    lamb = float(cfg["lamb"])
    train_tensors = STHRJourneyTensors(encoded_train, dev)
    val_tensors = STHRJourneyTensors(encoded_val, dev)
    train_loader = DataLoader(range(len(encoded_train)), batch_size=batch_size, shuffle=True, collate_fn=list)

    @torch.no_grad()
    def evaluate(journeys):
        model.eval()
        total = len(journeys.lengths)
        if total == 0:
            raise ValueError("STHR evaluation split has zero valid samples.")
        abs_errors = []
        sq_errors = []
        rel_errors = []
        for indices in DataLoader(range(total), batch_size=batch_size, collate_fn=list):
            links, mask, days, slots, rlen, rcnt, targets = journeys.batch(indices)
            shist = _lookup_speed_history(links, slots, mask, tables)
            pred_min, _ = model(links, tables, shist, days, slots, mask, rlen, rcnt)
            pred_sec = (pred_min * TIME_SCALE_SEC).clamp_min(1.0)
            diff = (pred_sec - targets).abs()
            abs_errors.append(diff.sum())
            sq_errors.append((diff * diff).sum())
            rel_errors.append((diff / targets.clamp_min(1.0)).sum())
        mae = (torch.stack(abs_errors).sum() / total).item()
        rmse = (torch.stack(sq_errors).sum() / total).sqrt().item()
        mape = (torch.stack(rel_errors).sum() / total).item()
        return {"MAE": mae, "RMSE": rmse, "MAPE": mape}

    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if final:
            test_journeys = read_journeys(files["test"], limit=limit)
            encoded_test = encode_journeys(test_journeys, state)
            if not encoded_test:
                raise ValueError("STHR test split produced no valid journeys.")
            return evaluate(STHRJourneyTensors(encoded_test, dev))
        return evaluate(val_tensors)

    optimizer = actions.optimizer(cfg, model.parameters(), lr=float(cfg["lr"]))
    scheduler = actions.schedule(cfg, optimizer, 0.5, direction="min")

    epochs = int(cfg["epochs"])
    patience = cfg.get("early_stopping_patience")
    best_mae = float("inf")
    best_epoch = 0
    best_metrics = None
    best_weights = None
    history = []

    for epoch in range(epochs):
        model.train()
        for indices in train_loader:
            links, mask, days, slots, rlen, rcnt, targets = train_tensors.batch(indices)
            shist = _lookup_speed_history(links, slots, mask, tables)
            pred_min, link_sum_min = model(links, tables, shist, days, slots, mask, rlen, rcnt)
            target_min = targets / TIME_SCALE_SEC
            loss_route = actions.regression(cfg, pred_min, target_min, default="huber")
            loss_link = F.smooth_l1_loss(link_sum_min, target_min, beta=1.0)
            loss = loss_route + lamb * loss_link
            step(optimizer, loss)

        metrics = evaluate(val_tensors)
        scheduler(metrics["MAE"])
        history.append(metrics)
        if metrics["MAE"] < best_mae:
            best_mae = metrics["MAE"]
            best_epoch = epoch
            best_metrics = metrics
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"Epoch {epoch + 1}/{epochs}: validation {metrics}", flush=True)
        if patience is not None and (epoch - best_epoch) >= patience:
            break

    if best_weights is None or best_metrics is None:
        raise ValueError("STHR training produced no valid validation metrics.")

    save("validation", best_metrics)
    model.load_state_dict(best_weights)
    if weights:
        torch.save(best_weights, "weights.pt")
    if "test" in files:
        test_journeys = read_journeys(files["test"], limit=limit)
        encoded_test = encode_journeys(test_journeys, state)
        save("test", evaluate(STHRJourneyTensors(encoded_test, dev)))
    save(
        "split_info",
        {
            **actions.lr_info(scheduler),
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
