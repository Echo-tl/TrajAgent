"""Multi-view trajectory representation pretraining & destination probing with MMTEC (IEEE TKDE 2023)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .mmtec_data import build_road_state, encode_trips, read_trips
from .sequence_train import save


def _load_mmtec_module():
    model_file = Path(__file__).resolve().parents[1] / "UniEnv/model_lib/MMTEC/model.py"
    if not model_file.is_file():
        raise ValueError(f"MMTEC model file missing at {model_file}")
    spec = importlib.util.spec_from_file_location("mmtec_model_module", model_file)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load MMTEC module from {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MMTECTripTensors:
    """All multi-view trips padded once on device for fast batch slicing."""

    def __init__(self, trips, device):
        self.lengths = [len(item[0]) for item in trips]
        max_len = max(self.lengths, default=0)
        n = len(trips)
        row = np.repeat(np.arange(n), self.lengths)
        col = np.concatenate([np.arange(k) for k in self.lengths]) if trips else row

        links = np.zeros((n, max_len), dtype=np.int64)
        slots = np.zeros((n, max_len), dtype=np.int64)
        cont = np.zeros((n, max_len, 4), dtype=np.float32)
        if trips:
            links[row, col] = np.concatenate([np.asarray(item[0], dtype=np.int64) for item in trips])
            slots[row, col] = np.concatenate([np.asarray(item[1], dtype=np.int64) for item in trips])
            cont[row, col] = np.concatenate([np.asarray(item[3], dtype=np.float32) for item in trips], axis=0)

        self.links = torch.from_numpy(links).to(device)
        self.slots = torch.from_numpy(slots).to(device)
        self.days = torch.tensor([item[2] for item in trips], dtype=torch.long, device=device)
        self.cont = torch.from_numpy(cont).to(device)
        self.targets = torch.tensor([item[4] for item in trips], dtype=torch.long, device=device)

    def batch(self, indices):
        longest = max(self.lengths[i] for i in indices)
        idx = torch.tensor(indices, dtype=torch.long, device=self.links.device)
        links = self.links[idx, :longest]
        pad_mask = links == 0
        return links, self.slots[idx, :longest], self.days[idx], self.cont[idx, :longest], pad_mask, self.targets[idx]


def train(data, cfg, device, weights, *, checkpoint=None, final=False):
    mmtec_mod = _load_mmtec_module()
    MMTECModel = mmtec_mod.MMTECModel

    files = {key: Path(path) for key, path in data["files"].items()}
    limit = data.get("sample_sequences")
    train_trips = read_trips(files["train"], limit=limit)
    state = build_road_state(files["edges"], files["nodes"], train_trips)
    encoded_train = encode_trips(train_trips, state)
    if not encoded_train:
        raise ValueError("MMTEC training set produced no valid trips.")

    validation_ids = data.get("validation_ids")
    val_trips = read_trips(
        files["val"], allowed_ids=validation_ids, limit=None if validation_ids is not None else limit
    )
    encoded_val = encode_trips(val_trips, state)
    if not encoded_val and not final:
        raise ValueError("MMTEC validation split produced no valid trips.")

    dev = torch.device(device)
    highway_ids = torch.from_numpy(state["highway_ids"]).to(dev)
    link_static = torch.from_numpy(state["link_static"]).to(dev)

    model = MMTECModel(
        num_links=state["num_links"],
        num_highways=state["num_highways"],
        link_static_dim=state["link_static"].shape[1],
        d_model=int(cfg["d_model"]),
        num_heads=int(cfg["num_heads"]),
        anchor_length=int(cfg["anchor_length"]),
        hidden_size=int(cfg["hidden_size"]),
        output_size=int(cfg["output_size"]),
    ).to(dev)

    batch_size = int(cfg["batch_size"])
    eps = float(cfg["eps"])
    mec_n = int(cfg["n"])
    teacher_momentum = float(cfg["teacher_momentum"])

    train_tensors = MMTECTripTensors(encoded_train, dev)
    val_tensors = MMTECTripTensors(encoded_val, dev)
    train_loader = DataLoader(range(len(encoded_train)), batch_size=batch_size, shuffle=True, collate_fn=list)

    @torch.no_grad()
    def evaluate(trips_tensors):
        model.eval()
        total = len(trips_tensors.lengths)
        if total == 0:
            raise ValueError("MMTEC evaluation split has zero valid trips.")
        top_k = min(5, state["num_links"])
        hit1 = 0.0
        hit5 = 0.0
        mrr_sum = 0.0
        for indices in DataLoader(range(total), batch_size=max(batch_size, 128), collate_fn=list):
            links, slots, days, cont, pad_mask, targets = trips_tensors.batch(indices)
            logits = model.predict_destination(
                links, highway_ids[links], link_static[links], slots, days, cont, pad_mask
            )
            logits[:, 0] = -1e9
            topk_idx = logits.topk(top_k, dim=-1).indices
            target_col = targets.unsqueeze(1)
            hits = topk_idx == target_col
            hit1 += hits[:, :1].sum().item()
            hit5 += hits.any(dim=1).float().sum().item()
            target_scores = logits.gather(1, target_col)
            ranks = (logits > target_scores).sum(dim=1).float() + 1.0
            mrr_sum += (1.0 / ranks).sum().item()
        return {
            "Acc@1": hit1 / total,
            "Acc@5": hit5 / total,
            "MRR": mrr_sum / total,
        }

    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if final:
            test_trips = read_trips(files["test"], limit=limit)
            encoded_test = encode_trips(test_trips, state)
            if not encoded_test:
                raise ValueError("MMTEC test split produced no valid trips.")
            return evaluate(MMTECTripTensors(encoded_test, dev))
        return evaluate(val_tensors)

    # Pure self-supervised SGD pretraining (matching official MMTEC config) + detached online destination probe
    epochs = int(cfg["epochs"])
    base_lr = float(cfg["lr"])
    pretrain_opt = torch.optim.SGD(model.pretrain_parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-5)
    probe_opt = torch.optim.Adam(model.dest_head.parameters(), lr=1e-3, weight_decay=1e-5)
    warmup_epochs = min(5, max(1, epochs // 3))

    patience = cfg.get("early_stopping_patience")
    best_score = -1.0
    best_epoch = 0
    best_metrics = None
    best_weights = None
    history = []

    for epoch in range(epochs):
        if epoch < warmup_epochs:
            lr_scale = float(epoch + 1) / float(warmup_epochs)
        else:
            progress = float(epoch - warmup_epochs) / max(1.0, float(epochs - warmup_epochs))
            lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in pretrain_opt.param_groups:
            group["lr"] = base_lr * lr_scale

        model.train()
        for indices in train_loader:
            links, slots, days, cont, pad_mask, targets = train_tensors.batch(indices)
            loss_mec, fused_detached = model.pretrain_step(
                links, highway_ids[links], link_static[links], slots, days, cont, pad_mask, eps=eps, n=mec_n
            )
            if not torch.isfinite(loss_mec):
                raise ValueError("Non-finite MMTEC pretraining loss.")
            pretrain_opt.zero_grad()
            loss_mec.backward()
            torch.nn.utils.clip_grad_norm_(model.pretrain_parameters(), 5.0)
            pretrain_opt.step()
            model.update_teachers(teacher_momentum)

            # Detached online destination probe (no label gradients into pretrained encoders)
            dest_logits = model.dest_head(fused_detached)
            loss_dest = F.cross_entropy(dest_logits, targets, ignore_index=0)
            if not torch.isfinite(loss_dest):
                raise ValueError("Non-finite MMTEC destination probe loss.")
            probe_opt.zero_grad()
            loss_dest.backward()
            torch.nn.utils.clip_grad_norm_(model.dest_head.parameters(), 5.0)
            probe_opt.step()

        metrics = evaluate(val_tensors)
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
        raise ValueError("MMTEC training produced no valid validation metrics.")

    save("validation", best_metrics)
    model.load_state_dict(best_weights)
    if weights:
        torch.save(best_weights, "weights.pt")
    if "test" in files:
        test_trips = read_trips(files["test"], limit=limit)
        encoded_test = encode_trips(test_trips, state)
        save("test", evaluate(MMTECTripTensors(encoded_test, dev)))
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
