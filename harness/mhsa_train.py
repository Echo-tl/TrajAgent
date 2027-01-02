"""Next-location prediction training with the lightweight MHSA (TRC 2023) architecture."""
import sys
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from . import training_actions as actions
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .mhsa_data import build_vocabularies, encode_sessions, read_sessions
from .sequence_train import save, step

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "UniEnv/model_lib"))


class MHSASessionTensors:
    """All sessions padded once on the target device for fast zero-copy batching."""

    def __init__(self, sessions, device):
        self.lengths = [len(item[1]) for item in sessions]
        shape = (len(sessions), max(self.lengths, default=0))
        row = np.repeat(np.arange(len(sessions)), self.lengths)
        col = np.concatenate([np.arange(n) for n in self.lengths]) if sessions else row
        self.columns = []
        for field, padding in ((1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, -1)):
            values = np.full(shape, padding, dtype=np.int64)
            if sessions:
                values[row, col] = np.concatenate([np.asarray(item[field], dtype=np.int64) for item in sessions])
            self.columns.append(torch.from_numpy(values).to(device))
        self.users = torch.tensor([item[0] for item in sessions], dtype=torch.long, device=device)
        self.last = torch.tensor(self.lengths, dtype=torch.long, device=device) - 1

    def batch(self, indices):
        longest = max(self.lengths[i] for i in indices)
        idx = torch.tensor(indices, dtype=torch.long, device=self.users.device)
        in_loc, in_slot, in_weekday, in_cat, in_dur, out_loc = (c[idx, :longest] for c in self.columns)
        padding_mask = out_loc == -1
        return self.users[idx], in_loc, in_slot, in_weekday, in_cat, in_dur, out_loc, padding_mask, self.last[idx]


def train(data, cfg, device, weights, *, checkpoint=None, final=False):
    from MHSA.model import MHSAModel

    files = {key: Path(path) for key, path in data["files"].items()}
    limit = data.get("sample_sequences")
    schema, train_sessions = read_sessions(files["train"], limit=limit, window_long=True)
    is_staypoint = schema == "staypoint"
    vocab = build_vocabularies(train_sessions, include_unknown=is_staypoint)

    encoded_train = encode_sessions(
        train_sessions,
        vocab["user2idx"],
        vocab["poi2idx"],
        vocab["poi2cat"],
        strict_train=True,
        unk_loc_idx=vocab["unk_loc_idx"],
        unk_user_idx=vocab["unk_user_idx"],
    )
    if not encoded_train:
        raise ValueError("MHSA training set produced no valid transition sequences.")

    validation_ids = data.get("validation_ids")
    if is_staypoint:
        _, val_sessions = read_sessions(
            files["val"], allowed_indices=validation_ids, limit=None if validation_ids is not None else limit
        )
    else:
        _, val_sessions = read_sessions(
            files["val"], allowed_users=validation_ids, limit=None if validation_ids is not None else limit
        )
    if "training_users" in data:
        chosen = set(data["training_users"])
        val_sessions = [row for row in val_sessions if str(row[0]) in chosen]
    encoded_val = encode_sessions(
        val_sessions,
        vocab["user2idx"],
        vocab["poi2idx"],
        vocab["poi2cat"],
        strict_train=False,
        unk_loc_idx=vocab["unk_loc_idx"],
        unk_user_idx=vocab["unk_user_idx"],
    )
    if not encoded_val and not final:
        raise ValueError("MHSA validation split has no sequences covered by training users and locations.")

    dev = torch.device(device)
    model = MHSAModel(
        num_pois=vocab["num_pois"],
        num_users=vocab["num_users"],
        num_cats=vocab["num_cats"],
        base_emb_size=int(cfg["base_emb_size"]),
        nhead=int(cfg["nhead"]),
        num_encoder_layers=int(cfg["num_encoder_layers"]),
        dim_feedforward=int(cfg["dim_feedforward"]),
        fc_dropout=float(cfg["fc_dropout"]),
        encoder_dropout=min(0.5, float(cfg["fc_dropout"]) * 0.5),
        if_embed_user=True,
        if_embed_time=True,
        if_embed_cat=not is_staypoint,
        if_embed_duration=is_staypoint,
    ).to(dev)

    batch_size = int(cfg["batch_size"])
    unk_loc_idx = vocab["unk_loc_idx"]
    train_tensors = MHSASessionTensors(encoded_train, dev)
    val_tensors = MHSASessionTensors(encoded_val, dev)
    train_loader = DataLoader(range(len(encoded_train)), batch_size=batch_size, shuffle=True, collate_fn=list)

    @torch.no_grad()
    def evaluate(sessions):
        model.eval()
        total = len(sessions.lengths)
        if total == 0:
            raise ValueError("MHSA evaluation split has zero valid samples.")
        top_k = min(10, vocab["num_pois"])
        results = []
        # Scoring does not depend on the batch size, so small training batches need not slow it down.
        for indices in DataLoader(range(total), batch_size=max(batch_size, 256), collate_fn=list):
            user_idx, in_loc, in_slot, in_weekday, in_cat, in_dur, out_loc, pad_mask, last_pos = sessions.batch(indices)
            b_idx = torch.arange(len(indices), device=dev)
            # Only the last visit is scored, so skip the location logits of the others.
            last_logits = model(
                in_loc, user_idx, in_slot, in_weekday, in_cat, dur_seq=in_dur, padding_mask=pad_mask,
                select=(b_idx, last_pos),
            )
            if unk_loc_idx is not None:
                # Never award credit for predicting the <UNK_LOC> bucket.
                last_logits = last_logits.clone()
                last_logits[:, unk_loc_idx] = -1e9
            last_targets = out_loc[b_idx, last_pos]
            top_indices = last_logits.topk(top_k, dim=-1).indices
            target_col = last_targets.unsqueeze(1)
            known = (last_targets != unk_loc_idx) if unk_loc_idx is not None else torch.ones_like(last_targets, dtype=torch.bool)
            hits = (top_indices == target_col) & known.unsqueeze(1)
            target_scores = last_logits.gather(1, target_col)
            ranks = (last_logits > target_scores).sum(dim=1).float() + 1.0
            mrr = torch.where(known, 1.0 / ranks, torch.zeros_like(ranks))
            results.append(torch.stack([
                hits[:, :1].sum().float(),
                hits[:, :5].sum().float(),
                hits.sum().float(),
                mrr.sum(),
            ]))
        hit1, hit5, hit10, mrr_sum = (sum(col) for col in zip(*torch.stack(results).tolist()))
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
            _, test_sessions = read_sessions(files["test"], limit=limit)
            encoded_test = encode_sessions(
                test_sessions,
                vocab["user2idx"],
                vocab["poi2idx"],
                vocab["poi2cat"],
                strict_train=False,
                unk_loc_idx=vocab["unk_loc_idx"],
                unk_user_idx=vocab["unk_user_idx"],
            )
            if not encoded_test:
                raise ValueError("MHSA test split has no sequences covered by training users and locations.")
            return evaluate(MHSASessionTensors(encoded_test, dev))
        return evaluate(val_tensors)

    optimizer = actions.optimizer(cfg, model.parameters(), default="adamw", lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )

    epochs = int(cfg["epochs"])
    fixed_updates = cfg.get("fixed_optimizer_updates")
    if fixed_updates is not None and (type(fixed_updates) is not int or fixed_updates < 1):
        raise ValueError("fixed_optimizer_updates must be a positive integer.")
    target_updates = fixed_updates
    patience = cfg.get("early_stopping_patience")
    best_score = -1.0
    best_epoch = 0
    best_metrics = None
    best_weights = None
    history = []
    train_losses = []
    optimizer_steps = 0

    # A fixed budget uses the same validation and scheduler milestones for every batch size.
    # Cycling the loader reshuffles between complete passes, including when the budget exceeds epochs.
    best_step = 0
    validation_steps = []
    started = perf_counter()
    elapsed = []
    if target_updates is None:
        milestones = [i * len(train_loader) for i in range(1, epochs + 1)]
    else:
        checks = min(epochs, target_updates)
        milestones = [(i * target_updates + checks - 1) // checks for i in range(1, checks + 1)]
    batches = iter(train_loader)
    schedule = actions.schedule(cfg, optimizer, .5, len(milestones))
    for check, milestone in enumerate(milestones):
        model.train()
        loss_sum = torch.zeros((), device=dev)
        target_count = 0
        while optimizer_steps < milestone:
            indices = next(batches, None)
            if indices is None:
                batches = iter(train_loader)
                indices = next(batches)
            user_idx, in_loc, in_slot, in_weekday, in_cat, in_dur, out_loc, pad_mask, _ = train_tensors.batch(indices)
            # Location logits dominate the cost. Padding and unknown targets never enter the loss.
            scored = ~pad_mask
            if unk_loc_idx is not None:
                scored &= out_loc != unk_loc_idx
            logits = model(
                in_loc, user_idx, in_slot, in_weekday, in_cat, dur_seq=in_dur, padding_mask=pad_mask, select=scored
            )
            loss = actions.classification(cfg, logits, out_loc[scored])
            # Weight by valid targets, not batches (padding and window lengths vary).
            loss_sum += loss.detach() * logits.shape[0]
            target_count += logits.shape[0]
            step(optimizer, loss)
            optimizer_steps += 1

        train_losses.append(loss_sum.item() / target_count)
        metrics = evaluate(val_tensors)
        schedule(metrics["Acc@5"])
        history.append(metrics)
        validation_steps.append(optimizer_steps)
        elapsed.append(perf_counter() - started)
        if metrics["Acc@5"] > best_score:
            best_score = metrics["Acc@5"]
            best_epoch = (optimizer_steps - 1) // len(train_loader)
            best_step = optimizer_steps
            best_metrics = metrics
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"Validation {check + 1}/{len(milestones)} at step {optimizer_steps}: {metrics}", flush=True)
        if target_updates is None and patience is not None and (check - best_epoch) >= patience:
            break

    if target_updates is not None and optimizer_steps != target_updates:
        raise RuntimeError("Incomplete MHSA update budget.")
    if best_weights is None or best_metrics is None:
        raise ValueError("MHSA training produced no valid validation metrics.")

    save("validation", best_metrics)
    model.load_state_dict(best_weights)
    if weights:
        torch.save(best_weights, "weights.pt")
    if "test" in files:
        _, test_sessions = read_sessions(files["test"], limit=limit)
        encoded_test = encode_sessions(
            test_sessions,
            vocab["user2idx"],
            vocab["poi2idx"],
            vocab["poi2cat"],
            strict_train=False,
            unk_loc_idx=vocab["unk_loc_idx"],
            unk_user_idx=vocab["unk_user_idx"],
        )
        save("test", evaluate(MHSASessionTensors(encoded_test, dev)))
    # One diagnostic pass on the restored checkpoint, using the same last-visit
    # scoring as validation. It never enters early stopping or model selection.
    best_train_metrics = evaluate(train_tensors)
    save(
        "split_info",
        {
            **actions.lr_info(schedule),
            "train": len(encoded_train),
            "validation": len(encoded_val),
            "schema": schema,
            "num_users": vocab["num_users"],
            "num_pois": vocab["num_pois"],
            "num_cats": vocab["num_cats"],
            "best_epoch": best_epoch + 1,
            "epochs_run": (optimizer_steps + len(train_loader) - 1) // len(train_loader),
            "epochs_budgeted": epochs if target_updates is None else (target_updates + len(train_loader) - 1) // len(train_loader),
            "validation_steps": validation_steps,
            "train_losses": train_losses,
            "best_train_metrics": best_train_metrics,
            "elapsed_seconds_by_check": elapsed,
            "best_optimizer_step": best_step,
            "steps_per_epoch": len(train_loader),
            "optimizer_steps": optimizer_steps,
            "optimizer_steps_budgeted": target_updates if target_updates is not None else epochs * len(train_loader),
            "fixed_optimizer_updates": fixed_updates,
            "history": history,
            "early_stopped": target_updates is None and len(history) < epochs,
        },
    )
