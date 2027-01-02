"""Check-in sequence contrastive representation training with pure-PyTorch CACSR (AAAI 2023)."""
import importlib.util
from pathlib import Path

import numpy as np
import torch
from . import training_actions as actions
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .cacsr_data import build_vocabularies, encode_sessions, read_sessions
from .sequence_train import save


def _load_cacsr_module():
    model_file = Path(__file__).resolve().parents[1] / "UniEnv/model_lib/CACSR/model.py"
    if not model_file.is_file():
        raise ValueError(f"CACSR model file missing at {model_file}")
    spec = importlib.util.spec_from_file_location("cacsr_model_module", model_file)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load CACSR module from {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CACSRTensors:
    """All check-in prefix sequences padded once on device for fast batch slicing."""

    def __init__(self, sessions, device):
        self.lengths = [len(item[1]) for item in sessions]
        shape = (len(sessions), max(self.lengths, default=0))
        row = np.repeat(np.arange(len(sessions)), self.lengths)
        col = np.concatenate([np.arange(n) for n in self.lengths]) if sessions else row

        locs = np.zeros(shape, dtype=np.int64)
        slots = np.zeros(shape, dtype=np.int64)
        days = np.zeros(shape, dtype=np.int64)
        log_dts = np.zeros(shape, dtype=np.float32)
        log_dists = np.zeros(shape, dtype=np.float32)
        if sessions:
            locs[row, col] = np.concatenate([np.asarray(item[1], dtype=np.int64) for item in sessions])
            slots[row, col] = np.concatenate([np.asarray(item[2], dtype=np.int64) for item in sessions])
            days[row, col] = np.concatenate([np.asarray(item[3], dtype=np.int64) for item in sessions])
            log_dts[row, col] = np.concatenate([np.asarray(item[4], dtype=np.float32) for item in sessions])
            log_dists[row, col] = np.concatenate([np.asarray(item[5], dtype=np.float32) for item in sessions])

        self.users = torch.tensor([item[0] for item in sessions], dtype=torch.long, device=device)
        self.locs = torch.from_numpy(locs).to(device)
        self.slots = torch.from_numpy(slots).to(device)
        self.days = torch.from_numpy(days).to(device)
        self.log_dts = torch.from_numpy(log_dts).to(device)
        self.log_dists = torch.from_numpy(log_dists).to(device)
        self.targets = torch.tensor([item[6] for item in sessions], dtype=torch.long, device=device)

    def batch(self, indices):
        longest = max(self.lengths[i] for i in indices)
        idx = torch.tensor(indices, dtype=torch.long, device=self.users.device)
        locs = self.locs[idx, :longest]
        pad_mask = locs == 0
        return (
            self.users[idx],
            locs,
            self.slots[idx, :longest],
            self.days[idx, :longest],
            self.log_dts[idx, :longest],
            self.log_dists[idx, :longest],
            pad_mask,
            self.targets[idx],
        )


def train(data, cfg, device, weights, *, checkpoint=None, final=False):
    cacsr_mod = _load_cacsr_module()
    CACSRModel = cacsr_mod.CACSRModel

    files = {key: Path(path) for key, path in data["files"].items()}
    limit = data.get("sample_sequences")

    # Build vocabulary strictly from the original unaugmented training file so DA never alters model dimensions.
    vocab_source = files.get("vocab_train", files["train"])
    vocab_sessions = read_sessions(vocab_source, limit=limit)
    vocab = build_vocabularies(vocab_sessions)

    train_sessions = vocab_sessions if vocab_source == files["train"] else read_sessions(files["train"], limit=None if limit is None else limit * 4)
    operator = cfg.get("da_operator", "none")
    if operator != "none" and checkpoint is None:
        from tempfile import TemporaryDirectory
        from .schemas import PaperAugmentationArgs
        from .cacsr_data import augment_checkin_csv
        if vocab_source != files["train"]:
            raise ValueError("Integrated DA requires unmodified training sessions")
        with TemporaryDirectory(dir=".") as tmp:
            dest = Path(tmp) / "augmented.csv"
            augment_checkin_csv(files["train"], dest, PaperAugmentationArgs(operator=operator),
                                seed=torch.initial_seed())
            train_sessions = read_sessions(dest, limit=limit)
    encoded_train = encode_sessions(train_sessions, vocab, strict_train=False)
    if not encoded_train:
        raise ValueError("CACSR training set produced no valid check-in sequences.")

    validation_users = data.get("validation_ids")
    val_sessions = read_sessions(
        files["val"], allowed_users=validation_users, limit=None if validation_users is not None else limit
    )
    if "training_users" in data:
        chosen = set(data["training_users"])
        val_sessions = [row for row in val_sessions if str(row[0]) in chosen]
    encoded_val = encode_sessions(val_sessions, vocab, strict_train=False)
    if not encoded_val and not final:
        raise ValueError("CACSR validation split has no sequences covered by training users and POIs.")

    dev = torch.device(device)
    model = CACSRModel(
        num_users=vocab["num_users"],
        num_pois=vocab["num_pois"],
        loc_emb_size=int(cfg["loc_emb_size"]),
        tim_emb_size=int(cfg["tim_emb_size"]),
        user_emb_size=int(cfg["user_emb_size"]),
        num_layers=int(cfg["num_layers"]),
        hidden_size=int(cfg["hidden_size"]),
        dropout_rate=float(cfg["dropout_rate"]),
    ).to(dev)

    batch_size = int(cfg["batch_size"])
    self_weight = float(cfg["self_weight"])
    tau = float(cfg["tau"])
    adv_eps = float(cfg["adv_eps"])

    train_tensors = CACSRTensors(encoded_train, dev)
    val_tensors = CACSRTensors(encoded_val, dev)
    train_loader = DataLoader(range(len(encoded_train)), batch_size=batch_size, shuffle=True, collate_fn=list)

    @torch.no_grad()
    def evaluate(sessions_tensors):
        model.eval()
        total = len(sessions_tensors.lengths)
        if total == 0:
            raise ValueError("CACSR evaluation split has zero valid samples.")
        top_k = min(10, vocab["num_pois"])
        hit1 = 0.0
        hit5 = 0.0
        hit10 = 0.0
        mrr_sum = 0.0
        for indices in DataLoader(range(total), batch_size=max(batch_size, 64), collate_fn=list):
            users, locs, slots, days, log_dts, log_dists, pad_mask, targets = sessions_tensors.batch(indices)
            logits, _, _ = model(users, locs, slots, days, log_dts, log_dists, pad_mask)
            top_indices = logits.topk(top_k, dim=-1).indices
            target_col = targets.unsqueeze(1)
            hits = top_indices == target_col
            hit1 += hits[:, :1].sum().item()
            hit5 += hits[:, : min(5, top_k)].any(dim=1).float().sum().item()
            hit10 += hits.any(dim=1).float().sum().item()
            target_scores = logits.gather(1, target_col)
            ranks = (logits > target_scores).sum(dim=1).float() + 1.0
            mrr_sum += (1.0 / ranks).sum().item()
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
            encoded_test = encode_sessions(test_sessions, vocab, strict_train=False)
            if not encoded_test:
                raise ValueError("CACSR test split has no sequences covered by training users and POIs.")
            return evaluate(CACSRTensors(encoded_test, dev))
        return evaluate(val_tensors)

    optimizer = actions.optimizer(cfg, model.parameters(), lr=float(cfg["lr"]), amsgrad=True, weight_decay=1e-5)
    schedule = actions.schedule(cfg, optimizer, 0.5)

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
            users, locs, slots, days, log_dts, log_dists, pad_mask, targets = train_tensors.batch(indices)
            logits, repr_clean, emb_seq = model(users, locs, slots, days, log_dts, log_dists, pad_mask)
            loss_cls = actions.classification(cfg, logits, targets)

            if self_weight > 0.0:
                emb_pos = emb_seq + 0.01 * torch.randn_like(emb_seq)
                repr_pos = model.encode_embedded(emb_pos, pad_mask)
                repr_adv = None
                if adv_eps > 0.0:
                    grad_emb = torch.autograd.grad(loss_cls, emb_seq, retain_graph=True)[0].detach()
                    grad_norm = grad_emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    emb_adv = emb_seq.detach() + adv_eps * (grad_emb / grad_norm)
                    repr_adv = model.encode_embedded(emb_adv, pad_mask)
                loss_cl = model.contrastive_loss(repr_clean, repr_pos, repr_adv, tau=tau)
                loss = loss_cls + self_weight * loss_cl
            else:
                loss = loss_cls

            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss.")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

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
        raise ValueError("CACSR training produced no valid validation metrics.")

    save("validation", best_metrics)
    model.load_state_dict(best_weights)
    if weights:
        torch.save(best_weights, "weights.pt")
    if "test" in files:
        test_sessions = read_sessions(files["test"], limit=limit)
        encoded_test = encode_sessions(test_sessions, vocab, strict_train=False)
        save("test", evaluate(CACSRTensors(encoded_test, dev)))
    save(
        "split_info",
        {
            **actions.lr_info(schedule),
            "train": len(encoded_train),
            "validation": len(encoded_val),
            "num_users": vocab["num_users"],
            "num_pois": vocab["num_pois"],
            "best_epoch": best_epoch + 1,
            "epochs_run": len(history),
            "epochs_budgeted": epochs,
            "steps_per_epoch": len(train_loader),
            "history": history,
            "early_stopped": len(history) < epochs,
        },
    )
