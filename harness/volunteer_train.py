"""Activity trajectory generation training & JSD evaluation with pure-PyTorch VOLUNTEER (KDD 2023)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .sequence_train import save, step
from .volunteer_data import select_training_users, build_training_state, compute_jsd_metrics, encode_sessions, read_sessions, real_distributions


def _load_volunteer_module():
    model_file = Path(__file__).resolve().parents[1] / "UniEnv/model_lib/VOLUNTEER/model.py"
    if not model_file.is_file():
        raise ValueError(f"VOLUNTEER model file missing at {model_file}")
    spec = importlib.util.spec_from_file_location("volunteer_model_module", model_file)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load VOLUNTEER module from {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VOLUNTEERTensors:
    """All check-in activity sequences padded once on device for fast batch slicing."""

    def __init__(self, sessions, device):
        self.raw = sessions
        self.real_dist = None  # Counted on first use. The real trajectories never change between epochs.
        self.lengths = [len(item[1]) for item in sessions]
        shape = (len(sessions), max(self.lengths, default=0))
        row = np.repeat(np.arange(len(sessions)), self.lengths)
        col = np.concatenate([np.arange(n) for n in self.lengths]) if sessions else row

        locs = np.zeros(shape, dtype=np.int64)
        slots = np.zeros(shape, dtype=np.int64)
        days = np.zeros(shape, dtype=np.int64)
        cats = np.zeros(shape, dtype=np.int64)
        log_dts = np.zeros(shape, dtype=np.float32)
        if sessions:
            locs[row, col] = np.concatenate([np.asarray(item[1], dtype=np.int64) for item in sessions])
            slots[row, col] = np.concatenate([np.asarray(item[2], dtype=np.int64) for item in sessions])
            days[row, col] = np.concatenate([np.asarray(item[3], dtype=np.int64) for item in sessions])
            cats[row, col] = np.concatenate([np.asarray(item[4], dtype=np.int64) for item in sessions])
            log_dts[row, col] = np.concatenate([np.asarray(item[5], dtype=np.float32) for item in sessions])

        self.users = torch.tensor([item[0] for item in sessions], dtype=torch.long, device=device)
        self.locs = torch.from_numpy(locs).to(device)
        self.slots = torch.from_numpy(slots).to(device)
        self.days = torch.from_numpy(days).to(device)
        self.cats = torch.from_numpy(cats).to(device)
        self.log_dts = torch.from_numpy(log_dts).to(device)
        self.len_tensor = torch.tensor(self.lengths, dtype=torch.long, device=device)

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
            self.cats[idx, :longest],
            self.log_dts[idx, :longest],
            pad_mask,
            self.len_tensor[idx],
        )


def _train_user_length_pools(encoded_train):
    pools = {}
    for item in encoded_train:
        pools.setdefault(item[0], []).append(len(item[1]))
    return pools


def train(data, cfg, device, weights, *, checkpoint=None, final=False):
    volunteer_mod = _load_volunteer_module()
    VOLUNTEERModel = volunteer_mod.VOLUNTEERModel

    files = {key: Path(path) for key, path in data["files"].items()}
    limit = data.get("sample_sequences")
    user_limit = data.get("sample_users")
    train_sessions = read_sessions(files["train"], limit=limit)
    if user_limit:
        # Preserve complete histories and keep sampling independent of the validation split.
        users = select_training_users(train_sessions, user_limit)
        train_sessions = [row for row in train_sessions if row[0] in users]
    state = build_training_state(train_sessions)
    encoded_train = encode_sessions(train_sessions, state, strict_train=True)
    if not encoded_train:
        raise ValueError("VOLUNTEER training set produced no valid activity sessions.")

    validation_users = data.get("validation_ids")
    val_sessions = read_sessions(
        files["val"], allowed_users=validation_users, limit=None if validation_users is not None else limit
    )
    encoded_val = encode_sessions(val_sessions, state, strict_train=False)
    if not encoded_val and not final:
        raise ValueError("VOLUNTEER validation split has no sessions covered by training users and POIs.")

    dev = torch.device(device)
    user_profiles = torch.from_numpy(state["user_profiles"]).to(dev)
    poi2cat = torch.from_numpy(state["poi2cat"]).to(dev)
    user_len_pools = _train_user_length_pools(encoded_train)
    user_start_pools = state["user_start_pools"]

    model = VOLUNTEERModel(
        num_users=state["num_users"],
        num_pois=state["num_pois"],
        num_cats=state["num_cats"],
        user_profile_dim=state["user_profiles"].shape[1],
        loc_emb_size=int(cfg["loc_emb_size"]),
        tim_emb_size=int(cfg["tim_emb_size"]),
        usr_emb_size=int(cfg["usr_emb_size"]),
        d_model=int(cfg["d_model"]),
        encoder_rnn_hidden_size=int(cfg["encoder_rnn_hidden_size"]),
        decoder_rnn_hidden_size=int(cfg["decoder_rnn_hidden_size"]),
        latent_size=int(cfg["latent_size"]),
        dropout=float(cfg["dropout"]),
    ).to(dev)

    batch_size = int(cfg["batchsize"])
    eval_batch_size = max(batch_size, 64)
    poi_weight = float(cfg["poi_weight"])
    train_tensors = VOLUNTEERTensors(encoded_train, dev)
    val_tensors = VOLUNTEERTensors(encoded_val, dev)
    train_loader = DataLoader(range(len(encoded_train)), batch_size=batch_size, shuffle=True, collate_fn=list)

    @torch.no_grad()
    def evaluate(sessions_tensors, eval_seed: int = 2023):
        model.eval()
        if not sessions_tensors.lengths:
            raise ValueError("VOLUNTEER evaluation split has zero valid sessions.")

        # Compute teacher-forced NLL for diagnostic monitoring alongside generative JSD
        nll_sum = 0.0
        step_count = 0
        for indices in DataLoader(range(len(sessions_tensors.lengths)), batch_size=eval_batch_size, collate_fn=list):
            users, locs, slots, days, cats, log_dts, pad_mask, _ = sessions_tensors.batch(indices)
            targets = locs[:, 1:]
            valid = targets != 0
            loc_logits, _, _, _, _ = model(
                users, user_profiles[users], locs, slots, days, cats, log_dts, pad_mask, select=valid
            )
            targets = targets[valid]
            if len(targets):
                nll_sum += F.cross_entropy(loc_logits, targets, reduction="sum").item()
                step_count += len(targets)

        # Deterministic synthetic generation conditioned strictly on train-only user start/length pools
        rng = np.random.default_rng(eval_seed)
        gen_user_list = [item[0] for item in sessions_tensors.raw]
        start_locs = []
        start_slots = []
        start_days = []
        gen_lengths = []
        for u in gen_user_list:
            starts = user_start_pools[u]
            s_loc, s_slot, s_day = starts[int(rng.integers(0, len(starts)))]
            start_locs.append(s_loc)
            start_slots.append(s_slot)
            start_days.append(s_day)
            lens = user_len_pools[u]
            gen_lengths.append(int(lens[int(rng.integers(0, len(lens)))]))

        gen_sequences = []
        devices = [dev.index] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(eval_seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed(eval_seed)
            for start in range(0, len(gen_user_list), eval_batch_size):
                end = min(len(gen_user_list), start + eval_batch_size)
                b_users = torch.tensor(gen_user_list[start:end], dtype=torch.long, device=dev)
                b_locs = torch.tensor(start_locs[start:end], dtype=torch.long, device=dev)
                b_slots = torch.tensor(start_slots[start:end], dtype=torch.long, device=dev)
                b_days = torch.tensor(start_days[start:end], dtype=torch.long, device=dev)
                b_lens = torch.tensor(gen_lengths[start:end], dtype=torch.long, device=dev)
                out_locs, out_slots, out_dts = model.generate(
                    b_users, user_profiles[b_users], b_locs, b_slots, b_days, poi2cat, b_lens
                )
                out_locs_np = out_locs.cpu().numpy()
                out_slots_np = out_slots.cpu().numpy()
                out_dts_np = out_dts.cpu().numpy()
                for row_i, length in enumerate(gen_lengths[start:end]):
                    gen_sequences.append(
                        (
                            out_locs_np[row_i, :length].tolist(),
                            out_slots_np[row_i, :length].tolist(),
                            out_dts_np[row_i, :length].tolist(),
                        )
                    )

        if sessions_tensors.real_dist is None:
            real_sequences = [(item[1], item[2], item[5]) for item in sessions_tensors.raw]
            sessions_tensors.real_dist = real_distributions(real_sequences, state)
        metrics = compute_jsd_metrics((), gen_sequences, state, real_dist=sessions_tensors.real_dist)
        metrics["NLL"] = nll_sum / max(1, step_count)
        return metrics

    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if final:
            test_sessions = read_sessions(files["test"], allowed_users=users if user_limit else None)
            encoded_test = encode_sessions(test_sessions, state, strict_train=False)
            if not encoded_test:
                raise ValueError("VOLUNTEER test split has no sessions covered by training users and POIs.")
            return evaluate(VOLUNTEERTensors(encoded_test, dev))
        return evaluate(val_tensors)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["L2"]),
        fused=dev.type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=float(cfg["gamma"]))

    epochs = int(cfg["epochs"])
    patience = cfg.get("early_stopping_patience")
    best_jsd = float("inf")
    best_epoch = 0
    best_metrics = None
    best_weights = None
    history = []
    learning_rates = []

    for epoch in range(epochs):
        learning_rates.append(optimizer.param_groups[0]["lr"])
        model.train()
        kl_weight = min(1.0, (epoch + 1) / 5.0) * 0.01
        for indices in train_loader:
            users, locs, slots, days, cats, log_dts, pad_mask, _ = train_tensors.batch(indices)
            # Location logits dominate the cost and padding never enters the loss. Every session has a next visit.
            valid = locs[:, 1:] != 0
            loc_logits, cat_logits, tpp_mu, tpp_logstd, kl_loss = model(
                users, user_profiles[users], locs, slots, days, cats, log_dts, pad_mask, select=valid
            )
            loss_loc = F.cross_entropy(loc_logits, locs[:, 1:][valid])
            loss_cat = F.cross_entropy(cat_logits, cats[:, 1:][valid])
            var = torch.exp(2.0 * tpp_logstd).clamp_min(1e-4)
            loss_tpp = 0.5 * ((log_dts[:, 1:][valid] - tpp_mu).pow(2) / var + 2.0 * tpp_logstd).mean()
            loss = loss_loc + poi_weight * loss_cat + 0.1 * loss_tpp + kl_weight * kl_loss

            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss.")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        scheduler.step()
        metrics = evaluate(val_tensors)
        history.append(metrics)
        if metrics["JSD"] < best_jsd:
            best_jsd = metrics["JSD"]
            best_epoch = epoch
            best_metrics = metrics
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"Epoch {epoch + 1}/{epochs}: validation {metrics}", flush=True)
        if patience is not None and (epoch - best_epoch) >= patience:
            break

    if best_weights is None or best_metrics is None:
        raise ValueError("VOLUNTEER training produced no valid validation metrics.")

    save("validation", best_metrics)
    model.load_state_dict(best_weights)
    if weights:
        torch.save(best_weights, "weights.pt")
    if "test" in files:
        test_sessions = read_sessions(files["test"], allowed_users=users if user_limit else None)
        encoded_test = encode_sessions(test_sessions, state, strict_train=False)
        save("test", evaluate(VOLUNTEERTensors(encoded_test, dev)))
    save(
        "split_info",
        {
            "train": len(encoded_train),
            "validation": len(encoded_val),
            "num_users": state["num_users"],
            "num_pois": state["num_pois"],
            "num_cats": state["num_cats"],
            "best_epoch": best_epoch + 1,
            "epochs_run": len(history),
            "learning_rates": learning_rates,
            "epochs_budgeted": epochs,
            "steps_per_epoch": len(train_loader),
            "history": history,
            "early_stopped": len(history) < epochs,
        },
    )
