"""Next-visit training with the official TrajGPT network."""
import os
import sys
from pathlib import Path

import torch
from torch.distributions import Categorical, MixtureSameFamily, Normal
from torch.nn.functional import cross_entropy
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .sequence_train import save, step
from .trajgpt_data import effective_epochs, read_visits


def train(data, cfg, device, weights, *, checkpoint=None, final=False):
    default = Path(__file__).resolve().parents[1] / "UniEnv/model_lib/TrajGPT"
    upstream = Path(os.environ.get("TRAJGPT_SOURCE", default)).resolve()
    if not (upstream / "modules/model.py").is_file():
        raise ValueError(f"TrajGPT checkout missing at {upstream}. Set TRAJGPT_SOURCE to its root.")
    sys.path.insert(0, str(upstream))
    from modules.model import TrajGPT
    from utils.constants import MAX_VALID_TRAVEL_TIME, N_SPECIAL_TOKENS, RAW_SEQ_LEN

    files = {key: Path(path) for key, path in data["files"].items()}
    raw_train = read_visits(files["train"])
    raw_val = read_visits(files["val"])
    if raw_train.keys() & raw_val.keys():
        raise ValueError("TrajGPT training and validation sequence IDs overlap.")
    limit = data["sample_sequences"]
    train_visits = list(raw_train.values())[:limit]
    vocab = {region: idx for idx, region in enumerate(
        sorted({visit[0] for sequence in train_visits for visit in sequence}), N_SPECIAL_TOKENS)}
    unknown = N_SPECIAL_TOKENS + len(vocab)
    xs = [row[1] for visits in train_visits for row in visits]
    ys = [row[2] for visits in train_visits for row in visits]
    spatial_scale = max(1.0, ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** .5)
    # Normalization/clipping upper bounds computed strictly on training visits (no leakage).
    train_durations = [(visit[4] - visit[3]) / 3600 for visits in train_visits for visit in visits]
    max_duration = max(1e-3, float(torch.quantile(torch.tensor(train_durations, dtype=torch.float32), 0.99)))

    def encode(visits):
        rows = []
        for index, (region, x, y, arrival, departure) in enumerate(visits):
            travel = (arrival - visits[index - 1][4]) / 3600 if index else 0.0
            duration = min((departure - arrival) / 3600, max_duration)
            # Periodic time-of-week in [0, 7) days keeps Time2Vec O(1) and avoids multi-year drift.
            rows.append((vocab.get(region, unknown), x, y, (arrival % 604800) / 86400,
                         (departure % 604800) / 86400, travel, duration))
        return torch.tensor(rows, dtype=torch.float32)

    def loader(sequences, training):
        windows = []
        stride = max(1, RAW_SEQ_LEN // 8)
        for visits in sequences:
            rows = encode(visits)
            if training:
                if len(rows) <= RAW_SEQ_LEN:
                    windows.append(rows)
                else:
                    starts = list(range(0, len(rows) - RAW_SEQ_LEN, stride))
                    starts.append(len(rows) - RAW_SEQ_LEN)
                    windows.extend(rows[start:start + RAW_SEQ_LEN] for start in starts)
            else:
                windows.append(rows[-RAW_SEQ_LEN:])
        return DataLoader(windows, batch_size=cfg["train_batch_size"], shuffle=training,
                          collate_fn=lambda rows: pad_sequence(rows, batch_first=True))

    validation = list(raw_val.values())
    indices = data.get("validation_ids")
    validation = validation[:limit] if indices is None else [validation[index] for index in indices]
    train_loader = loader(train_visits, True)
    val_loader = loader(validation, False)
    model = TrajGPT(len(vocab) + 1, RAW_SEQ_LEN, spatial_scale, **{
        key: cfg[key] for key in ("num_heads", "num_layers", "num_gaussians", "d_feedforward", "d_embed")
    }).to(device)
    optimizer = torch.optim.Adafactor(model.parameters())

    @torch.no_grad()
    def evaluate(batches):
        model.eval()
        hits = count = 0
        for batch in batches:
            batch = batch.to(device)
            ids = batch[:, :, 0].long()
            inputs = dict(zip(("region_id", "x", "y", "arrival_time", "departure_time"),
                              (ids, *batch[:, :, 1:5].unbind(-1))))
            memory, _ = model.encode_sequence(inputs)
            last = (ids != 0).sum(dim=1) - 1
            index = torch.arange(len(batch), device=device)
            logits = model.predict_region(memory)[index, last - 1, N_SPECIAL_TOKENS:unknown]
            top = logits.topk(min(5, len(vocab))).indices + N_SPECIAL_TOKENS
            hits += (top == ids[index, last, None]).any(dim=1).sum().item()
            count += len(batch)
        return {"Acc@5": hits / count}

    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if final:
            test = read_visits(files["test"])
            if test.keys() & (raw_train.keys() | raw_val.keys()):
                raise ValueError("TrajGPT test sequence IDs overlap with training or validation.")
            return evaluate(loader(list(test.values())[:limit], False))
        return evaluate(val_loader)

    best_score = -1
    patience = cfg.get("early_stopping_patience")
    minimum_epochs = effective_epochs(1, len(train_loader))
    epochs = cfg["epochs"] if patience is not None else effective_epochs(cfg["epochs"], len(train_loader))
    history = []
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            ids = batch[:, :, 0].long()
            inputs = dict(zip(("region_id", "x", "y", "arrival_time", "departure_time"),
                              (ids, *batch[:, :, 1:5].unbind(-1))))
            output = model(inputs)
            targets = ids[:, 1:]
            valid = targets != 0
            loss = cross_entropy(output["region_id"][valid], targets[valid])
            for field, column in (("travel_time", 5), ("duration", 6)):
                field_valid = valid & (batch[:, 1:, column] < MAX_VALID_TRAVEL_TIME) if field == "travel_time" else valid
                if not field_valid.any():
                    continue
                mixture = output[field]
                distribution = MixtureSameFamily(Categorical(probs=mixture["weight"][field_valid]),
                                                 Normal(mixture["loc"][field_valid], mixture["scale"][field_valid]))
                loss -= distribution.log_prob(batch[:, 1:, column][field_valid]).mean()
            optimizer.zero_grad()
            step(optimizer, loss)
        metrics = evaluate(val_loader)
        if metrics["Acc@5"] > best_score:
            best_score = metrics["Acc@5"]
            best_epoch = epoch
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history.append(metrics)
        print(f"Epoch {epoch + 1}/{epochs}: validation {metrics}", flush=True)
        if patience is None or epoch + 1 >= minimum_epochs:
            if epoch - best_epoch >= cfg["patience"]:
                break
    save("validation", {"Acc@5": best_score})
    model.load_state_dict(best_weights)
    if weights:
        torch.save(best_weights, "weights.pt")
    if "test" in files:
        test = read_visits(files["test"])
        if test.keys() & (raw_train.keys() | raw_val.keys()):
            raise ValueError("TrajGPT test sequence IDs overlap with training or validation.")
        save("test", evaluate(loader(list(test.values())[:limit], False)))
    save("split_info", {"train": len(train_visits), "validation": len(validation), "best_epoch": best_epoch + 1,
                        "epochs_run": epoch + 1, "epochs_budgeted": epochs, "steps_per_epoch": len(train_loader),
                        "history": history, "early_stopped": epoch + 1 < epochs})
