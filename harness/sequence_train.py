"""Process-isolated training on trusted, local AugMove archives."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from . import training_actions as actions
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, TensorDataset

from eval_harness.sequence import EventReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "UniEnv/model_lib"))


def load_gps(path, ids):
    with np.load(path, allow_pickle=False) as data:
        x, visible, missing, target = (torch.from_numpy(data[k][ids]) for k in
                                      ("traj", "attn_mask", "miss_mask", "miss_label"))
    if (x.ndim != 3 or x.shape[1] != 2 or x.shape[2] > 200 or x.shape != target.shape
            or missing.shape != visible.shape or visible.shape != x[:, 0].shape
            or not visible.bool().any(1).all() or not missing.bool().any(1).all()):
        raise ValueError("Invalid TrajBERT trajectory or mask dimensions.")
    missing = missing.bool()
    visible = visible.bool() & ~missing
    if not len(x) or not visible.any(1).all() or not torch.isfinite(x).all() or not torch.isfinite(target).all():
        raise ValueError("Empty, nonfinite or fully masked GPS records.")
    return TensorDataset(x.float(), visible, missing, target.float())


def recovery(files, cfg, limit, device, validation_ids=None):
    from TrajBERT.TrajBERT_model import TrajBERT
    with np.load(files["train"], allow_pickle=False) as archive:
        n = len(archive["traj"])
    # Independent of the optimizer seed so PO and repeated runs share the same holdout.
    order = np.random.default_rng(42).permutation(n)
    cut = max(1, n // 10)
    train = load_gps(files["train"], order[cut:][:limit])
    validation = order[:cut][:limit] if validation_ids is None else validation_ids
    val = load_gps(files["train"], validation)
    observed = train.tensors[0].transpose(1, 2)[train.tensors[1]]
    center = observed.mean(0)
    scale = observed.std(0, unbiased=False).clamp_min(1e-6)
    model = TrajBERT(cfg).to(device)
    optimizer = actions.optimizer(cfg, model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    schedule = actions.schedule(cfg, optimizer)

    def run(data, training):
        errors = []
        model.train(training)
        for x, visible, missing, target in DataLoader(data, batch_size=cfg["batch_size"], shuffle=training):
            inputs = ((x.transpose(1, 2) - center) / scale).masked_fill(~visible.unsqueeze(-1), 0)
            mask = visible.long().to(device)
            output = model(inputs.transpose(1, 2).to(device), torch.zeros_like(mask), mask)
            pred = output.transpose(1, 2)[missing.to(device)]
            labels = target.transpose(1, 2)[missing]
            if training:
                loss = actions.regression(cfg, pred, ((labels - center) / scale).to(device))
                step(optimizer, loss)
            else:
                errors.append(pred.cpu() * scale + center - labels)
        if training:
            schedule()
        else:
            error = torch.cat(errors)
            return {"MAE": error.abs().mean().item(), "RMSE": error.square().mean().sqrt().item()}

    run.diagnostics = actions.lr_info(schedule)
    info = dict(center=center.tolist(), scale=scale.tolist(), split_seed=42)
    return model, train, val, lambda: load_gps(files["test"], slice(limit)), run, info


def events(path, limit, indices=None):
    with open(path, "rb") as stream:
        rows = EventReader(stream).load()
    rows = rows[:limit] if indices is None else [rows[i] for i in indices]
    if not rows:
        raise ValueError("Empty Earthquake split.")
    result = []
    for row in rows:
        a = np.asarray(row, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 3 or len(a) < 2 or not np.isfinite(a).all():
            raise ValueError("Expected at least two finite [time, longitude, latitude] events.")
        gaps = np.diff(a[:, 0], prepend=0)
        if (gaps <= 0).any():
            raise ValueError("Earthquake timestamps must increase strictly.")
        result.append(torch.tensor(np.insert(a, 1, gaps, axis=1), dtype=torch.float32))
    return result


def generation(files, cfg, limit, device, validation_ids=None):
    from DSTPP import Transformer_ST, ST_Diffusion, GaussianDiffusion_ST, Model_all
    train = events(files["train"], limit)
    val = events(files["val"], limit, validation_ids)
    values = torch.cat(train)[:, 1:]
    low = values.amin(0)
    span = (values.amax(0) - low).clamp_min(1e-7)
    encoder = Transformer_ST(d_model=64, d_rnn=256, d_inner=cfg["d_inner"], n_layers=cfg["n_layers"],
                             n_head=4, d_k=16, d_v=16, dropout=cfg["dropout"], device=device, loc_dim=2, CosSin=True)
    network = ST_Diffusion(n_steps=100, dim=3, condition=True, cond_dim=64)
    diffusion = GaussianDiffusion_ST(network, loss_type="l2", seq_length=3, timesteps=100,
                                     sampling_timesteps=100, objective="pred_noise", beta_schedule="cosine")
    model = Model_all(encoder, diffusion).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], betas=(.9, .99),
                                  weight_decay=cfg["weight_decay"])

    def run(data, training):
        model.train(training)
        errors = []
        for seq in DataLoader(data, batch_size=cfg["batch_size"], shuffle=training,
                              collate_fn=lambda rows: pad_sequence(rows, batch_first=True)):
            values = ((seq[:, :, 1:] - low) / span).to(device)
            encoded, mask = model.transformer(values[:, :, 1:], seq[:, :, 0].to(device))
            valid = mask[:, 1:, 0].bool()
            cond = encoded[:, :-1][valid].unsqueeze(1)
            target = values[:, 1:][valid].unsqueeze(1)
            if training:
                step(optimizer, model.diffusion(target, cond))
            else:
                sample = model.diffusion.sample(batch_size=len(cond), cond=cond)
                errors.append((sample - target)[:, 0].cpu() * span)
        if not training:
            error = torch.cat(errors)
            return {"MAE": error[:, 0].abs().mean().item(),
                    "RMSE": error[:, 0].square().mean().sqrt().item(),
                    "spatial_distance": error[:, 1:].norm(dim=1).mean().item()}

    return model, train, val, lambda: events(files["test"], limit), run, dict(low=low.tolist(), span=span.tolist())


def step(optimizer, loss):
    if not torch.isfinite(loss):
        raise ValueError("Non-finite loss.")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def save(name, data):
    Path(name + ".json").write_text(json.dumps(data, allow_nan=False), encoding="utf8")


def travel_time(data, cfg, device, weights):
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace

    library = Path(__file__).resolve().parents[1] / "UniEnv/model_lib/MulT-TTE"
    sys.path.insert(0, str(library))
    from train.training_main import test_model, train_model
    from utils.prepare import create_loss, create_model, load_datadict, load_datadoct_pre

    args = SimpleNamespace(**cfg, dataset=data["dataset"], device=device, model="MulT_TTE",
                           loss="smoothL1", data_path=str(Path(data["files"]["train"]).parent))
    load_datadoct_pre(args)
    args.data_config["batch_size"] = cfg["batch_size"]
    limit = data["sample_sequences"]
    inner_ids = None
    if "test" not in data["files"]:
        from eval_harness.porto import partitions
        if data.get("calibration"):
            train_ids, val_ids = (np.load(data["files"][key], allow_pickle=True)[:, 0].astype(np.int64)
                                  for key in ("train", "val"))
            if (len(np.unique(train_ids)) != len(train_ids) or len(np.unique(val_ids)) != len(val_ids)
                    or np.intersect1d(train_ids, val_ids).size):
                raise ValueError("Calibration requires unique, disjoint training and validation IDs.")
        inner_ids = data.get("validation_ids") or partitions(Path(args.data_path))["inner"]
    loaders, args.scaler = load_datadict(args, ("train", "val"), limit, inner_ids=inner_ids)
    model = create_model(args).to(device)
    if any(cfg[k] != v for k, v in args.model_config.items() if k != "pad_token_id"):
        raise ValueError("MulT-TTE architecture differs from the selected model configuration.")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    with TemporaryDirectory(dir=".") as folder:
        history = train_model(model, loaders, create_loss(args), optimizer, folder, args)
        best = torch.load(Path(folder) / "best_model.pkl", map_location="cpu")
        model.load_state_dict(best["model_state_dict"])
        epoch = best["epoch"]
        del best
    save("validation", {k: history[epoch][k] for k in ("MAE", "MAPE", "RMSE")})
    if weights:
        torch.save(model.state_dict(), "weights.pt")
    if inner_ids is not None:
        save("split_info", dict(train=len(loaders["train"].dataset), validation=len(inner_ids),
                                best_epoch=epoch + 1, epochs_run=len(history), history=history,
                                early_stopped=len(history) < args.epochs))
        return
    test, _ = load_datadict(args, ("test",), limit)
    save("test", test_model(model, test["test"], args, metrics_only=True))
    save("split_info", dict(train=len(loaders["train"].dataset), validation=len(loaders["val"].dataset),
                            test=len(test["test"].dataset), best_epoch=epoch + 1, epochs_run=len(history),
                            early_stopped=len(history) < args.epochs, history=history))


def score_saved(data, cfg, device, seed, checkpoint, final):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if data["model"] == "TrajGPT":
        from .trajgpt_train import train
        return train(data, cfg, device, False, checkpoint=checkpoint, final=final)
    if data["model"] == "S2TUL":
        from .s2tul_train import train
        return train(data, cfg, device, False, checkpoint=checkpoint, final=final)
    if data["model"] == "GETNext":
        from .getnext_train import train
        return train(data, cfg, device, False, checkpoint=checkpoint, final=final)
    if data["model"] == "TrajCL":
        from .trajcl_train import train
        return train(data, cfg, device, False, checkpoint=checkpoint, final=final)
    if data["model"] == "MHSA":
        from .mhsa_train import train
        return train(data, cfg, device, False, checkpoint=checkpoint, final=final)
    if data["model"] == "STHR":
        from .sthr_train import train
        return train(data, cfg, device, False, checkpoint=checkpoint, final=final)
    if data["model"] == "MM-STGED":
        from .mmstged_train import train
        return train(data, cfg, device, False, checkpoint=checkpoint, final=final)
    if data["model"] == "MobilityGPT":
        from .mobilitygpt_train import train
        return train(data, cfg, device, False, checkpoint=checkpoint, final=final)
    if data["model"] == "VOLUNTEER":
        from .volunteer_train import train
        return train(data, cfg, device, False, checkpoint=checkpoint, final=final)
    if data["model"] == "CACSR":
        from .cacsr_train import train
        return train(data, cfg, device, False, checkpoint=checkpoint, final=final)
    if data["model"] == "MMTEC":
        from .mmtec_train import train
        return train(data, cfg, device, False, checkpoint=checkpoint, final=final)
    build = {"TrajBERT": recovery, "DSTPP": generation}[data["model"]]
    model, _, val, test_loader, run, _ = build(
        data["files"], cfg, data["sample_sequences"], device, data.get("validation_ids"))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    with torch.no_grad():
        torch.manual_seed(seed)
        return run(test_loader() if final else val, False)


def main(manifest, device, seed, weights):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    cfg = json.loads(Path("model.json").read_text(encoding="utf8"))
    data = json.loads(Path(manifest).read_text(encoding="utf8"))
    if data["model"] == "MulT-TTE":
        return travel_time(data, cfg, device, weights)
    if data["model"] == "TrajGPT":
        from .trajgpt_train import train
        return train(data, cfg, device, weights)
    if data["model"] == "S2TUL":
        from .s2tul_train import train
        return train(data, cfg, device, weights)
    if data["model"] == "GETNext":
        from .getnext_train import train
        return train(data, cfg, device, weights)
    if data["model"] == "TrajCL":
        from .trajcl_train import train
        return train(data, cfg, device, weights)
    if data["model"] == "MHSA":
        from .mhsa_train import train
        return train(data, cfg, device, weights)
    if data["model"] == "STHR":
        from .sthr_train import train
        return train(data, cfg, device, weights)
    if data["model"] == "MM-STGED":
        from .mmstged_train import train
        return train(data, cfg, device, weights)
    if data["model"] == "MobilityGPT":
        from .mobilitygpt_train import train
        return train(data, cfg, device, weights)
    if data["model"] == "VOLUNTEER":
        from .volunteer_train import train
        return train(data, cfg, device, weights)
    if data["model"] == "CACSR":
        from .cacsr_train import train
        return train(data, cfg, device, weights)
    if data["model"] == "MMTEC":
        from .mmtec_train import train
        return train(data, cfg, device, weights)
    build = {"TrajBERT": recovery, "DSTPP": generation}[data["model"]]
    model, train, val, test_loader, run, info = build(
        data["files"], cfg, data["sample_sequences"], device, data.get("validation_ids"))
    patience = cfg.get("early_stopping_patience")
    history = []
    training_info = {}
    best_epoch = 0
    best_mae = float("inf")
    best_weights = None
    for epoch in range(cfg["epochs"]):
        run(train, True)
        if patience is not None:
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                metrics = run(val, False)
            history.append(metrics)
            print(f"Epoch {epoch + 1}: validation MAE={metrics['MAE']:.8g}")
            if metrics["MAE"] < best_mae:
                best_mae, best_epoch = metrics["MAE"], epoch + 1
                best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if epoch + 1 - best_epoch >= patience:
                break
        else:
            print("Completed epoch", epoch + 1)
    with torch.no_grad():
        torch.manual_seed(seed)
        if patience is not None:
            if best_weights is None:
                raise ValueError("No valid MAE during adaptive training.")
            model.load_state_dict(best_weights)
            training_info = dict(best_epoch=best_epoch, epochs_run=len(history), history=history,
                                 epochs_budgeted=cfg["epochs"], early_stopped=len(history) < cfg["epochs"])
            save("validation", history[best_epoch - 1])
        else:
            save("validation", run(val, False))
        if weights:
            torch.save(model.state_dict(), "weights.pt")
        training_info.update(getattr(run, "diagnostics", {}))
        if "test" not in data["files"]:
            save("split_info", dict(train=len(train), validation=len(val), normalization=info, **training_info))
            return
        test = test_loader()
        save("test", run(test, False))
    save("split_info", dict(train=len(train), validation=len(val), test=len(test),
                            normalization=info, **training_info))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
