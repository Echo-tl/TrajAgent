"""Opt-in train-only actions. No changes to metrics, labels, model code or data splits."""

IDEAS = {
    "STHR": "Compare Huber and MAE on route duration at fixed lamb and lr. Keep link supervision fixed.",
    "MHSA": "After a width increase, test cosine vs plateau at fixed lr before retuning lr. Check smoothing separately.",
    "S2TUL": "For imbalanced user counts compare focal vs CE with graph propagation unchanged.",
    "CACSR": "Test masking vs clean at fixed self_weight, then compare their interaction. Cropping may harm short sessions.",
    "TrajBERT": "If a few missing coordinates dominate MSE, compare Huber at fixed normalization and identical masks.",
    "GETNext": "Compare balanced and fixed auxiliary loss weights before attributing POI gains to a larger GCN.",
}


def idea(name, space):
    if name == "CACSR" and "da_operator" not in space:
        return "Compare smoothing vs CE at fixed self_weight, then test the interaction with self_weight."
    return IDEAS[name]


def extend(profile, suite):
    ao = getattr(suite, "training_algorithms", False)
    da = getattr(suite, "cacsr_da", False)
    if not (ao or da):
        return profile
    name = suite.model
    if name not in IDEAS or (da and name != "CACSR"):
        raise ValueError("Unsupported training action space for " + name)
    params = dict(profile["parameters"])

    def add(key, choices, description):
        if key in params:
            raise ValueError("Parameter collision: " + key)
        params[key] = dict(type="str", default=choices[0], choices=choices, category="training",
                           description=description, tunable=True)

    if ao:
        add("ao_optimizer", ["adamw", "adam"] if name == "MHSA" else ["adam", "adamw"],
            "Optimizer. Check interaction with lr and weight decay.")
        schedules = ["constant", "cosine", "step"]
        if name in ("GETNext", "CACSR", "MHSA", "STHR"):
            schedules.insert(0, "plateau")
        add("ao_schedule", schedules, "Learning rate schedule over epochs or validation checks.")
        losses = {"STHR": ["huber", "mae", "mse"], "TrajBERT": ["mse", "huber", "mae"]}
        add("ao_loss", losses.get(name, ["ce", "smooth", "focal"]),
            "Primary training loss only. Evaluation metrics stay fixed.")
        if name == "GETNext":
            add("ao_balance", ["fixed", "adaptive"], "Scale auxiliary losses using detached relative magnitudes.")
    if da:
        add("da_operator", ["none", "Ti-mask", "Ti-crop", "Ti-reorder", "Ti-insert_random", "Ti-replace_random"],
            "One train-only CACSR operator applied to original training sessions before fitting.")
    return dict(profile, parameters=params)


def optimizer(cfg, parameters, default="adam", **kwargs):
    import torch
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[cfg.get("ao_optimizer", default)]
    return cls(parameters, **kwargs)


def schedule(cfg, opt, plateau_factor=None, checks=None, *, direction="max"):
    step = _schedule(cfg, opt, plateau_factor, checks, direction)
    if "ao_schedule" not in cfg:
        return step
    import json
    usage = dict(schedule=cfg["ao_schedule"], updates=0, changes=0, first_rates=[], last_rates=[], history=[])

    def record_used_lr(optimizer, args, kwargs):
        rates = [float(group["lr"]) for group in optimizer.param_groups]
        usage["updates"] += 1
        if rates != usage["last_rates"]:
            if usage["updates"] == 1:
                usage["first_rates"] = rates
            else:
                usage["changes"] += 1
            usage["last_rates"] = rates
            usage["history"].append(dict(update=usage["updates"], rates=rates))
            print("lr_used", json.dumps(dict(schedule=usage["schedule"], rates=rates,
                                              changes=usage["changes"])), flush=True)

    # A scheduler update after the last batch does not affect training.
    opt.register_step_post_hook(record_used_lr)

    def advance(*args, **kwargs):
        return step(*args, **kwargs)

    advance.lr_usage = usage
    return advance


def lr_info(schedule):
    """Only publish diagnostics when AO is enabled. Keep all rate transitions in split_info."""
    return {"lr_usage": schedule.lr_usage} if hasattr(schedule, "lr_usage") else {}


def _schedule(cfg, opt, plateau_factor=None, checks=None, direction="max"):
    from torch.optim import lr_scheduler as lr
    mode = cfg.get("ao_schedule", "plateau" if plateau_factor is not None else "constant")
    if mode == "constant":
        return lambda metric=None: None
    total = checks or int(cfg["epochs"])
    if mode == "plateau":
        return lr.ReduceLROnPlateau(opt, mode=direction, factor=plateau_factor, patience=2).step
    sched = {"cosine": lambda: lr.CosineAnnealingLR(opt, T_max=total),
             "step": lambda: lr.StepLR(opt, step_size=max(1, total // 3), gamma=.5)}[mode]()
    return lambda metric=None: sched.step()


def classification(cfg, logits, target, reduction="mean"):
    from torch.nn import functional as F
    mode = cfg.get("ao_loss", "ce")
    if mode == "focal":
        ce = F.cross_entropy(logits, target, reduction="none")
        loss = (1 - (-ce).exp()).square() * ce
        return loss.sum() if reduction == "sum" else loss.mean()
    return F.cross_entropy(logits, target, reduction=reduction, label_smoothing={"ce": 0., "smooth": .1}[mode])


def regression(cfg, pred, labels, *, default="mse"):
    from torch.nn import functional as F
    return {"mse": F.mse_loss, "huber": F.smooth_l1_loss, "mae": F.l1_loss}[cfg.get("ao_loss", default)](pred, labels)


def multitask(cfg, primary, time, category, time_weight, *, ema=None):
    if cfg.get("ao_balance", "fixed") == "fixed":
        return primary + time_weight * time + category
    if ema is None:
        ema = {}
    def scaled(name, aux, prior):
        ratio = (primary.detach() / aux.detach().clamp_min(1e-6)).clamp(.1, 10.)
        target = (ratio * prior).sqrt()
        ema[name] = .9 * ema.get(name, prior) + .1 * target
        return ema[name] * aux
    return primary + scaled("time", time, time_weight) + scaled("category", category, 1.)
