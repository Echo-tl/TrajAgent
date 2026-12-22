"""S2TUL-R training on complete check-in sessions and sealed query scoring."""
from pathlib import Path

import torch
import torch.nn.functional as F

from UniEnv.model_lib.S2TUL.model import GlobalTUL, Graph, incidence
from .s2tul_data import sessions
from .sequence_train import save
from .splits import digest


def train(data, cfg, device, weights, *, checkpoint=None, final=False):
    files = data["files"]
    limit = data.get("sample_sequences")
    train_rows = sessions(files["train"])
    if limit:
        # Spread the smoke-test subset over the file rather than taking one user's prefix.
        import random
        keys = random.Random(42).sample(list(train_rows), min(limit, len(train_rows)))
        train_rows = {k: train_rows[k] for k in keys}
    users = {u: i for i, u in enumerate(sorted({u for u, _ in train_rows}))}
    if len(users) <= 5:
        raise ValueError("Acc@5 requires more than five training users. Increase sample_sequences.")
    vocab = dict.fromkeys(p for visits in train_rows.values() for p in visits)
    vocab = {p: i for i, p in enumerate(vocab)}
    graph = Graph(incidence(train_rows.values(), vocab, device))
    labels = torch.tensor([users[u] for u, _ in train_rows], device=device)
    model = GlobalTUL(len(labels), len(users), cfg["hidden_size"], cfg["dropout"]).to(device)
    batch = cfg["batch_size"]
    identity = (digest(Path(files["train"])), limit, list(users))

    def queries(role):
        rows = sessions(files[role])
        if rows.keys() & train_rows.keys():
            raise ValueError("Training and evaluation sessions overlap")
        if role == "test" and rows.keys() & sessions(files["val"]).keys():
            raise ValueError("Validation and test sessions overlap")
        ids = data.get("validation_ids") if role == "val" else None
        if ids is not None:
            if len(set(ids)) != len(ids) or any(i < 0 or i >= len(rows) for i in ids):
                raise ValueError("Invalid validation session IDs")
            keys = list(rows)
            rows = {keys[i]: rows[keys[i]] for i in ids}
        if limit:
            rows = {key: visits for key, visits in rows.items() if key[0] in users}
        if not rows or any(u not in users for u, _ in rows):
            raise ValueError("Empty evaluation cohort or user missing from training")
        return incidence(rows.values(), vocab, device), torch.tensor([users[u] for u, _ in rows], device=device)

    @torch.no_grad()
    def evaluate(query, truth):
        model.eval()
        encoded = model(graph, query)
        hits = torch.zeros(2, device=device, dtype=torch.long)
        for x, y in zip(encoded.split(batch), truth.split(batch)):
            correct = model.predictor(x).topk(5, dim=1).indices.eq(y[:, None])
            hits[0] += correct[:, 0].sum()
            hits[1] += correct.any(dim=1).sum()
        return dict(zip(("Acc@1", "Acc@5"), [n / len(truth) for n in hits.tolist()]))

    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("S2TUL training data or user mapping changed")
        model.load_state_dict(saved["state"])
        return evaluate(*queries("test" if final else "val"))

    validation = queries("val")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    history, best, patience = [], -1, cfg.get("early_stopping_patience")
    for epoch in range(1, cfg["epochs"] + 1):
        optimizer.zero_grad(set_to_none=True)
        model.train()
        encoded = model(graph)
        # One full-graph update. Chunk the classifier's logits to bound memory for Brightkite.
        grad = torch.empty_like(encoded)
        for x, y, out in zip(encoded.detach().split(batch), labels.split(batch), grad.split(batch)):
            x.requires_grad_()
            loss = F.cross_entropy(model.predictor(x), y, reduction="sum") / len(labels)
            loss.backward()
            out.copy_(x.grad)
        encoded.backward(grad)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        metrics = evaluate(*validation)
        history.append(metrics)
        print(f"Epoch {epoch}: {metrics}", flush=True)
        if metrics["Acc@1"] > best:
            best, best_epoch = metrics["Acc@1"], epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if patience and epoch - best_epoch >= patience:
            break
    save("validation", history[best_epoch - 1])
    if weights:
        torch.save(dict(identity=identity, state=state), "weights.pt")
    if "test" in files:
        model.load_state_dict(state)
        save("test", evaluate(*queries("test")))
    save("split_info", dict(train=len(labels), validation=len(validation[1]), num_users=len(users),
                            num_pois=len(vocab), best_epoch=best_epoch, epochs_run=len(history),
                            history=history, epochs_budgeted=cfg["epochs"], steps_per_epoch=1,
                            early_stopped=len(history) < cfg["epochs"]))
