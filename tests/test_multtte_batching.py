"""The batched MulT-TTE code must match the step-by-step computation it replaced."""
import subprocess
import sys
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[1] / "UniEnv/model_lib/MulT-TTE"

# A separate process keeps the generic package names "models" and "utils" out of the other tests.
CHECK = r'''
from types import SimpleNamespace
import numpy as np
import torch
from models.LayerNormGRU import LayerNormGRU
from models.MulT_TTE import Decoder, MulT_TTE
from utils.prepare import MulT_TTE_collate_func, edge_table, highway

torch.set_num_threads(1)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
lens = torch.tensor([5, 3, 1, 5])

# Recurrent layer: values and gradients against the cell applied step by step.
gru, x = LayerNormGRU(6, 8, 2), torch.randn(5, 4, 6)
state, steps = [torch.zeros(4, 8)] * 2, []
for t in range(5):
    y = x[t]
    for l, cell in enumerate(gru.hidden0):
        y = cell(y, state[l]) * (t < lens)[:, None]
        state[l] = y
    steps.append(y)
expected = torch.stack(steps)
weights = torch.randn_like(expected)
grads = torch.autograd.grad((expected * weights).sum(), list(gru.parameters()))
output, final = gru(x, lens)
torch.testing.assert_close(output, expected)
torch.testing.assert_close(output.square().mean(), expected.square().mean())
torch.testing.assert_close(final[-1], expected[lens - 1, torch.arange(4)])
for a, b in zip(torch.autograd.grad((output * weights).sum(), list(gru.parameters())), grads):
    torch.testing.assert_close(a, b)

# Pooling and decoder: padding never changes a trajectory's result.
pooled = MulT_TTE.pooling_sum(None, x.transpose(0, 1), lens)
torch.testing.assert_close(pooled, torch.stack([x[:n, i].sum(0) for i, n in enumerate(lens)]))
decoder = Decoder(8, N=2).eval()
full = decoder(output, lens)
for i, n in enumerate(lens):
    torch.testing.assert_close(full[:n, i], decoder(output[:n, i:i + 1], lens[i:i + 1])[:, 0])

# Batches: per-edge features and the random mask, one edge at a time.
nodes = {n: (100. + n, 30. + n / 7) for n in range(6)}
edges = {e: ("primary" if e % 2 else "unknown", 10.1 * (e + 1), e, e + 1) for e in range(5)}
scale = SimpleNamespace(transform=lambda v: v / 3)
args = SimpleNamespace(data_config={"edges": 5}, mask_rate=0.5)
data = [(7, [0, 1, 4], 1, 2, 3, 60.), (8, [3], 4, 5, 6, 30.)]
np.random.seed(1)
batch, target = MulT_TTE_collate_func(data, args, (edge_table(edges, nodes), scale, scale))
np.random.seed(1)
for row, (_, tokens, *date, _) in enumerate(data):
    travelled = 0
    hidden = np.random.random(len(tokens)) <= 0.5
    for col, e in enumerate(tokens):
        kind, length, a, b = edges[e]
        want = [highway.get(kind, 0), length / 3, travelled / 3, *date, *(v / 3 for v in nodes[a] + nodes[b])]
        assert np.array_equal(batch["links"][row, col].numpy(), np.asarray(want, dtype=np.float32))
        assert batch["mask_label"][row, col] == (e if hidden[col] else -100)
        assert batch["linkindex"][row, col] == (6 if hidden[col] else e)
        travelled += length
assert batch["rawlinks"].tolist() == [[0, 1, 4], [3, 6, 6]]
assert batch["encoder_attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
assert target.tolist() == [60., 30.]

# An edge with unknown end nodes is reported instead of silently producing bad features.
try:
    MulT_TTE_collate_func([(9, [9], 1, 1, 1, 5.)], args, (edge_table({**edges, 9: ("primary", 1., 98, 99)}, nodes), scale, scale))
except ValueError as error:
    assert "network information" in str(error)
else:
    raise AssertionError("missing nodes were accepted")
'''


def test_batched_computation_matches_step_by_step():
    result = subprocess.run([sys.executable, "-c", CHECK], cwd=LIBRARY, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
