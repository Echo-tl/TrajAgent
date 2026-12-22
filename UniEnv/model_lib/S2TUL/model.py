"""Native PyTorch adaptation of S2TUL-R GlobalTUL and construct_global_graph.
Upstream https://github.com/LIWEIDENG0830/S2TUL/tree/c933da7acb82fa97e1e8116ad0884ef01ca9e16f
"""
import torch
from torch import nn


def incidence(rows, vocab, device):
    # Repeated visits sum to counts, as in the upstream CSR construction.
    src, dst = [], []
    for i, visits in enumerate(rows):
        for poi in visits:
            if poi in vocab:
                src.append(i)
                dst.append(vocab[poi])
    matrix = torch.sparse_coo_tensor(torch.tensor([src, dst], dtype=torch.long),
                                     torch.ones(len(src)), (len(rows), len(vocab))).coalesce()
    return matrix.to(device)


class Graph:
    """Factor D^-1/2 X X^T D^-1/2 to avoid materializing a trajectory clique."""
    def __init__(self, x):
        self.x = x
        self.xt = x.t().coalesce()
        self.freq = self.xt @ torch.ones(len(x), 1, device=x.device)
        self.scale = (x @ self.freq).clamp_min(1).rsqrt()

    def propagate(self, features, query=None):
        poi = self.xt @ (features * self.scale)
        if query is None:
            return (self.x @ poi) * self.scale
        # Only incoming edges from the frozen training graph, no query-query edges.
        return (query @ poi) * (query @ self.freq).clamp_min(1).rsqrt()


class GlobalTUL(nn.Module):
    def __init__(self, trajectories, users, hidden_size, dropout):
        super().__init__()
        self.embedding_layer = nn.Embedding(trajectories, hidden_size)
        self.conv1 = nn.Linear(hidden_size, hidden_size)
        self.conv2 = nn.Linear(hidden_size, hidden_size)
        for layer in (self.conv1, self.conv2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.dropout = nn.Dropout(dropout)
        self.predictor = nn.Linear(hidden_size, users)

    def forward(self, graph, query=None):
        hidden = self.dropout(self.conv1(graph.propagate(self.embedding_layer.weight)))
        return self.dropout(self.conv2(graph.propagate(hidden, query)))
