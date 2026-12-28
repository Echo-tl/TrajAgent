"""Pure-PyTorch implementation of STHR (PVLDB 2023) for lightweight Route Travel Time Estimation.

Reference:
    Haitao Yuan, Guoliang Li, Zhifeng Bao.
    "Route Travel Time Estimation on a Road Network Revisited: Heterogeneity, Proximity,
    Periodicity and Dynamicity."
    Proceedings of the VLDB Endowment (PVLDB), 16(3), 2023.
    Official repo: https://github.com/yuanhaitao/STHR_CODE

Design notes:
    - Decouples static road/periodic representations from dynamic recent speed histograms.
    - Uses localized topological Link-Connection Graph (LCG) attention in pure PyTorch (no DGL
      runtime dependency) and lightweight sequence attention for route aggregation.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalLinkGraphAttention(nn.Module):
    """Localized heterogeneous link-connection graph attention without dense N x N matrices.

    Aggregates each route link's representation with up to `max_neighbors` topological neighbors
    from the road network Link-Connection Graph (LCG) and its road-type heterogeneity features.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.proj_self = nn.Linear(in_dim, out_dim)
        self.proj_nbr = nn.Linear(in_dim, out_dim)
        self.attn_vec = nn.Linear(out_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def fuse(self, h_self: torch.Tensor, agg: torch.Tensor) -> torch.Tensor:
        return self.norm(h_self + self.dropout(agg))

    def attend(
        self,
        self_feat: torch.Tensor,
        nbr_feat: torch.Tensor,
        nbr_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            self_feat: (M, in_dim), one row per road link
            nbr_feat: (M, K, in_dim)
            nbr_mask: (M, K) bool, True for valid neighbor
        Returns:
            Projected links and neighbor messages, both (M, out_dim) and free of dropout
        """
        h_self = self.proj_self(self_feat)  # (M, D)
        h_nbr = self.proj_nbr(nbr_feat)  # (M, K, D)
        h_self_exp = h_self.unsqueeze(1).expand_as(h_nbr)
        logits = F.leaky_relu(self.attn_vec(torch.cat([h_self_exp, h_nbr], dim=-1)).squeeze(-1), 0.2)
        has_nbr = nbr_mask.any(dim=-1, keepdim=True)
        safe_mask = torch.where(has_nbr, nbr_mask, torch.ones_like(nbr_mask))
        logits = logits.masked_fill(~safe_mask, -1e9)
        alpha = torch.softmax(logits, dim=-1)
        alpha = alpha * nbr_mask.to(alpha.dtype)
        agg = torch.sum(alpha.unsqueeze(-1) * h_nbr, dim=1)
        return h_self, agg


class TemporalDynamicEncoder(nn.Module):
    """Lightweight temporal self-attention encoder over historical speed histograms."""

    def __init__(
        self,
        hist_bins: int,
        hidden_size: int,
        key_depth: int,
        value_depth: int,
        num_heads: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        if key_depth % num_heads != 0 or value_depth % num_heads != 0:
            raise ValueError(
                f"st_total_key_depth ({key_depth}) and st_total_value_depth ({value_depth}) "
                f"must be divisible by num_heads ({num_heads})."
            )
        self.num_heads = num_heads
        self.head_k = key_depth // num_heads
        self.head_v = value_depth // num_heads
        self.in_proj = nn.Linear(hist_bins, hidden_size)
        self.q_proj = nn.Linear(hidden_size, key_depth)
        self.k_proj = nn.Linear(hidden_size, key_depth)
        self.v_proj = nn.Linear(hidden_size, value_depth)
        self.out_proj = nn.Linear(value_depth, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, speed_hist: torch.Tensor) -> torch.Tensor:
        """
        Args:
            speed_hist: (N, T, hist_bins), one row per visited link
        Returns:
            (N, hidden_size) summary of recent traffic dynamics for each link.
        """
        count, slots, _ = speed_hist.shape
        x = self.in_proj(speed_hist)  # (N, T, H)
        q = self.q_proj(x).view(count, slots, self.num_heads, self.head_k).transpose(1, 2)
        k = self.k_proj(x).view(count, slots, self.num_heads, self.head_k).transpose(1, 2)
        v = self.v_proj(x).view(count, slots, self.num_heads, self.head_v).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_k)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(count, slots, -1)
        out = self.norm(x + self.dropout(self.out_proj(ctx)))
        # Pool most recent and mean temporal states
        return 0.5 * out[:, -1, :] + 0.5 * out.mean(dim=1)


class STHRModel(nn.Module):
    """Spatio-Temporal Heterogeneous Route (STHR) model for fast route TTE."""

    def __init__(
        self,
        num_links: int,
        num_highways: int,
        link_static_dim: int,
        hist_bins: int = 5,
        *,
        node_feature_dim: int = 16,
        local_num_hidden: int = 32,
        st_hidden_size: int = 32,
        st_total_key_depth: int = 12,
        st_total_value_depth: int = 24,
        global_num_hidden: int = 64,
        day_embedding_dim: int = 4,
        time_embedding_dim: int = 2,
        dropout: float = 0.1,
        num_days: int = 7,
        num_time_slots: int = 288,
    ):
        super().__init__()
        self.num_links = num_links
        self.link_emb = nn.Embedding(num_links + 1, node_feature_dim, padding_idx=0)
        self.highway_emb = nn.Embedding(num_highways + 1, max(4, node_feature_dim // 2), padding_idx=0)
        self.day_emb = nn.Embedding(num_days, day_embedding_dim)
        self.time_emb = nn.Embedding(num_time_slots, time_embedding_dim)

        static_in_dim = node_feature_dim + max(4, node_feature_dim // 2) + link_static_dim
        self.static_proj = nn.Sequential(
            nn.Linear(static_in_dim, local_num_hidden),
            nn.ReLU(),
        )
        self.lcg_attn = LocalLinkGraphAttention(local_num_hidden, local_num_hidden, dropout=dropout)
        self.dynamic_encoder = TemporalDynamicEncoder(
            hist_bins=hist_bins,
            hidden_size=st_hidden_size,
            key_depth=st_total_key_depth,
            value_depth=st_total_value_depth,
            num_heads=2,
            dropout=dropout,
        )

        # Stage 1 decoder: per-link static + periodic + dynamic -> link-level time contribution
        link_fused_dim = local_num_hidden + st_hidden_size + day_embedding_dim + time_embedding_dim
        self.link_fuse = nn.Sequential(
            nn.Linear(link_fused_dim, global_num_hidden),
            nn.LayerNorm(global_num_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.link_time_head = nn.Sequential(
            nn.Linear(global_num_hidden, global_num_hidden // 2),
            nn.ReLU(),
            nn.Linear(global_num_hidden // 2, 1),
        )

        # Stage 2 decoder: lightweight route-level sequence attention for global interaction & residual time
        self.route_attn = nn.MultiheadAttention(
            embed_dim=global_num_hidden,
            num_heads=2,
            dropout=dropout,
            batch_first=True,
        )
        self.route_norm = nn.LayerNorm(global_num_hidden)
        self.route_pool_score = nn.Linear(global_num_hidden, 1)
        self.route_head = nn.Sequential(
            nn.Linear(global_num_hidden + day_embedding_dim + time_embedding_dim + 2, global_num_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(global_num_hidden, 1),
        )

    def _encode_static_links(
        self,
        link_ids: torch.Tensor,
        highway_ids: torch.Tensor,
        link_static: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([self.link_emb(link_ids), self.highway_emb(highway_ids), link_static], dim=-1)
        return self.static_proj(x)

    def _spatial_table(self, graph) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode every road link once. The result does not depend on the journey, so visits just look it up."""
        ids = torch.arange(self.num_links + 1, device=graph["nbr_ids"].device)
        static = self._encode_static_links(ids, graph["highway_ids"], graph["link_static"])
        nbr_ids = graph["nbr_ids"]
        return self.lcg_attn.attend(static, static[nbr_ids], nbr_ids != 0)

    def forward(
        self,
        link_ids: torch.Tensor,
        graph: dict,
        speed_hist: torch.Tensor,
        day_of_week: torch.Tensor,
        time_slot: torch.Tensor,
        route_mask: torch.Tensor,
        route_length_norm: torch.Tensor,
        route_count_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            link_ids: (B, L) padded routes
            graph: per-link tables `highway_ids`, `link_static` and `nbr_ids`
            speed_hist: (N, T, hist_bins) for the N valid positions of `route_mask`, in row-major order
        Returns:
            total_time_pred: (B,) estimated total route travel time (normalized or seconds)
            link_sum_pred: (B,) sum of per-link estimated times for auxiliary Stage-1 supervision
        """
        # Stage 1 runs on visited links only. Padding is most of a batch and never affects the output.
        visited = link_ids[route_mask]
        row = route_mask.nonzero(as_tuple=True)[0]
        h_self, message = self._spatial_table(graph)
        spatial_h = self.lcg_attn.fuse(h_self[visited], message[visited])
        dynamic_h = self.dynamic_encoder(speed_hist)

        d_emb = self.day_emb(day_of_week)  # (B, day_dim)
        t_emb = self.time_emb(time_slot)   # (B, time_dim)
        visit_h = self.link_fuse(torch.cat([spatial_h, dynamic_h, d_emb[row], t_emb[row]], dim=-1))
        link_h = visit_h.new_zeros(*link_ids.shape, visit_h.size(-1))
        link_h[route_mask] = visit_h
        # Positive per-link travel time estimate summed across valid links
        per_link_time = visit_h.new_zeros(link_ids.shape)
        per_link_time[route_mask] = F.softplus(self.link_time_head(visit_h).squeeze(-1))
        link_sum_pred = per_link_time.sum(dim=1)

        # Stage 2: route-level sequence self-attention + attention pooling
        key_padding_mask = ~route_mask
        attn_out, _ = self.route_attn(link_h, link_h, link_h, key_padding_mask=key_padding_mask, need_weights=False)
        route_h = self.route_norm(link_h + attn_out)

        pool_logits = self.route_pool_score(route_h).squeeze(-1).masked_fill(key_padding_mask, -1e9)
        pool_weights = torch.softmax(pool_logits, dim=-1) * route_mask.to(route_h.dtype)
        pooled = torch.sum(pool_weights.unsqueeze(-1) * route_h, dim=1)

        route_ctx = torch.cat(
            [pooled, d_emb, t_emb, route_length_norm.unsqueeze(-1), route_count_norm.unsqueeze(-1)],
            dim=-1,
        )
        residual = self.route_head(route_ctx).squeeze(-1)
        total_time_pred = link_sum_pred + residual
        return total_time_pred, link_sum_pred
