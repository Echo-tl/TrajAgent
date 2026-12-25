"""Pure-PyTorch implementation of MM-STGED (IEEE TKDE 2024) for Map-Constrained Trajectory Recovery.

Reference:
    Tonglong Wei, Youfang Lin, Yan Lin, Shengnan Guo, Lan Zhang, Huaiyu Wan.
    "Micro-Macro Spatial-Temporal Graph-based Encoder-Decoder for Map-Constrained Trajectory Recovery."
    IEEE Transactions on Knowledge and Data Engineering (TKDE), Vol. 36, No. 11, pp. 6574-6587, 2024.
    Official repo: https://github.com/wtl52656/MM-STGED

Design notes:
    - Micro-semantics graph encoder aggregates each sparse trajectory step with local road-network
      LCG neighbors and bidirectional spatio-temporal attention.
    - Macro-semantics decoder fuses periodic road condition embeddings and top-K topological
      transition candidate priors to recover masked road segments and midpoint coordinates.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1), :])


class MicroGraphAggregator(nn.Module):
    """Lightweight localized message passing over each link's LCG neighbors (pure PyTorch)."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.self_proj = nn.Linear(d_model, d_model)
        self.nbr_proj = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(d_model * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h_self: torch.Tensor, h_nbr: torch.Tensor, nbr_mask: torch.Tensor) -> torch.Tensor:
        s = self.self_proj(h_self)
        n = self.nbr_proj(h_nbr)
        s_exp = s.unsqueeze(2).expand_as(n)
        logits = F.leaky_relu(self.gate(torch.cat([s_exp, n], dim=-1)).squeeze(-1), 0.2)
        logits = logits.masked_fill(~nbr_mask, -1e9)
        alpha = torch.softmax(logits, dim=-1) * nbr_mask.to(s.dtype)
        agg = torch.sum(alpha.unsqueeze(-1) * n, dim=2)
        return self.norm(s + self.dropout(agg))


class MMSTGEDModel(nn.Module):
    """Micro-Macro Spatial-Temporal Graph-based Encoder-Decoder for sparse trajectory recovery."""

    def __init__(
        self,
        num_links: int,
        num_highways: int,
        link_static_dim: int,
        *,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        macro_weight: float = 0.5,
        dropout: float = 0.1,
        num_days: int = 7,
        num_time_slots: int = 48,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads}).")
        self.num_links = num_links
        self.mask_token_id = num_links + 1  # 0 = pad, 1..num_links = real links, num_links+1 = [MASK]
        self.macro_weight = macro_weight

        # Micro node representation
        self.link_emb = nn.Embedding(num_links + 2, hidden_dim, padding_idx=0)
        self.highway_emb = nn.Embedding(num_highways + 1, max(8, hidden_dim // 4), padding_idx=0)
        self.static_proj = nn.Linear(hidden_dim + max(8, hidden_dim // 4) + link_static_dim + 1, hidden_dim)
        self.micro_gnn = MicroGraphAggregator(hidden_dim, dropout=dropout)

        # Macro periodic road condition embedding
        macro_dim = max(8, hidden_dim // 4)
        self.day_emb = nn.Embedding(num_days, macro_dim)
        self.slot_emb = nn.Embedding(num_time_slots, macro_dim)
        self.macro_fuse = nn.Sequential(
            nn.Linear(hidden_dim + macro_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.pos_enc = PositionalEncoding(hidden_dim, dropout=dropout)

        # Bidirectional spatial-temporal sequence encoder-decoder backbone
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)

        self.dec_norm = nn.LayerNorm(hidden_dim)
        self.seg_head = nn.Linear(hidden_dim, num_links + 1)  # predicts 1..num_links (0 ignored)
        self.coord_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def _embed_node(
        self,
        link_ids: torch.Tensor,
        hw_ids: torch.Tensor,
        static_feat: torch.Tensor,
        obs_flag: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([self.link_emb(link_ids), self.highway_emb(hw_ids), static_feat, obs_flag.unsqueeze(-1)], dim=-1)
        return self.static_proj(x)

    def forward(
        self,
        masked_links: torch.Tensor,
        hw_ids: torch.Tensor,
        link_static: torch.Tensor,
        obs_mask: torch.Tensor,
        nbr_ids: torch.Tensor,
        nbr_hw: torch.Tensor,
        nbr_static: torch.Tensor,
        nbr_mask: torch.Tensor,
        day_of_week: torch.Tensor,
        time_slot: torch.Tensor,
        pad_mask: torch.Tensor,
        cand_ids: torch.Tensor | None = None,
        cand_scores: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            masked_links: (B, L) observed links + mask_token_id at masked positions + 0 for pad
            obs_mask: (B, L) float 1.0 at observed positions, 0.0 at masked/pad positions
            pad_mask: (B, L) bool True at padding positions
            cand_ids: optional (B, L, K) top-K macro transition candidate link IDs
            cand_scores: optional (B, L, K) normalized macro transition prior scores
        Returns:
            seg_logits: (B, L, num_links + 1)
            coord_pred: (B, L, 2) normalized midpoint coordinates
        """
        h_self = self._embed_node(masked_links, hw_ids, link_static, obs_mask)
        nbr_obs = nbr_mask.to(h_self.dtype)
        h_nbr = self._embed_node(nbr_ids, nbr_hw, nbr_static, nbr_obs)
        h_micro = self.micro_gnn(h_self, h_nbr, nbr_mask)

        bs, seq_len, _ = h_micro.shape
        d_emb = self.day_emb(day_of_week).unsqueeze(1).expand(-1, seq_len, -1)
        s_emb = self.slot_emb(time_slot).unsqueeze(1).expand(-1, seq_len, -1)
        h = self.pos_enc(self.macro_fuse(torch.cat([h_micro, d_emb, s_emb], dim=-1)))

        decoded = self.dec_norm(self.encoder(h, src_key_padding_mask=pad_mask))
        seg_logits = self.seg_head(decoded)

        if self.macro_weight > 0.0 and cand_ids is not None and cand_scores is not None:
            # Scatter-add sparse macro transition priors onto candidate road segments
            prior = torch.zeros_like(seg_logits)
            prior.scatter_add_(2, cand_ids, (self.macro_weight * cand_scores).to(seg_logits.dtype))
            seg_logits = seg_logits + prior

        coord_pred = self.coord_head(decoded)
        return seg_logits, coord_pred
