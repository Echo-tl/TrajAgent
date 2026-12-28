"""Lightweight Context-Aware Multi-Head Self-Attention (MHSA) model for Next Location Prediction.

Reference:
    Ye Hong, Yatao Zhang, Konrad Schindler, Martin Raubal.
    "Context-aware multi-head self-attentional neural network model for next location prediction."
    Transportation Research Part C: Emerging Technologies, Vol. 156, 104315, 2023.
    Official repo: https://github.com/mie-lab/location-prediction
"""
import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (batch_first=True)."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1024):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(f"Sequence length {seq_len} exceeds positional encoding max_len {self.pe.size(1)}.")
        return self.dropout(x + self.pe[:, :seq_len, :])


class AllEmbedding(nn.Module):
    """Modular context embedding fusion following mie-lab/location-prediction."""

    def __init__(
        self,
        num_pois: int,
        num_users: int,
        num_cats: int,
        base_emb_size: int,
        *,
        if_embed_user: bool = True,
        if_embed_time: bool = True,
        if_embed_cat: bool = True,
        if_embed_duration: bool = False,
        time_slots: int = 48,
        weekdays: int = 7,
        duration_slots: int = 48,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.base_emb_size = base_emb_size
        self.if_embed_user = if_embed_user
        self.if_embed_time = if_embed_time
        self.if_embed_cat = if_embed_cat
        self.if_embed_duration = if_embed_duration

        self.emb_loc = nn.Embedding(num_pois, base_emb_size)
        sub_dim = max(8, base_emb_size // 4)
        total_dim = base_emb_size

        if if_embed_time:
            self.emb_time = nn.Embedding(time_slots, sub_dim)
            self.emb_weekday = nn.Embedding(weekdays, max(4, sub_dim // 2))
            total_dim += sub_dim + max(4, sub_dim // 2)
        if if_embed_duration:
            self.emb_duration = nn.Embedding(duration_slots, sub_dim)
            total_dim += sub_dim
        if if_embed_cat:
            self.emb_cat = nn.Embedding(num_cats, sub_dim)
            total_dim += sub_dim
        if if_embed_user:
            self.emb_user = nn.Embedding(num_users, sub_dim)
            total_dim += sub_dim

        self.proj = nn.Linear(total_dim, base_emb_size) if total_dim != base_emb_size else nn.Identity()
        self.norm = nn.LayerNorm(base_emb_size)
        self.pos_encoder = PositionalEncoding(base_emb_size, dropout=dropout)

    def forward(
        self,
        loc_seq: torch.Tensor,
        user_idx: torch.Tensor,
        time_slot: torch.Tensor,
        weekday: torch.Tensor,
        cat_seq: torch.Tensor,
        dur_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = [self.emb_loc(loc_seq)]
        if self.if_embed_time:
            parts.append(self.emb_time(time_slot))
            parts.append(self.emb_weekday(weekday))
        if self.if_embed_duration:
            if dur_seq is None:
                raise ValueError("dur_seq is required when if_embed_duration=True.")
            parts.append(self.emb_duration(dur_seq))
        if self.if_embed_cat:
            parts.append(self.emb_cat(cat_seq))
        if self.if_embed_user:
            u = self.emb_user(user_idx).unsqueeze(1).expand(-1, loc_seq.size(1), -1)
            parts.append(u)
        fused = self.proj(torch.cat(parts, dim=-1))
        fused = self.norm(fused) * math.sqrt(self.base_emb_size)
        return self.pos_encoder(fused)


class FullyConnectedHead(nn.Module):
    """Residual projection head with LayerNorm and dropout (mie-lab/location-prediction)."""

    def __init__(self, d_model: int, num_pois: int, fc_dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(fc_dropout)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, num_pois)

    def forward(self, x: torch.Tensor, select=None) -> torch.Tensor:
        h = self.norm(x + self.dropout(self.act(self.fc1(x))))
        return self.out(h if select is None else h[select])


class MHSAModel(nn.Module):
    """Context-aware Multi-Head Self-Attention network without global GCN overhead."""

    def __init__(
        self,
        num_pois: int,
        num_users: int,
        num_cats: int,
        *,
        base_emb_size: int = 32,
        nhead: int = 8,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 128,
        fc_dropout: float = 0.2,
        encoder_dropout: float = 0.1,
        if_embed_user: bool = True,
        if_embed_time: bool = True,
        if_embed_cat: bool = True,
        if_embed_duration: bool = False,
    ):
        super().__init__()
        if base_emb_size % nhead != 0:
            raise ValueError(f"base_emb_size ({base_emb_size}) must be divisible by nhead ({nhead}).")
        self.embedding = AllEmbedding(
            num_pois=num_pois,
            num_users=num_users,
            num_cats=num_cats,
            base_emb_size=base_emb_size,
            if_embed_user=if_embed_user,
            if_embed_time=if_embed_time,
            if_embed_cat=if_embed_cat,
            if_embed_duration=if_embed_duration,
            dropout=encoder_dropout,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=base_emb_size,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=encoder_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers, enable_nested_tensor=False
        )
        self.head = FullyConnectedHead(base_emb_size, num_pois, fc_dropout=fc_dropout)
        self._causal_masks = {}

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        key = (seq_len, device)
        mask = self._causal_masks.get(key)
        if mask is None:
            mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
            self._causal_masks[key] = mask
        return mask

    def forward(
        self,
        loc_seq: torch.Tensor,
        user_idx: torch.Tensor,
        time_slot: torch.Tensor,
        weekday: torch.Tensor,
        cat_seq: torch.Tensor,
        dur_seq: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        select=None,
    ) -> torch.Tensor:
        """Score every position, or only those picked by `select` (a boolean mask or an index tuple)."""
        x = self.embedding(loc_seq, user_idx, time_slot, weekday, cat_seq, dur_seq=dur_seq)
        causal_mask = self._causal_mask(loc_seq.size(1), loc_seq.device)
        encoded = self.encoder(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        return self.head(encoded, select)
