"""Lightweight Decoder-only MobilityGPT (arXiv 2024 / IEEE T-ITS) with Road Connectivity Matrix (RCM) guidance.

Reference:
    Ammar Haydari, Dongjie Chen, Zhengfeng Lai, Michael Zhang, Chen-Nee Chuah.
    "MobilityGPT: Enhanced Human Mobility Modeling with a GPT model."
    arXiv:2402.03264 (2024) / IEEE Transactions on Intelligent Transportation Systems (T-ITS).
    Official repo: https://github.com/ammarhydr/MobilityGPT

Design notes:
    - Faithful compact GPT decoder architecture (default n_embd=64, n_head=4, n_layer=6).
    - Uses Road Connectivity Matrix (RCM) sparse outgoing-neighbor bias during autoregressive
      next-segment generation for high topological validity and low-variance AdamW + CE training.
"""
import torch
import torch.nn as nn


class MobilityGPTModel(nn.Module):
    """Compact causal Transformer decoder with sparse Road Connectivity Matrix (RCM) prior."""

    def __init__(
        self,
        num_links: int,
        *,
        n_embd: int = 64,
        n_head: int = 4,
        n_layer: int = 6,
        dropout: float = 0.1,
        rcm_bias: float = 2.0,
        max_len: int = 320,
        num_days: int = 7,
        num_time_slots: int = 48,
    ):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head}).")
        self.num_links = num_links
        self.vocab_size = num_links + 1  # 0 = pad, 1..num_links = road segments
        self.rcm_bias = rcm_bias
        self.max_len = max_len

        self.tok_emb = nn.Embedding(self.vocab_size, n_embd, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, n_embd)
        self.day_emb = nn.Embedding(num_days, n_embd)
        self.slot_emb = nn.Embedding(num_time_slots, n_embd)
        self.drop = nn.Dropout(dropout)

        block = nn.TransformerEncoderLayer(
            d_model=n_embd,
            nhead=n_head,
            dim_feedforward=n_embd * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(block, num_layers=n_layer, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, self.vocab_size, bias=False)
        # Weight tying + GPT-2 small-std init keeps initial logits bounded so RCM priors take effect cleanly
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[0].zero_()
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        self.lm_head.weight = self.tok_emb.weight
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
        in_links: torch.Tensor,
        day_of_week: torch.Tensor,
        time_slot: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        rcm_neighbors: torch.Tensor | None = None,
        rcm_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            in_links: (B, L) road segment token IDs (1..num_links, 0 for pad)
            day_of_week: (B,) departure day [0..6]
            time_slot: (B,) departure half-hour slot [0..47]
            pad_mask: (B, L) bool True at padding positions
            rcm_neighbors: optional (B, L, K) outgoing connected road segment IDs from RCM
            rcm_mask: optional (B, L, K) bool True for valid connected neighbors
        Returns:
            logits: (B, L, vocab_size)
        """
        bs, seq_len = in_links.shape
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds MobilityGPT max_len {self.max_len}.")
        positions = torch.arange(seq_len, device=in_links.device).unsqueeze(0)
        ctx = (self.day_emb(day_of_week) + self.slot_emb(time_slot)).unsqueeze(1)
        x = self.drop(self.tok_emb(in_links) + self.pos_emb(positions) + ctx)
        causal_mask = self._causal_mask(seq_len, in_links.device)
        h = self.ln_f(self.blocks(x, mask=causal_mask, src_key_padding_mask=pad_mask))
        logits = self.lm_head(h)

        if self.rcm_bias > 0.0 and rcm_neighbors is not None and rcm_mask is not None:
            prior = torch.zeros_like(logits)
            bonus = rcm_mask.to(logits.dtype) * self.rcm_bias
            prior.scatter_add_(2, rcm_neighbors, bonus)
            logits = logits + prior

        return logits
