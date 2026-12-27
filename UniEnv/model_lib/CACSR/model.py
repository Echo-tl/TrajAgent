"""Pure-PyTorch implementation of CACSR (AAAI 2023) for Check-in Sequence Contrastive Representation.

Reference:
    Letian Gong, Youfang Lin, Shengnan Guo, Yan Lin, Tianyi Wang, Erwen Zheng, Zeyu Zhou, Huaiyu Wan.
    "Contrastive Pre-training with Adversarial Perturbations for Check-in Sequence Representation Learning."
    Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2023).
    Official repo: https://github.com/LetianGong/CACSR

Design notes:
    - Encodes check-in history prefixes (location, time slot, weekday, inter-visit time & distance)
      with a multi-layer Bi-LSTM + context-aware temporal attention pooling.
    - Built-in latent-space perturbation (Gaussian noise + optional gradient-based adversarial perturbation
      controlled by adv_eps) constructs positive/hard-negative views for InfoNCE contrastive learning
      with temperature tau and weight self_weight.
    - Downstream Location Prediction (CACSR-LP) fuses trajectory representation with user preference
      embedding to predict the next POI (Acc@5 primary metric).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CACSRModel(nn.Module):
    """Context-Aware Contrastive Bi-LSTM Check-in Sequence Representation model."""

    def __init__(
        self,
        num_users: int,
        num_pois: int,
        *,
        loc_emb_size: int = 256,
        tim_emb_size: int = 256,
        user_emb_size: int = 256,
        num_layers: int = 3,
        hidden_size: int = 256,
        dropout_rate: float = 0.5,
        num_time_slots: int = 48,
        num_weekdays: int = 7,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_pois = num_pois
        self.vocab_size = num_pois + 2  # 0=pad, 1=mask, 2..num_pois+1=real POIs
        self.hidden_size = hidden_size

        self.loc_emb = nn.Embedding(self.vocab_size, loc_emb_size, padding_idx=0)
        self.slot_emb = nn.Embedding(num_time_slots, tim_emb_size)
        self.day_emb = nn.Embedding(num_weekdays, max(16, tim_emb_size // 4))
        self.user_emb = nn.Embedding(num_users, user_emb_size)
        self.cont_proj = nn.Linear(2, max(16, tim_emb_size // 4))

        step_in_dim = loc_emb_size + tim_emb_size + max(16, tim_emb_size // 4) * 2
        self.in_drop = nn.Dropout(dropout_rate)
        self.encoder = nn.LSTM(
            input_size=step_in_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if num_layers > 1 else 0.0,
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )
        self.attn_score = nn.Linear(hidden_size, 1)
        self.out_drop = nn.Dropout(dropout_rate)

        # Contrastive projection head for InfoNCE representation alignment
        self.contrastive_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        # Downstream next-POI classification head (CACSR-LP)
        self.classifier = nn.Linear(hidden_size + user_emb_size, num_pois)

    def embed_sequence(
        self,
        locs: torch.Tensor,
        slots: torch.Tensor,
        weekdays: torch.Tensor,
        log_dts: torch.Tensor,
        log_dists: torch.Tensor,
    ) -> torch.Tensor:
        cont = self.cont_proj(torch.stack([log_dts, log_dists], dim=-1))
        return torch.cat(
            [self.loc_emb(locs), self.slot_emb(slots), self.day_emb(weekdays), cont],
            dim=-1,
        )

    def encode_embedded(self, emb_seq: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """Encode embedded prefix sequences via Bi-LSTM + context attention pooling."""
        h, _ = self.encoder(self.in_drop(emb_seq))
        h = self.out_proj(h)
        scores = self.attn_score(h).squeeze(-1).masked_fill(pad_mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)
        return pooled

    def predict_from_repr(self, traj_repr: torch.Tensor, user_idx: torch.Tensor) -> torch.Tensor:
        u = self.user_emb(user_idx)
        return self.classifier(self.out_drop(torch.cat([traj_repr, u], dim=-1)))

    def forward(
        self,
        user_idx: torch.Tensor,
        locs: torch.Tensor,
        slots: torch.Tensor,
        weekdays: torch.Tensor,
        log_dts: torch.Tensor,
        log_dists: torch.Tensor,
        pad_mask: torch.Tensor,
    ):
        emb_seq = self.embed_sequence(locs, slots, weekdays, log_dts, log_dists)
        traj_repr = self.encode_embedded(emb_seq, pad_mask)
        logits = self.predict_from_repr(traj_repr, user_idx)
        return logits, traj_repr, emb_seq

    def contrastive_loss(
        self,
        repr_clean: torch.Tensor,
        repr_pos: torch.Tensor,
        repr_adv: torch.Tensor | None = None,
        *,
        tau: float = 4.0,
    ) -> torch.Tensor:
        """Context-aware InfoNCE contrastive loss between clean, positive, and adversarial views."""
        z1 = F.normalize(self.contrastive_proj(repr_clean), dim=-1)
        z2 = F.normalize(self.contrastive_proj(repr_pos), dim=-1)
        temp = max(float(tau), 0.05)
        batch_size = z1.size(0)
        if batch_size < 2:
            return (1.0 - (z1 * z2).sum(dim=-1)).mean()
        logits = torch.matmul(z1, z2.T) / temp
        if repr_adv is not None:
            z_adv = F.normalize(self.contrastive_proj(repr_adv), dim=-1)
            # Align with positive view while pushing away from adversarially perturbed hard negatives
            adv_sim = (z1 * z_adv).sum(dim=-1, keepdim=True) / temp
            logits = torch.cat([logits, adv_sim], dim=1)
        labels = torch.arange(batch_size, device=z1.device)
        return F.cross_entropy(logits, labels)
