"""Pure-PyTorch implementation of MMTEC (IEEE TKDE 2023) for Multi-View Trajectory Representation Learning.

Reference:
    Yan Lin, Huaiyu Wan, Shengnan Guo, Jilin Hu, Christian S. Jensen, Youfang Lin.
    "Pre-training General Trajectory Embeddings with Maximum Multi-view Entropy Coding."
    IEEE Transactions on Knowledge and Data Engineering (TKDE), 2023 (arXiv:2207.14539).
    Official repo: https://github.com/Logan-Lin/MMTEC

Design notes:
    - Discrete View: Induced Attention (ISAB-style anchor queries) encoding discrete road segment prefixes
      with highway type, road static geometry, time-of-day slot, and weekday embeddings.
    - Continuous View: Pure-PyTorch Neural Controlled Differential Equation (Neural CDE) integrator over
      continuous 4D path increments [norm_lng, norm_lat, norm_tod, log1p_cum_km] without fragile external
      torchcde/torchdiffeq binary dependencies.
    - Alignment: EMA momentum teacher encoders (teacher_momentum) + Taylor-series Maximum Entropy Coding
      (MEC) loss parameterized by expansion order `n` and error-bound coefficient `eps`.
    - Downstream Evaluation: Online detached destination predictor (predicting target road segment Acc@1)
      ensuring pure self-supervised pretraining of the two-view encoders with leakage-free validation curves.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


class InducedAttentionEncoder(nn.Module):
    """Discrete road-sequence view encoder using learnable inducing anchor points (MMTEC discrete view)."""

    def __init__(
        self,
        num_links: int,
        num_highways: int,
        link_static_dim: int,
        *,
        d_model: int = 64,
        num_heads: int = 8,
        anchor_length: int = 8,
        hidden_size: int = 128,
        output_size: int = 64,
        num_days: int = 7,
        num_time_slots: int = 48,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        self.link_emb = nn.Embedding(num_links + 1, d_model, padding_idx=0)
        self.hw_emb = nn.Embedding(num_highways + 1, max(8, d_model // 4), padding_idx=0)
        self.slot_emb = nn.Embedding(num_time_slots, max(8, d_model // 4))
        self.day_emb = nn.Embedding(num_days, max(4, d_model // 8))
        in_dim = d_model + max(8, d_model // 4) * 2 + max(4, d_model // 8) + link_static_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.anchors = nn.Parameter(torch.randn(1, anchor_length, d_model) * 0.02)
        self.induced_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(
        self,
        prefix_links: torch.Tensor,
        hw_ids: torch.Tensor,
        link_static: torch.Tensor,
        prefix_slots: torch.Tensor,
        days: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = prefix_links.shape
        d_emb = self.day_emb(days).unsqueeze(1).expand(-1, seq_len, -1)
        x = torch.cat(
            [self.link_emb(prefix_links), self.hw_emb(hw_ids), self.slot_emb(prefix_slots), d_emb, link_static],
            dim=-1,
        )
        x = self.in_proj(x)
        q = self.anchors.expand(bsz, -1, -1)
        h, _ = self.induced_attn(q, x, x, key_padding_mask=pad_mask, need_weights=False)
        h = self.norm1(q + h)
        h = self.norm2(h + self.ffn(h))
        pooled = h.mean(dim=1)
        return self.out_proj(pooled)


class NeuralCDEEncoder(nn.Module):
    """Continuous trajectory view encoder via discrete-step Neural CDE integration."""

    def __init__(self, input_channels: int = 4, *, hidden_size: int = 128, output_size: int = 64):
        super().__init__()
        self.input_channels = input_channels
        self.hidden_size = hidden_size
        self.initial_net = nn.Sequential(
            nn.Linear(input_channels, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
        )
        # Vector field f_theta(h) -> (H, C) applied to continuous path increment dX_t
        self.field_net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size * input_channels),
            nn.Tanh(),
        )
        self.step_norm = nn.LayerNorm(hidden_size)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, cont_path: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cont_path: (B, L, C) continuous trajectory channels [norm_lng, norm_lat, norm_tod, log1p_cum_km]
            pad_mask: (B, L) bool True at padding positions
        """
        bsz, seq_len, channels = cont_path.shape
        h = self.initial_net(cont_path[:, 0, :])
        if seq_len > 1:
            dx = (cont_path[:, 1:, :] - cont_path[:, :-1, :]).clamp(-5.0, 5.0)
            valid = (~pad_mask[:, 1:]).to(h.dtype).unsqueeze(-1)
            # Vectorized chunked Euler/RK1 Neural CDE integration over prefix steps
            scale = 1.0 / max(1.0, float(seq_len - 1) ** 0.5)
            for t in range(seq_len - 1):
                field = self.field_net(h).view(bsz, self.hidden_size, channels)
                dh = torch.bmm(field, dx[:, t, :].unsqueeze(-1)).squeeze(-1) * scale
                h = self.step_norm(h + dh * valid[:, t, :])
        return self.out_proj(h)


def mec_loss(
    student_z: torch.Tensor,
    teacher_z: torch.Tensor,
    *,
    eps: float = 512.0,
    n: int = 5,
) -> torch.Tensor:
    """Maximum Entropy Coding (MEC) Taylor-series loss aligning student and teacher views.

    Operates in the smaller of (batch_size, output_size) space with spectral damping for numerical stability.
    """
    z = F.normalize(student_z, dim=-1)
    p = F.normalize(teacher_z.detach(), dim=-1)
    bsz, dim = z.shape
    c = dim / (max(float(bsz), 1.0) * max(float(eps), 1e-4))
    # Use Gram matrix in R^{d x d} (since d = output_size <= 256 is compact)
    corr = torch.matmul(z.T, p)  # (d, d)
    # Clamp operator norm of c * corr strictly below 0.95 so the alternating Taylor series always converges
    scaled = c * corr
    frob = torch.linalg.norm(scaled).clamp_min(1e-6)
    if frob.item() > 0.95:
        scaled = scaled * (0.95 / frob)

    power = scaled
    series = power
    sign = -1.0
    for k in range(2, max(1, int(n)) + 1):
        power = torch.matmul(power, scaled)
        series = series + (sign / float(k)) * power
        sign = -sign

    # Maximize tr(log(I + c Z^T P)) => minimize -tr(series) / d, plus alignment term -(z * p).sum(-1).mean()
    entropy_term = -torch.trace(series) / float(dim)
    align_term = 1.0 - (z * p).sum(dim=-1).mean()
    return align_term + 0.25 * entropy_term


class MMTECModel(nn.Module):
    """MMTEC dual-view trajectory representation encoder with EMA teachers and destination probe."""

    def __init__(
        self,
        num_links: int,
        num_highways: int,
        link_static_dim: int,
        *,
        d_model: int = 64,
        num_heads: int = 8,
        anchor_length: int = 8,
        hidden_size: int = 128,
        output_size: int = 64,
    ):
        super().__init__()
        self.num_links = num_links
        self.output_size = output_size

        self.discrete_encoder = InducedAttentionEncoder(
            num_links=num_links,
            num_highways=num_highways,
            link_static_dim=link_static_dim,
            d_model=d_model,
            num_heads=num_heads,
            anchor_length=anchor_length,
            hidden_size=hidden_size,
            output_size=output_size,
        )
        self.continuous_encoder = NeuralCDEEncoder(
            input_channels=4,
            hidden_size=hidden_size,
            output_size=output_size,
        )
        self.discrete_predictor = nn.Sequential(
            nn.Linear(output_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, output_size),
        )
        self.continuous_predictor = nn.Sequential(
            nn.Linear(output_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, output_size),
        )

        # Momentum teacher encoders (updated via EMA, no gradients)
        self.teacher_discrete = copy.deepcopy(self.discrete_encoder)
        self.teacher_continuous = copy.deepcopy(self.continuous_encoder)
        for param in self.teacher_discrete.parameters():
            param.requires_grad = False
        for param in self.teacher_continuous.parameters():
            param.requires_grad = False

        # Downstream destination predictor (operates on detached concatenated two-view embeddings)
        self.dest_head = nn.Sequential(
            nn.Linear(output_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, num_links + 1),
        )

    def pretrain_parameters(self):
        return [
            *self.discrete_encoder.parameters(),
            *self.continuous_encoder.parameters(),
            *self.discrete_predictor.parameters(),
            *self.continuous_predictor.parameters(),
        ]

    @torch.no_grad()
    def update_teachers(self, momentum: float) -> None:
        m = float(momentum)
        for s_p, t_p in zip(self.discrete_encoder.parameters(), self.teacher_discrete.parameters()):
            t_p.data.mul_(m).add_(s_p.data, alpha=1.0 - m)
        for s_p, t_p in zip(self.continuous_encoder.parameters(), self.teacher_continuous.parameters()):
            t_p.data.mul_(m).add_(s_p.data, alpha=1.0 - m)

    def encode_views(
        self,
        prefix_links: torch.Tensor,
        hw_ids: torch.Tensor,
        link_static: torch.Tensor,
        prefix_slots: torch.Tensor,
        days: torch.Tensor,
        cont_path: torch.Tensor,
        pad_mask: torch.Tensor,
    ):
        z_disc = self.discrete_encoder(prefix_links, hw_ids, link_static, prefix_slots, days, pad_mask)
        z_cont = self.continuous_encoder(cont_path, pad_mask)
        return z_disc, z_cont

    def pretrain_step(
        self,
        prefix_links: torch.Tensor,
        hw_ids: torch.Tensor,
        link_static: torch.Tensor,
        prefix_slots: torch.Tensor,
        days: torch.Tensor,
        cont_path: torch.Tensor,
        pad_mask: torch.Tensor,
        *,
        eps: float = 512.0,
        n: int = 5,
    ):
        z_disc, z_cont = self.encode_views(prefix_links, hw_ids, link_static, prefix_slots, days, cont_path, pad_mask)
        p_disc = self.discrete_predictor(z_disc)
        p_cont = self.continuous_predictor(z_cont)
        with torch.no_grad():
            t_disc = self.teacher_discrete(prefix_links, hw_ids, link_static, prefix_slots, days, pad_mask)
            t_cont = self.teacher_continuous(cont_path, pad_mask)
        loss_dc = mec_loss(p_disc, t_cont, eps=eps, n=n)
        loss_cd = mec_loss(p_cont, t_disc, eps=eps, n=n)
        loss = 0.5 * (loss_dc + loss_cd)
        fused_detached = torch.cat([z_disc.detach(), z_cont.detach()], dim=-1)
        return loss, fused_detached

    def predict_destination(
        self,
        prefix_links: torch.Tensor,
        hw_ids: torch.Tensor,
        link_static: torch.Tensor,
        prefix_slots: torch.Tensor,
        days: torch.Tensor,
        cont_path: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        z_disc, z_cont = self.encode_views(prefix_links, hw_ids, link_static, prefix_slots, days, cont_path, pad_mask)
        return self.dest_head(torch.cat([z_disc, z_cont], dim=-1))
