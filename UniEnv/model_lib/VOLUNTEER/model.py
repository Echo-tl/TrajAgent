"""Pure-PyTorch implementation of VOLUNTEER (KDD 2023) for Human Activity Trajectory Generation.

Reference:
    Qingyue Long, Huandong Wang, Tong Li, Lisi Huang, Kun Wang, Qiong Wu, Guangyu Li,
    Yanping Liang, Li Yu, Yong Li.
    "Practical Synthetic Human Trajectories Generation Based on Variational Point Processes."
    Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2023).
    Official repo: https://github.com/tsinghua-fib-lab/VOLUNTEER

Design notes:
    - Two-layer hierarchical VAE:
        (1) Upper-level User VAE infers latent user portrait z_u from user identity + training mobility profile.
        (2) Lower-level Trajectory VAE encodes check-in sequence (location, time slot, weekday, category,
            log inter-visit duration) with internal self-attention + Encoder GRU into trajectory latent z_traj.
    - Autoregressive Decoder GRU conditioned on [z_u, z_traj] jointly models next-location distribution,
      auxiliary POI category distribution (weighted by poi_weight), and Temporal Point Process (LogNormal
      inter-visit duration) for synthetic activity trajectory sampling and JSD evaluation.
    - Uses float32 throughout (avoiding upstream global DoubleTensor memory overhead).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class VOLUNTEERModel(nn.Module):
    """Two-layer Hierarchical Variational Point Process model for check-in trajectory generation."""

    def __init__(
        self,
        num_users: int,
        num_pois: int,
        num_cats: int,
        user_profile_dim: int = 8,
        *,
        loc_emb_size: int = 256,
        tim_emb_size: int = 256,
        usr_emb_size: int = 128,
        d_model: int = 64,
        encoder_rnn_hidden_size: int = 512,
        decoder_rnn_hidden_size: int = 512,
        latent_size: int = 512,
        dropout: float = 0.2,
        num_time_slots: int = 48,
        num_weekdays: int = 7,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_pois = num_pois
        self.num_cats = num_cats
        self.latent_size = latent_size
        self.decoder_hidden_size = decoder_rnn_hidden_size

        # Shared embeddings (index 0 = pad for loc & cat)
        self.loc_emb = nn.Embedding(num_pois + 1, loc_emb_size, padding_idx=0)
        self.slot_emb = nn.Embedding(num_time_slots, tim_emb_size)
        self.day_emb = nn.Embedding(num_weekdays, max(8, tim_emb_size // 4))
        self.cat_emb = nn.Embedding(num_cats + 1, max(16, loc_emb_size // 4), padding_idx=0)
        self.usr_emb = nn.Embedding(num_users, usr_emb_size)

        # Upper-level User VAE: q(z_u | u, profile)
        user_in_dim = usr_emb_size + user_profile_dim
        self.user_enc = nn.Sequential(
            nn.Linear(user_in_dim, latent_size),
            nn.LayerNorm(latent_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.user_mu = nn.Linear(latent_size, latent_size)
        self.user_logvar = nn.Linear(latent_size, latent_size)

        # Lower-level Trajectory Encoder: step fusion -> internal self-attention -> Encoder GRU -> q(z_traj | x, z_u)
        step_in_dim = loc_emb_size + tim_emb_size + max(8, tim_emb_size // 4) + max(16, loc_emb_size // 4) + 1
        self.step_proj = nn.Sequential(
            nn.Linear(step_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        nhead = 4 if d_model % 4 == 0 else (2 if d_model % 2 == 0 else 1)
        self.step_attn = nn.MultiheadAttention(d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(d_model)
        self.encoder_rnn = nn.GRU(d_model, encoder_rnn_hidden_size, batch_first=True)
        self.traj_enc_drop = nn.Dropout(dropout)
        self.traj_mu = nn.Linear(encoder_rnn_hidden_size + latent_size, latent_size)
        self.traj_logvar = nn.Linear(encoder_rnn_hidden_size + latent_size, latent_size)

        # Lower-level Trajectory Decoder GRU conditioned on [z_u, z_traj]
        self.dec_init = nn.Linear(latent_size * 2, decoder_rnn_hidden_size)
        self.dec_step_proj = nn.Linear(d_model + latent_size, d_model)
        self.decoder_rnn = nn.GRU(d_model, decoder_rnn_hidden_size, batch_first=True)
        self.dec_drop = nn.Dropout(dropout)

        # Output heads: next location, next POI category, and TPP log-interval (mu, log_sigma)
        self.loc_head = nn.Linear(decoder_rnn_hidden_size, num_pois + 1)
        self.cat_head = nn.Linear(decoder_rnn_hidden_size, num_cats + 1)
        self.tpp_head = nn.Linear(decoder_rnn_hidden_size, 2)

    @staticmethod
    def _reparameterize(mu: torch.Tensor, logvar: torch.Tensor, sample: bool = True) -> torch.Tensor:
        logvar = logvar.clamp(-6.0, 4.0)
        if not sample:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    @staticmethod
    def _kl_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        logvar = logvar.clamp(-6.0, 4.0)
        return -0.5 * torch.mean(torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1))

    def _embed_steps(
        self,
        locs: torch.Tensor,
        slots: torch.Tensor,
        weekdays: torch.Tensor,
        cats: torch.Tensor,
        log_deltas: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat(
            [
                self.loc_emb(locs),
                self.slot_emb(slots),
                self.day_emb(weekdays),
                self.cat_emb(cats),
                log_deltas.unsqueeze(-1),
            ],
            dim=-1,
        )
        return self.step_proj(x)

    def encode_user(self, user_idx: torch.Tensor, user_profile: torch.Tensor):
        u_in = torch.cat([self.usr_emb(user_idx), user_profile], dim=-1)
        h_u = self.user_enc(u_in)
        return self.user_mu(h_u), self.user_logvar(h_u).clamp(-6.0, 4.0)

    def forward(
        self,
        user_idx: torch.Tensor,
        user_profile: torch.Tensor,
        locs: torch.Tensor,
        slots: torch.Tensor,
        weekdays: torch.Tensor,
        cats: torch.Tensor,
        log_deltas: torch.Tensor,
        pad_mask: torch.Tensor,
        select: torch.Tensor = None,
    ):
        """
        With `select`, a (B, L-1) boolean mask, the heads score only those steps and return them flattened.

        Args:
            locs: (B, L) full session locations (1..num_pois, 0=pad)
            pad_mask: (B, L) bool True at pad positions
        Returns:
            loc_logits: (B, L-1, num_pois+1)
            cat_logits: (B, L-1, num_cats+1)
            tpp_mu: (B, L-1) predicted log1p(delta_min) mean
            tpp_logstd: (B, L-1) predicted log1p(delta_min) log-std
            kl_loss: scalar KL(z_u) + KL(z_traj)
        """
        mu_u, logvar_u = self.encode_user(user_idx, user_profile)
        z_u = self._reparameterize(mu_u, logvar_u, sample=self.training)

        step_feat = self._embed_steps(locs, slots, weekdays, cats, log_deltas)
        attn_out, _ = self.step_attn(step_feat, step_feat, step_feat, key_padding_mask=pad_mask, need_weights=False)
        enc_in = self.attn_norm(step_feat + attn_out)
        enc_out, _ = self.encoder_rnn(enc_in)
        valid_f = (~pad_mask).to(enc_out.dtype).unsqueeze(-1)
        pooled = (enc_out * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
        traj_ctx = self.traj_enc_drop(torch.cat([pooled, z_u], dim=-1))
        mu_t = self.traj_mu(traj_ctx)
        logvar_t = self.traj_logvar(traj_ctx).clamp(-6.0, 4.0)
        z_t = self._reparameterize(mu_t, logvar_t, sample=self.training)

        # Autoregressive decoding: condition on prefix [:, :-1] to reconstruct [:, 1:]
        dec_in_feat = step_feat[:, :-1, :]
        z_u_exp = z_u.unsqueeze(1).expand(-1, dec_in_feat.size(1), -1)
        dec_in = F.gelu(self.dec_step_proj(torch.cat([dec_in_feat, z_u_exp], dim=-1)))
        h0 = torch.tanh(self.dec_init(torch.cat([z_u, z_t], dim=-1))).unsqueeze(0)
        dec_out, _ = self.decoder_rnn(dec_in, h0)
        dec_out = self.dec_drop(dec_out)
        if select is not None:
            dec_out = dec_out[select]

        loc_logits = self.loc_head(dec_out)
        cat_logits = self.cat_head(dec_out)
        tpp_params = self.tpp_head(dec_out)
        tpp_mu = F.softplus(tpp_params[..., 0])
        tpp_logstd = tpp_params[..., 1].clamp(-2.5, 1.5)

        kl_loss = self._kl_normal(mu_u, logvar_u) + self._kl_normal(mu_t, logvar_t)
        return loc_logits, cat_logits, tpp_mu, tpp_logstd, kl_loss

    @torch.no_grad()
    def generate(
        self,
        user_idx: torch.Tensor,
        user_profile: torch.Tensor,
        start_locs: torch.Tensor,
        start_slots: torch.Tensor,
        start_weekdays: torch.Tensor,
        poi2cat: torch.Tensor,
        lengths: torch.Tensor,
        temperature: float = 1.0,
    ):
        """Sample synthetic daily trajectories from the learned User VAE + Trajectory VAE prior."""
        batch_size = user_idx.size(0)
        device = user_idx.device
        max_len = int(lengths.max().item())

        mu_u, logvar_u = self.encode_user(user_idx, user_profile)
        z_u = self._reparameterize(mu_u, logvar_u, sample=True)
        z_t = torch.randn((batch_size, self.latent_size), device=device)
        h = torch.tanh(self.dec_init(torch.cat([z_u, z_t], dim=-1))).unsqueeze(0)

        cur_loc = start_locs.clone()
        cur_slot = start_slots.clone()
        cur_day = start_weekdays.clone()
        cur_log_dt = torch.zeros(batch_size, dtype=torch.float32, device=device)

        gen_locs = [cur_loc]
        gen_slots = [cur_slot]
        gen_log_dts = [cur_log_dt]

        for _ in range(1, max_len):
            cur_cat = poi2cat[cur_loc]
            step_f = self._embed_steps(
                cur_loc.unsqueeze(1),
                cur_slot.unsqueeze(1),
                cur_day.unsqueeze(1),
                cur_cat.unsqueeze(1),
                cur_log_dt.unsqueeze(1),
            )
            dec_in = F.gelu(self.dec_step_proj(torch.cat([step_f, z_u.unsqueeze(1)], dim=-1)))
            dec_out, h = self.decoder_rnn(dec_in, h)
            dec_step = dec_out[:, 0, :]

            logits = self.loc_head(dec_step) / max(temperature, 1e-3)
            logits[:, 0] = -1e9
            probs = torch.softmax(logits, dim=-1)
            next_loc = torch.multinomial(probs, num_samples=1).squeeze(-1)

            tpp_params = self.tpp_head(dec_step)
            tpp_mu = F.softplus(tpp_params[:, 0])
            tpp_std = torch.exp(tpp_params[:, 1].clamp(-2.5, 1.0))
            next_log_dt = (tpp_mu + 0.5 * torch.randn_like(tpp_mu) * tpp_std).clamp(0.0, math.log1p(1440.0))

            dt_min = torch.expm1(next_log_dt)
            slot_advance = (dt_min / 30.0).long()
            next_slot = (cur_slot + slot_advance) % 48
            day_advance = (cur_slot + slot_advance) // 48
            next_day = (cur_day + day_advance) % 7

            gen_locs.append(next_loc)
            gen_slots.append(next_slot)
            gen_log_dts.append(next_log_dt)

            cur_loc = next_loc
            cur_slot = next_slot
            cur_day = next_day
            cur_log_dt = next_log_dt

        return (
            torch.stack(gen_locs, dim=1),
            torch.stack(gen_slots, dim=1),
            torch.stack(gen_log_dts, dim=1),
        )
