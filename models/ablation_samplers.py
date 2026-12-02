"""Alternative proposal-ranking samplers separated from the main DriftIR pipeline.

Provides the comparison baselines evaluated in Table 2 of the main paper and
Table 7 of the supplementary material:
  - ``attention_entropy``: Shannon entropy of the final decoder self-attention map.
  - ``lr_latent_consistency``: Cosine disagreement between predicted x0 and LR latents.
  - ``log_variance``: Mean predicted reverse-diffusion log-variance.
  - ``learned_predictor``: Auxiliary convolutional error predictor on LR latents.
"""

import math
from typing import Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mar import MAR, apply_rotary_emb, get_2d_sincos_pos_embed_torch
from models.trajectory_drift import parse_trajectory_window


class LRLatentConsistencyAccumulator:
    """Measure disagreement between predicted-clean tokens and LR latent tokens.

    Computes ``1 - cosine_similarity(pred_x0, lr_latent)`` averaged across steps
    in ``window_steps`` (Supplementary Eq. 13).
    """

    def __init__(
        self,
        target_features: torch.Tensor,
        window_steps: Optional[Sequence[int]] = None,
        eps: float = 1e-6,
    ):
        self.target_features = target_features
        self.window_steps = set(int(s) for s in window_steps) if window_steps else None
        self.eps = eps
        self.reset()

    def reset(self) -> None:
        self.score_accum = None
        self.cnt = 0

    def update(self, t: int, x_start: torch.Tensor, **kwargs) -> None:
        if self.window_steps is not None and t not in self.window_steps:
            return
        target = (
            self.target_features.reshape(x_start.shape)
            if x_start.shape != self.target_features.shape
            else self.target_features
        )
        if self.score_accum is None:
            self.score_accum = torch.zeros(
                x_start.shape[:-1], device=x_start.device, dtype=x_start.dtype
            )
        sim = F.cosine_similarity(x_start, target, dim=-1, eps=self.eps)
        self.score_accum += 1.0 - sim
        self.cnt += 1

    def finalize(self) -> torch.Tensor:
        if self.score_accum is None or self.cnt == 0:
            return torch.zeros(
                self.target_features.shape[:-1], device=self.target_features.device
            )
        return self.score_accum / max(self.cnt, 1)


class LogVarianceAccumulator:
    """Accumulate mean predicted log-variance over selected diffusion timesteps.

    Implements the learned-variance baseline in Supplementary Eq. 12.
    """

    def __init__(self, window_steps: Sequence[int], eps: float = 1e-8):
        self.window_steps: Set[int] = set(int(s) for s in window_steps)
        self.eps = eps
        self.reset()

    def reset(self) -> None:
        self.score_accum = None
        self.cnt = 0

    def update(
        self, t: int, log_variance: Optional[torch.Tensor] = None, **kwargs
    ) -> None:
        if log_variance is None or t not in self.window_steps:
            return
        mean_logvar = log_variance.mean(dim=1)
        if self.score_accum is None:
            self.score_accum = torch.zeros_like(mean_logvar)
        self.score_accum = self.score_accum + mean_logvar
        self.cnt += 1

    def finalize(self) -> torch.Tensor:
        if self.score_accum is None or self.cnt == 0:
            return torch.zeros(0)
        return self.score_accum / max(self.cnt, 1)


class LRErrorPredictor(nn.Module):
    """Auxiliary convolutional predictor estimating per-token error from LR latents."""

    def __init__(self, in_channels: int = 16, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 3, 1, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, 1, 1),
            nn.ReLU(),
        )

    def forward(self, lr_latent: torch.Tensor) -> torch.Tensor:
        return self.net(lr_latent)


def load_error_predictor(
    ckpt_path: str, in_channels: int = 16, device: Union[str, torch.device] = "cuda"
) -> LRErrorPredictor:
    """Load a trained auxiliary error predictor for ablation evaluation."""
    predictor = LRErrorPredictor(in_channels=in_channels)
    state = torch.load(ckpt_path, map_location="cpu")
    predictor.load_state_dict(state)
    predictor.eval()
    return predictor.to(device)


def _forward_decoder_with_entropy(
    model: MAR,
    x: torch.Tensor,
    mask: torch.Tensor,
    shape_hr: Tuple[int, int],
    shape_lr: Tuple[int, int],
    cond_tokens: Optional[torch.Tensor] = None,
    gate_multiplier: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ``model``'s decoder and compute final-block self-attention Shannon entropy."""
    x = model.decoder_embed(x)
    num_lr_tokens = shape_lr[0] * shape_lr[1]
    bsz = x.shape[0]
    embed_dim = x.shape[-1]
    num_heads = model.decoder_blocks[0].attn.num_heads
    head_dim = embed_dim // num_heads

    mask_with_buffer = torch.cat(
        [torch.zeros(bsz, num_lr_tokens, device=x.device), mask], dim=1
    )
    mask_tokens = model.mask_token.repeat(bsz, mask_with_buffer.shape[1], 1).to(x.dtype)
    x_after_pad = mask_tokens.clone()
    keep_indices = (1 - mask_with_buffer).nonzero(as_tuple=True)
    x_after_pad[keep_indices] = x.reshape(-1, embed_dim)
    x = x_after_pad

    if model.use_rope:
        freqs_cis_full = model.get_rope_freqs(shape_hr, shape_lr, x.device, head_dim)
        freqs_cis_full = freqs_cis_full.repeat(bsz, 1, 1)
    else:
        freqs_cis_full = None
        x = x + model.decoder_pos_embed_learned[:, : x.shape[1], :]

    freqs_cis_lr = freqs_cis_full[:, :num_lr_tokens] if freqs_cis_full is not None else None
    last_idx = len(model.decoder_blocks) - 1
    entropy = None

    for idx, block in enumerate(model.decoder_blocks):
        if idx < last_idx:
            x = block(
                x,
                freqs_cis=freqs_cis_full,
                cond_tokens=cond_tokens,
                gate_multiplier=gate_multiplier,
                cross_attn_freqs_q=freqs_cis_full,
                cross_attn_freqs_k=freqs_cis_lr,
            )
            continue

        # Explicit attention materialization for final-block Shannon entropy (Eqs. 10-11).
        h_norm = block.norm1(x)
        seq_len = h_norm.shape[1]
        qkv = (
            block.attn.qkv(h_norm)
            .reshape(bsz, seq_len, 3, block.attn.num_heads, embed_dim // block.attn.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        if freqs_cis_full is not None:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            q, k = apply_rotary_emb(q, k, freqs_cis_full)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)

        attn_logits = (q.float() @ k.float().transpose(-2, -1)) * block.attn.scale
        attn_probs = attn_logits.softmax(dim=-1)
        entropy = -(attn_probs * torch.log(attn_probs + 1e-10)).sum(dim=-1).mean(dim=1)

        attn_out = (attn_probs.to(q.dtype) @ v).transpose(1, 2).reshape(bsz, seq_len, embed_dim)
        attn_out = block.attn.proj_drop(block.attn.proj(attn_out))
        x = x + block.drop_path(attn_out)
        x = x + block.drop_path(block.mlp(block.norm2(x)))
        if block.cross_attn is not None and cond_tokens is not None:
            gm = (
                gate_multiplier
                if torch.is_tensor(gate_multiplier)
                else x.new_tensor(gate_multiplier)
            )
            cross_out = block.cross_attn(
                block.norm_cross(x),
                cond_tokens=cond_tokens,
                freqs_cis_q=freqs_cis_full,
                freqs_cis_k=freqs_cis_lr,
            )
            x = x + block.drop_path(cross_out) * gm * block.lr_inject_gate

    x = model.decoder_norm(x)[:, num_lr_tokens:]
    entropy_hr = entropy[:, num_lr_tokens:]
    pos_embed = get_2d_sincos_pos_embed_torch(
        model.decoder_embed.out_features,
        shape_hr,
        shape_lr,
        x.device,
        base_size=model.seq_h,
    )
    pos_embed_hr = pos_embed[:, num_lr_tokens:, :].expand(bsz, -1, -1)
    return x, pos_embed_hr, entropy_hr


def _run_transformer(
    model: MAR,
    tokens_in: torch.Tensor,
    mask_in: torch.Tensor,
    lr_tokens_cond: torch.Tensor,
    lr_tokens_uncond: Optional[torch.Tensor],
    cond_enc_cond: Optional[torch.Tensor],
    cond_enc_uncond: Optional[torch.Tensor],
    cond_dec_cond: Optional[torch.Tensor],
    cond_dec_uncond: Optional[torch.Tensor],
    shape_hr: Tuple[int, int],
    shape_lr: Tuple[int, int],
    gate_mul: float,
    use_cfg: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Run ``model`` encoder-decoder forward pass with optional CFG batching."""
    if not use_cfg:
        x = model.forward_mae_encoder(
            tokens_in, mask_in, lr_tokens_cond, shape_hr, shape_lr,
            cond_tokens=cond_enc_cond, gate_multiplier=gate_mul,
        )
        z, pos_embed = model.forward_mae_decoder(
            x, mask_in, shape_hr, shape_lr,
            cond_tokens=cond_dec_cond, gate_multiplier=gate_mul,
        )
        return z, pos_embed, None

    tokens_cat = torch.cat([tokens_in, tokens_in], dim=0)
    mask_cat = torch.cat([mask_in, mask_in], dim=0)
    lr_tokens_cat = torch.cat([lr_tokens_uncond, lr_tokens_cond], dim=0)
    cond_enc_cat = torch.cat([cond_enc_uncond, cond_enc_cond], dim=0) if cond_enc_cond is not None else None
    cond_dec_cat = torch.cat([cond_dec_uncond, cond_dec_cond], dim=0) if cond_dec_cond is not None else None
    gate_mul_cat = (
        torch.cat([gate_mul, gate_mul], dim=0)
        if torch.is_tensor(gate_mul) and gate_mul.shape[0] == tokens_in.shape[0] else gate_mul
    )
    x = model.forward_mae_encoder(
        tokens_cat, mask_cat, lr_tokens_cat, shape_hr, shape_lr,
        cond_tokens=cond_enc_cat, gate_multiplier=gate_mul_cat,
    )
    z_cat, pos_embed_cat = model.forward_mae_decoder(
        x, mask_cat, shape_hr, shape_lr,
        cond_tokens=cond_dec_cat, gate_multiplier=gate_mul_cat,
    )
    z_uncond, z_cond = z_cat.chunk(2, dim=0)
    _, pos_cond = pos_embed_cat.chunk(2, dim=0)
    return z_cond, pos_cond, z_uncond


def sample_tokens_ablation(
    model: MAR,
    bsz: int,
    x_lr: torch.Tensor,
    method: str = "attention_entropy",
    temperature: float = 0.95,
    cfg_scale: float = 1.0,
    threshold_start: float = 0.5,
    threshold_end: float = 2.0,
    ramp_rounds: float = 5.0,
    min_commit_fraction: float = 0.05,
    min_commit_scope: str = "per_image",
    window: str = "20:10",
    error_predictor: Optional[LRErrorPredictor] = None,
    gate_multiplier: float = 1.0,
) -> Tuple[torch.Tensor, dict]:
    """Run commit-remask sampling using an alternative ablation ranking policy.

    Args:
        model: Trained ``MAR`` instance.
        bsz: Batch size.
        x_lr: Scaled LR latent tensor ``[B, C, H, W]``.
        method: One of ``"attention_entropy"``, ``"lr_latent_consistency"``,
            ``"log_variance"``, or ``"learned_predictor"``.
    """
    if method not in {
        "attention_entropy",
        "lr_latent_consistency",
        "log_variance",
        "learned_predictor",
    }:
        raise ValueError(f"Unsupported ablation method: {method}")
    if method == "learned_predictor" and error_predictor is None:
        raise ValueError("error_predictor must be provided for learned_predictor mode")

    use_cfg = cfg_scale is not None and cfg_scale > 1.0
    shape_lr = (model.seq_h, model.seq_w)
    shape_hr = (model.seq_h, model.seq_w)
    num_hr_tokens = model.seq_len

    lr_tokens = model.patchify(x_lr)
    cond_enc, cond_dec = model._build_lr_cond_tokens(x_lr, lr_tokens)
    lr_tokens_uncond = cond_enc_uncond = cond_dec_uncond = None
    if use_cfg:
        x_lr_uncond, lr_tokens_uncond = model._build_null_condition(x_lr, lr_tokens)
        cond_enc_uncond, cond_dec_uncond = model._build_lr_cond_tokens(
            x_lr_uncond, lr_tokens_uncond
        )

    device = x_lr.device
    mask = torch.ones(bsz, num_hr_tokens, device=device)
    tokens = torch.zeros(bsz, num_hr_tokens, model.token_embed_dim, device=device)

    window_steps = parse_trajectory_window(window, model.diffloss.gen_diffusion.num_timesteps)
    if not window_steps:
        window_steps = list(range(model.diffloss.gen_diffusion.num_timesteps))

    unfinished_batch_mask = torch.ones(bsz, dtype=torch.bool, device=device)
    steps_per_image = torch.zeros(bsz, dtype=torch.long, device=device)
    round_stats = []
    round_idx = 0

    while unfinished_batch_mask.any():
        active_indices = torch.nonzero(unfinished_batch_mask).squeeze(1)
        curr_bsz_active = active_indices.shape[0]

        tokens_active = tokens[active_indices]
        mask_active = mask[active_indices]
        lr_tokens_active = lr_tokens[active_indices]
        cond_enc_active = cond_enc[active_indices] if cond_enc is not None else None
        cond_dec_active = cond_dec[active_indices] if cond_dec is not None else None
        lr_uncond_active = lr_tokens_uncond[active_indices] if use_cfg else None
        cond_enc_uncond_active = (
            cond_enc_uncond[active_indices] if cond_enc_uncond is not None else None
        )
        cond_dec_uncond_active = (
            cond_dec_uncond[active_indices] if cond_dec_uncond is not None else None
        )

        z_list, pos_list, z_uncond_list, ent_list = [], [], [], []
        for i in range(curr_bsz_active):
            if method == "attention_entropy":
                if use_cfg:
                    t_cat = torch.cat([tokens_active[i : i + 1], tokens_active[i : i + 1]], dim=0)
                    m_cat = torch.cat([mask_active[i : i + 1], mask_active[i : i + 1]], dim=0)
                    lr_cat = torch.cat([lr_uncond_active[i : i + 1], lr_tokens_active[i : i + 1]], dim=0)
                    ce_cat = torch.cat([cond_enc_uncond_active[i : i + 1], cond_enc_active[i : i + 1]], dim=0) if cond_enc_active is not None else None
                    cd_cat = torch.cat([cond_dec_uncond_active[i : i + 1], cond_dec_active[i : i + 1]], dim=0) if cond_dec_active is not None else None
                    x_enc = model.forward_mae_encoder(t_cat, m_cat, lr_cat, shape_hr, shape_lr, cond_tokens=ce_cat, gate_multiplier=gate_multiplier)
                    z_cat, pos_cat, ent_cat = _forward_decoder_with_entropy(model, x_enc, m_cat, shape_hr, shape_lr, cond_tokens=cd_cat, gate_multiplier=gate_multiplier)
                    z_uncond_i, z_i = z_cat.chunk(2, dim=0)
                    pos_i = pos_cat.chunk(2, dim=0)[1]
                    ent_i = ent_cat.chunk(2, dim=0)[1]
                else:
                    x_enc = model.forward_mae_encoder(tokens_active[i : i + 1], mask_active[i : i + 1], lr_tokens_active[i : i + 1], shape_hr, shape_lr, cond_tokens=cond_enc_active[i : i + 1] if cond_enc_active is not None else None, gate_multiplier=gate_multiplier)
                    z_i, pos_i, ent_i = _forward_decoder_with_entropy(model, x_enc, mask_active[i : i + 1], shape_hr, shape_lr, cond_tokens=cond_dec_active[i : i + 1] if cond_dec_active is not None else None, gate_multiplier=gate_multiplier)
                    z_uncond_i = None
                ent_list.append(ent_i)
            else:
                z_i, pos_i, z_uncond_i = _run_transformer(
                    model,
                    tokens_active[i : i + 1],
                    mask_active[i : i + 1],
                    lr_tokens_active[i : i + 1],
                    lr_uncond_active[i : i + 1] if use_cfg else None,
                    cond_enc_active[i : i + 1] if cond_enc_active is not None else None,
                    cond_enc_uncond_active[i : i + 1] if cond_enc_uncond_active is not None else None,
                    cond_dec_active[i : i + 1] if cond_dec_active is not None else None,
                    cond_dec_uncond_active[i : i + 1] if cond_dec_uncond_active is not None else None,
                    shape_hr,
                    shape_lr,
                    gate_multiplier,
                    use_cfg,
                )
            z_list.append(z_i)
            pos_list.append(pos_i)
            if use_cfg:
                z_uncond_list.append(z_uncond_i)

        z_active = torch.cat(z_list, dim=0)
        pos_active = torch.cat(pos_list, dim=0)
        z_uncond_active = torch.cat(z_uncond_list, dim=0) if use_cfg else None
        entropy_active = torch.cat(ent_list, dim=0) if method == "attention_entropy" else None

        indices_to_pred = mask_active.bool().nonzero(as_tuple=True)
        if indices_to_pred[0].numel() == 0:
            unfinished_batch_mask[active_indices] = False
            continue

        z_cond = z_active[indices_to_pred] + pos_active[indices_to_pred]
        z_cond_uncond = (
            z_uncond_active[indices_to_pred] + pos_active[indices_to_pred]
            if use_cfg
            else None
        )

        if method == "learned_predictor":
            sampled_tokens = model.diffloss.sample(
                z_cond, temperature, cfg_scale=cfg_scale, z_uncond=z_cond_uncond
            )
            lr_map = model.unpatchify(lr_tokens_active, shape=shape_lr)
            with torch.no_grad():
                pred_error_map = error_predictor(lr_map)
            scores = pred_error_map.flatten(2).squeeze(1)[indices_to_pred]
        elif method == "attention_entropy":
            sampled_tokens = model.diffloss.sample(
                z_cond, temperature, cfg_scale=cfg_scale, z_uncond=z_cond_uncond
            )
            scores = entropy_active[indices_to_pred]
        else:
            if method == "lr_latent_consistency":
                acc = LRLatentConsistencyAccumulator(
                    target_features=lr_tokens_active[indices_to_pred],
                    window_steps=window_steps,
                )
            else:
                acc = LogVarianceAccumulator(window_steps=window_steps)
            sampled_tokens, scores = model.diffloss.sample(
                z=z_cond,
                temperature=temperature,
                trajectory_accumulator=acc,
                return_trajectory_score=True,
                cfg_scale=cfg_scale,
                z_uncond=z_cond_uncond,
            )

        if scores is None or scores.numel() == 0:
            scores = torch.zeros(z_cond.shape[0], device=z_cond.device)

        scores_flat = scores.reshape(-1)
        progress_ratio = min(round_idx / ramp_rounds, 1.0)
        current_threshold = threshold_start + (threshold_end - threshold_start) * progress_ratio
        pass_mask_flat = scores_flat < current_threshold

        if min_commit_scope == "global":
            safety_min = min(
                scores_flat.shape[0],
                max(1, math.ceil(curr_bsz_active * model.seq_len * min_commit_fraction)),
            )
            if pass_mask_flat.sum().item() < safety_min:
                topk = torch.topk(scores_flat, k=safety_min, largest=False)
                pass_mask_flat[topk.indices] = True
        else:
            for local_image in range(curr_bsz_active):
                local_positions = torch.nonzero(
                    indices_to_pred[0] == local_image, as_tuple=False
                ).flatten()
                safety_min = min(
                    local_positions.numel(),
                    max(1, math.ceil(model.seq_len * min_commit_fraction)),
                )
                if pass_mask_flat[local_positions].sum().item() < safety_min:
                    topk = torch.topk(scores_flat[local_positions], k=safety_min, largest=False)
                    pass_mask_flat[local_positions[topk.indices]] = True

        fail_mask_flat = ~pass_mask_flat
        round_stats.append(
            {
                "round": round_idx,
                "active_counts": mask_active.sum(dim=-1).detach().to(torch.int64).cpu().tolist(),
                "accepted_counts": [
                    int(pass_mask_flat[indices_to_pred[0] == li].sum().item())
                    for li in range(curr_bsz_active)
                ],
            }
        )

        pass_indices = (indices_to_pred[0][pass_mask_flat], indices_to_pred[1][pass_mask_flat])
        fail_indices = (indices_to_pred[0][fail_mask_flat], indices_to_pred[1][fail_mask_flat])
        cur_tokens_active = tokens_active.clone()
        cur_tokens_active[pass_indices] = sampled_tokens[pass_mask_flat]
        if fail_mask_flat.any():
            cur_tokens_active[fail_indices] = 0

        mask_active[pass_indices] = 0
        tokens[active_indices] = cur_tokens_active
        mask[active_indices] = mask_active

        completed_local = mask_active.sum(dim=-1) == 0
        if completed_local.any():
            completed_global = active_indices[completed_local]
            steps_per_image[completed_global] = round_idx + 1
            unfinished_batch_mask[completed_global] = False

        round_idx += 1

    steps_per_image[steps_per_image == 0] = round_idx
    return model.unpatchify(tokens, shape=shape_hr), {
        "steps_per_image": steps_per_image,
        "rounds_batch_max": round_idx,
        "round_stats": round_stats,
    }
