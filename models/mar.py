"""DriftIR backbone: continuous masked autoregression with trajectory-drift dynamic inference."""

from functools import partial
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import scipy.stats as stats
from timm.models.vision_transformer import Mlp, DropPath
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
from tqdm import tqdm

from models.diffloss import DiffLoss
from models.trajectory_drift import (
    DEFAULT_TRAJECTORY_STATS_PATH,
    TrajectoryDriftAccumulator,
    load_calibration_scales,
    parse_trajectory_window,
)
from util.misc import is_main_process


# Rotary position embedding helpers.

def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    """Reshape complex rotary frequencies for broadcasting over attention heads."""
    ndim = x.ndim
    assert 0 <= 1 < ndim
    if freqs_cis.ndim < 3:
        # Inputs use [B, L, H, D]; frequencies broadcast over batch and heads.
        shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    else:
        shape = [d if i == 1 or i == ndim - 1 or i == 0 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    """Apply axial 2D rotary position embeddings with complex multiplication."""
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def precompute_freqs_cis_2d(dim: int, coords_h, coords_w, theta: float = 10000.0):
    """Precompute 2D rotary frequencies for explicit height and width coordinates."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim)).to(coords_h.device)
    freqs_h = torch.outer(coords_h, freqs)
    freqs_w = torch.outer(coords_w, freqs)
    freqs_cis_h = torch.polar(torch.ones_like(freqs_h), freqs_h)
    freqs_cis_w = torch.polar(torch.ones_like(freqs_w), freqs_w)
    return torch.cat([freqs_cis_h, freqs_cis_w], dim=1)


# Sinusoidal 2D positional embeddings (used by the diffusion token head).

def get_1d_sincos_pos_embed_from_grid_torch(embed_dim, pos):
    """Generate 1D sinusoidal embeddings for a flattened coordinate vector."""
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.float, device=pos.device)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega
    pos = pos.reshape(-1)
    out = torch.einsum('m,d->md', pos, omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def get_2d_sincos_pos_embed_from_grid_torch(embed_dim, grid):
    """Generate 2D sinusoidal embeddings from a [2, H, W] coordinate grid."""
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid_torch(embed_dim // 2, grid[0].flatten())
    emb_w = get_1d_sincos_pos_embed_from_grid_torch(embed_dim // 2, grid[1].flatten())
    return torch.cat([emb_h, emb_w], dim=1)


def get_2d_sincos_pos_embed_torch(embed_dim, grid_size_hr, grid_size_lr, device, base_size=16):
    """Generate normalized 2D absolute position embeddings for concatenated LR and HR grids."""
    h_hr, w_hr = grid_size_hr
    h_lr, w_lr = grid_size_lr

    grid_h = (torch.arange(h_hr, dtype=torch.float, device=device) + 0.5) / h_hr * base_size
    grid_w = (torch.arange(w_hr, dtype=torch.float, device=device) + 0.5) / w_hr * base_size
    grid_x, grid_y = torch.meshgrid(grid_w, grid_h, indexing='xy')
    grid_hr = torch.stack([grid_y, grid_x], dim=0)

    grid_l_h = (torch.arange(h_lr, dtype=torch.float, device=device) + 0.5) / h_lr * base_size
    grid_l_w = (torch.arange(w_lr, dtype=torch.float, device=device) + 0.5) / w_lr * base_size
    grid_lx, grid_ly = torch.meshgrid(grid_l_w, grid_l_h, indexing='xy')
    grid_lr = torch.stack([grid_ly, grid_lx], dim=0)

    pos_embed_hr = get_2d_sincos_pos_embed_from_grid_torch(embed_dim, grid_hr)
    pos_embed_lr = get_2d_sincos_pos_embed_from_grid_torch(embed_dim, grid_lr)
    # LR tokens precede HR tokens throughout the Transformer sequence.
    return torch.cat([pos_embed_lr, pos_embed_hr], dim=0).unsqueeze(0)


def mask_by_order(mask_len, order, bsz, seq_len):
    """Build a boolean mask keeping the first mask_len tokens in order masked."""
    device = order.device
    masking = torch.zeros(bsz, seq_len, device=device)
    src = torch.ones(bsz, seq_len, device=device)
    return torch.scatter(masking, dim=-1, index=order[:, :mask_len.long()], src=src).bool()


# Transformer blocks with 2D-RoPE and spatially aligned LQ cross-attention.

class RoPEAttention(nn.Module):
    """Multi-head self-attention with optional axial 2D rotary embeddings."""

    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, freqs_cis=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if freqs_cis is not None:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            q, k = apply_rotary_emb(q, k, freqs_cis)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)

        dropout_p = self.attn_drop.p if self.training else 0.0
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dropout_p, scale=self.scale)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return self.proj_drop(x)


class CrossAttention(nn.Module):
    """Spatially aligned cross-attention from target tokens to LQ condition tokens."""

    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def project_kv(self, cond_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = cond_tokens.shape
        kv = self.kv(cond_tokens).reshape(bsz, seq_len, 2, self.num_heads, dim // self.num_heads)
        k, v = kv.permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, x: torch.Tensor, cond_tokens: Optional[torch.Tensor] = None,
                freqs_cis_q: Optional[torch.Tensor] = None,
                freqs_cis_k: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q(x).reshape(bsz, seq_len, self.num_heads, dim // self.num_heads).transpose(1, 2)

        if cond_tokens is None:
            raise ValueError("cond_tokens must be provided for cross attention.")
        k, v = self.project_kv(cond_tokens)

        if freqs_cis_q is not None:
            q = q.transpose(1, 2)
            q, _ = apply_rotary_emb(q, q, freqs_cis_q)
            q = q.transpose(1, 2)

        if freqs_cis_k is not None:
            k = k.transpose(1, 2)
            k, _ = apply_rotary_emb(k, k, freqs_cis_k)
            k = k.transpose(1, 2)

        dropout_p = self.attn_drop.p if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dropout_p, scale=self.scale)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, dim)
        attn_out = self.proj(attn_out)
        return self.proj_drop(attn_out)


class RoPEBlock(nn.Module):
    """Transformer block with self-attention, MLP, and gated LQ cross-attention."""

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, use_lr_inject=False):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = RoPEAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

        self.enable_lr_inject = use_lr_inject
        if use_lr_inject:
            self.cross_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
            self.norm_cross = norm_layer(dim)
            # Zero-initialized residual gate allows gradual LQ conditioning integration.
            self.lr_inject_gate = nn.Parameter(torch.zeros(1))
        else:
            self.cross_attn = None
            self.norm_cross = None
            self.lr_inject_gate = None

    def forward(self, x, freqs_cis=None, cond_tokens=None, gate_multiplier=1.0,
                cross_attn_freqs_q=None, cross_attn_freqs_k=None):
        x = x + self.drop_path(self.attn(self.norm1(x), freqs_cis=freqs_cis))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        if self.cross_attn is not None and cond_tokens is not None:
            if not torch.is_tensor(gate_multiplier):
                gate_multiplier = x.new_tensor(gate_multiplier)
            cross_out = self.cross_attn(
                self.norm_cross(x), cond_tokens=cond_tokens,
                freqs_cis_q=cross_attn_freqs_q, freqs_cis_k=cross_attn_freqs_k,
            )
            x = x + self.drop_path(cross_out) * gate_multiplier * self.lr_inject_gate
        return x


class MAR(nn.Module):
    """Continuous masked-autoregressive model for DriftIR image restoration.

    Defaults to trajectory-drift-guided dynamic commit-remask inference (Algorithm 1),
    and supports fixed cosine-schedule static inference when use_dynamic_inference=False.
    """

    def __init__(self, img_size=512, vae_stride=16, patch_size=1,
                 encoder_embed_dim=1024, encoder_depth=16, encoder_num_heads=16,
                 decoder_embed_dim=1024, decoder_depth=16, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=nn.LayerNorm,
                 vae_embed_dim=16, mask_ratio_min=0.7, attn_dropout=0.1, proj_dropout=0.1,
                 diffloss_d=6, diffloss_w=1024, timestep_respacing="ddim20",
                 diffusion_batch_mul=1, grad_checkpointing=False, mse_weight=0.2,
                 use_lr_inject=True, lr_inject_layers="all", lr_inject_cond_source="encoder",
                 use_rope=True, use_mse_loss=True,
                 use_dynamic_inference: bool = True,
                 drift_threshold_start: Optional[float] = 0.5,
                 drift_threshold_end: Optional[float] = 2.0,
                 drift_ramp_rounds: float = 5.0,
                 min_commit_fraction: float = 0.05,
                 min_commit_scope: str = "per_image",
                 trajectory_window: str = "20:10",
                 trajectory_stats_path: Optional[str] = DEFAULT_TRAJECTORY_STATS_PATH,
                 drift_verbose: bool = False,
                 cfg_drop_prob: float = 0.1):
        super().__init__()

        # VAE and patchify geometry.
        self.vae_embed_dim = vae_embed_dim
        self.img_size = img_size
        self.vae_stride = vae_stride
        self.patch_size = patch_size
        self.seq_h = self.seq_w = img_size // vae_stride // patch_size
        self.seq_len = self.seq_h * self.seq_w
        self.token_embed_dim = vae_embed_dim * patch_size**2

        self.grad_checkpointing = grad_checkpointing
        self.mse_weight = mse_weight
        self.use_lr_inject = use_lr_inject
        self.lr_inject_cond_source = lr_inject_cond_source
        self.use_rope = use_rope
        self.use_mse_loss = use_mse_loss

        # Trajectory-guided dynamic inference parameters.
        self.use_dynamic_inference = use_dynamic_inference
        self.drift_threshold_start = drift_threshold_start
        self.drift_threshold_end = drift_threshold_end
        self.drift_ramp_rounds = drift_ramp_rounds
        self.min_commit_fraction = min_commit_fraction
        self.min_commit_scope = min_commit_scope
        self.trajectory_window = trajectory_window
        self.trajectory_stats_path = trajectory_stats_path
        self.drift_verbose = drift_verbose
        self._trajectory_stats_cache = None
        self._trajectory_window_cache = None

        self.cfg_drop_prob = cfg_drop_prob

        # Training mask ratio follows a left-truncated Gaussian centered at full masking.
        self.mask_ratio_generator = stats.truncnorm((mask_ratio_min - 1.0) / 0.25, 0, loc=1.0, scale=0.25)

        # Latent projections and regression head.
        self.z_proj = nn.Linear(self.token_embed_dim, encoder_embed_dim, bias=True)
        self.z_proj_ln = nn.LayerNorm(encoder_embed_dim, eps=1e-6)
        self.final_proj = nn.Linear(decoder_embed_dim, self.token_embed_dim)

        # MAR encoder.
        if not self.use_rope:
            total_tokens = 2 * self.seq_len
            self.encoder_pos_embed_learned = nn.Parameter(torch.zeros(1, total_tokens, encoder_embed_dim))
        encoder_inject_layers = self._resolve_lr_inject_layers(encoder_depth, lr_inject_layers)
        self.encoder_blocks = nn.ModuleList([
            RoPEBlock(
                encoder_embed_dim, encoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer,
                drop=proj_dropout, attn_drop=attn_dropout,
                use_lr_inject=self.use_lr_inject and i in encoder_inject_layers,
            ) for i in range(encoder_depth)])
        self.encoder_norm = norm_layer(encoder_embed_dim)

        # MAR decoder.
        self.decoder_embed = nn.Linear(encoder_embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        if not self.use_rope:
            total_tokens = 2 * self.seq_len
            self.decoder_pos_embed_learned = nn.Parameter(torch.zeros(1, total_tokens, decoder_embed_dim))
        decoder_inject_layers = self._resolve_lr_inject_layers(decoder_depth, lr_inject_layers)
        self.decoder_blocks = nn.ModuleList([
            RoPEBlock(
                decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer,
                drop=proj_dropout, attn_drop=attn_dropout,
                use_lr_inject=self.use_lr_inject and i in decoder_inject_layers,
            ) for i in range(decoder_depth)])
        self.decoder_norm = norm_layer(decoder_embed_dim)

        self.initialize_weights()

        # Conditional diffusion token head.
        self.diffloss = DiffLoss(
            target_channels=self.token_embed_dim, z_channels=decoder_embed_dim,
            width=diffloss_w, depth=diffloss_d,
            timestep_respacing=timestep_respacing, grad_checkpointing=grad_checkpointing,
        )
        self.diffusion_batch_mul = diffusion_batch_mul

        # Spatially aligned LQ conditioning projections.
        if self.use_lr_inject:
            source_dim = self._infer_lr_inject_source_dim(encoder_embed_dim)
            self.lr_inject_cond_proj_encoder = self._build_cond_proj(source_dim, encoder_embed_dim)
            self.lr_inject_cond_proj_decoder = self._build_cond_proj(source_dim, decoder_embed_dim)
            if not self.use_rope:
                lr_seq_len = self.seq_h * self.seq_w
                self.lr_pos_embed_encoder = nn.Parameter(torch.zeros(1, lr_seq_len, encoder_embed_dim))
                self.lr_pos_embed_decoder = nn.Parameter(torch.zeros(1, lr_seq_len, decoder_embed_dim))
        self._lr_inject_rope_logged = False

    def initialize_weights(self):
        torch.nn.init.normal_(self.mask_token, std=.02)
        self.apply(self._init_weights)
        torch.nn.init.xavier_uniform_(self.final_proj.weight)
        if self.final_proj.bias is not None:
            torch.nn.init.constant_(self.final_proj.bias, 0)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    def _maybe_log_lr_inject_rope(self, num_img_tokens: int, shape_hr: Tuple[int, int]) -> None:
        if not self.use_lr_inject or self._lr_inject_rope_logged or not is_main_process():
            return
        h_tokens, w_tokens = shape_hr
        print(f"[LR Inject RoPE] N_img={num_img_tokens} Ht={h_tokens} Wt={w_tokens}")
        self._lr_inject_rope_logged = True

    def _infer_lr_inject_source_dim(self, encoder_embed_dim):
        if self.lr_inject_cond_source == "encoder":
            return encoder_embed_dim
        if self.lr_inject_cond_source == "patch_embed":
            return self.token_embed_dim
        if self.lr_inject_cond_source == "vae_latent":
            return self.vae_embed_dim
        raise ValueError(f"Unsupported lr_inject_cond_source: {self.lr_inject_cond_source}")

    @staticmethod
    def _build_cond_proj(source_dim: int, target_dim: int) -> nn.Module:
        if source_dim == target_dim:
            return nn.Identity()
        return nn.Linear(source_dim, target_dim)

    def _resolve_lr_inject_layers(self, depth: int, mode: str) -> Sequence[int]:
        if mode == "all":
            return set(range(depth))
        if mode == "first_half":
            return set(range(depth // 2))
        if mode == "last_half":
            return set(range(depth - depth // 2, depth))
        raise ValueError(f"Unsupported lr_inject_layers mode: {mode}")

    def _build_lr_inject_cond_tokens(self, x_lr, lr_tokens=None):
        if self.lr_inject_cond_source == "vae_latent":
            return x_lr.permute(0, 2, 3, 1).reshape(x_lr.shape[0], -1, x_lr.shape[1])
        if lr_tokens is None:
            lr_tokens = self.patchify(x_lr)
        if self.lr_inject_cond_source == "patch_embed":
            return lr_tokens
        if self.lr_inject_cond_source == "encoder":
            return self.z_proj_ln(self.z_proj(lr_tokens))
        raise ValueError(f"Unsupported lr_inject_cond_source: {self.lr_inject_cond_source}")

    def _build_lr_cond_tokens(self, x_lr, lr_tokens):
        if not self.use_lr_inject:
            return None, None
        cond_tokens_base = self._build_lr_inject_cond_tokens(x_lr, lr_tokens=lr_tokens)
        cond_tokens_encoder = self.lr_inject_cond_proj_encoder(cond_tokens_base)
        cond_tokens_decoder = self.lr_inject_cond_proj_decoder(cond_tokens_base)
        if not self.use_rope:
            lr_pos_enc = self.lr_pos_embed_encoder[:, : cond_tokens_encoder.shape[1], :]
            lr_pos_dec = self.lr_pos_embed_decoder[:, : cond_tokens_decoder.shape[1], :]
            cond_tokens_encoder = cond_tokens_encoder + lr_pos_enc
            cond_tokens_decoder = cond_tokens_decoder + lr_pos_dec
        return cond_tokens_encoder, cond_tokens_decoder

    def _build_null_condition(self, x_lr, lr_tokens):
        return torch.zeros_like(x_lr), torch.zeros_like(lr_tokens)

    def get_lr_inject_gate_mean(self) -> float:
        """Return mean scalar gate across all LQ cross-attention blocks."""
        if not self.use_lr_inject:
            return 0.0
        gates = [
            block.lr_inject_gate.detach().mean()
            for block in list(self.encoder_blocks) + list(self.decoder_blocks)
            if getattr(block, "lr_inject_gate", None) is not None
        ]
        return torch.stack(gates).mean().item() if gates else 0.0

    def _get_trajectory_window(self) -> List[int]:
        if self._trajectory_window_cache is None:
            num_steps = self.diffloss.gen_diffusion.num_timesteps
            self._trajectory_window_cache = parse_trajectory_window(self.trajectory_window, num_steps)
        return self._trajectory_window_cache

    def _get_trajectory_stats(self, device: torch.device) -> torch.Tensor:
        if self._trajectory_stats_cache is None:
            if self.trajectory_stats_path is None:
                raise ValueError("Trajectory-drift inference requires an explicit trajectory_stats_path")
            stats_tensor = load_calibration_scales(self.trajectory_stats_path)
            if stats_tensor is None:
                raise RuntimeError(f"Failed to load trajectory calibration statistics: {self.trajectory_stats_path}")
            print("Loaded Trajectory Drift Calibration Scales (Sigma Delta).")
            self._trajectory_stats_cache = stats_tensor.float()
        return self._trajectory_stats_cache.to(device)

    def patchify(self, x):
        """Convert latent grid [B, C, H, W] to token sequence [B, L, C*p*p]."""
        bsz, c, h, w = x.shape
        p = self.patch_size
        h_, w_ = h // p, w // p
        x = x.reshape(bsz, c, h_, p, w_, p)
        x = torch.einsum('nchpwq->nhwcpq', x)
        return x.reshape(bsz, h_ * w_, c * p ** 2)

    def unpatchify(self, x, shape=None):
        """Convert token sequence [B, L, C*p*p] back to latent grid [B, C, H, W]."""
        bsz = x.shape[0]
        p = self.patch_size
        c = self.vae_embed_dim
        h_, w_ = shape if shape is not None else (self.seq_h, self.seq_w)
        x = x.reshape(bsz, h_, w_, c, p, p)
        x = torch.einsum('nhwcpq->nchpwq', x)
        return x.reshape(bsz, c, h_ * p, w_ * p)

    def sample_orders(self, bsz, num_tokens=None, device=None):
        """Sample random token permutations per batch element."""
        if num_tokens is None:
            num_tokens = self.seq_len
        if device is None:
            device = 'cuda'
        return torch.stack([torch.randperm(num_tokens, device=device) for _ in range(bsz)]).long()

    def random_masking(self, x, orders):
        """Sample a binary mask (1 = masked target, 0 = visible context) for training."""
        bsz, seq_len, _ = x.shape
        mask_rate = self.mask_ratio_generator.rvs(1)[0]
        num_masked_tokens = int(np.ceil(seq_len * mask_rate))
        mask = torch.zeros(bsz, seq_len, device=x.device)
        return torch.scatter(mask, dim=-1, index=orders[:, :num_masked_tokens], src=torch.ones(bsz, seq_len, device=x.device))

    def get_rope_freqs(self, shape_hr, shape_lr, device, head_dim):
        """Generate aligned 2D rotary frequencies for concatenated LR and HR token grids."""
        h_hr, w_hr = shape_hr
        h_lr, w_lr = shape_lr
        base_size = self.seq_h

        grid_h_hr = (torch.arange(h_hr, device=device) + 0.5) / h_hr * base_size
        grid_w_hr = (torch.arange(w_hr, device=device) + 0.5) / w_hr * base_size
        mesh_y_hr, mesh_x_hr = torch.meshgrid(grid_h_hr, grid_w_hr, indexing='ij')

        grid_h_lr = (torch.arange(h_lr, device=device) + 0.5) / h_lr * base_size
        grid_w_lr = (torch.arange(w_lr, device=device) + 0.5) / w_lr * base_size
        mesh_y_lr, mesh_x_lr = torch.meshgrid(grid_h_lr, grid_w_lr, indexing='ij')

        coords_h = torch.cat([mesh_y_lr.flatten(), mesh_y_hr.flatten()], dim=0)
        coords_w = torch.cat([mesh_x_lr.flatten(), mesh_x_hr.flatten()], dim=0)
        return precompute_freqs_cis_2d(head_dim, coords_h, coords_w)

    def forward_mae_encoder(self, x_hr, mask, x_lr, shape_hr, shape_lr,
                            cond_tokens=None, gate_multiplier=1.0):
        """Encode visible HR context tokens together with full LR condition tokens."""
        hr_embedding = self.z_proj(x_hr)
        lr_embedding = self.z_proj(x_lr)
        bsz, _, embed_dim = hr_embedding.shape

        num_heads = self.encoder_blocks[0].attn.num_heads
        head_dim = embed_dim // num_heads

        x = torch.cat([lr_embedding, hr_embedding], dim=1)
        num_lr_tokens = shape_lr[0] * shape_lr[1]
        if self.use_rope:
            freqs_cis_full = self.get_rope_freqs(shape_hr, shape_lr, x.device, head_dim)
            freqs_cis_full = freqs_cis_full.unsqueeze(0).repeat(bsz, 1, 1)
            freqs_cis_lr = freqs_cis_full[:, :num_lr_tokens]
        else:
            freqs_cis_full = None
            freqs_cis_lr = None

        # LR conditioning tokens are always visible.
        mask_with_buffer = torch.cat([torch.zeros(bsz, num_lr_tokens, device=x.device), mask], dim=1)

        x = self.z_proj_ln(x)
        if not self.use_rope:
            x = x + self.encoder_pos_embed_learned[:, : x.shape[1], :]

        keep_indices = (1 - mask_with_buffer).nonzero(as_tuple=True)
        num_kept = int(mask_with_buffer.shape[1] - mask_with_buffer.sum(dim=1)[0].item())
        x = x[keep_indices].reshape(bsz, num_kept, embed_dim)
        freqs_cis_kept = None if freqs_cis_full is None else freqs_cis_full[keep_indices].reshape(bsz, num_kept, -1)

        if cond_tokens is not None:
            assert cond_tokens.shape[0] == x.shape[0], "cond_tokens batch mismatch with encoder tokens."
            assert cond_tokens.shape[-1] == embed_dim, "cond_tokens dim mismatch with encoder embed dim."

        for block in self.encoder_blocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                gate_multiplier_tensor = x.new_tensor(gate_multiplier)
                x = checkpoint(block, x, freqs_cis_kept, cond_tokens, gate_multiplier_tensor, freqs_cis_kept, freqs_cis_lr)
            else:
                x = block(x, freqs_cis=freqs_cis_kept, cond_tokens=cond_tokens, gate_multiplier=gate_multiplier,
                          cross_attn_freqs_q=freqs_cis_kept, cross_attn_freqs_k=freqs_cis_lr)
        return self.encoder_norm(x)

    def forward_mae_decoder(self, x, mask, shape_hr, shape_lr,
                            cond_tokens=None, gate_multiplier=1.0):
        """Reinsert mask tokens and decode contextual representations for target tokens."""
        x = self.decoder_embed(x)
        num_lr_tokens = shape_lr[0] * shape_lr[1]
        bsz = x.shape[0]
        embed_dim = x.shape[-1]
        num_heads = self.decoder_blocks[0].attn.num_heads
        head_dim = embed_dim // num_heads

        # Pad mask tokens onto the full [LR, HR] sequence.
        mask_with_buffer = torch.cat([torch.zeros(bsz, num_lr_tokens, device=x.device), mask], dim=1)
        mask_tokens = self.mask_token.repeat(bsz, mask_with_buffer.shape[1], 1).to(x.dtype)
        x_after_pad = mask_tokens.clone()
        keep_indices = (1 - mask_with_buffer).nonzero(as_tuple=True)
        x_after_pad[keep_indices] = x.reshape(-1, embed_dim)
        x = x_after_pad

        if self.use_rope:
            freqs_cis_full = self.get_rope_freqs(shape_hr, shape_lr, x.device, head_dim)
            freqs_cis_full = freqs_cis_full.repeat(bsz, 1, 1)
        else:
            freqs_cis_full = None
            if not hasattr(self, "decoder_pos_embed_learned"):
                raise RuntimeError("decoder_pos_embed_learned is not initialized when use_rope=False")
            x = x + self.decoder_pos_embed_learned[:, : x.shape[1], :]

        if cond_tokens is not None:
            assert cond_tokens.shape[0] == x.shape[0], "cond_tokens batch mismatch with decoder tokens."
            assert cond_tokens.shape[-1] == embed_dim, "cond_tokens dim mismatch with decoder embed dim."

        freqs_cis_lr = freqs_cis_full[:, :num_lr_tokens] if freqs_cis_full is not None else None
        for block in self.decoder_blocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                gate_multiplier_tensor = x.new_tensor(gate_multiplier)
                x = checkpoint(block, x, freqs_cis_full, cond_tokens, gate_multiplier_tensor, freqs_cis_full, freqs_cis_lr)
            else:
                x = block(x, freqs_cis=freqs_cis_full, cond_tokens=cond_tokens, gate_multiplier=gate_multiplier,
                          cross_attn_freqs_q=freqs_cis_full, cross_attn_freqs_k=freqs_cis_lr)

        x = self.decoder_norm(x)[:, num_lr_tokens:]
        pos_embed = get_2d_sincos_pos_embed_torch(self.decoder_embed.out_features, shape_hr, shape_lr, x.device, base_size=self.seq_h)
        pos_embed_hr_only = pos_embed[:, num_lr_tokens:, :].expand(bsz, -1, -1)
        return x, pos_embed_hr_only

    def forward_loss(self, z, pos_embed, target, mask):
        """Compute combined diffusion loss and fidelity-oriented latent regression loss."""
        if self.use_mse_loss:
            z_projected = self.final_proj(z)
            loss_mse_token = ((z_projected - target) ** 2).mean(dim=-1)
            loss_mse = (loss_mse_token * mask).sum() / (mask.sum() + 1e-6)
        else:
            loss_mse = torch.zeros(1, device=z.device, dtype=z.dtype)

        z_for_diff = z + pos_embed
        bsz, seq_len, _ = target.shape
        target_diff = target.reshape(bsz * seq_len, -1).repeat(self.diffusion_batch_mul, 1)
        z_diff = z_for_diff.reshape(bsz * seq_len, -1).repeat(self.diffusion_batch_mul, 1)
        mask_diff = mask.reshape(bsz * seq_len).repeat(self.diffusion_batch_mul)

        loss_diff = self.diffloss(z=z_diff, target=target_diff, mask=mask_diff)
        loss = loss_diff + (self.mse_weight * loss_mse if self.use_mse_loss else loss_mse)
        return loss, loss_diff, loss_mse

    def forward(self, x_hr, x_lr, gate_multiplier=1.0):
        """Training forward pass returning (loss, loss_diff, loss_mse)."""
        shape_hr = (self.seq_h, self.seq_w)
        shape_lr = (self.seq_h, self.seq_w)

        if self.training and self.cfg_drop_prob > 0:
            drop_mask = torch.rand(x_lr.shape[0], device=x_lr.device) < self.cfg_drop_prob
            if drop_mask.any():
                x_lr = x_lr.clone()
                x_lr[drop_mask] = 0

        lr_tokens = self.patchify(x_lr)
        hr_tokens = self.patchify(x_hr)
        num_tokens = hr_tokens.shape[1]
        self._maybe_log_lr_inject_rope(num_tokens, shape_hr)

        gt_latents = hr_tokens.clone().detach()
        orders = self.sample_orders(bsz=hr_tokens.size(0), num_tokens=num_tokens)
        mask = self.random_masking(hr_tokens, orders)
        cond_tokens_encoder, cond_tokens_decoder = self._build_lr_cond_tokens(x_lr, lr_tokens)

        x = self.forward_mae_encoder(hr_tokens, mask, lr_tokens, shape_hr, shape_lr,
                                     cond_tokens=cond_tokens_encoder, gate_multiplier=gate_multiplier)
        z, pos_embed = self.forward_mae_decoder(x, mask, shape_hr, shape_lr,
                                                cond_tokens=cond_tokens_decoder, gate_multiplier=gate_multiplier)
        return self.forward_loss(z=z, pos_embed=pos_embed, target=gt_latents, mask=mask)

    def sample_tokens(self, bsz, num_iter=None, x_lr=None, temperature=1.0, progress=False,
                      gate_multiplier=1.0, cfg_scale: float = 1.0, return_sampling_stats: bool = False):
        """Restore latent grids via dynamic trajectory-drift (default) or static cosine inference."""
        if x_lr is None:
            raise ValueError("Image restoration requires LR input.")
        use_cfg = cfg_scale is not None and cfg_scale > 1.0
        shape_lr = (self.seq_h, self.seq_w)
        shape_hr = (self.seq_h, self.seq_w)
        num_hr_tokens = self.seq_len
        self._maybe_log_lr_inject_rope(num_hr_tokens, shape_hr)

        lr_tokens = self.patchify(x_lr)
        cond_tokens_encoder, cond_tokens_decoder = self._build_lr_cond_tokens(x_lr, lr_tokens)
        lr_tokens_uncond = cond_tokens_encoder_uncond = cond_tokens_decoder_uncond = None
        if use_cfg:
            x_lr_uncond, lr_tokens_uncond = self._build_null_condition(x_lr, lr_tokens)
            cond_tokens_encoder_uncond, cond_tokens_decoder_uncond = self._build_lr_cond_tokens(x_lr_uncond, lr_tokens_uncond)

        device = x_lr.device
        mask = torch.ones(bsz, num_hr_tokens, device=device)
        tokens = torch.zeros(bsz, num_hr_tokens, self.token_embed_dim, device=device)

        def run_transformer(tokens_in, mask_in, lr_tokens_cond, lr_tokens_uncond_in,
                            cond_enc_cond, cond_enc_uncond, cond_dec_cond, cond_dec_uncond, gate_mul):
            if not use_cfg:
                x = self.forward_mae_encoder(tokens_in, mask_in, lr_tokens_cond, shape_hr, shape_lr,
                                             cond_tokens=cond_enc_cond, gate_multiplier=gate_mul)
                z, pos_embed = self.forward_mae_decoder(x, mask_in, shape_hr, shape_lr,
                                                        cond_tokens=cond_dec_cond, gate_multiplier=gate_mul)
                return z, pos_embed, None

            tokens_cat = torch.cat([tokens_in, tokens_in], dim=0)
            mask_cat = torch.cat([mask_in, mask_in], dim=0)
            lr_tokens_cat = torch.cat([lr_tokens_uncond_in, lr_tokens_cond], dim=0)
            cond_enc_cat = torch.cat([cond_enc_uncond, cond_enc_cond], dim=0) if cond_enc_cond is not None else None
            cond_dec_cat = torch.cat([cond_dec_uncond, cond_dec_cond], dim=0) if cond_dec_cond is not None else None
            gate_mul_cat = (
                torch.cat([gate_mul, gate_mul], dim=0)
                if torch.is_tensor(gate_mul) and gate_mul.shape[0] == tokens_in.shape[0] else gate_mul
            )

            x = self.forward_mae_encoder(tokens_cat, mask_cat, lr_tokens_cat, shape_hr, shape_lr,
                                         cond_tokens=cond_enc_cat, gate_multiplier=gate_mul_cat)
            z_cat, pos_embed_cat = self.forward_mae_decoder(x, mask_cat, shape_hr, shape_lr,
                                                            cond_tokens=cond_dec_cat, gate_multiplier=gate_mul_cat)
            z_uncond, z_cond = z_cat.chunk(2, dim=0)
            _, pos_cond = pos_embed_cat.chunk(2, dim=0)
            return z_cond, pos_cond, z_uncond

        # Static cosine-schedule baseline inference.
        if not self.use_dynamic_inference:
            if num_iter is None:
                num_iter = 64
            orders = self.sample_orders(bsz, num_tokens=num_hr_tokens, device=device)
            indices = tqdm(list(range(num_iter))) if progress else list(range(num_iter))
            prev_mask_len = None
            actual_steps = 0
            for step in indices:
                cur_tokens = tokens.clone()
                z, pos_embed, z_uncond = run_transformer(
                    tokens, mask, lr_tokens, lr_tokens_uncond,
                    cond_tokens_encoder, cond_tokens_encoder_uncond,
                    cond_tokens_decoder, cond_tokens_decoder_uncond, gate_multiplier,
                )
                mask_ratio = np.cos(math.pi / 2. * (step + 1) / num_iter)
                mask_len = torch.tensor([np.floor(num_hr_tokens * mask_ratio)], device=device)
                mask_len = torch.maximum(
                    torch.tensor([1], device=device),
                    torch.minimum(torch.sum(mask, dim=-1, keepdims=True) - 1, mask_len),
                )
                if prev_mask_len is not None:
                    assert mask_len[0] <= prev_mask_len + 1e-6
                prev_mask_len = mask_len[0]
                mask_next = mask_by_order(mask_len[0], orders, bsz, num_hr_tokens)
                if step >= num_iter - 1:
                    mask_to_pred = mask[:bsz].bool()
                    mask_next = torch.zeros_like(mask)
                else:
                    mask_to_pred = torch.logical_xor(mask[:bsz].bool(), mask_next.bool())
                mask = mask_next
                indices_to_pred = mask_to_pred.nonzero(as_tuple=True)
                z_cond = z[indices_to_pred] + pos_embed[indices_to_pred]
                z_cond_uncond = z_uncond[indices_to_pred] + pos_embed[indices_to_pred] if use_cfg else None
                cur_tokens[indices_to_pred] = self.diffloss.sample(
                    z_cond, temperature, cfg_scale=cfg_scale, z_uncond=z_cond_uncond
                )
                tokens = cur_tokens.clone()
                actual_steps = step + 1

            steps_per_image = torch.full((bsz,), actual_steps, dtype=torch.long, device=device)
            round_stats = []
        # Trajectory-drift-guided dynamic commit-remask inference (Algorithm 1).
        else:
            window_steps = self._get_trajectory_window()
            if not window_steps:
                window_steps = list(range(self.diffloss.gen_diffusion.num_timesteps))
            sigma_delta = self._get_trajectory_stats(tokens.device)

            if self.drift_verbose and is_main_process():
                print("[DriftIR] Running Trajectory-Guided Dynamic Inference.")

            start_threshold = self.drift_threshold_start
            end_threshold = self.drift_threshold_end
            ramp_rounds = self.drift_ramp_rounds
            if start_threshold is None or end_threshold is None:
                raise ValueError("Dynamic inference requires drift_threshold_start and drift_threshold_end")

            round_idx = 0
            unfinished_batch_mask = torch.ones(bsz, dtype=torch.bool, device=device)
            round_stats = []
            steps_per_image = torch.zeros(bsz, dtype=torch.long, device=device)

            while unfinished_batch_mask.any():
                active_indices = torch.nonzero(unfinished_batch_mask).squeeze(1)
                curr_bsz_active = active_indices.shape[0]

                tokens_active = tokens[active_indices]
                mask_active = mask[active_indices]
                lr_tokens_active = lr_tokens[active_indices]
                cond_enc_active = cond_tokens_encoder[active_indices] if cond_tokens_encoder is not None else None
                cond_dec_active = cond_tokens_decoder[active_indices] if cond_tokens_decoder is not None else None
                lr_tokens_uncond_active = lr_tokens_uncond[active_indices] if use_cfg else None
                cond_enc_uncond_active = cond_tokens_encoder_uncond[active_indices] if cond_tokens_encoder_uncond is not None else None
                cond_dec_uncond_active = cond_tokens_decoder_uncond[active_indices] if cond_tokens_decoder_uncond is not None else None
                gate_mul_active = (
                    gate_multiplier[active_indices]
                    if (torch.is_tensor(gate_multiplier) and gate_multiplier.shape[0] == bsz) else gate_multiplier
                )

                # Evaluate each active image individually as active mask counts vary per image.
                z_list, pos_embed_list, z_uncond_list = [], [], []
                for i in range(curr_bsz_active):
                    z_i, pos_i, z_uncond_i = run_transformer(
                        tokens_active[i:i+1], mask_active[i:i+1], lr_tokens_active[i:i+1],
                        lr_tokens_uncond_active[i:i+1] if use_cfg else None,
                        cond_enc_active[i:i+1] if cond_enc_active is not None else None,
                        cond_enc_uncond_active[i:i+1] if cond_enc_uncond_active is not None else None,
                        cond_dec_active[i:i+1] if cond_dec_active is not None else None,
                        cond_dec_uncond_active[i:i+1] if cond_dec_uncond_active is not None else None,
                        gate_mul_active[i:i+1] if torch.is_tensor(gate_mul_active) else gate_mul_active,
                    )
                    z_list.append(z_i)
                    pos_embed_list.append(pos_i)
                    if use_cfg:
                        z_uncond_list.append(z_uncond_i)

                z_active = torch.cat(z_list, dim=0)
                pos_embed_active = torch.cat(pos_embed_list, dim=0)
                z_uncond_active = torch.cat(z_uncond_list, dim=0) if use_cfg else None

                indices_to_pred_active = mask_active.bool().nonzero(as_tuple=True)
                if indices_to_pred_active[0].numel() == 0:
                    unfinished_batch_mask[active_indices] = False
                    continue

                z_cond_active = z_active[indices_to_pred_active] + pos_embed_active[indices_to_pred_active]
                z_cond_uncond_active = (
                    z_uncond_active[indices_to_pred_active] + pos_embed_active[indices_to_pred_active]
                    if use_cfg else None
                )

                # Sample proposals and record predicted-clean trajectory drift in the same pass.
                drift_acc = TrajectoryDriftAccumulator(window_steps, sigma_delta=sigma_delta)
                sampled_token_latent, drift_scores = self.diffloss.sample(
                    z=z_cond_active, temperature=temperature, trajectory_accumulator=drift_acc,
                    return_trajectory_score=True, cfg_scale=cfg_scale, z_uncond=z_cond_uncond_active,
                )
                if drift_scores is None or drift_scores.numel() == 0:
                    drift_scores = torch.zeros(z_cond_active.shape[0], device=z_cond_active.device)

                if self.drift_verbose and is_main_process():
                    print(
                        f"  [Round {round_idx}] Drift Stats: Min={drift_scores.min().item():.4f}, "
                        f"Max={drift_scores.max().item():.4f}, Mean={drift_scores.mean().item():.4f}"
                    )

                # Linearly relax commitment threshold (Eq. 12) and enforce minimum progress (Eq. 14).
                drift_flat = drift_scores.reshape(-1)
                progress_ratio = min(round_idx / ramp_rounds, 1.0)
                current_threshold = start_threshold + (end_threshold - start_threshold) * progress_ratio
                pass_mask_flat = drift_flat < current_threshold

                if self.min_commit_scope == "global":
                    global_min_tokens = math.ceil(curr_bsz_active * self.seq_len * self.min_commit_fraction)
                    safety_min = min(drift_flat.shape[0], max(1, global_min_tokens))
                    if pass_mask_flat.sum().item() < safety_min:
                        topk = torch.topk(drift_flat, k=safety_min, largest=False)
                        pass_mask_flat[topk.indices] = True
                elif self.min_commit_scope == "per_image":
                    for local_image in range(curr_bsz_active):
                        local_positions = torch.nonzero(indices_to_pred_active[0] == local_image, as_tuple=False).flatten()
                        safety_min = min(local_positions.numel(), max(1, math.ceil(self.seq_len * self.min_commit_fraction)))
                        if pass_mask_flat[local_positions].sum().item() < safety_min:
                            topk = torch.topk(drift_flat[local_positions], k=safety_min, largest=False)
                            pass_mask_flat[local_positions[topk.indices]] = True
                else:
                    raise ValueError(f"Unknown min_commit_scope: {self.min_commit_scope}")

                fail_mask_flat = ~pass_mask_flat
                round_stats.append({
                    "round": round_idx,
                    "active_counts": mask_active.sum(dim=-1).detach().to(torch.int64).cpu().tolist(),
                    "accepted_counts": [
                        int(pass_mask_flat[indices_to_pred_active[0] == li].sum().item())
                        for li in range(curr_bsz_active)
                    ],
                })

                # Commit accepted proposals and remask remaining active positions.
                pass_indices = (indices_to_pred_active[0][pass_mask_flat], indices_to_pred_active[1][pass_mask_flat])
                fail_indices = (indices_to_pred_active[0][fail_mask_flat], indices_to_pred_active[1][fail_mask_flat])
                cur_tokens_active = tokens_active.clone()
                cur_tokens_active[pass_indices] = sampled_token_latent[pass_mask_flat]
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

                if self.drift_verbose and is_main_process():
                    print(
                        f"[DriftIR] Round {round_idx}: Thresh {current_threshold:.2f}, "
                        f"Active {curr_bsz_active}/{bsz}, Committed {pass_mask_flat.sum().item()}, "
                        f"Remaining {mask.sum().item()}"
                    )
                round_idx += 1

            steps_per_image[steps_per_image == 0] = round_idx
            actual_steps = round_idx

        if return_sampling_stats:
            return self.unpatchify(tokens, shape=shape_hr), {
                "steps_per_image": steps_per_image,
                "rounds_batch_max": actual_steps,
                "round_stats": round_stats,
            }
        return self.unpatchify(tokens, shape=shape_hr), steps_per_image


def mar_base(**kwargs):
    """Compact MAR configuration (encoder/decoder depth 8, width 768)."""
    return MAR(
        encoder_embed_dim=768, encoder_depth=8, encoder_num_heads=8,
        decoder_embed_dim=768, decoder_depth=8, decoder_num_heads=8,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)


def mar_large(**kwargs):
    """Default DriftIR MAR-Large configuration (encoder/decoder depth 16, width 1024)."""
    return MAR(
        encoder_embed_dim=1024, encoder_depth=16, encoder_num_heads=16,
        decoder_embed_dim=1024, decoder_depth=16, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)


def mar_huge(**kwargs):
    """Large-capacity MAR-Huge configuration (encoder/decoder depth 20, width 1280)."""
    return MAR(
        encoder_embed_dim=1280, encoder_depth=20, encoder_num_heads=16,
        decoder_embed_dim=1280, decoder_depth=20, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
