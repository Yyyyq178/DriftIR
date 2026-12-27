"""Matched-count ranking comparisons using the current DriftIR checkpoint.

Only the trajectory reference decides how many tokens each image commits.
The alternatives rank their own proposals at the same per-round counts:
  - ``attention_entropy``: Shannon entropy of the final decoder self-attention map.
  - ``lr_latent_consistency``: Cosine disagreement between predicted x0 and LR latents.
  - ``log_variance``: Mean predicted reverse-diffusion log-variance.
"""

from contextlib import nullcontext
from typing import Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from models.mar import MAR, apply_rotary_emb


RANKINGS = ("attention_entropy", "lr_latent_consistency", "log_variance")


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
            raise RuntimeError("No predicted-clean estimates in the scoring window")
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
            raise RuntimeError("No log variances in the scoring window")
        return self.score_accum / max(self.cnt, 1)


def _attention_entropy(model: MAR, qkv: torch.Tensor) -> torch.Tensor:
    """Read the conditional Q/K without changing the decoder's attention output."""
    attn = model.decoder_blocks[-1].attn
    _, length, width = qkv.shape
    head_dim = width // (3 * attn.num_heads)
    # Each call processes one image, optionally preceded by its CFG null branch.
    q, k, _ = qkv[-1:].reshape(1, length, 3, attn.num_heads, head_dim).unbind(2)
    if model.use_rope:
        grid = (model.seq_h, model.seq_w)
        freqs = model.get_rope_freqs(grid, grid, q.device, head_dim)
        q, k = apply_rotary_emb(q, k, freqs)

    # Restoration queries attend to both LQ and restoration keys (Eqs. 10-11).
    q = q[:, -model.seq_len:].transpose(1, 2)
    k = k.transpose(1, 2)
    with torch.autocast(device_type=q.device.type, enabled=False):
        logits = (q.float() @ k.float().transpose(-2, -1)) * attn.scale
        probs = logits.softmax(dim=-1)
        return -(probs * torch.log(probs + 1e-10)).sum(dim=-1).mean(dim=1)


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


def _commit_schedule(round_stats, batch_size, num_tokens):
    """Expand active-only reference records to counts indexed by original batch row."""
    remaining = [num_tokens] * batch_size
    schedule = []
    for r, record in enumerate(round_stats):
        active = [i for i, n in enumerate(remaining) if n > 0]
        counts = record["accepted_counts"]
        if (not active or record["round"] != r or len(counts) != len(active)
                or record["active_counts"] != [remaining[i] for i in active]):
            raise ValueError(f"Invalid active set at round {r}")
        row = [0] * batch_size
        for i, count in zip(active, counts):
            if not isinstance(count, int) or not 0 <= count <= remaining[i]:
                raise ValueError(f"Invalid commit count for image {i} at round {r}: {count}")
            row[i] = count
            remaining[i] -= count
        if not any(row):
            raise ValueError(f"No progress at round {r}")
        schedule.append(row)
    if any(remaining):
        raise ValueError("Incomplete trajectory reference")
    return schedule


@torch.no_grad()
def sample_tokens_ablation(
    model: MAR,
    bsz: int,
    x_lr: torch.Tensor,
    method: str,
    *,
    reference_rounds: Sequence[dict],
    temperature: float = 0.95,
    cfg_scale: float = 1.0,
    gate_multiplier: float = 1.0,
) -> Tuple[torch.Tensor, dict]:
    """Replay counts, not token IDs, from the same batch's trajectory round_stats."""
    if method not in RANKINGS:
        raise ValueError(f"Unsupported ablation method: {method}")
    if bsz != x_lr.shape[0]:
        raise ValueError("Reference and input batch sizes must match")
    schedule = _commit_schedule(reference_rounds, bsz, model.seq_len)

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

    window_steps = model._get_trajectory_window()
    if not window_steps:
        window_steps = list(range(model.diffloss.gen_diffusion.num_timesteps))

    unfinished_batch_mask = torch.ones(bsz, dtype=torch.bool, device=device)
    steps_per_image = torch.zeros(bsz, dtype=torch.long, device=device)
    round_stats = []
    for round_idx, counts in enumerate(schedule):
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

        def collect_entropy(module, inputs, qkv):
            ent_list.append(_attention_entropy(model, qkv))

        hook = nullcontext()
        if method == "attention_entropy":
            hook = model.decoder_blocks[-1].attn.qkv.register_forward_hook(collect_entropy)
        with hook:
            for i in range(curr_bsz_active):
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

        z_cond = z_active[indices_to_pred] + pos_active[indices_to_pred]
        z_cond_uncond = (
            z_uncond_active[indices_to_pred] + pos_active[indices_to_pred]
            if use_cfg
            else None
        )

        if method == "attention_entropy":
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

        if scores is None or scores.numel() != z_cond.shape[0] or not torch.isfinite(scores).all():
            raise RuntimeError(f"{method}: invalid proposal scores at round {round_idx}")

        scores_flat = scores.reshape(-1)
        pass_mask_flat = torch.zeros_like(scores_flat, dtype=torch.bool)
        for local, image in enumerate(active_indices.tolist()):
            positions = (indices_to_pred[0] == local).nonzero(as_tuple=True)[0]
            k = counts[image]
            chosen = torch.topk(scores_flat[positions], k=k, largest=False).indices
            pass_mask_flat[positions[chosen]] = True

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

        if round_stats[-1] != reference_rounds[round_idx]:
            raise RuntimeError(f"{method}: commit counts differ at round {round_idx}")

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

    return model.unpatchify(tokens, shape=shape_hr), {
        "steps_per_image": steps_per_image,
        "rounds_batch_max": len(schedule),
        "round_stats": round_stats,
    }


@torch.no_grad()
def sample_matched_batch(model: MAR, x_lr: torch.Tensor, temperature=0.95, cfg_scale=1.0):
    """Run trajectory once, then replay its count and proposal-noise budgets."""
    if model.training or not model.use_dynamic_inference:
        raise ValueError("Matched-count comparisons require a dynamic model in eval mode")

    args = dict(bsz=len(x_lr), x_lr=x_lr, temperature=temperature, cfg_scale=cfg_scale)
    rng = torch.cuda.default_generators[x_lr.device.index] if x_lr.is_cuda else torch.default_generator
    start = rng.get_state()
    latent, reference = model.sample_tokens(**args, return_sampling_stats=True)
    end = rng.get_state()
    results = {"trajectory": (latent, reference)}

    # Identical active counts give identical noise shapes. Leave the caller's RNG
    # exactly where the reference alone would have left it for the next batch.
    with torch.random.fork_rng(devices=[x_lr.device] if x_lr.is_cuda else []):
        for method in RANKINGS:
            rng.set_state(start)
            latent, stats = sample_tokens_ablation(
                model, **args, method=method, reference_rounds=reference["round_stats"]
            )
            if not torch.equal(stats["steps_per_image"], reference["steps_per_image"]):
                raise RuntimeError(f"{method}: completion rounds differ from trajectory")
            if not torch.equal(rng.get_state(), end):
                raise RuntimeError(f"{method}: proposal noise consumption differs from trajectory")
            results[method] = (latent, stats)
    return results


@torch.no_grad()
def main():
    """Run the matched-count comparison with the released EMA model."""
    import argparse
    import csv
    from pathlib import Path

    import cv2
    from torch.utils.data import DataLoader

    from dataset.dataset_paired import SingleLRDataset
    from models.mar import mar_large
    from models.vae import AutoencoderKL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr_data_path", default="data/datasets/CelebA-Test/LR")
    parser.add_argument("--checkpoint", default="pretrained_models/driftir_large.pth")
    parser.add_argument("--vae_path", default="pretrained_models/kl16.ckpt")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/matched_count"))
    parser.add_argument("--eval_bsz", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    dataset = SingleLRDataset(args.lr_data_path, img_size=512)
    if not dataset or len({Path(f).stem for f in dataset.lr_files}) != len(dataset):
        raise ValueError("Expected a nonempty LR dataset with unique filename stems")
    loader = DataLoader(dataset, batch_size=args.eval_bsz, shuffle=False, num_workers=4)
    torch.manual_seed(args.seed)
    vae = AutoencoderKL(embed_dim=16, ch_mult=(1, 1, 2, 2, 4), ckpt_path=args.vae_path).cuda().eval()
    model = mar_large()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model_ema"])
    model.cuda().eval()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    for method in ("trajectory", *RANKINGS):
        (args.output_dir / method).mkdir()
    with (args.output_dir / "counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "method", "round", "active", "committed"])
        for batch, (_, lr, names) in enumerate(loader):
            x_lr = vae.encode(lr.cuda()).sample().mul_(0.2325)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                results = sample_matched_batch(model, x_lr)
                for method, (latent, stats) in results.items():
                    images = ((vae.decode(latent / 0.2325) + 1) / 2).clamp(0, 1).float()
                    images = (images * 255).byte().cpu().permute(0, 2, 3, 1).numpy()
                    schedule = _commit_schedule(stats["round_stats"], len(names), model.seq_len)
                    for i, name in enumerate(names):
                        path = args.output_dir / method / (Path(name).stem + ".png")
                        if not cv2.imwrite(str(path), cv2.cvtColor(images[i], cv2.COLOR_RGB2BGR)):
                            raise OSError(f"Failed to write {path}")
                        active = model.seq_len
                        for r, counts in enumerate(schedule, start=1):
                            writer.writerow([name, method, r, active, counts[i]])
                            active -= counts[i]
                            if active == 0:
                                break
            print(f"Verified matched counts for batch {batch + 1}/{len(loader)}")


if __name__ == "__main__":
    main()
