"""Unified training and evaluation entrypoint for DriftIR."""

import argparse
import copy
import datetime
import glob
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

from dataset.dataset_paired import PairedSRDataset, HROnlyDataset, SingleLRDataset
from dataset.dataset_sr import SRDataset
from engine_mar import train_one_epoch, evaluate
from models import mar
from models.trajectory_drift import DEFAULT_TRAJECTORY_STATS_PATH
from models.vae import AutoencoderKL
import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler


def validate_drift_args(args):
    """Validate trajectory-drift threshold schedule parameters."""
    if args.drift_threshold_start > args.drift_threshold_end:
        raise ValueError("drift_threshold_start must not exceed drift_threshold_end")
    if args.drift_ramp_rounds <= 0:
        raise ValueError("drift_ramp_rounds must be positive")


def resolve_checkpoint_path(resume_path: str) -> str:
    """Resolve a checkpoint file path from a file or directory."""
    if os.path.isfile(resume_path):
        return resume_path
    if os.path.isdir(resume_path):
        candidate = os.path.join(resume_path, "checkpoint-last.pth")
        if os.path.isfile(candidate):
            return candidate
        raise FileNotFoundError(
            f"Checkpoint file 'checkpoint-last.pth' not found inside directory: {resume_path}"
        )
    raise FileNotFoundError(
        f"Checkpoint path not found: {resume_path}. "
        "Please set --resume to a valid .pth file or checkpoint directory."
    )


def validate_runtime_paths(args):
    """Fail fast when required weight or calibration files are misconfigured."""
    if not args.vae_path or not os.path.isfile(args.vae_path):
        raise FileNotFoundError(
            f"VAE checkpoint not found: {args.vae_path}. "
            "Please place kl16.ckpt at the configured --vae_path."
        )
    if args.evaluate:
        if not args.resume:
            raise ValueError(
                "Inference (--evaluate) requires --resume pointing to a valid checkpoint "
                "file or directory. Refusing to run inference with randomly initialized weights."
            )
        resolve_checkpoint_path(args.resume)
        if args.use_dynamic_inference:
            if not args.trajectory_stats_path or not os.path.isfile(args.trajectory_stats_path):
                raise FileNotFoundError(
                    f"Trajectory calibration stats not found: {args.trajectory_stats_path}"
                )
    elif args.resume:
        resolve_checkpoint_path(args.resume)


def get_args_parser():
    parser = argparse.ArgumentParser('DriftIR training and inference', add_help=True)

    # Model & VAE parameters
    model_group = parser.add_argument_group('Model & VAE')
    model_group.add_argument('--model', default='mar_large', type=str, metavar='MODEL',
                             help='Model architecture name (mar_base, mar_large, mar_huge)')
    model_group.add_argument('--img_size', default=512, type=int, help='Input image resolution')
    model_group.add_argument('--vae_path', default='pretrained_models/kl16.ckpt', type=str,
                             help='Path to frozen KL-VAE checkpoint')
    model_group.add_argument('--vae_embed_dim', default=16, type=int, help='VAE latent channel dimension')
    model_group.add_argument('--vae_stride', default=16, type=int, help='VAE spatial downsampling stride')
    model_group.add_argument('--patch_size', default=1, type=int, help='Number of latent tokens grouped as a patch')
    model_group.add_argument('--diffloss_d', type=int, default=6, help='Diffusion token-head MLP depth')
    model_group.add_argument('--diffloss_w', type=int, default=1024, help='Diffusion token-head MLP width')
    model_group.add_argument('--timestep_respacing', type=str, default='ddim20',
                             help='Diffusion respacing schedule (e.g. ddim20, ddim100)')
    model_group.add_argument('--diffusion_batch_mul', type=int, default=1)
    model_group.add_argument('--use_lr_inject', action='store_true',
                             help='Enable spatially aligned LQ cross-attention conditioning')
    model_group.add_argument('--no_lr_inject', action='store_false', dest='use_lr_inject',
                             help='Disable LQ cross-attention conditioning')
    model_group.set_defaults(use_lr_inject=True)
    model_group.add_argument('--lr_inject_layers', default='all', choices=['all', 'first_half', 'last_half'],
                             help='Transformer blocks equipped with LQ cross-attention')
    model_group.add_argument('--lr_inject_cond_source', default='encoder',
                             choices=['encoder', 'vae_latent', 'patch_embed'],
                             help='Feature source used for LQ cross-attention conditioning')
    model_group.add_argument('--use_rope', action='store_true', help='Use axial 2D-RoPE')
    model_group.add_argument('--no_rope', action='store_false', dest='use_rope', help='Disable axial 2D-RoPE')
    model_group.add_argument('--use_mse_loss', action='store_true', help='Enable auxiliary latent-regression MSE loss')
    model_group.add_argument('--no_mse_loss', action='store_false', dest='use_mse_loss',
                             help='Disable auxiliary latent-regression MSE loss')
    model_group.set_defaults(use_rope=True, use_mse_loss=True)
    model_group.add_argument('--mse_weight', default=0.2, type=float, help='Weight for latent-regression MSE loss')

    # Inference & trajectory-drift parameters
    infer_group = parser.add_argument_group('Inference & Trajectory Drift')
    infer_group.add_argument('--evaluate', action='store_true', help='Run restoration inference only')
    infer_group.add_argument('--eval_bsz', type=int, default=16, help='Inference batch size per GPU')
    infer_group.add_argument('--temperature', default=0.95, type=float, help='Diffusion proposal sampling temperature')
    infer_group.add_argument('--cfg_scale', type=float, default=1.0, help='Classifier-free guidance scale')
    infer_group.add_argument('--use_dynamic_inference', action='store_true',
                             help='Use trajectory-drift-guided dynamic commit-remask inference (default)')
    infer_group.add_argument('--no_dynamic_inference', action='store_false', dest='use_dynamic_inference',
                             help='Use fixed cosine-schedule static inference')
    infer_group.set_defaults(use_dynamic_inference=True)
    infer_group.add_argument('--num_iter', default=64, type=int,
                             help='Number of outer rounds for static inference (--no_dynamic_inference)')
    infer_group.add_argument('--drift_threshold_start', type=float, default=0.5,
                             help='Initial trajectory-drift commitment threshold')
    infer_group.add_argument('--drift_threshold_end', type=float, default=2.0,
                             help='Final trajectory-drift commitment threshold')
    infer_group.add_argument('--drift_ramp_rounds', type=float, default=5.0,
                             help='Number of rounds to linearly ramp from start to end threshold')
    infer_group.add_argument('--min_commit_fraction', type=float, default=0.05,
                             help='Minimum fraction of tokens committed per round')
    infer_group.add_argument('--min_commit_scope', choices=['global', 'per_image'], default='per_image',
                             help='Scope for the minimum commitment safeguard')
    infer_group.add_argument('--trajectory_window', type=str, default='20:10',
                             help='Predicted-clean recording window (e.g., "20:10" or comma-separated steps)')
    infer_group.add_argument('--trajectory_stats_path', type=str, default=DEFAULT_TRAJECTORY_STATS_PATH,
                             help='Path to offline channel-wise calibration scales (sigma_delta .npz)')
    infer_group.add_argument('--drift_verbose', action='store_true',
                             help='Print per-round trajectory-drift diagnostics during inference')

    # Training & optimization parameters
    train_group = parser.add_argument_group('Training & Optimization')
    train_group.add_argument('--batch_size', default=16, type=int,
                             help='Batch size per GPU (effective batch size is batch_size * # gpus)')
    train_group.add_argument('--epochs', default=600, type=int)
    train_group.add_argument('--steps_per_epoch', default=1000, type=int, help='Maximum training steps per epoch')
    train_group.add_argument('--start_epoch', default=0, type=int, metavar='N', help='Start epoch')
    train_group.add_argument('--save_last_freq', type=int, default=5, help='Epoch interval for saving checkpoint-last.pth')
    train_group.add_argument('--grad_checkpointing', action='store_true')
    train_group.add_argument('--lr', type=float, default=5e-4, help='Peak learning rate')
    train_group.add_argument('--sche', type=str, default='lin0', help='LR schedule (lin0, cos, lin, exp, etc.)')
    train_group.add_argument('--warmup_epochs', type=int, default=30, help='Number of warmup epochs')
    train_group.add_argument('--wp', type=float, default=0.03, help='Warmup ratio when warmup_epochs is 0')
    train_group.add_argument('--wp0', type=float, default=0.005, help='Initial LR ratio relative to peak')
    train_group.add_argument('--wpe', type=float, default=0.01, help='Final LR ratio relative to peak')
    train_group.add_argument('--weight_decay', type=float, default=0.02, help='Initial weight decay')
    train_group.add_argument('--weight_decay_end', type=float, default=0.02, help='Final weight decay')
    train_group.add_argument('--ema_rate', default=0.9999, type=float)
    train_group.add_argument('--grad_clip', type=float, default=1.0, help='Gradient clip norm')
    train_group.add_argument('--mask_ratio_min', type=float, default=0.7, help='Minimum random mask ratio')
    train_group.add_argument('--attn_dropout', type=float, default=0.1, help='Attention dropout')
    train_group.add_argument('--proj_dropout', type=float, default=0.1, help='Projection dropout')
    train_group.add_argument('--cfg_drop_prob', type=float, default=0.1,
                             help='Condition dropout probability for CFG training')

    # Dataset & I/O parameters
    io_group = parser.add_argument_group('Dataset & I/O')
    io_group.add_argument('--hr_data_path', default=None, type=str, help='Directory path for HR images')
    io_group.add_argument('--lr_data_path', default=None, type=str, help='Directory path for LR images')
    io_group.add_argument('--paired_test', action='store_true', help='Use paired HR/LR dataset for evaluation')
    io_group.add_argument('--only_lr_test', action='store_true', help='Use LR-only dataset for inference')
    io_group.add_argument('--output_dir', default='./output_dir', help='Path to save checkpoints or restored outputs')
    io_group.add_argument('--log_dir', default=None, help='Path for TensorBoard logs (defaults to output_dir)')
    io_group.add_argument('--device', default='cuda', help='Device to use for training / testing')
    io_group.add_argument('--seed', default=1, type=int)
    io_group.add_argument('--resume', default='', help='Path to checkpoint file or directory containing checkpoint-last.pth')
    io_group.add_argument('--num_workers', default=10, type=int)
    io_group.add_argument('--pin_mem', action='store_true', help='Pin CPU memory in DataLoader')
    io_group.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # Distributed parameters
    dist_group = parser.add_argument_group('Distributed')
    dist_group.add_argument('--world_size', default=1, type=int, help='Number of distributed processes')
    dist_group.add_argument('--local_rank', default=-1, type=int)
    dist_group.add_argument('--dist_on_itp', action='store_true')
    dist_group.add_argument('--dist_url', default='env://', help='URL used to set up distributed training')

    return parser


def main(args):
    misc.init_distributed_mode(args)
    if args.warmup_epochs == 0 and args.wp > 0:
        args.warmup_epochs = int(args.epochs * args.wp)
        if misc.is_main_process():
            print(f"[Config] Auto-set warmup_epochs to {args.warmup_epochs} (Ratio {args.wp})")
    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()

    validate_drift_args(args)
    validate_runtime_paths(args)

    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    dataset_train = None
    data_loader_train = None
    data_loader_val = None

    if not args.evaluate:
        print(f"Loading Training Dataset from {args.hr_data_path}")
        dataset_train = SRDataset(
            root=args.hr_data_path, hr_size=args.img_size, is_train=True,
        )
        print(dataset_train)

        if args.distributed:
            sampler_train = torch.utils.data.DistributedSampler(
                dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
            )
        else:
            sampler_train = torch.utils.data.RandomSampler(dataset_train)
        print("Sampler_train = %s" % str(sampler_train))

        data_loader_train = torch.utils.data.DataLoader(
            dataset_train, sampler=sampler_train, batch_size=args.batch_size,
            num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=True,
        )
    else:
        if args.paired_test and args.lr_data_path is not None:
            print(f"Loading Paired Test Dataset from {args.hr_data_path} and {args.lr_data_path}")
            dataset_val = PairedSRDataset(root_hr=args.hr_data_path, root_lr=args.lr_data_path, img_size=args.img_size)
        elif args.only_lr_test:
            print(f"Loading Single LR Test Dataset from {args.lr_data_path}")
            dataset_val = SingleLRDataset(root_lr=args.lr_data_path, img_size=args.img_size)
        else:
            print(f"Loading HR-Only Test Dataset from {args.hr_data_path}")
            dataset_val = HROnlyDataset(root_hr=args.hr_data_path, img_size=args.img_size)

        if args.distributed:
            if len(dataset_val) % num_tasks != 0:
                print("Warning: distributed inference will pad a dataset whose size is not divisible by the number of workers.")
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False,
            )
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)

        data_loader_val = torch.utils.data.DataLoader(
            dataset_val, sampler=sampler_val, batch_size=args.eval_bsz,
            num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=False,
        )

    # Frozen KL-VAE tokenizer.
    vae = AutoencoderKL(embed_dim=args.vae_embed_dim, ch_mult=(1, 1, 2, 2, 4), ckpt_path=args.vae_path).cuda().eval()
    for param in vae.parameters():
        param.requires_grad = False

    vae_param_stats = misc.count_parameters(vae)
    if log_writer is not None:
        log_writer.add_scalar('params/vae_total_millions', vae_param_stats["total"] / 1e6, 0)
        log_writer.add_scalar('params/vae_trainable_millions', vae_param_stats["trainable"] / 1e6, 0)

    model = mar.__dict__[args.model](
        img_size=args.img_size, vae_stride=args.vae_stride, patch_size=args.patch_size,
        vae_embed_dim=args.vae_embed_dim, mask_ratio_min=args.mask_ratio_min,
        attn_dropout=args.attn_dropout, proj_dropout=args.proj_dropout,
        diffloss_d=args.diffloss_d, diffloss_w=args.diffloss_w,
        timestep_respacing=args.timestep_respacing, diffusion_batch_mul=args.diffusion_batch_mul,
        grad_checkpointing=args.grad_checkpointing, mse_weight=args.mse_weight,
        use_lr_inject=args.use_lr_inject, lr_inject_layers=args.lr_inject_layers,
        lr_inject_cond_source=args.lr_inject_cond_source, use_rope=args.use_rope,
        use_mse_loss=args.use_mse_loss, use_dynamic_inference=args.use_dynamic_inference,
        drift_threshold_start=args.drift_threshold_start, drift_threshold_end=args.drift_threshold_end,
        drift_ramp_rounds=args.drift_ramp_rounds, min_commit_fraction=args.min_commit_fraction,
        min_commit_scope=args.min_commit_scope, trajectory_window=args.trajectory_window,
        trajectory_stats_path=args.trajectory_stats_path, drift_verbose=args.drift_verbose,
        cfg_drop_prob=args.cfg_drop_prob,
    )

    print("Model = %s" % str(model))
    param_stats = misc.count_parameters(model)
    print("=" * 40)
    print("Detailed parameter statistics:")
    print(f"  [1] MAR model:              {param_stats['total'] / 1e6:.2f} M")
    print(f"  [2] VAE:                    {vae_param_stats['total'] / 1e6:.2f} M")
    grand_total = param_stats['total'] + vae_param_stats['total']
    grand_trainable = param_stats['trainable'] + vae_param_stats['trainable']
    print("-" * 40)
    print(f"System total:                 {grand_total / 1e6:.2f} M")
    print(f"Total trainable:              {grand_trainable / 1e6:.2f} M")
    print("=" * 40)
    if log_writer is not None:
        log_writer.add_scalar('params/total_millions', param_stats["total"] / 1e6, 0)
        log_writer.add_scalar('params/trainable_millions', param_stats["trainable"] / 1e6, 0)

    model.to(device)
    model_without_ddp = model

    eff_batch_size = args.batch_size * misc.get_world_size()
    print("==============================================")
    print(f"Peak LR: {args.lr:.2e}")
    print(f"Warmup Epochs: {args.warmup_epochs} (Start LR: {args.lr * args.wp0:.2e})")
    print(f"End LR: {args.lr * args.wpe:.2e}")
    print(f"Effective Batch Size: {eff_batch_size}")
    print("==============================================")

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    param_groups = misc.add_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
    loss_scaler = NativeScaler()

    if args.resume:
        ckpt_path = resolve_checkpoint_path(args.resume)
        try:
            checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        except Exception:
            checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)

        if isinstance(checkpoint, dict) and 'model_ema' in checkpoint and 'model' not in checkpoint:
            model_state = checkpoint['model_ema']
            ema_state_dict = checkpoint['model_ema']
        elif isinstance(checkpoint, dict) and 'model' in checkpoint:
            model_state = checkpoint['model']
            ema_state_dict = checkpoint.get('model_ema') or checkpoint['model']
        else:
            model_state = checkpoint
            ema_state_dict = checkpoint

        missing, unexpected = model_without_ddp.load_state_dict(model_state, strict=False)
        if missing or unexpected:
            print(f"Checkpoint loaded with missing keys: {missing} and unexpected keys: {unexpected}")
        if args.evaluate and missing:
            raise RuntimeError(f"Checkpoint {ckpt_path} is missing required model keys: {missing}")

        model_params = list(model_without_ddp.parameters())
        if args.evaluate:
            missing_ema = [n for n, _ in model_without_ddp.named_parameters() if n not in ema_state_dict]
            if missing_ema:
                raise RuntimeError(f"Checkpoint {ckpt_path} is missing EMA parameters: {missing_ema}")
        ema_params = [
            ema_state_dict[name].to(device) if name in ema_state_dict else p.data.clone()
            for name, p in model_without_ddp.named_parameters()
        ]
        print("Loaded checkpoint: %s" % ckpt_path)

        if isinstance(checkpoint, dict) and 'optimizer' in checkpoint and 'epoch' in checkpoint and not args.evaluate:
            optimizer.load_state_dict(checkpoint['optimizer'])
            args.start_epoch = checkpoint['epoch'] + 1
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])
            print("With optim & sched!")
        del checkpoint
    else:
        model_params = list(model_without_ddp.parameters())
        ema_params = copy.deepcopy(model_params)
        print("Training from scratch")

    if args.evaluate:
        torch.cuda.empty_cache()
        is_paired_mode = args.paired_test or args.only_lr_test
        evaluate(
            model_without_ddp, vae, ema_params, args,
            data_loader=data_loader_val, use_ema=True, paired_mode=is_paired_mode,
        )
        return

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_one_epoch(
            model, vae, model_params, ema_params, data_loader_train,
            optimizer, device, epoch, loss_scaler, log_writer=log_writer, args=args,
        )

        if epoch % args.save_last_freq == 0 or epoch + 1 == args.epochs:
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch, ema_params=ema_params, epoch_name="last",
            )

        long_term_freq = 50
        if (epoch % long_term_freq == 0 and epoch > 0) or epoch + 1 == args.epochs:
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch, ema_params=ema_params, epoch_name=str(epoch),
            )

        if misc.is_main_process():
            try:
                all_files = glob.glob(os.path.join(args.output_dir, 'checkpoint-*.pth'))
                long_term_ckpts = []
                for p in all_files:
                    fname = os.path.basename(p)
                    if 'last' in fname or 'best' in fname:
                        continue
                    try:
                        e_num = int(fname.replace('checkpoint-', '').replace('.pth', ''))
                        if e_num % long_term_freq == 0:
                            long_term_ckpts.append((e_num, p))
                    except ValueError:
                        continue

                long_term_ckpts.sort(key=lambda x: x[0], reverse=True)
                keep_num = 2
                if len(long_term_ckpts) > keep_num:
                    for _, p_to_remove in long_term_ckpts[keep_num:]:
                        os.remove(p_to_remove)
                        print(f"[Auto-Clean] Removed old long-term checkpoint: {os.path.basename(p_to_remove)}")
            except Exception as e:
                print(f"Error during checkpoint cleanup: {e}")

        if misc.is_main_process() and log_writer is not None:
            log_writer.flush()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if args.log_dir is None:
        args.log_dir = args.output_dir
    main(args)
