"""Training and evaluation loops for DriftIR."""

import copy
import math
import os
import sys
import time
from typing import Iterable

import cv2
import numpy as np
import torch

from dataset.codeformer_face import CodeFormerDegradation
import util.lr_sched as lr_sched
import util.misc as misc


def update_ema(target_params, source_params, rate=0.99):
    """Update target EMA parameters in-place toward source parameters."""
    for targ, src in zip(target_params, source_params):
        targ.detach().mul_(rate).add_(src, alpha=1 - rate)


def train_one_epoch(model, vae, model_params, ema_params,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler,
                    log_writer=None, args=None):
    """Run one training epoch with online degradation and EMA updates."""
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    num_steps_per_epoch = len(data_loader)
    if args.steps_per_epoch > 0 and args.steps_per_epoch < len(data_loader):
        num_steps_per_epoch = args.steps_per_epoch

    degradation_model = CodeFormerDegradation()
    gate_multiplier = 1.0

    for data_iter_step, (samples_hr, _, _) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        if args.steps_per_epoch > 0 and data_iter_step >= args.steps_per_epoch:
            break

        lr_sched.adjust_learning_rate(optimizer, data_iter_step / num_steps_per_epoch + epoch, args)

        samples_hr = samples_hr.to(device, non_blocking=True)
        samples_lr = degradation_model(samples_hr, scale=None).to(device, non_blocking=True)

        with torch.no_grad():
            x_hr = vae.encode(samples_hr).sample().mul_(0.2325)
            x_lr = vae.encode(samples_lr).sample().mul_(0.2325)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            loss, loss_diff, loss_mse = model(x_hr, x_lr, gate_multiplier=gate_multiplier)
            loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss_scaler(loss, optimizer, clip_grad=args.grad_clip, parameters=model.parameters(), update_grad=True)
        optimizer.zero_grad()

        update_ema(ema_params, model_params, rate=args.ema_rate)

        metric_logger.update(loss=loss_value)
        metric_logger.update(loss_diff=loss_diff.item())
        metric_logger.update(loss_mse=loss_mse.item())

        if args.use_lr_inject:
            model_ref = model.module if hasattr(model, "module") else model
            metric_logger.update(lr_inject_gate_mean=model_ref.get_lr_inject_gate_mean())
            metric_logger.update(lr_inject_gate_multiplier=gate_multiplier)

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        loss_diff_mean = misc.all_reduce_mean(loss_diff.item())
        loss_mse_mean = misc.all_reduce_mean(loss_mse.item())
        if log_writer is not None:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('train_loss_diff', loss_diff_mean, epoch_1000x)
            log_writer.add_scalar('train_loss_mse', loss_mse_mean, epoch_1000x)
            log_writer.add_scalar('lr', lr, epoch_1000x)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def evaluate(model_without_ddp, vae, ema_params, args, data_loader, use_ema=True, paired_mode=False):
    """Run restoration inference, save outputs, and record per-image round statistics."""
    torch.cuda.empty_cache()
    prev_training_mode = model_without_ddp.training
    model_without_ddp.eval()

    dynamic_inference = model_without_ddp.use_dynamic_inference
    schedule_name = "trajectory" if dynamic_inference else f"ariter{args.num_iter}"
    save_folder = os.path.join(
        args.output_dir,
        "{}-diffsteps{}-temp{}".format(schedule_name, args.timestep_respacing, args.temperature),
    )
    if use_ema:
        save_folder = save_folder + "_ema"
    if args.evaluate:
        save_folder = save_folder + "_evaluate"
    print("Save to:", save_folder)

    if misc.get_rank() == 0:
        os.makedirs(save_folder, exist_ok=True)

    if use_ema:
        model_state_dict = copy.deepcopy(model_without_ddp.state_dict())
        ema_state_dict = copy.deepcopy(model_without_ddp.state_dict())
        for i, (name, _value) in enumerate(model_without_ddp.named_parameters()):
            assert name in ema_state_dict
            ema_state_dict[name] = ema_params[i]
        print("Switch to ema")
        model_without_ddp.load_state_dict(ema_state_dict)

    sr_save_dir = os.path.join(save_folder, "sr_images")
    hr_save_dir = os.path.join(save_folder, "hr_images")
    print(f"Start inference on {len(data_loader)} batches...")

    total_inference_time = 0.0
    timed_images = 0
    total_rounds = 0
    round_images = 0
    all_rounds = []
    round_records = []
    warmup_batches = 10

    for i, (imgs_hr, imgs_lr, filenames) in enumerate(data_loader):
        imgs_hr = imgs_hr.cuda(args.device, non_blocking=True)
        imgs_lr = imgs_lr.cuda(args.device, non_blocking=True)

        if not paired_mode:
            degradation_model = CodeFormerDegradation()
            imgs_lr = degradation_model(imgs_hr, scale=None if args.evaluate else 4.0)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()

        with torch.inference_mode():
            x_lr = vae.encode(imgs_lr).sample().mul_(0.2325)

        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                sample_kwargs = {
                    "bsz": imgs_lr.shape[0],
                    "x_lr": x_lr,
                    "temperature": args.temperature,
                    "cfg_scale": args.cfg_scale,
                    "return_sampling_stats": True,
                }
                if not dynamic_inference:
                    sample_kwargs["num_iter"] = args.num_iter
                sampled_tokens, sampling_stats = model_without_ddp.sample_tokens(**sample_kwargs)
                sampled_images = vae.decode(sampled_tokens / 0.2325)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()
        batch_time = end_time - start_time
        curr_bsz = imgs_lr.shape[0]

        if not isinstance(sampling_stats, dict):
            raise TypeError("sample_tokens must return per-image sampling statistics")
        steps_per_image = sampling_stats["steps_per_image"]
        if steps_per_image.numel() != curr_bsz:
            raise ValueError("steps_per_image must contain one value for every image in the batch")
        rounds_cpu = steps_per_image.detach().to(torch.int64).cpu()
        batch_mean_rounds = rounds_cpu.float().mean().item()
        batch_max_rounds = int(sampling_stats["rounds_batch_max"])

        total_rounds += rounds_cpu.sum().item()
        round_images += curr_bsz
        all_rounds.extend(rounds_cpu.tolist())
        for j in range(curr_bsz):
            filename = str(filenames[j]) if filenames is not None and len(filenames) > j else f"batch{i}_img{j}"
            round_records.append({"index": len(round_records), "filename": filename, "rounds": int(rounds_cpu[j].item())})

        if i >= warmup_batches:
            total_inference_time += batch_time
            timed_images += curr_bsz

        if misc.get_rank() == 0:
            status = " [timing warmup]" if i < warmup_batches else ""
            print(
                f"[{i}/{len(data_loader)}]{status} "
                f"file: {filenames[0] if len(filenames) > 0 else 'N/A'} | "
                f"batch mean rounds: {batch_mean_rounds:.2f} | "
                f"batch max rounds: {batch_max_rounds} | "
                f"batch time: {batch_time:.3f}s | "
                f"per image: {batch_time / curr_bsz:.3f}s"
            )

        sr_tensor = ((sampled_images + 1) / 2).clamp(0, 1).float()
        hr_tensor = ((imgs_hr + 1) / 2).clamp(0, 1).float()
        save_sr_hr_images(sr_tensor, hr_tensor, filenames, sr_save_dir, hr_save_dir, i)

        if misc.get_rank() == 0 and round_images > 0 and i == len(data_loader) - 1:
            mean_rounds = total_rounds / round_images
            rounds_np = np.array(all_rounds, dtype=np.float32)
            median_rounds = float(np.median(rounds_np))
            max_rounds = float(np.max(rounds_np))
            std_rounds = float(np.std(rounds_np))

            print("\n" + "=" * 50)
            print("Inference performance:")
            print(f"  - mean outer rounds: {mean_rounds:.2f}")
            print(f"  - median outer rounds: {median_rounds:.2f}")
            print(f"  - max outer rounds: {max_rounds:.0f}")
            print(f"  - outer-round standard deviation: {std_rounds:.2f}")
            print(f"  - images: {round_images}")
            if timed_images > 0:
                mean_time = total_inference_time / timed_images
                print(f"  - timed images: {timed_images}")
                print(f"  - total timed inference: {total_inference_time:.2f}s")
                print(f"  - mean time per timed image: {mean_time:.4f}s")
            print("=" * 50 + "\n")

    if misc.is_dist_avail_and_initialized():
        torch.distributed.barrier()

    if misc.get_rank() == 0 and round_records:
        round_csv_path = os.path.join(save_folder, "round_stats.csv")
        with open(round_csv_path, "w", encoding="utf-8") as f:
            f.write("index,filename,rounds\n")
            for row in round_records:
                filename = str(row["filename"]).replace(",", "_")
                f.write(f'{row["index"]},{filename},{row["rounds"]}\n')
        print(f"Per-image round statistics saved to: {round_csv_path}")

    time.sleep(1)

    if use_ema:
        print("Switch back from ema")
        model_without_ddp.load_state_dict(model_state_dict)

    if prev_training_mode:
        model_without_ddp.train()

    return save_folder


def save_sr_hr_images(sr, hr, filenames, sr_dir, hr_dir, batch_idx):
    """Save restored and reference image tensors in [0, 1] as PNG files."""
    os.makedirs(sr_dir, exist_ok=True)
    os.makedirs(hr_dir, exist_ok=True)

    def to_numpy(x):
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        return (x * 255).byte().cpu().permute(0, 2, 3, 1).numpy()

    sr_np = to_numpy(sr)
    hr_np = to_numpy(hr)

    for idx in range(sr_np.shape[0]):
        base_name = None
        if filenames is not None and len(filenames) > idx:
            base_name = os.path.splitext(os.path.basename(str(filenames[idx])))[0]
        if not base_name:
            base_name = f"batch{batch_idx}_img{idx}"

        sr_path = os.path.join(sr_dir, f"{base_name}.png")
        hr_path = os.path.join(hr_dir, f"{base_name}.png")
        cv2.imwrite(sr_path, cv2.cvtColor(sr_np[idx], cv2.COLOR_RGB2BGR))
        cv2.imwrite(hr_path, cv2.cvtColor(hr_np[idx], cv2.COLOR_RGB2BGR))
