import math
from copy import deepcopy
from datetime import datetime
import json
import os
import shutil

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image
from cleanfid import fid

from UnetDenoiser import UnetDenoiser
from Diffusion import DDPM
from image_saver import (
    save_image_grid,
    interleave_triplets,
    interleave_two_tensors,
    make_label_image_batch,
    interleave_four_tensors,
)


def setup_distributed():
    if "WORLD_SIZE" not in os.environ or int(os.environ["WORLD_SIZE"]) == 1:
        return False, 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")

    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    dist.init_process_group(backend="nccl", init_method="env://")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    return True, rank, world_size, device


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def get_small_cifar10_loaders(
    batch_size: int,
    root: str,
    num_workers: int,
    distributed: bool,
    limit_train: int = 1000,
):
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    val_tf = T.Compose([
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_full = torchvision.datasets.CIFAR10(
        root=root,
        train=True,
        download=(not os.path.exists(os.path.join(root, "cifar-10-batches-py"))),
        transform=train_tf,
    )
    val_full = torchvision.datasets.CIFAR10(
        root=root,
        train=False,
        download=False,
        transform=val_tf,
    )

    small_indices = list(range(min(limit_train, len(train_full))))
    train_small = Subset(train_full, small_indices)

    if distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_small, shuffle=True
        )
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_full, shuffle=False
        )
        shuffle_train = False
        shuffle_val = False
    else:
        train_sampler = None
        val_sampler = None
        shuffle_train = True
        shuffle_val = False

    train_loader = DataLoader(
        train_small,
        batch_size=batch_size,
        shuffle=shuffle_train,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_full,
        batch_size=batch_size,
        shuffle=shuffle_val,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    num_classes = 10
    return train_loader, val_loader, train_sampler, num_classes


def update_ema(model: torch.nn.Module, ema_model: torch.nn.Module, decay: float):
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema_model.state_dict().items():
            v.copy_(v * decay + msd[k] * (1.0 - decay))


@torch.no_grad()
def compute_fid_for_ema(
    diffusion: DDPM,
    ema_model: torch.nn.Module,
    num_classes: int,
    epoch: int,
    device: torch.device,
    n_samples: int = 2000,
    steps: int = 200,
) -> float:
    ema_model.eval()

    out_dir = f"./best/fid_samples_epoch_{epoch}"
    os.makedirs(out_dir, exist_ok=True)

    diffusion_ema = DDPM(
        model=ema_model,
        timesteps=diffusion.timesteps,
        beta_start=diffusion.betas[0].item(),
        beta_end=diffusion.betas[-1].item(),
        num_labels=num_classes,
        label_dropout_prob=0.0,
        device=device,
    )

    batch_size = 100
    n_generated = 0

    while n_generated < n_samples:
        cur_bs = min(batch_size, n_samples - n_generated)
        labels = torch.randint(0, num_classes, (cur_bs,), device=device)

        imgs = diffusion_ema.ddim_sample(
            batch_size=cur_bs,
            channels=3,
            image_size=32,
            eta=0.0,
            steps=steps,
            labels=labels,
        )
        imgs = (imgs.clamp(-1.0, 1.0) + 1.0) / 2.0

        for i in range(cur_bs):
            idx = n_generated + i
            fn = os.path.join(out_dir, f"{idx:05d}.png")
            save_image(imgs[i], fn)

        n_generated += cur_bs
        print(f"[FID gen] {n_generated}/{n_samples}", end="\r")
    print()

    fid_score = fid.compute_fid(
        out_dir,
        dataset_name="cifar10",
        dataset_res=32,
        dataset_split="train",
        mode="clean",
    )
    return float(fid_score)


if __name__ == "__main__":

    is_distributed, rank, world_size, device = setup_distributed()
    is_main = (rank == 0)
    if is_main:
        print(f"Distributed: {is_distributed}, world_size: {world_size}")
        print(f"Using device: {device}")

    os.makedirs('./images', exist_ok=True)
    os.makedirs('./logs', exist_ok=True)
    os.makedirs('./best', exist_ok=True)

    num_classes = 10

    unet_raw = UnetDenoiser(
        image_channels=3,
        model_channels=128,
        dropout=0.1,
        num_classes=num_classes + 1,  # +1 for the None label
    ).to(device)

    if is_distributed:
        unet = DDP(
            unet_raw,
            device_ids=[device.index],
            output_device=device.index,
            find_unused_parameters=False,
        )
    else:
        unet = unet_raw

    diffusion = DDPM(
        model=unet,
        timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        num_labels=num_classes,
        label_dropout_prob=0.2,
        device=device,
    )

    ema_decay = 0.9999
    ema_model = deepcopy(unet_raw).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    total_steps = 800_000
    base_global_batch = 512
    if is_distributed:
        per_gpu_batch = max(1, base_global_batch // world_size)
    else:
        per_gpu_batch = base_global_batch

    batch_size = per_gpu_batch

    if is_main:
        print(f"Global target batch size ~ {base_global_batch}, "
              f"world_size={world_size}, per-GPU batch={batch_size}")

    train_loader, val_loader, train_sampler, _ = get_small_cifar10_loaders(
        batch_size=batch_size,
        root='./data',
        num_workers=8,
        distributed=is_distributed,
        limit_train=1_000_000,
    )

    steps_per_epoch = len(train_loader)
    max_epochs = math.ceil(total_steps / steps_per_epoch)

    optimizer = torch.optim.Adam(
        diffusion.model.parameters(),
        lr=1e-4,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )

    RESUME_FROM_BEST = True
    start_epoch = 0
    global_step = 0
    best_loss = float('inf')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f'./logs/training_log_{timestamp}.txt'

    if RESUME_FROM_BEST:
        metadata_path = './best/metadata.json'
        if os.path.exists(metadata_path):
            if is_main:
                print("=" * 60)
                print("RESUMING FROM BEST CHECKPOINT")
                print("=" * 60)

            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

            checkpoint_path = metadata['checkpoint_path']

            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=device)

                unet_raw.load_state_dict(checkpoint['model_state_dict'])
                if is_distributed:
                    unet.module.load_state_dict(checkpoint['model_state_dict'])
                else:
                    unet.load_state_dict(checkpoint['model_state_dict'])

                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

                start_epoch = checkpoint.get('epoch', 0)
                best_loss = checkpoint.get('loss', float('inf'))
                global_step = checkpoint.get('global_step', start_epoch * steps_per_epoch)

                if 'ema_state_dict' in checkpoint:
                    ema_model.load_state_dict(checkpoint['ema_state_dict'])
                else:
                    ema_model.load_state_dict(unet_raw.state_dict())

                if is_main:
                    print(f"Loaded checkpoint from epoch {start_epoch}")
                    print(f"Best loss: {best_loss:.4f}")
                    print(f"Resuming from epoch {start_epoch + 1}")
                    print(f"Global step (approx): {global_step}")

                    log_file = metadata['log_file']
                    print(f"Continuing log file: {log_file}")

                    with open(log_file, 'a') as f:
                        f.write("\n" + "=" * 50 + "\n")
                        f.write(f"RESUMED TRAINING at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write(f"Resuming from epoch {start_epoch + 1}, global_step {global_step}\n")
                        f.write(f"Best loss so far: {best_loss:.4f}\n")
                        f.write(f"LR reset to {optimizer.param_groups[0]['lr']:.6f} after resume\n")
                        f.write("=" * 50 + "\n\n")

                    print("=" * 60)

                if is_distributed:
                    dist.barrier()
            else:
                if is_main:
                    print(f"Warning: Checkpoint file not found at {checkpoint_path}")
                    print("Starting training from scratch...")
                RESUME_FROM_BEST = False
        else:
            if is_main:
                print("Warning: No metadata.json found in ./best folder")
                print("Starting training from scratch...")
            RESUME_FROM_BEST = False

    if not RESUME_FROM_BEST and is_main:
        with open(log_file, 'w') as f:
            f.write(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Distributed: {is_distributed}, world_size: {world_size}\n")
            f.write(f"Device (rank 0): {device}\n")
            f.write(f"Total steps (target): {total_steps}\n")
            f.write(f"Global batch (approx): {base_global_batch}\n")
            f.write(f"Per-GPU batch: {batch_size}\n")
            f.write(f"Steps per epoch: {steps_per_epoch}\n")
            f.write(f"Max epochs (ceil): {max_epochs}\n")
            f.write(f"Initial LR: {optimizer.param_groups[0]['lr']}\n")
            f.write(f"Num classes: {num_classes}\n")
            f.write(f"Label dropout prob: {diffusion.label_dropout_prob}\n")
            f.write(f"EMA decay: {ema_decay}\n")
            f.write("=" * 50 + "\n\n")

    for epoch in range(start_epoch, max_epochs):
        if is_distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        diffusion.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch_idx, (data, labels) in enumerate(train_loader):
            if global_step >= total_steps:
                break

            data = data.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            loss, x_0, x_t, x_0_pred = diffusion.training_loss(
                data,
                labels=labels,
                return_x0_pred=True
            )
            loss.backward()
            optimizer.step()

            update_ema(unet_raw, ema_model, ema_decay)

            total_loss += loss.item()
            num_batches += 1
            global_step += 1

        if num_batches == 0:
            break

        avg_loss = total_loss / num_batches
        if is_distributed:
            avg_loss_tensor = torch.tensor([avg_loss], device=device)
            dist.all_reduce(avg_loss_tensor, op=dist.ReduceOp.SUM)
            avg_loss = (avg_loss_tensor / world_size).item()

        current_lr = optimizer.param_groups[0]['lr']

        if is_main:
            print(
                f"Epoch [{epoch + 1}/{max_epochs}] "
                f"- Global step: {global_step}/{total_steps} "
                f"- Loss: {avg_loss:.4f} - LR: {current_lr:.6f}"
            )

            with open(log_file, 'a') as f:
                f.write(
                    f"Epoch {epoch + 1}/{max_epochs} - "
                    f"Global step: {global_step}/{total_steps} - "
                    f"Loss: {avg_loss:.4f} - LR: {current_lr:.6f}\n"
                )

        if is_main and (epoch + 1) % 100 == 0:
            best_loss = avg_loss

            for file in os.listdir('./best'):
                file_path = os.path.join('./best', file)
                try:
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
                except Exception as e:
                    print(f"Error deleting {file_path}: {e}")

            best_model_path = f'./best/best_model_epoch_{epoch + 1}_loss_{avg_loss:.4f}.pth'
            torch.save({
                'epoch': epoch + 1,
                'global_step': global_step,
                'model_state_dict': unet_raw.state_dict(),
                'ema_state_dict': ema_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, best_model_path)

            best_log_path = f'./best/training_log_until_epoch_{epoch + 1}.txt'
            shutil.copy2(log_file, best_log_path)

            metadata = {
                'epoch': epoch + 1,
                'global_step': global_step,
                'loss': avg_loss,
                'learning_rate': current_lr,
                'checkpoint_path': best_model_path,
                'log_file': log_file,
                'best_log_copy': best_log_path,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'device': str(device),
                'world_size': world_size,
                'per_gpu_batch': batch_size,
                'steps_per_epoch': steps_per_epoch,
                'total_steps_target': total_steps,
                'num_classes': num_classes,
                'label_dropout_prob': diffusion.label_dropout_prob,
                'ema_decay': ema_decay,
            }

            with open('./best/metadata.json', 'w') as f:
                json.dump(metadata, f, indent=4)

            label_images = make_label_image_batch(labels, device)
            train_res = interleave_four_tensors(
                label_images.cpu(),
                x_0.cpu(),
                x_t.cpu(),
                x_0_pred.cpu()
            )
            save_image_grid(
                train_res,
                f'./best/best_train_epoch_{epoch + 1}.png',
                nrow=4,
            )

            ema_model.eval()
            diffusion_ema = DDPM(
                model=ema_model,
                timesteps=diffusion.timesteps,
                beta_start=diffusion.betas[0].item(),
                beta_end=diffusion.betas[-1].item(),
                num_labels=num_classes,
                label_dropout_prob=0.0,
                device=device,
            )
            with torch.no_grad():
                sample_labels = torch.randint(
                    0, num_classes + 1, (16,),
                    device=device
                )
                sample_label_images = make_label_image_batch(sample_labels, device)

                samples = diffusion_ema.sample(
                    batch_size=16,
                    channels=3,
                    image_size=32,
                    labels=sample_labels
                )

                samples_vis = (samples.clamp(-1.0, 1.0) + 1.0) / 2.0

                best_sample_grid = interleave_two_tensors(
                    sample_label_images.cpu(),
                    samples_vis.cpu()
                )
                save_image_grid(
                    best_sample_grid,
                    f'./best/best_samples_epoch_{epoch + 1}.png',
                    nrow=2,
                )

            log_message = (
                f"New best model saved at epoch {epoch + 1} "
                f"(global_step {global_step}) with loss {avg_loss:.4f}"
            )
            print(f">>> {log_message}")
            with open(log_file, 'a') as f:
                f.write(f">>> {log_message}\n")

        if is_main and (epoch + 1) % 100 == 0:
            print("===================================================")
            print(f"Running periodic FID eval at epoch {epoch + 1} (global_step {global_step})...")
            fid_score = compute_fid_for_ema(
                diffusion=diffusion,
                ema_model=ema_model,
                num_classes=num_classes,
                epoch=epoch + 1,
                device=device,
                n_samples=2000,
                steps=200,
            )
            print(f">>> Periodic FID (EMA, steps=200, n=2000) at epoch {epoch + 1}: {fid_score:.3f}")
            with open(log_file, 'a') as f:
                f.write(
                    f">>> Periodic FID at epoch {epoch + 1} "
                    f"(global_step {global_step}): "
                    f"{fid_score:.3f} (EMA, steps=200, n=2000)\n"
                )
            print("===================================================")

        if is_main and (epoch + 1) % 100 == 0:
            train_res = interleave_triplets(
                x_0.cpu(),
                x_t.cpu(),
                x_0_pred.cpu()
            )
            save_image_grid(
                train_res,
                f'./images/train_epoch_{epoch + 1}.png',
                nrow=3,
            )

            ema_model.eval()
            diffusion_ema = DDPM(
                model=ema_model,
                timesteps=diffusion.timesteps,
                beta_start=diffusion.betas[0].item(),
                beta_end=diffusion.betas[-1].item(),
                num_labels=num_classes,
                label_dropout_prob=0.0,
                device=device,
            )
            with torch.no_grad():
                sample_labels = torch.randint(
                    0, num_classes,
                    (16,),
                    device=device
                )
                sample_label_images = make_label_image_batch(sample_labels, device)

                samples = diffusion_ema.sample(
                    batch_size=16,
                    channels=3,
                    image_size=32,
                    labels=sample_labels
                )

                samples_vis = (samples.clamp(-1.0, 1.0) + 1.0) / 2.0

                sample_grid = interleave_two_tensors(
                    sample_label_images.cpu(),
                    samples_vis.cpu()
                )
                save_image_grid(
                    sample_grid,
                    f'./images/samples_epoch_{epoch + 1}.png',
                    nrow=2,
                )

                if num_classes == 10:
                    class_labels = torch.arange(num_classes, device=device).repeat_interleave(2)
                    class_label_images = make_label_image_batch(class_labels, device)

                    class_samples = diffusion_ema.sample(
                        batch_size=num_classes * 2,
                        channels=3,
                        image_size=32,
                        labels=class_labels
                    )

                    class_samples_vis = (class_samples.clamp(-1.0, 1.0) + 1.0) / 2.0

                    class_grid = interleave_two_tensors(
                        class_label_images.cpu(),
                        class_samples_vis.cpu()
                    )
                    save_image_grid(
                        class_grid,
                        f'./images/class_samples_epoch_{epoch + 1}.png',
                        nrow=2,
                    )

        if global_step >= total_steps:
            if is_main:
                print(f"Reached target total_steps = {total_steps}. Stopping training.")
            break

    if is_main:
        with open(log_file, 'a') as f:
            f.write("\n" + "=" * 50 + "\n")
            f.write(f"Training completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Best loss achieved: {best_loss:.4f}\n")
            f.write(f"Final global_step: {global_step}/{total_steps}\n")

        print(f"\nTraining completed! Best loss: {best_loss:.4f}")
        print(f"Final global_step: {global_step}/{total_steps}")
        print(f"Logs saved to: {log_file}")

    cleanup_distributed()
