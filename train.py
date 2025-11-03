from UnetDenoiser import UnetDenoiser
from Diffusion import DDPM
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
import os
import shutil
from datetime import datetime
import json

from image_saver import (
    save_image_grid,
    interleave_triplets,
    interleave_two_tensors,
    make_label_image_batch,
    interleave_four_tensors,
)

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
    ])
    val_tf = T.Compose([
        T.ToTensor(),
    ])

    train_full = torchvision.datasets.CIFAR10(
        root=root,
        train=True,
        download=True,
        transform=train_tf,
    )
    val_full = torchvision.datasets.CIFAR10(
        root=root,
        train=False,
        download=True,
        transform=val_tf,
    )

    small_indices = list(range(min(limit_train, len(train_full))))
    train_small = Subset(train_full, small_indices)

    if distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_small)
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
    return train_loader, val_loader, None, num_classes


if __name__ == "__main__":

    RESUME_FROM_BEST = False

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    os.makedirs('./images', exist_ok=True)
    os.makedirs('./logs', exist_ok=True)
    os.makedirs('./best', exist_ok=True)

    num_classes = 10

    unet = UnetDenoiser(
        image_channels=3, 
        model_channels=128, 
        dropout=0.1,
        num_classes=num_classes + 1  # +1 for the None label
    ).to(device)

    diffusion = DDPM(
        model=unet,
        timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        num_labels=num_classes,
        label_dropout_prob=0.2,
        device=device
    )

    epochs = 1000
    batch_size = 64
    train_loader, val_loader, _, _ = get_small_cifar10_loaders(
        batch_size=batch_size,
        root='./data',
        num_workers=8,
        distributed=False,
        limit_train=1000000,
    )

    optimizer = torch.optim.Adam(diffusion.model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )

    start_epoch = 0
    best_loss = float('inf')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f'./logs/training_log_{timestamp}.txt'

    if RESUME_FROM_BEST:
        metadata_path = './best/metadata.json'
        if os.path.exists(metadata_path):
            print("="*60)
            print("RESUMING FROM BEST CHECKPOINT")
            print("="*60)

            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

            checkpoint_path = metadata['checkpoint_path']

            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=device)
                diffusion.model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                start_epoch = checkpoint['epoch']
                best_loss = checkpoint['loss']

                print(f"Loaded checkpoint from epoch {start_epoch}")
                print(f"Best loss: {best_loss:.4f}")
                print(f"Resuming from epoch {start_epoch + 1}")

                log_file = metadata['log_file']
                print(f"Continuing log file: {log_file}")

                with open(log_file, 'a') as f:
                    f.write("\n" + "="*50 + "\n")
                    f.write(f"RESUMED TRAINING at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(f"Resuming from epoch {start_epoch + 1}\n")
                    f.write(f"Best loss so far: {best_loss:.4f}\n")
                    f.write("="*50 + "\n\n")

                print("="*60)
            else:
                print(f"Warning: Checkpoint file not found at {checkpoint_path}")
                print("Starting training from scratch...")
                RESUME_FROM_BEST = False
        else:
            print("Warning: No metadata.json found in ./best folder")
            print("Starting training from scratch...")
            RESUME_FROM_BEST = False

    if not RESUME_FROM_BEST:
        with open(log_file, 'w') as f:
            f.write(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Device: {device}\n")
            f.write(f"Epochs: {epochs}\n")
            f.write(f"Batch size: {batch_size}\n")
            f.write(f"Initial LR: {optimizer.param_groups[0]['lr']}\n")
            f.write(f"Num classes: {num_classes}\n")
            f.write(f"Label dropout prob: {diffusion.label_dropout_prob}\n")
            f.write("="*50 + "\n\n")

    for epoch in range(start_epoch, epochs):
        diffusion.model.train()
        total_loss = 0.0

        for batch_idx, (data, labels) in enumerate(train_loader):
            data = data.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            loss, x_0, x_t, x_0_pred = diffusion.training_loss(
                data,
                labels=labels,
                return_x0_pred=True
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f} - LR: {current_lr:.6f}")

        with open(log_file, 'a') as f:
            f.write(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - LR: {current_lr:.6f}\n")

        scheduler.step()

        
        # Best model check and save
        if avg_loss < best_loss:
            best_loss = avg_loss

            for file in os.listdir('./best'):
                file_path = os.path.join('./best', file)
                try:
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
                except Exception as e:
                    print(f"Error deleting {file_path}: {e}")

            best_model_path = f'./best/best_model_epoch_{epoch+1}_loss_{avg_loss:.4f}.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': diffusion.model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_loss,
            }, best_model_path)

            best_log_path = f'./best/training_log_until_epoch_{epoch+1}.txt'
            shutil.copy2(log_file, best_log_path)

            metadata = {
                'epoch': epoch + 1,
                'loss': avg_loss,
                'learning_rate': current_lr,
                'checkpoint_path': best_model_path,
                'log_file': log_file,
                'best_log_copy': best_log_path,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'device': device,
                'batch_size': batch_size,
                'total_epochs': epochs,
                'num_classes': num_classes,
                'label_dropout_prob': diffusion.label_dropout_prob,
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
                f'./best/best_train_epoch_{epoch+1}.png',
                nrow=4,
            )

            diffusion.model.eval()
            with torch.no_grad():
                sample_labels = torch.randint(
                    0, num_classes + 1, (16,),
                    device=device
                )
                sample_label_images = make_label_image_batch(sample_labels, device)

                samples = diffusion.sample(
                    batch_size=16,
                    channels=3,
                    image_size=32,
                    labels=sample_labels
                )

                best_sample_grid = interleave_two_tensors(
                    sample_label_images.cpu(),
                    samples.cpu()
                )
                save_image_grid(
                    best_sample_grid,
                    f'./best/best_samples_epoch_{epoch+1}.png',
                    nrow=2,
                )

            log_message = (
                f"New best model saved at epoch {epoch+1} "
                f"with loss {avg_loss:.4f}"
            )
            print(f">>> {log_message}")
            with open(log_file, 'a') as f:
                f.write(f">>> {log_message}\n")

        # Periodic Snapshot
        if (epoch + 1) % 10 == 0:
            train_res = interleave_triplets(
                x_0.cpu(),
                x_t.cpu(),
                x_0_pred.cpu()
            )
            save_image_grid(
                train_res,
                f'./images/train_epoch_{epoch+1}.png',
                nrow=3,
            )

            diffusion.model.eval()
            with torch.no_grad():
                sample_labels = torch.randint(
                    0, num_classes,
                    (16,),
                    device=device
                )
                sample_label_images = make_label_image_batch(sample_labels, device)

                samples = diffusion.sample(
                    batch_size=16,
                    channels=3,
                    image_size=32,
                    labels=sample_labels
                )

                sample_grid = interleave_two_tensors(
                    sample_label_images.cpu(),
                    samples.cpu()
                )
                save_image_grid(
                    sample_grid,
                    f'./images/samples_epoch_{epoch+1}.png',
                    nrow=2,
                )

                if num_classes == 10:
                    class_labels = torch.arange(num_classes, device=device).repeat_interleave(2)
                    class_label_images = make_label_image_batch(class_labels, device)

                    class_samples = diffusion.sample(
                        batch_size=num_classes * 2,
                        channels=3,
                        image_size=32,
                        labels=class_labels
                    )

                    class_grid = interleave_two_tensors(
                        class_label_images.cpu(),
                        class_samples.cpu()
                    )
                    save_image_grid(
                        class_grid,
                        f'./images/class_samples_epoch_{epoch+1}.png',
                        nrow=2,
                    )

    with open(log_file, 'a') as f:
        f.write("\n" + "="*50 + "\n")
        f.write(f"Training completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Best loss achieved: {best_loss:.4f}\n")

    print(f"\nTraining completed! Best loss: {best_loss:.4f}")
    print(f"Logs saved to: {log_file}")
