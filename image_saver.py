import torch
import torchvision
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

def create_image_grid(
    images,
    nrow: int = 8,
    normalize: bool = True,
    value_range = (-1, 1),
    padding: int = 2,
    pad_value: float = 0.0,
    show: bool = False,
    save_path: str | None = None,
):
    grid = make_grid(
        images,
        nrow=nrow,
        normalize=normalize,
        value_range=value_range,
        padding=padding,
        pad_value=pad_value,
    )

    grid_np = grid.detach().cpu().numpy().transpose(1, 2, 0)

    grid_np = np.clip(grid_np, 0.0, 1.0)

    grid_pil = Image.fromarray((grid_np * 255).astype(np.uint8))

    if save_path is not None:
        grid_pil.save(save_path)
        print(f"Saved image grid to {save_path}")

    if show:
        plt.figure(figsize=(12, 12))
        plt.imshow(grid_np)
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    return grid_pil


def create_comparison_grid(image_groups, labels=None, nrow=8, normalize=True, 
                          value_range=(-1, 1), save_path=None, show=True):
    
    all_images = torch.cat(image_groups, dim=0)
    
    grid = make_grid(all_images, nrow=nrow, normalize=normalize, 
                     value_range=value_range, padding=2, pad_value=1)
    
    grid_np = grid.cpu().numpy().transpose(1, 2, 0)
    grid_np = np.clip(grid_np, 0, 1)
    
    grid_pil = Image.fromarray((grid_np * 255).astype(np.uint8))
    
    if save_path:
        grid_pil.save(save_path)
        print(f"Saved comparison grid to {save_path}")
    
    if show:
        fig, ax = plt.subplots(figsize=(15, 3 * len(image_groups)))
        ax.imshow(grid_np)
        ax.axis('off')
        
        if labels:
            num_images = image_groups[0].shape[0]
            height = grid_np.shape[0]
            group_height = height / len(image_groups)
            
            for i, label in enumerate(labels):
                y_pos = (i + 0.5) * group_height
                ax.text(-50, y_pos, label, fontsize=12, ha='right', va='center',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.show()
    
    return grid_pil


def save_image_grid(images, save_path, nrow=8, normalize=True, value_range=(-1, 1)):
    
    torchvision.utils.save_image(
        images, 
        save_path, 
        nrow=nrow, 
        normalize=normalize, 
        value_range=value_range,
        padding=2
    )
    print(f"Saved to {save_path}")

def interleave_triplets(t1: torch.Tensor,
                        t2: torch.Tensor,
                        t3: torch.Tensor) -> torch.Tensor:
    
    assert t1.shape == t2.shape == t3.shape, "shapes must match"
    assert t1.dim() == 4, "expected (n,3,32,32)"

    n = t1.shape[0]

    stacked = torch.stack([t1, t2, t3], dim=0)

    swapped = stacked.transpose(0, 1)

    out = swapped.reshape(n * 3, *t1.shape[1:])

    return out


def interleave_two_tensors(t1: torch.Tensor,
                        t2: torch.Tensor) -> torch.Tensor:

    assert t1.shape == t2.shape, "shapes must match"
    assert t1.dim() == 4, "expected (n,3,32,32)"

    n = t1.shape[0]

    stacked = torch.stack([t1, t2], dim=0)

    swapped = stacked.transpose(0, 1)

    out = swapped.reshape(n * 2, *t1.shape[1:])

    return out

def interleave_four_tensors(t1: torch.Tensor,
                        t2: torch.Tensor,
                        t3: torch.Tensor,
                        t4: torch.Tensor) -> torch.Tensor:

    assert t1.shape == t2.shape == t3.shape == t4.shape, "shapes must match"
    assert t1.dim() == 4, "expected (n,3,32,32)"

    n = t1.shape[0]

    stacked = torch.stack([t1, t2, t3, t4], dim=0)

    swapped = stacked.transpose(0, 1)

    out = swapped.reshape(n * 4, *t1.shape[1:])

    return out

def make_label_image_batch(
    labels: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:

    cifar10_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck", "None"
    ]

    imgs = []
    labels_cpu = labels.detach().to("cpu")

    font = ImageFont.load_default()

    for lbl in labels_cpu.tolist():
        if 0 <= lbl < len(cifar10_names):
            text = cifar10_names[lbl]
        else:
            text = str(lbl)

        canvas = Image.new("RGB", (32, 32), color=(255, 255, 255))
        draw = ImageDraw.Draw(canvas)

        try:
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
        except AttributeError:
            tw, th = font.getsize(text)

        x = max(0, (32 - tw) // 2)
        y = max(0, (32 - th) // 2)

        draw.text((x, y), text, fill=(0, 0, 0), font=font)

        arr = torch.ByteTensor(
            torch.ByteStorage.from_buffer(canvas.tobytes())
        ).view(32, 32, 3)

        img_t = arr.permute(2, 0, 1).float() / 255.0

        imgs.append(img_t)

    batch = torch.stack(imgs, dim=0).to(device)
    return batch