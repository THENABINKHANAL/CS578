import os
import json
import time
import argparse

import torch
from torchvision.utils import save_image

from UnetDenoiser import UnetDenoiser
from Diffusion import DDPM

from cleanfid import fid
import numpy as np
import matplotlib.pyplot as plt
from torch_fidelity import calculate_metrics

def load_best_model(device):
    metadata_path = "./best/metadata.json"
    if not os.path.exists(metadata_path):
        raise FileNotFoundError("No ./best/metadata.json found. Train first.")

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    ckpt_path = metadata["checkpoint_path"]
    print(f"Loading best model from: {ckpt_path}")

    num_classes = metadata.get("num_classes", 10)

    unet = UnetDenoiser(
        image_channels=3,
        model_channels=128,
        dropout=0.1,
        num_classes=num_classes + 1,
    ).to(device)

    diffusion = DDPM(
        model=unet,
        timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        num_labels=num_classes,
        label_dropout_prob=0.2,
        device=device,
    )

    ckpt = torch.load(ckpt_path, map_location=device)
    diffusion.model.load_state_dict(ckpt["model_state_dict"])
    diffusion.model.eval()

    return diffusion, num_classes

@torch.no_grad()
def generate_images_for_nfe(
    diffusion,
    num_classes,
    out_dir,
    total_samples=50_000,
    batch_size=200,
    nfe=1000,
    use_ddim=True,
    device="cuda",
):
    os.makedirs(out_dir, exist_ok=True)
    diffusion.model.eval()

    n_generated = 0
    start_time = time.time()

    all_files = []

    while n_generated < total_samples:
        cur_bs = min(batch_size, total_samples - n_generated)

        labels = torch.randint(0, num_classes, (cur_bs,), device=device)

        if use_ddim and nfe < diffusion.timesteps:
            imgs = diffusion.ddim_sample(
                batch_size=cur_bs,
                channels=3,
                image_size=32,
                steps=nfe,
                labels=labels,
                eta=0.0,
            )
        else:
            imgs = diffusion.sample(
                batch_size=cur_bs,
                channels=3,
                image_size=32,
                labels=labels,
            )

        imgs = (imgs.clamp(-1, 1) + 1) / 2

        for i in range(cur_bs):
            idx = n_generated + i
            fn = os.path.join(out_dir, f"{idx:05d}.png")
            save_image(imgs[i], fn)
            all_files.append(fn)

        n_generated += cur_bs

    elapsed = time.time() - start_time
    images_per_sec = total_samples / elapsed

    print(
        f"Generated {total_samples} images for NFE={nfe} "
        f"in {elapsed:.1f}s ({images_per_sec:.1f} img/s)"
    )
    return images_per_sec

def compute_fid_cifar10(gen_dir):
    score = fid.compute_fid(
        gen_dir,
        dataset_name="cifar10",
        dataset_res=32,
        dataset_split="train",
        mode="clean",
    )
    return float(score)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--nfe_list",
        type=int,
        nargs="+",
        default=[1000, 250, 100, 50, 25, 10, 4, 2],
    )
    parser.add_argument("--total_samples", type=int, default=20_000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--out_root", type=str, default="./eval_samples")
    parser.add_argument("--metrics_csv", type=str, default="./eval_metrics_teacher.csv")
    parser.add_argument("--plot_path", type=str, default="./fid_vs_nfe_teacher.png")

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    diffusion, num_classes = load_best_model(device)

    rows = []
    for nfe in args.nfe_list:
        print("=" * 60)
        print(f"Evaluating NFE={nfe}")
        print("=" * 60)

        gen_dir = os.path.join(args.out_root, f"teacher_nfe_{nfe}")
        use_ddim = (nfe < diffusion.timesteps)

        ips = generate_images_for_nfe(
            diffusion=diffusion,
            num_classes=num_classes,
            out_dir=gen_dir,
            total_samples=args.total_samples,
            batch_size=args.batch_size,
            nfe=nfe,
            use_ddim=use_ddim,
            device=device,
        )

        fid_score = compute_fid_cifar10(gen_dir)

        print(
            f"NFE={nfe}  FID={fid_score:.3f}  "
        )

        rows.append({
            "NFE": nfe,
            "FID": fid_score,
            "images_per_sec": ips,
        })

    import csv
    if rows:
        with open(args.metrics_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f"Saved metrics to {args.metrics_csv}")

    # Plot FID vs NFE
    nfes = [r["NFE"] for r in rows]
    fids = [r["FID"] for r in rows]

    plt.figure()
    plt.plot(nfes, fids, marker="o")
    plt.xlabel("NFE (1 UNet forward per step)")
    plt.ylabel("Clean FID-50k (CIFAR-10 train)")
    plt.xscale("log")
    plt.gca().invert_xaxis()
    plt.title("Teacher FID vs NFE")
    plt.tight_layout()
    plt.savefig(args.plot_path, bbox_inches="tight")
    print(f"Saved FID–NFE plot to {args.plot_path}")


if __name__ == "__main__":
    main()
