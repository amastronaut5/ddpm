"""Run ancestral DDPM sampling with the epoch-35 MNIST checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from deepinv.models import DiffUNet
from torchvision.utils import save_image

TIMESTEPS = 1000
SNAPSHOT_STEPS = {999, 749, 499, 249, 99, 49, 0}


@torch.inference_mode()
def sample(model, count, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    images = torch.randn(count, 1, 32, 32, device=device, generator=generator)
    betas = torch.linspace(0.0001, 0.02, TIMESTEPS, device=device)
    alphas = 1 - betas
    alpha_bars = alphas.cumprod(dim=0)
    previous = torch.cat((torch.ones_like(alpha_bars[:1]), alpha_bars[:-1]))
    variance = betas * (1 - previous) / (1 - alpha_bars)
    snapshots = {}

    for step in reversed(range(TIMESTEPS)):
        timestep = torch.full((count,), step, device=device, dtype=torch.long)
        predicted_noise = model(images, timestep, type_t="timestep")
        images = (
            images - betas[step] / (1 - alpha_bars[step]).sqrt() * predicted_noise
        ) / alphas[step].sqrt()
        if step > 0:
            noise = torch.randn(images.shape, device=device, generator=generator)
            images = images + variance[step].sqrt() * noise
        if step in SNAPSHOT_STEPS:
            snapshots[step] = images.cpu()

    return images.cpu(), snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    epoch = int(checkpoint["epoch"])
    loss = float(checkpoint["avg_loss"])
    model = DiffUNet(in_channels=1, out_channels=1, pretrained=None)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    del checkpoint
    model.to(device).eval()

    images, snapshots = sample(model, args.samples, args.seed, device)
    args.output.mkdir(parents=True, exist_ok=True)
    save_image(images.clamp(0, 1), args.output / "generated-grid.png", nrow=4)
    for index, image in enumerate(images, 1):
        save_image(image.clamp(0, 1), args.output / f"sample-{index:02d}.png")
    for step, snapshot in snapshots.items():
        save_image(snapshot.clamp(0, 1), args.output / f"step-{step:03d}.png", nrow=4)
    metadata = dict(epoch=epoch, training_loss=loss, seed=args.seed, samples=args.samples,
                    timesteps=TIMESTEPS, device=str(device))
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {args.samples} samples from epoch {epoch} to {args.output}")


if __name__ == "__main__":
    main()
