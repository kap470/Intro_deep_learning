from __future__ import annotations

from pathlib import Path

import torch
import torchvision
from torchvision import transforms


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "out"


def main() -> None:
    # ==================== Part 1: Data Download (Provided) ====================
    # Students should run this script first to download MNIST into the data folder.
    # No implementation is required in this file.
    # ==========================================================================
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    train_dataset = torchvision.datasets.MNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = torchvision.datasets.MNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform,
    )

    print(f"MNIST downloaded to: {DATA_DIR}")
    print(f"Training examples: {len(train_dataset)}")
    print(f"Test examples: {len(test_dataset)}")

    # Part 1. explore the data
    print(f"Image shape: {train_dataset[0][0].shape}")
    print(
        f"Pixel range: {train_dataset[0][0].min().item()} to "
        f"{train_dataset[0][0].max().item()}"
    )

    first_three = torch.stack([train_dataset[i][0] for i in range(3)])
    for i in range(3):
        print(f"Image {i}: label = {train_dataset[i][1]}")

    # The dataset is normalized to [-1, 1], so map back to [0, 1] before saving
    torchvision.utils.save_image((first_three + 1) / 2, OUT_DIR / "first_3_images.png", nrow=3)


if __name__ == "__main__":
    main()
