from pathlib import Path

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from models.cnn import SimpleCNN
from schedulers.simple_noise_scheduler import SimpleNoiseScheduler


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "out"
CHECKPOINT_PATH = DATA_DIR / "simple_cnn_diffusion.pth"

# Edit these values if you want a faster or smaller training run.
# This script assumes MNIST has already been downloaded by 0_download_mnist.py.
# Students can inspect the first 3 images from `dataset` and test noise addition
# with `scheduler.add_noise(...)` before the main training loop if desired.
# NUM_STEPS: total number of diffusion steps in the scheduler.
# BETA_START and BETA_END: the scheduler linearly increases the noise level
# from BETA_START to BETA_END across NUM_STEPS steps.
BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 1e-3
NUM_STEPS = 10000
BETA_START = 1e-4
BETA_END = 0.02
HIDDEN_CHANNELS = 256


def main() -> None:
    torch.backends.cudnn.enabled = False
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    # ==================== Part 1: Data Loading and Exploration ====================
    # Students should load the MNIST training dataset here.
    # Students should also inspect:
    # 1. len(dataset)
    # 2. dataset[0][0].shape
    # 3. the first 3 images, e.g. dataset[i][0] for i in range(3)
    # They may save the first 3 images with torchvision.utils.save_image(...)
    # or plot them with matplotlib and then place the results in README.md.
    # ============================================================================

    dataset = torchvision.datasets.MNIST(
    root=DATA_DIR, train=True, download=False, transform=transform
    )
    print("Number of training samples:", len(dataset))
    print("Image shape:", dataset[0][0].shape)
    print("Pixel range:", dataset[0][0].min().item(), "to", dataset[0][0].max().item())
    first_three = torch.stack([dataset[i][0] for i in range(3)])
    for i in range(3):
        print(f"Image {i}: label = {dataset[i][1]}")
    torchvision.utils.save_image(
        (first_three + 1) / 2, OUT_DIR / "first_3_images.png", nrow=3
    )

    data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # ==================== Part 2: Demonstrate Noise Adding ====================
    # Students should reuse the first 3 images from Part 1 in this section.
    # Suggested operations:
    # 1. sample Gaussian noise with torch.randn_like(...)
    # 2. choose timesteps with torch.tensor([...]) or similar
    # 3. call scheduler.add_noise(first_three_images, timesteps, noise)
    # 4. save or plot the noisy images and compare them with the clean images
    # =========================================================================
    # The scheduler controls how much noise is added at each diffusion step.
    # num_steps: total number of forward/reverse diffusion steps
    # beta_start: noise level at the beginning of the schedule
    # beta_end: noise level at the end of the schedule

    scheduler = SimpleNoiseScheduler(
        num_steps=NUM_STEPS, beta_start=BETA_START, beta_end=BETA_END, device=device
    )

    demo_steps = [t for t in [10, 50, 100, 250, 500, 1000, 2000] if t < NUM_STEPS]
    rows = [(first_three + 1) / 2]
    for t in demo_steps:
        imgs = first_three.to(device)
        noise = torch.randn_like(imgs)
        timesteps = torch.full((3,), t, device=device, dtype=torch.long)
        noisy = scheduler.add_noise(imgs, timesteps, noise)
        rows.append(((noisy.cpu() + 1) / 2).clamp(0, 1))
    torchvision.utils.save_image(torch.cat(rows), OUT_DIR / "noise_demo.png", nrow=3)

    # ==================== Part 3: Instantiate Model, Loss, Optimizer ====================
    # Students should understand how the model, optimizer, and loss function
    # are created before training starts.
    # ====================================================================================
    
    model = SimpleCNN(hidden_channels=HIDDEN_CHANNELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    loss_history: list[float] = []

    # ==================== Part 3: Training Loop ====================
    # Students should follow the main diffusion training steps in this loop:
    # 1. sample noise
    # 2. sample timesteps
    # 3. add noise to clean images
    # 4. predict the noise with the CNN
    # 5. compute MSE loss
    # 6. backpropagate and update the model
    # ===============================================================
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, _ in data_loader:
            images = images.to(device)
            noise = torch.randn_like(images)
            timesteps = torch.randint(0, NUM_STEPS, (images.size(0),), device=device)
            noisy_images = scheduler.add_noise(images, timesteps, noise)

            predicted_noise = model(noisy_images)
            loss = loss_fn(predicted_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(dataset)
        loss_history.append(epoch_loss)
        print(f"Epoch {epoch}/{EPOCHS} - loss: {epoch_loss:.6f}")

    # ==================== Part 3: Save the Model Checkpoint ====================
    # Students must save the trained weights and the scheduler/model settings
    # needed later for inference:
    # - model_state_dict
    # - hidden_channels
    # - num_steps
    # - beta_start
    # - beta_end
    # ==========================================================================
    
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_steps": NUM_STEPS,
            "hidden_channels": HIDDEN_CHANNELS,
            "beta_start": BETA_START,
            "beta_end": BETA_END,
            "uses_timestep_conditioning": False,
        },
        CHECKPOINT_PATH,
    )
    
    with open(OUT_DIR / "loss_history.csv", "w", encoding="utf-8") as file_obj:
        file_obj.write("epoch,loss\n")
        for epoch, loss_value in enumerate(loss_history, start=1):
            file_obj.write(f"{epoch},{loss_value:.8f}\n")

    print(f"Saved checkpoint to: {CHECKPOINT_PATH}")
    print(f"Saved loss history to: {OUT_DIR / 'loss_history.csv'}")


if __name__ == "__main__":
    main()
