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
EPOCHS = 80
LEARNING_RATE = 1e-3
NUM_STEPS = 10000
BETA_START = 1e-4
BETA_END = 0.02
HIDDEN_CHANNELS = 256


def main() -> None:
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
    # ******************* REMOVE THIS SOLUTION BLOCK BEFORE SENDING TO STUDENTS *******************

    # TODO 1: add code to load the data that you have downloaded

    # ******************* END REMOVE BLOCK ********************************************************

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
    # ******************* REMOVE THIS SOLUTION BLOCK BEFORE SENDING TO STUDENTS *******************

    # TODO 2: use the NUM_STEPS, BETA_START, BETA_END, and device to initialize a schedular 
    #         using the given SimpleNoiseSchedular class

    # ******************* END REMOVE BLOCK ********************************************************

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
    # ******************* REMOVE THIS SOLUTION BLOCK BEFORE SENDING TO STUDENTS *******************
    
    # TODO 3: add your training code 

    # ******************* END REMOVE BLOCK ********************************************************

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
