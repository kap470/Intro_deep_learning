# **Introduction to Deep Learning**
Diffusion Model

## **1. Data Loading and Exploration**
- Training samples: 60000
- Test examples: 10000
- Image shape: torch.Size([1, 28, 28])
- Pixel range after normalization: -1.0 to 1.0
- Labels of first 3 images: (your printed values)

![First 3 images](out/first_3_images.png)


## **2. Demonstrate Noise Adding **
Scheduler: SimpleNoiseScheduler(num_steps=10000, beta_start=1e-4, beta_end=0.02)
Gaussian noise was added to the first 3 training images (labels 5, 0, 4) at
timesteps 10, 50, 100, 250, 500, 1000 and 2000. Rows from top to bottom: clean
images, then t = 10, 50, 100, 250, 500, 1000, 2000.

![Noise demo](out/noise_demo.png)

At t = 10, 50 and 100 the images look almost identical to the
clean ones. At t = 250 and 500
the speckle is clearly visible, but the digits 5, 0 and 4 are still easy to
read. At t = 1000 the noise is heavy and the strokes are only partly visible.
At t = 2000 the images look like random static.

## **3. Define the CNN Model and Training Loop**
Settings: 

| Setting | Value |
|---------|-------|
| Batch size | 128 |
| Epochs | 40 |
| Learning rate | 1e-3 |
| Optimizer | Adam |
| Loss | MSE (`nn.MSELoss()`) |
| Diffusion steps (`NUM_STEPS`) | 10000 |
| `BETA_START` | 1e-4 |
| `BETA_END` | 0.02 |
| Hidden channels | 256 |

![Training loss](out/loss_curve.png)

### Hardware limitations

Training was run locally on an NVIDIA Quadro P1000 (Pascal generation, 4 GB
of memory) under WSL2. cuDNN failed on this setup with the error "GET was
unable to find an engine to execute this computation", so I disabled it with
`torch.backends.cudnn.enabled = False`. PyTorch then used its generic
convolution kernels, which are slower. The combination of a low-memory GPU
and no cuDNN made training slow: 40 epochs took 3 h 55 min of wall-clock time
(`real 235m40s`), or 5.9 minutes per epoch in average.

Because of this, I trained for 40 epochs instead of the 80 in the provided
skeleton. The model may therefore be less converged than the full schedule would produce, and the generated samples may be lower quality than a longer run on a faster GPU would give.
All other settings are listed above.

### Loss behavior

The loss falls very quickly at first, from about 0.048 in epoch 1 to about
0.027 in epoch 2 and about 0.020 by epoch 10. After that it improves slowly
and flattens, reaching about 0.018 by epoch 40. 

## **4. Inference and Reverse Diffusion**
Starting from pure Gaussian noise, the reverse process ran for 10000 steps.
The generated images are essentially black: in the last steps all pixel values
lie between about -1.07 and -0.86 (in the [-1, 1] range), so no digit strokes
were produced. The sampling did not diverge (no NaNs, values stayed bounded).
The model removed the noise but converged to a blank background image.

Starting noise:
![Start](out/starting_noise_3.png)

Generated from those 3 starting points:
![Generated](out/generated_from_3_noise.png)

3x3 grid:
![Grid](out/generated_grid_3x3.png)

## **5. Analysis and interpretation**

The model learned to predict the added noise, but the full
generation pipeline did not produce digits.

- **Loss:** the training MSE dropped from about 0.048 in epoch 1 to about
  0.018 by epoch 40.
- **Noisy examples:** the forward process worked as expected. The digits
  5, 0 and 4 were still readable at t = 250 to 500, and by t = 2000 the images
  looked like static.
- **Generated results:** the generated images are essentially black. See description of results in previous section.

## **6. Use of IA**
I used Claude Sonnet 5.5 (Anthropic, https://claude.ai) for help
implementing the diffusion pipeline abd debugging a cuDNN/GPU error. I ran all code myself, and the results and observations reported
here come from my own runs.