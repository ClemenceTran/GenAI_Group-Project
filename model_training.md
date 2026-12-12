# Part 2 – Model and Training: Fashion-MNIST DDPM

## Overview

This part of the MSc2 Generative AI capstone project implements and trains a Denoising Diffusion Probabilistic Model (DDPM) from scratch using the Fashion-MNIST dataset.

The objective is to train a diffusion model that learns to generate new grayscale clothing images by progressively learning to reverse a noise-adding process.

The model is implemented in PyTorch and trained using a Google Colab NVIDIA T4 GPU.

## Dataset

- **Dataset:** Fashion-MNIST
- **Image format:** Grayscale images
- **Image dimensions:** 28 × 28 pixels (subject to the preprocessing used by the notebook)
- **Number of classes:** 10
- **Training split:** 60,000 images
- **Test split:** 10,000 images

The model is trained using the official training split. The test split is reserved for evaluation.

## Model Architecture

- **Model type:** Denoising Diffusion Probabilistic Model (DDPM)
- **Neural network:** U-Net
- **Framework:** PyTorch
- **Training approach:** From scratch, with randomly initialized weights
- **Diffusion timesteps:** 1,000

The U-Net receives a noisy image and its corresponding diffusion timestep. It predicts the noise present in that image.

## Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.0002 (2e-4) |
| Loss function | Mean Squared Error (MSE) |
| Batch size | 128 |
| Number of epochs | 10 |
| Diffusion timesteps | 1,000 |
| GPU | NVIDIA T4 (Google Colab) |

## Training Objective

During training, Gaussian noise is added to the original images according to a randomly selected diffusion timestep.

The model learns to predict the noise that was added.

The training objective is:

`L = MSE(predicted_noise, actual_noise)`

This allows the network to learn the denoising process required for image generation.

## Training Results

The first completed epoch produced the following result:

| Metric | Result |
|---|---:|
| Epoch | 1 / 10 |
| Training MSE | 0.03766 |
| Epoch duration | 1.18 minutes |

Training time and loss values for the remaining epochs will be added after training is complete.

**Note:** Training loss alone does not establish image-generation quality. Generated samples, diversity, and generation speed must also be evaluated.

## Checkpoints

The trained model and optimizer state are saved after each completed epoch.

Checkpoint location:

`checkpoints/fashion_mnist_ddpm_unet.pt`

The checkpoint contains:
- Model state dictionary
- Optimizer state dictionary
- Completed epoch count
- Number of diffusion timesteps
- Random seed
- Training loss history

This allows the trained model to be shared and supports resuming training.

## Repository Contents

```text
fashion-mnist-ddpm/
│
├── notebooks/
│   └── ddpm_training.ipynb
│
├── checkpoints/
│   └── fashion_mnist_ddpm_unet.pt
│
├── README.md
└── requirements.txt
```

## Reproducibility

The notebook contains the implementation and training procedure. The random seed, package versions, GPU configuration, and training settings should be documented to support reproducibility.

The checkpoint can be loaded to reuse the trained model without training it again.

## Scope of This Contribution

This contribution focuses on:
- DDPM implementation and U-Net architecture.
- Forward diffusion and noise addition.
- Noise-prediction training objective.
- Model optimisation and training.
- Checkpoint saving and model handover.

Sampling experiments, image quality, diversity, and computational-cost evaluation should be documented alongside the corresponding project experiments.

## Project

**MSc2 Generative AI Capstone – One Model, Three Clients**