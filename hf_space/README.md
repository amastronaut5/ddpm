---
title: DDPM MNIST Live
emoji: ✍️
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: 3.12.12
app_file: app.py
---

# DDPM MNIST Live

Generate a handwritten digit from Gaussian noise using Akshat Mehta’s epoch-35 MNIST checkpoint. The DeepInv DiffUNet runs 1,000 ancestral reverse-diffusion steps. Each result includes the seed and sampling time.

Select **ZeroGPU** in the Space settings. The app downloads the public [epoch-35 weights](https://huggingface.co/astroavenger007/ddpm-mnist-weights) on startup. Set `HF_MODEL_REPO`, `HF_MODEL_FILE`, and optionally `HF_MODEL_REVISION` in Space variables to point to another compatible checkpoint. For private weights, add `HF_TOKEN` as a Space secret with read access to the model.
