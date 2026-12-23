import os
import secrets
import time

import spaces
import gradio as gr
import torch
from deepinv.models import DiffUNet
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

from sample import sample

DEVICE = torch.device("cuda")
weights_path = hf_hub_download(
    repo_id=os.getenv("HF_MODEL_REPO", "astroavenger007/ddpm-mnist-weights"),
    filename=os.getenv("HF_MODEL_FILE", "ddpm_epoch_35.safetensors"),
    revision=os.getenv("HF_MODEL_REVISION") or None,
)

model = DiffUNet(in_channels=1, out_channels=1, pretrained=None)
model.load_state_dict(load_file(weights_path, device="cpu"), strict=True)
model.eval().to(DEVICE)


@spaces.GPU(duration=60)
def generate(progress=gr.Progress()):
    seed = secrets.randbelow(2**32)
    progress(0, desc="Running 1,000 reverse diffusion steps")
    start = time.perf_counter()

    images, _ = sample(model, count=1, seed=seed, device=DEVICE)

    elapsed = time.perf_counter() - start
    pixels = (images[0, 0].clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    image = Image.fromarray(pixels).resize((256, 256), Image.Resampling.NEAREST)

    progress(1, desc="Done")
    return image, f"Seed {seed} · 1,000 DDPM steps · Sampling: {elapsed:.1f}s"


with gr.Blocks(title="DDPM MNIST Live") as demo:
    gr.Markdown("# DDPM MNIST Live\nGenerate a digit from Gaussian noise using my epoch-35 checkpoint.")
    button = gr.Button("Generate a new digit", variant="primary")
    result = gr.Image(label="Generated digit", interactive=False)
    status = gr.Textbox(label="Run details", interactive=False)
    button.click(fn=generate, outputs=[result, status], concurrency_limit=1, api_name="generate")

if __name__ == "__main__":
    demo.queue().launch()