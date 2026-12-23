# From Noise · DDPM on MNIST

[Run locally or deploy to Render, GitHub Pages, and Hugging Face](DEPLOYMENT.md).

A PyTorch reproduction of the DDPM method from Ho, Jain, and Abbeel (NeurIPS 2020), adapted to MNIST. I implemented the forward noising schedule, noise-prediction training loop, and ancestral reverse sampler around DeepInv’s DiffUNet. This project evaluates its own MNIST checkpoint, using a different dataset and denoiser from the paper’s reported experiments.

![Sixteen digit samples from the epoch-35 checkpoint](results/generated-samples.png)

## Checkpoint and results

| Item | Value |
| --- | --- |
| Training data | MNIST, 60,000 examples · 32 × 32 grayscale · pixel range [0, 1] |
| Denoiser | DeepInv DiffUNet, 93,555,841 parameters |
| Training | Adam, 1e-4 learning rate, batch size 32 · Kaggle Tesla T4 |
| Objective | MSE between predicted and sampled Gaussian noise |
| Schedule | 1,000 timesteps · linear β from 0.0001 to 0.02 |
| Sampling | DDPM ancestral · fixed-small posterior variance · no noise draw at t=0 |
| Checkpoint | Epoch 35 · training MSE 0.009413790187984704 |
| Demo run | Seed 42 · 16 generated digits · seven saved timesteps for samples 1–8 |

The generated batch contains recognizable strokes, some blurry samples, and repeated digit shapes. The notebook recorded an InceptionV3 FID of **44.3155**, based on 128 real and 128 generated images. It used 2048-dimensional features and converted the grayscale images to 299 × 299 RGB uint8 tensors. This was a pipeline check. Sample count and the ImageNet feature domain limit its usefulness as a digit-quality benchmark. The notebook shuffled the real examples without fixing a seed for the DataLoader.

[View the reverse diffusion figure](results/reverse-diffusion.png)

## Repository contents

| Path | Contents |
| --- | --- |
| `notebooks/training-resume.ipynb` | Training code and log for epochs 26–35, resumed from epoch 25 |
| `notebooks/inference-evaluation.ipynb` | Checkpoint reconstruction, sampling, saved figures, and preliminary FID |
| `sample.py` | Standalone inference CLI for generating a new batch from the checkpoint |
| `results/` | Original notebook figures for the gallery and denoising trajectory |
| `backend/` | FastAPI frontend server and Hugging Face inference relay |
| `hf_space/` | Gradio ZeroGPU application and sampler for a separate Space repository |
| `dist/` | Portfolio with live GPU generation, teaching-model activations, and checkpoint replay |
| `tools/train_lab.py` | Rebuilds the small browser teaching model from notebook reference crops |
| `.github/workflows/pages.yml` | GitHub Pages deployment workflow |

## Generate a new batch

Use a CUDA-enabled PyTorch environment for practical sampling times. In Kaggle, attach the committed training notebook output. The recorded mounted checkpoint path was `/kaggle/input/notebooks/akshatmehta005/ddpmv3/checkpoints/ddpm_epoch_35.pt`. If your mount differs, pass the actual path. The original training artifact is about 1.1 GB because it includes Adam state. Keep it in Kaggle and link the Kaggle output from your repository.

```bash
python -m pip install -r requirements.txt
python sample.py /path/to/ddpm_epoch_35.pt --device cuda --samples 16 --seed 42 --output outputs
```

The CLI loads the default DiffUNet with strict key matching and writes individual PNGs, seven snapshot grids, and metadata. Seed 42 matches the notebook’s sampler settings. Exact output can vary with device, library versions, and batch shape. The CLI follows the notebook’s reverse update and applies display clipping only when writing images. The attached notebook run provides the visual evidence. The CLI was syntax-checked and requires the checkpoint for end-to-end verification.

## Run or deploy the portfolio

```bash
python -m http.server 8000 --directory dist
```

Open `http://localhost:8000`. The site keeps the notebook’s independent MNIST references and unconditional generated samples in separate galleries. The final frame in each of the eight trajectories uses the corresponding gallery PNG. The reverse view replays saved frames from Kaggle.

The forward view applies the same linear beta schedule in the browser, with timestep 0 representing the clean input before any noise is applied. The lab renders the digit, noisy input, twelve activation maps from one hidden layer, and predicted noise as perspective planes. The live activations come from a separate, 12-unit patch model trained on crops of the eight reference images. It takes a 3 × 3 noisy patch and three schedule features, passes them through tanh units, and predicts the noise at the center pixel. It's a teaching example fitted to the displayed references. To regenerate its weights, run `python -m pip install numpy pillow` then `python tools/train_lab.py`. The teaching assets and weights are bundled. The live generation section uses the public Hugging Face ZeroGPU Space through FastAPI or directly in Pages mode and displays the returned digit, seed, and sampling time. The replay and teaching labs run independently of the Space.

For a recruiter-facing link, push this repository to GitHub on `main`, enable **Settings → Pages → Source → GitHub Actions**, and run **Deploy portfolio to GitHub Pages** from the Actions tab. Copy the published URL from the workflow or Pages settings and check it in a signed-out browser. Keep the source and demo links together on your résumé. If the Kaggle notebook is private, provide viewers with public source through this repository.

## References

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), Jonathan Ho, Ajay Jain, and Pieter Abbeel, NeurIPS 2020.
- [DeepInv](https://github.com/deepinv/deepinv), source of the DiffUNet backbone.
- [Training notebook on Kaggle](https://www.kaggle.com/code/akshatmehta005/ddpmv3), the path recorded with the notebook output. Public access has not been verified.
- The hero artwork is cropped from the project’s supplied theme reference.

## Résumé bullet

> Reproduced the DDPM method on MNIST using PyTorch and DeepInv, trained a 93.6M-parameter denoiser for 35 epochs on a Kaggle T4, and built a browser lab with live neuron visualization and a replay of its 1,000-step ancestral sampler.

## Interactive browser demos

The reverse exhibit displays the seven saved epoch-35 frames for each trajectory. The one-step inspector separately executes the sampler equations on a noised reference with the teaching model. Its intermediate predictions and posterior means are computed by the browser. At loop index 0, no Gaussian noise is added.

The optimizer playground compares SGD, momentum, and Adam on an illustrative two-parameter quadratic. Its loss curves are calculated live and show the effect of changing the demo learning rate. The DDPM training run used Adam at 0.0001.
