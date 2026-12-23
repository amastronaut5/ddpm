# Deploy DDPM MNIST

| Setup | Portfolio | API endpoint | GPU sampling |
| --- | --- | --- | --- |
| Render | Render Web Service | FastAPI on the same service | Hugging Face Space |
| GitHub Pages + Render | GitHub Pages | FastAPI on Render | Hugging Face Space |
| GitHub Pages directly | GitHub Pages | Space’s public Gradio API | Hugging Face Space |

The existing [DDPM MNIST Space](https://huggingface.co/spaces/astroavenger007/ddpm-mnist) is preconfigured. The ZIP includes its deployable source and the browser teaching assets. The roughly 374 MB [epoch-35 safetensors file](https://huggingface.co/astroavenger007/ddpm-mnist-weights/blob/main/ddpm_epoch_35.safetensors) downloads separately when the Space starts. The lab, replay, and galleries run independently of live inference.

## Run locally

1. Extract the ZIP and open the directory containing this guide. Use Python 3.12.
2. Create and activate a virtual environment. On macOS or Linux use `python -m venv .venv` and `source .venv/bin/activate`. In Windows PowerShell use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.
3. Keep `window.DDPM_API_BASE = ""` in `dist/config.js`. From the project root run:

   ```bash
   python -m pip install -r backend/requirements.txt
   python -m uvicorn backend.main:app --reload
   ```

4. Open [localhost:8000](http://127.0.0.1:8000/) and click **Generate a new digit**. API docs are at [localhost:8000/docs](http://127.0.0.1:8000/docs). Generation needs internet access and an available GPU slot on the Space.

## Deploy everything through Render

1. Push the extracted contents to a GitHub repository on `main`. Include `dist/`, `backend/`, `render.yaml`, and the hidden `.github/` directory.
2. In Render choose **New → Blueprint** and select that repository. The included configuration deploys a single Python Web Service. You can also choose **New → Web Service** and enter these settings manually.

   | Render setting | Value |
   | --- | --- |
   | Root Directory | Leave blank |
   | Runtime | Python |
   | Build Command | `pip install -r backend/requirements.txt` |
   | Start Command | `uvicorn backend.main:app --host 0.0.0.0 --port $PORT` |
   | Health Check Path | `/api/health` |
   | Python version environment variable | `PYTHON_VERSION=3.12.12` |

3. Leave the API base empty in `dist/config.js`. By default, the backend calls the existing Space. For a replacement Space, set the Render variable `HF_SPACE_URL` to its `https://…hf.space` origin and update the public Space link in `dist/config.js`.
4. Open the Render service URL and test generation. `GET /api/health` checks whether FastAPI is running. `POST /api/generate` checks the sampler and returns a JSON image data URL and run details. The first request on a free Render instance can take longer after it has gone idle.

## Deploy the portfolio on GitHub Pages

1. Push the project to `main` and select **Settings → Pages → Source → GitHub Actions**.
2. Edit `dist/config.js` for the setup you want.

   | Setup | `window.DDPM_API_BASE` | Render configuration |
   | --- | --- | --- |
   | Pages + FastAPI | `"https://YOUR-SERVICE.onrender.com"` | Set `ALLOWED_ORIGINS=https://YOUR-USER.github.io`. Use the origin without the repository path. Use your custom domain origin if applicable. |
   | Pages directly to the public Space | `"direct"` | Render is optional. Keep the public Space URL in `DDPM_SPACE_URL`. |

3. Commit the config change. The included workflow publishes `dist/`. You can also run **Actions → Deploy portfolio to GitHub Pages → Run workflow**.
4. Open the Pages URL shown by the deployment and generate a digit. If Render also serves this checkout in Pages + Render mode, both copies use the configured Render API origin.

## Publish or duplicate the Hugging Face Space

Skip this section if you want to use the existing Space.

1. Create a Gradio Space. Copy the **contents** of `hf_space/` into its repository root, including `README.md`, `app.py`, `sample.py`, `requirements.txt`, and `.gitattributes`.
2. Select **ZeroGPU** in the Space settings. A compatible CUDA GPU Space can also run the app. The default CPU hardware cannot run this CUDA-configured app. Check current hardware eligibility in the [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu).
3. Wait for the build and model download, then generate a digit in the Space UI. Keep the defaults to use the existing public model. For a private copy of the weights, set `HF_MODEL_REPO` in Space variables and add `HF_TOKEN` in Space secrets. The optional `HF_MODEL_FILE` and `HF_MODEL_REVISION` variables select the checkpoint file and revision.
4. Point Render’s `HF_SPACE_URL` and the frontend’s `DDPM_SPACE_URL` and `DDPM_SPACE_PAGE` settings at the new Space. If FastAPI needs authenticated access, set an appropriately scoped `HF_TOKEN` in Render’s environment settings. Treat tokens as server secrets. On a public portfolio, requests relayed through FastAPI can consume the configured account’s quota, so leave the Render token unset unless needed.

## Troubleshoot

- **404 on Pages** — Set the API base to a Render URL or `"direct"` and redeploy Pages.
- **Browser CORS error on Pages + Render** — Match the exact Pages origin in `ALLOWED_ORIGINS` and redeploy the Web Service.
- **429 or GPU quota error** — Try again later or open the Space and sign in. You can still explore all the bundled teaching views.
- **502 or 504 from FastAPI** — Open the Space directly, check its runtime logs and hardware, and confirm that its Gradio API lists `/generate`.
- **Checkpoint loading error in a new Space** — Confirm that the configured file is a safetensors state dict for the project’s one-channel DiffUNet and that the Space can read the model repository.

[Render FastAPI guide](https://render.com/docs/deploy-fastapi) · [GitHub Pages publishing guide](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) · [Hugging Face Spaces configuration](https://huggingface.co/docs/hub/spaces-config-reference)
