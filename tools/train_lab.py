"""Train the small noise predictor used only in the browser teaching lab."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "dist/assets"
PIXELS = 32
UNITS = 12


def main():
    rng = np.random.default_rng(1057)
    digits = np.stack([
        np.asarray(Image.open(ASSETS / f"real-{i}.png").convert("L")
                   .resize((PIXELS, PIXELS), Image.Resampling.BOX))
        for i in range(1, 9)
    ])
    padded = np.pad(digits.astype(np.float32) / 255, ((0, 0), (1, 1), (1, 1)))
    patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    patches = patches.reshape(-1, 9)
    signal = np.r_[1, np.cumprod(1 - np.linspace(0.0001, 0.02, 1000))] ** 0.5
    w = rng.normal(0, 0.22, (12, UNITS)).astype(np.float32)
    b = np.zeros(UNITS, dtype=np.float32)
    v = rng.normal(0, 0.10, UNITS).astype(np.float32)
    c = np.zeros(1, dtype=np.float32)
    params = (w, b, v, c)
    moment = [np.zeros_like(p) for p in params]
    square = [np.zeros_like(p) for p in params]

    for step in range(1, 2501):
        clean = patches[rng.integers(len(patches), size=512)]
        t = rng.integers(1, 1001, size=512)
        a = signal[t]
        s = np.sqrt(1 - a * a)
        epsilon = rng.normal(size=clean.shape)
        x = np.column_stack((a[:, None] * clean + s[:, None] * epsilon,
                             a, s, t / 1000)).astype(np.float32)
        h = np.tanh(x @ w + b)
        error = ((h @ v + c - epsilon[:, 4]) / len(x)).astype(np.float32)
        local = error[:, None] * v * (1 - h * h)
        gradients = (x.T @ local, local.sum(axis=0), h.T @ error, error.sum())
        for param, m, q, grad in zip(params, moment, square, gradients):
            m[:] = 0.9 * m + 0.1 * grad
            q[:] = 0.999 * q + 0.001 * np.square(grad)
            param -= 0.006 * (m / (1 - 0.9 ** step)) / (
                np.sqrt(q / (1 - 0.999 ** step)) + 1e-8
            )

    data = dict(digits=digits.reshape(8, -1).tolist(), w=w.tolist(),
                b=b.tolist(), v=v.tolist(), c=float(c[0]))
    (ASSETS / "teaching-model.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    main()
