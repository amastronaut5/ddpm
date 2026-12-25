"""Serve the portfolio and relay generation to the configured Gradio Space."""
import asyncio
import base64
import json
import logging
import os
import re
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

DIST = Path(__file__).resolve().parents[1] / "dist"
SPACE_URL = os.getenv("HF_SPACE_URL", "https://astroavenger007-ddpm-mnist.hf.space").rstrip("/")
SPACE = urlsplit(SPACE_URL)
if (SPACE.scheme != "https" or not SPACE.netloc.endswith(".hf.space")
        or SPACE.path or SPACE.query or SPACE.fragment or SPACE.username):
    raise ValueError("HF_SPACE_URL must be the HTTPS origin of a Hugging Face Space")

MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_EVENT_CHARS = 64 * 1024
logger = logging.getLogger(__name__)
generation_slots = asyncio.Semaphore(2)
app = FastAPI(title="DDPM MNIST")
origins = [item.strip().rstrip("/") for item in os.getenv("ALLOWED_ORIGINS", "").split(",") if item.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])


@app.get("/api/health")
async def health():
    return {"status": "ok"}


async def read_result(client: httpx.AsyncClient, event_id: str):
    async with client.stream("GET", f"/gradio_api/call/generate/{quote(event_id, safe='')}") as stream:
        stream.raise_for_status()
        event = ""
        data = []
        async for line in stream.aiter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
                if sum(map(len, data)) > MAX_EVENT_CHARS:
                    raise ValueError("Space event exceeds size limit")
            elif not line:
                if event == "complete":
                    return json.loads("\n".join(data))
                if event == "error":
                    if re.search(r"quota|runs limit", " ".join(data), re.I):
                        raise HTTPException(429, "The Space GPU quota is exhausted. Try again later.")
                    raise ValueError("Space generation returned an error")
                event, data = "", []
    raise ValueError("Space closed the stream before returning a result")


async def fetch_image(client: httpx.AsyncClient, url: str):
    image_url = urljoin(SPACE_URL + "/", url)
    location = urlsplit(image_url)
    if (location.scheme, location.netloc) != (SPACE.scheme, SPACE.netloc):
        raise ValueError("The Space returned an external image URL")
    async with client.stream("GET", image_url) as response:
        response.raise_for_status()
        mime = response.headers.get("content-type", "").split(";")[0].lower()
        if mime not in {"image/png", "image/jpeg", "image/webp"}:
            raise ValueError("The Space returned an unsupported image format")
        image = bytearray()
        async for chunk in response.aiter_bytes():
            image.extend(chunk)
            if len(image) > MAX_IMAGE_BYTES:
                raise ValueError("Space image exceeds size limit")
    return f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"


@app.post("/api/generate")
async def generate():
    if generation_slots.locked():
        raise HTTPException(503, "The sampler is busy. Try again in a moment.")

    async with generation_slots:
        token = os.getenv("HF_TOKEN")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            async with asyncio.timeout(145):
                async with httpx.AsyncClient(base_url=SPACE_URL, headers=headers,
                                             timeout=httpx.Timeout(120, connect=15)) as client:
                    # job = await client.post("/gradio_api/call/v2/generate", json={}, timeout=25)
                    job = await client.post("/gradio_api/call/generate", json={}, timeout=25)
                    job.raise_for_status()
                    event_id = job.json()["event_id"]
                    if not isinstance(event_id, str) or not re.fullmatch(r"[\w-]{1,128}", event_id):
                        raise ValueError("Invalid Space event ID")
                    output, details = await read_result(client, event_id)
                    image = await fetch_image(client, output["url"])
                    return {"image": image, "details": details if isinstance(details, str) else ""}
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise HTTPException(504, "The Space took too long to generate a digit.") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                raise HTTPException(429, "The Space GPU quota is exhausted. Try again later.") from exc
            logger.warning("Space request returned HTTP %s", exc.response.status_code)
            raise HTTPException(502, "The Space is unavailable. Try again or open Hugging Face.") from exc
        except (httpx.RequestError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Could not obtain a Space result (%s)", type(exc).__name__)
            raise HTTPException(502, "The Space did not return a digit. Try again or open Hugging Face.") from exc


app.mount("/", StaticFiles(directory=DIST, html=True), name="portfolio")
