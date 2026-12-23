"use strict";

(() => {
  const base = window.DDPM_SPACE_URL;
  const backend = (window.DDPM_API_BASE || "").replace(/\/$/, "");
  const direct = backend === "direct";
  document.getElementById("live-space-link").href = window.DDPM_SPACE_PAGE;
  const api = `${base}/gradio_api`;
  const button = document.getElementById("live-generate");
  const status = document.getElementById("live-status");
  const elapsed = document.getElementById("live-time");
  const frame = document.getElementById("live-frame");
  const placeholder = document.getElementById("live-placeholder");
  const image = document.getElementById("live-image");
  const details = document.getElementById("live-details");

  function waitForResult(eventId) {
    return new Promise((resolve, reject) => {
      const stream = new EventSource(`${api}/call/generate/${encodeURIComponent(eventId)}`);
      const timeout = setTimeout(() => {
        finish(reject, new Error("This run timed out. Try again or open the Hugging Face Space."));
      }, 120_000);

      function finish(callback, value) {
        clearTimeout(timeout);
        stream.close();
        callback(value);
      }

      stream.addEventListener("generating", () => {
        status.textContent = "The GPU is generating your digit.";
      });
      stream.addEventListener("complete", event => {
        try {
          finish(resolve, JSON.parse(event.data));
        } catch {
          finish(reject, new Error("The sampler returned an unreadable result."));
        }
      });
      stream.addEventListener("error", event => {
        let message = "";
        try {
          const body = JSON.parse(event.data);
          message = typeof body === "string" ? body : body?.error ?? body?.title ?? "";
        } catch {
          // A network error does not carry a Gradio error payload.
        }
        if (/quota|runs limit/i.test(message)) {
          message = "ZeroGPU’s guest quota is exhausted. Open the Hugging Face Space and sign in to generate a digit.";
        }
        finish(reject, new Error(message || "The GPU run ended before a result arrived. Try again or open the Hugging Face Space."));
      });
    });
  }

  async function generateDirect() {
    const response = await fetch(`${api}/call/v2/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
      signal: AbortSignal.timeout(25_000)
    });
    if (!response.ok) {
      throw new Error(`The GPU service returned HTTP ${response.status}. Try again or open the Hugging Face Space.`);
    }
    const { event_id } = await response.json();
    if (typeof event_id !== "string" || !event_id) throw new Error("No generation job was returned.");

    status.textContent = "Waiting for GPU time or sampling to finish…";
    const [output, details] = await waitForResult(event_id);
    if (typeof output?.url !== "string" || !output.url) {
      throw new Error("The sampler did not return an image.");
    }
    const resultUrl = new URL(output.url, base);
    if (resultUrl.origin !== base) throw new Error("The sampler returned an unexpected image location.");
    return { image: resultUrl.href, details };
  }

  async function generateViaBackend() {
    const response = await fetch(`${backend}/api/generate`, {
      method: "POST",
      signal: AbortSignal.timeout(240_000)
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(result.detail || `Generation returned HTTP ${response.status}.`);
    }
    if (typeof result.image !== "string" || !result.image.startsWith("data:image/")) {
      throw new Error("The sampler did not return an image.");
    }
    return result;
  }

  async function generate() {
    button.disabled = true;
    button.textContent = "Generating…";
    frame.setAttribute("aria-busy", "true");
    placeholder.textContent = "···";
    placeholder.hidden = false;
    image.hidden = true;
    details.hidden = true;
    elapsed.hidden = false;
    elapsed.textContent = "0 s";
    status.textContent = "Requesting a ZeroGPU slot…";
    const start = performance.now();
    const clock = setInterval(() => {
      elapsed.textContent = `${Math.floor((performance.now() - start) / 1000)} s`;
    }, 1000);

    try {
      const result = await (direct ? generateDirect() : generateViaBackend());
      const runDetails = result.details;
      image.src = result.image;
      await image.decode();
      placeholder.hidden = true;
      image.hidden = false;
      if (typeof runDetails === "string" && runDetails) {
        details.textContent = runDetails;
        details.hidden = false;
      }
      status.textContent = "Your digit is ready.";
    } catch (error) {
      placeholder.textContent = "?";
      status.textContent = error.name === "TimeoutError"
        ? "The GPU service is taking longer to respond. Try again in a moment."
        : error.message || "Generation failed. Try again or open the Hugging Face Space.";
    } finally {
      clearInterval(clock);
      elapsed.hidden = true;
      frame.removeAttribute("aria-busy");
      button.textContent = "Generate a new digit";
      button.disabled = false;
    }
  }

  button.addEventListener("click", generate);
  button.disabled = false;
})();
