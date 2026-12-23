"use strict";

(() => {
  const el = id => document.getElementById(id);
  const forward = el("forward-mode");
  const reverse = el("reverse-mode");
  const source = el("forward-source");
  const timeline = el("forward-time");
  const playButtons = [el("network-play"), el("forward-play")];
  const reset = el("forward-reset");
  const noiseButton = el("new-noise");
  const width = 32;
  const pixels = width * width;
  const total = 1000;
  const alphaBar = new Float64Array(total + 1);
  alphaBar[0] = 1;
  for (let t = 1; t <= total; t++) {
    const beta = 0.0001 + (0.02 - 0.0001) * (t - 1) / (total - 1);
    alphaBar[t] = alphaBar[t - 1] * (1 - beta);
  }

  function makeGaussianField() {
    const values = new Float64Array(pixels);
    for (let i = 0; i < pixels; i += 2) {
      const radius = Math.sqrt(-2 * Math.log(1 - Math.random()));
      const angle = 2 * Math.PI * Math.random();
      values[i] = radius * Math.cos(angle);
      values[i + 1] = radius * Math.sin(angle);
    }
    return values;
  }

  let noise = makeGaussianField();
  let animation;
  let model;
  let unitMaps;
  const maps = [];
  const noisy = new Float64Array(pixels);
  const prediction = new Float64Array(pixels);
  const cleanFrame = el("clean-frame").getContext("2d");
  const noisyFrame = el("noisy-frame").getContext("2d");
  const predictedFrame = el("predicted-frame").getContext("2d");

  const drawNetwork = createNetworkScene(
    el("network-scene"), el("spread-planes"), cleanFrame.canvas, noisyFrame.canvas,
    maps, predictedFrame.canvas
  );

  function renderMap(context, values, kind) {
    const image = context.createImageData(width, width);
    for (let i = 0; i < pixels; i++) {
      const v = values[i];
      const offset = i * 4;
      if (kind === "heat") {
        const magnitude = Math.min(1, Math.abs(v));
        image.data[offset] = 20 + (v < 0 ? 105 : 235) * magnitude;
        image.data[offset + 1] = 14 + (v < 0 ? 148 : 115) * magnitude;
        image.data[offset + 2] = 29 + (v < 0 ? 226 : 152) * magnitude;
      } else {
        const grayscale = (kind === "noise" ? Math.max(0, Math.min(1, 0.5 + v / 5)) : v) * 255;
        image.data[offset] = grayscale;
        image.data[offset + 1] = grayscale;
        image.data[offset + 2] = grayscale;
      }
      image.data[offset + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  }

  function show() {
    const timestep = Number(timeline.value);
    const clean = model.digits[Number(source.value)];
    const a = Math.sqrt(alphaBar[timestep]);
    const s = Math.sqrt(1 - alphaBar[timestep]);
    for (let i = 0; i < pixels; i++) noisy[i] = a * clean[i] + s * noise[i];
    predictTeachingNoise(model, noisy, timestep, a, s, prediction, unitMaps);

    renderMap(cleanFrame, clean, "gray");
    renderMap(noisyFrame, noisy, "gray");
    renderMap(predictedFrame, prediction, "noise");
    maps.forEach((context, index) => renderMap(context, unitMaps[index], "heat"));
    drawNetwork(timestep);
    el("forward-t").value = `${timestep.toLocaleString("en-US")} / 1,000`;
    el("signal-weight").textContent = a.toFixed(3);
    el("noise-weight").textContent = s.toFixed(3);
  }

  function stop() {
    if (animation !== undefined) cancelAnimationFrame(animation);
    animation = undefined;
    for (const button of playButtons) button.textContent = "Play forward";
  }

  function showDirection(isForward) {
    stop();
    document.dispatchEvent(new Event("lab-direction-change"));
    forward.setAttribute("aria-pressed", isForward);
    reverse.setAttribute("aria-pressed", !isForward);
    el("forward-panel").hidden = !isForward;
    el("reverse-panel").hidden = isForward;
  }

  forward.addEventListener("click", () => showDirection(true));
  reverse.addEventListener("click", () => showDirection(false));
  document.addEventListener("open-diffusion-lab", event => {
    showDirection(event.detail.mode === "forward");
    if (event.detail.mode === "forward") {
      source.value = event.detail.index - 1;
      timeline.value = 0;
      if (model) show();
    }
  });
  source.addEventListener("change", show);
  timeline.addEventListener("input", () => {
    stop();
    show();
  });
  noiseButton.addEventListener("click", () => {
    noise = makeGaussianField();
    if (Number(timeline.value) === 0) timeline.value = 250;
    show();
  });
  reset.addEventListener("click", () => {
    stop();
    timeline.value = 0;
    show();
  });
  function togglePlayback() {
    if (animation !== undefined) {
      stop();
      return;
    }
    const initial = Number(timeline.value) === total ? 0 : Number(timeline.value);
    let start;
    for (const button of playButtons) button.textContent = "Pause";
    function update(now) {
      start ??= now;
      timeline.value = Math.min(total, initial + Math.floor((now - start) / 5));
      show();
      if (Number(timeline.value) === total) stop();
      else animation = requestAnimationFrame(update);
    }
    animation = requestAnimationFrame(update);
  }

  for (const button of playButtons) button.addEventListener("click", togglePlayback);

  fetch("assets/teaching-model.json")
    .then(response => {
      if (!response.ok) throw new Error("Model unavailable");
      return response.json();
    })
    .then(data => {
      model = data;
      unitMaps = model.b.map(() => new Float64Array(pixels));
      for (let i = 0; i < unitMaps.length; i++) {
        const figure = document.createElement("figure");
        const canvas = document.createElement("canvas");
        const label = document.createElement("figcaption");
        canvas.width = canvas.height = width;
        canvas.setAttribute("role", "img");
        canvas.setAttribute("aria-label", `Spatial activation map for neuron ${i + 1}`);
        label.textContent = `Unit ${i + 1}`;
        maps.push(canvas.getContext("2d"));
        figure.append(canvas, label);
        el("neuron-grid").append(figure);
      }
      data.digits = data.digits.map(digit => digit.map(pixel => pixel / 255));
      for (const control of [source, timeline, ...playButtons, reset, noiseButton]) control.disabled = false;
      el("forward-status").textContent = "The slider keeps the same Gaussian noise field while changing its strength. New noise draws another field.";
      show();
    })
    .catch(() => {
      el("forward-status").textContent = "The teaching model could not load. Refresh to retry, or open the checkpoint replay.";
    });
})();
