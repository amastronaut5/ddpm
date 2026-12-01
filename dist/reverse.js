"use strict";

(() => {
  const scene = el("reverse-scene");
  const context = scene.getContext("2d");
  const film = el("reverse-film");
  const cards = steps.map((step, i) => {
    const card = document.createElement("button");
    const image = new Image();
    card.type = "button";
    card.className = "reverse-card";
    image.alt = "";
    image.addEventListener("load", drawFilm);
    card.append(image, step === 0 ? "0 · final digit" : `t = ${step}`);
    card.addEventListener("click", () => seek(i));
    film.append(card);
    return { card, image };
  });
  let selected = 0;

  function drawFilm() {
    const { width, height } = scene;
    const glow = context.createRadialGradient(590, 175, 0, 590, 175, 615);
    glow.addColorStop(0, "#271c30");
    glow.addColorStop(1, "#08070d");
    context.fillStyle = glow;
    context.fillRect(0, 0, width, height);
    context.fillStyle = "#bd9dbb";
    for (let i = 0; i < 140; i++) {
      context.fillRect((i * 137.508) % 1 * width, (i * 113.271) % 1 * height, 1.15, 1.15);
    }
    context.strokeStyle = "#9d7cab";
    context.setLineDash([4, 9]);
    context.beginPath();
    context.moveTo(42, 111);
    context.lineTo(1031, 226);
    context.stroke();
    context.setLineDash([]);
    for (let i = cards.length - 1; i >= 0; i--) {
      const image = cards[i].image;
      const x = 106 + i * 143;
      const y = 113 + i * 16;
      const size = i === 6 ? 161 : 130;
      context.save();
      context.translate(x, y);
      context.transform(0.74, -0.28, 0.11, 0.96, 0, 0);
      context.imageSmoothingEnabled = false;
      context.fillStyle = "#12101a";
      context.fillRect(-size / 2, -size / 2, size, size);
      if (image.complete && image.naturalWidth) context.drawImage(image, -size / 2, -size / 2, size, size);
      context.shadowColor = "#f7abcd";
      context.shadowBlur = i === selected ? 24 : 0;
      context.strokeStyle = i === selected ? "#ffd1e2" : "#98779b";
      context.lineWidth = i === selected ? 4 : 1;
      context.strokeRect(-size / 2, -size / 2, size, size);
      context.restore();
      context.fillStyle = i === selected ? "#ffd1e2" : "#d0bccc";
      context.textAlign = "center";
      context.font = "20px monospace";
      context.fillText(i === 6 ? "Final digit" : `t = ${steps[i]}`, x, y + (i === 6 ? 112 : 98));
    }
  }

  function updateFilm(index, sampleId) {
    selected = index;
    cards.forEach(({ card, image }, i) => {
      const path = checkpointFrame(steps[i], sampleId);
      if (image.getAttribute("src") !== path) image.src = path;
      card.setAttribute("aria-pressed", i === selected);
    });
    scene.setAttribute("aria-label", `Seven saved frames for sample ${sampleId}, selected timestep ${steps[index]}`);
    drawFilm();
  }

  document.addEventListener("checkpoint-frame", event => updateFilm(event.detail.index, event.detail.sampleId));
  updateFilm(Number(timeline.value), sample.value);

  const loopTime = el("loop-time");
  const run = el("loop-step");
  const final = el("loop-final");
  const label = el("loop-state");
  const plots = Array.from(el("loop-images").querySelectorAll("canvas"), c => c.getContext("2d"));
  const coords = 32 * 32;
  const betas = Array.from({ length: 1000 }, (_, t) => 0.0001 + (0.02 - 0.0001) * t / 999);
  const bars = [];
  betas.reduce((previous, beta, i) => (bars[i] = previous * (1 - beta)), 1);
  let teaching;
  let current;
  let next;
  let t;
  let finished = false;

  function field(seed) {
    let state = seed >>> 0;
    function rand() {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return (state + 1) / 4294967297;
    }
    const values = new Float64Array(coords);
    for (let i = 0; i < coords; i += 2) {
      const r = Math.sqrt(-2 * Math.log(rand()));
      const angle = 2 * Math.PI * rand();
      values[i] = r * Math.cos(angle);
      values[i + 1] = r * Math.sin(angle);
    }
    return values;
  }

  function showPlot(ctx, values, scale = 0) {
    const image = ctx.createImageData(32, 32);
    for (let i = 0; i < coords; i++) {
      const level = (scale ? 0.5 + values[i] / scale : values[i]) * 255;
      image.data[i * 4] = image.data[i * 4 + 1] = image.data[i * 4 + 2] = level;
      image.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }

  function calculate() {
    const beta = betas[t];
    const signal = Math.sqrt(bars[t]);
    const noise = Math.sqrt(1 - bars[t]);
    const std = t === 0 ? 0 : Math.sqrt(beta * (1 - bars[t - 1]) / (1 - bars[t]));
    const estimate = new Float64Array(coords);
    predictTeachingNoise(teaching, current, t + 1, signal, noise, estimate);
    const mean = current.map((x, i) => (x - beta * estimate[i] / noise) / Math.sqrt(1 - beta));
    const added = field(171 + t).map(z => z * std);
    next = mean.map((value, i) => value + added[i]);
    showPlot(plots[0], current);
    showPlot(plots[1], estimate, 5);
    showPlot(plots[2], mean);
    showPlot(plots[3], added, 0.7);
    showPlot(plots[4], next);
    loopTime.value = t;
    el("loop-t").value = t;
    el("loop-noise-label").textContent = t === 0 ? "Final update. No random noise is added." : "Add Gaussian noise scaled by the posterior standard deviation.";
    label.textContent = `β = ${beta.toFixed(5)} · posterior σ = ${std.toFixed(5)}`;
  }

  function choose(step) {
    t = step;
    finished = false;
    run.disabled = false;
    const reference = teaching.digits[1];
    const signal = Math.sqrt(bars[t]);
    const noise = Math.sqrt(1 - bars[t]);
    current = field(542).map((z, i) => reference[i] / 255 * signal + z * noise);
    calculate();
  }

  loopTime.addEventListener("input", () => choose(Number(loopTime.value)));
  final.addEventListener("click", () => choose(0));
  run.addEventListener("click", () => {
    if (finished) return;
    current = next;
    if (t === 0) {
      finished = true;
      run.disabled = true;
      label.textContent = "Loop complete. The final output equals the posterior mean.";
      return;
    }
    t -= 1;
    calculate();
  });

  fetch("assets/teaching-model.json")
    .then(response => {
      if (!response.ok) throw new Error("Model unavailable");
      return response.json();
    })
    .then(model => {
      teaching = model;
      loopTime.disabled = final.disabled = false;
      choose(Number(loopTime.value));
    })
    .catch(() => {
      label.textContent = "The teaching model could not load. The checkpoint replay is still available.";
    });
})();
