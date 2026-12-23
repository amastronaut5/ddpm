"use strict";

const steps = [999, 749, 499, 249, 99, 49, 0];
const descriptions = [
  "The earliest recorded frame is still dominated by Gaussian noise.",
  "Several reverse updates have run, but the image still looks like noise.",
  "The model continues to predict and remove noise one timestep at a time.",
  "The image is approaching the low-noise part of the schedule.",
  "Digit strokes often become visible while residual noise remains.",
  "The strokes are clearer as the sampler approaches the final step.",
  "The final model output is shown in grayscale, clamped to the display range."
];
const el = id => document.getElementById(id);
const sample = el("sample");
const timeline = el("timeline");
const frame = el("frame");
const play = el("play");
const gallery = el("gallery");
const inspect = el("inspect");
const jump = el("jump");
let timer;
let selectedImage;
let selectedIsReference;
let galleryTrigger;
const number = value => String(value).padStart(2, "0");

function checkpointFrame(step, sampleId) {
  return step === 0 ? `assets/sample-${sampleId}.png` : `assets/step-${step}-${sampleId}.png`;
}

function showFrame() {
  const index = Number(timeline.value);
  const step = steps[index];
  const source = checkpointFrame(step, sample.value);
  frame.alt = `Sample ${sample.value} at saved timestep ${step}`;
  frame.src = source;
  el("stage-label").textContent = index === 0 ? "Earliest saved state" : index === 6 ? "Final output" : "Intermediate state";
  el("step-count").textContent = `t = ${step}`;
  el("sample-caption").textContent = `Sample ${number(sample.value)}`;
  el("current-step").value = step;
  timeline.setAttribute("aria-valuetext", `Timestep ${step}`);
  el("step-detail").textContent = descriptions[index];
  for (const [position, tick] of Array.from(el("ticks").children).entries()) {
    tick.setAttribute("aria-pressed", position === index);
  }
  document.dispatchEvent(new CustomEvent("checkpoint-frame", { detail: { index, sampleId: sample.value } }));
}

function stop() {
  window.clearInterval(timer);
  timer = undefined;
  play.textContent = "Play denoising";
}

function seek(index) {
  stop();
  timeline.value = index;
  showFrame();
}

for (const [index, step] of steps.entries()) {
  const tick = document.createElement("button");
  tick.type = "button";
  tick.textContent = step;
  tick.setAttribute("aria-label", `Jump to timestep ${step}`);
  tick.addEventListener("click", () => seek(index));
  el("ticks").append(tick);
}

play.addEventListener("click", () => {
  if (timer !== undefined) return stop();
  if (Number(timeline.value) === steps.length - 1) seek(0);
  for (const step of steps) {
    const preload = new Image();
    preload.src = checkpointFrame(step, sample.value);
  }
  play.textContent = "Pause";
  timer = window.setInterval(() => {
    timeline.value = Number(timeline.value) + 1;
    showFrame();
    if (Number(timeline.value) === steps.length - 1) stop();
  }, 600);
});

timeline.addEventListener("input", () => seek(Number(timeline.value)));
sample.addEventListener("change", () => seek(0));
el("reset").addEventListener("click", () => seek(0));
document.addEventListener("lab-direction-change", stop);

function addTiles(count, real) {
  const row = document.createElement("div");
  row.className = "grid";
  for (let i = 1; i <= count; i++) {
    const src = `assets/${real ? "real" : "sample"}-${i}.png`;
    const label = `${real ? "MNIST reference" : "Sample"} ${number(i)}`;
    const tile = document.createElement("button");
    tile.className = "tile";
    tile.type = "button";
    const thumbnail = new Image();
    thumbnail.src = src;
    thumbnail.alt = "";
    thumbnail.loading = "lazy";
    tile.append(thumbnail, label);
    tile.addEventListener("click", () => {
      galleryTrigger = tile;
      selectedImage = i;
      selectedIsReference = real;
      el("inspect-title").textContent = label;
      el("inspect-img").src = src;
      el("inspect-img").alt = real ? `MNIST test image ${i}` : `Generated image ${i} from checkpoint epoch 35`;
      el("inspect-note").textContent = real ? "Independent MNIST test image from the notebook figure. Open it in the forward lab to add noise to this same digit." : "Source: epoch-35 checkpoint, seed 42. PNG cropped from the notebook figure.";
      el("download").href = src;
      jump.hidden = !real && i > 8;
      jump.textContent = real ? "Open in forward lab" : "Replay this sample";
      inspect.showModal();
    });
    row.append(tile);
  }
  gallery.append(row);
}

function galleryLabel(text) {
  const label = document.createElement("h3");
  label.className = "grid-label";
  label.textContent = text;
  gallery.append(label);
}

function showGallery(references) {
  el("generated").setAttribute("aria-pressed", !references);
  el("compare").setAttribute("aria-pressed", references);
  gallery.replaceChildren();
  if (references) galleryLabel("Real · MNIST test split");
  addTiles(references ? 8 : 16, references);
  if (references) {
    const note = document.createElement("p");
    note.className = "note comparison-note";
    note.textContent = "These independent test-set images are the inputs to the forward lab.";
    gallery.append(note);
  }
}

jump.addEventListener("click", () => {
  galleryTrigger = undefined;
  inspect.close();
  const mode = selectedIsReference ? "forward" : "reverse";
  document.dispatchEvent(new CustomEvent("open-diffusion-lab", { detail: { mode, index: selectedImage } }));
  if (selectedIsReference) {
    el("forward-source").focus();
  } else {
    sample.value = selectedImage;
    seek(0);
    sample.focus();
  }
  location.hash = "lab";
});
inspect.addEventListener("close", () => galleryTrigger?.focus());
el("generated").addEventListener("click", () => showGallery(false));
el("compare").addEventListener("click", () => showGallery(true));
showFrame();
showGallery(false);
