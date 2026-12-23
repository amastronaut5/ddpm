"use strict";

(() => {
  const tick = el("opt-step");
  const rate = el("opt-rate");
  const play = el("opt-play");
  const surface = el("opt-surface").getContext("2d");
  const curves = el("opt-loss").getContext("2d");
  const limit = Number(tick.max);
  const methods = [
    { name: "SGD", color: "#adc1fa", dash: [3, 4] },
    { name: "Momentum", color: "#86d9bc", dash: [9, 4] },
    { name: "Adam", color: "#ff9ec9", dash: [] }
  ];
  const beta1 = 0.9;
  const beta2 = 0.999;
  const cosine = Math.cos(0.52);
  const sine = Math.sin(0.52);
  const toAxes = ([x, y]) => [cosine * x + sine * y, -sine * x + cosine * y];
  const fromAxes = ([u, v]) => [cosine * u - sine * v, sine * u + cosine * v];
  const loss = point => {
    const [u, v] = toAxes(point);
    return 0.5 * (0.65 * u * u + 8 * v * v);
  };
  const gradient = point => {
    const [u, v] = toAxes(point);
    return fromAxes([0.65 * u, 8 * v]);
  };

  function simulate(name, lr) {
    let point = [-2.5, 0.2];
    let m = [0, 0];
    let v = [0, 0];
    const run = [{ point, loss: loss(point) }];
    for (let i = 1; i <= limit; i++) {
      const g = gradient(point);
      let direction = g;
      let mHat;
      let vHat;
      if (name === "Momentum") {
        m = m.map((value, axis) => 0.9 * value + g[axis]);
        direction = m;
      } else if (name === "Adam") {
        m = m.map((value, axis) => beta1 * value + (1 - beta1) * g[axis]);
        v = v.map((value, axis) => beta2 * value + (1 - beta2) * g[axis] ** 2);
        vHat = v.map(value => value / (1 - beta2 ** i));
        mHat = m.map(value => value / (1 - beta1 ** i));
        direction = mHat.map((value, axis) => value / (Math.sqrt(vHat[axis]) + 1e-8));
      }
      const delta = direction.map(value => -lr * value);
      point = point.map((value, axis) => value + delta[axis]);
      run.push({ point, loss: loss(point), g, m, v, mHat, vHat, delta });
    }
    return run;
  }

  function path(ctx, points, color, width = 1, dash = []) {
    ctx.beginPath();
    points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function dot(ctx, [x, y], fill, radius = 5) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
  }

  function graph(ctx, horizontal, vertical) {
    ctx.fillStyle = "#0c0a11";
    ctx.fillRect(0, 0, 600, 360);
    ctx.font = "15px system-ui";
    ctx.fillStyle = "#c3b2c6";
    ctx.fillText(horizontal, 485, 338);
    ctx.fillText(vertical, 12, 24);
    path(ctx, [[61, 39], [61, 308], [574, 308]], "#655368");
  }

  const position = ([x, y]) => [317 + x * 73, 174 - y * 45];
  const graphY = value => 308 - (Math.log10(Math.max(1e-6, value)) + 6) * (269 / 8);
  const graphX = i => 61 + (i / limit) * 513;
  let runs;
  let timer;

  function render() {
    const index = Number(tick.value);
    el("opt-count").value = `${index} / ${limit}`;
    graph(surface, "Weight θ₁", "Weight θ₂");
    surface.save();
    surface.beginPath();
    surface.rect(61, 39, 513, 269);
    surface.clip();
    for (const level of [0.04, 0.12, 0.35, 0.85, 1.8, 3.5, 6, 11]) {
      const ring = Array.from({ length: 101 }, (_, i) => {
        const angle = 2 * Math.PI * i / 100;
        return position(fromAxes([Math.sqrt(2 * level / 0.65) * Math.cos(angle), Math.sqrt(2 * level / 8) * Math.sin(angle)]));
      });
      path(surface, ring, "#49384f");
    }
    dot(surface, position([0, 0]), "#f4e9f6", 3);
    methods.forEach(({ color, dash }, i) => {
      const points = runs[i].slice(0, index + 1).map(record => position(record.point));
      path(surface, points, color, 2.6, dash);
      dot(surface, points.at(-1), color);
    });
    surface.restore();

    graph(curves, "Update", "Loss");
    for (const exponent of [-6, -4, -2, 0, 2]) {
      const y = graphY(10 ** exponent);
      path(curves, [[61, y], [574, y]], "#3f3046");
      curves.fillStyle = "#c3b2c6";
      curves.fillText(exponent === 0 ? "1" : `1e${exponent}`, 21, y + 5);
    }
    for (const step of [0, 20, 40, 60, 80]) {
      curves.fillText(step, graphX(step) - 7, 326);
    }
    methods.forEach(({ color, dash }, i) => {
      const points = runs[i].slice(0, index + 1).map((record, step) => [graphX(step), graphY(record.loss)]);
      path(curves, points, color, 2.6, dash);
      dot(curves, points.at(-1), color);
    });

    for (let i = 0; i < methods.length; i++) {
      el("opt-legend").children[i].lastElementChild.textContent = runs[i][index].loss.toPrecision(4);
    }
    const adam = runs[2][index];
    el("adam-caption").textContent = index === 0
      ? "At initialization the first and second moments are zero."
      : `Update ${index} uses β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸. Bias correction adjusts both moments before they set the step size.`;
    const values = [adam.g, adam.m, adam.v, adam.mHat, adam.vHat, adam.delta];
    values.forEach((pair, i) => {
      el("adam-values").children[i].lastElementChild.textContent = pair
        ? pair.map(value => value.toPrecision(3)).join(" / ")
        : "—";
    });
  }

  function resetPaths() {
    const lr = Number(rate.value);
    runs = methods.map(method => simulate(method.name, lr));
    render();
  }

  function stop() {
    clearInterval(timer);
    timer = undefined;
    play.textContent = "Play optimization";
  }

  play.addEventListener("click", () => {
    if (timer !== undefined) return stop();
    tick.value = 0;
    render();
    play.textContent = "Pause";
    timer = setInterval(() => {
      tick.value = Number(tick.value) + 1;
      render();
      if (Number(tick.value) === limit) stop();
    }, 85);
  });
  rate.addEventListener("change", resetPaths);
  tick.addEventListener("input", () => {
    stop();
    render();
  });

  function readout(parent, label, color) {
    const item = document.createElement("div");
    const name = document.createElement("span");
    const value = document.createElement("strong");
    name.textContent = label;
    name.style.color = color;
    item.append(name, value);
    parent.append(item);
  }

  for (const method of methods) readout(el("opt-legend"), method.name, method.color);
  for (const label of ["Gradient g", "First moment m", "Second moment v", "Corrected m̂", "Corrected v̂", "Weight change Δθ"]) {
    readout(el("adam-values"), label, "#c8b6cc");
  }
  resetPaths();
})();
