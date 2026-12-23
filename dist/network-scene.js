"use strict";

function createNetworkScene(canvas, spreadControl, clean, noisy, maps, prediction) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  const backdrop = document.createElement("canvas");
  backdrop.width = width;
  backdrop.height = height;
  const bg = backdrop.getContext("2d");
  bg.fillStyle = "#07070c";
  bg.fillRect(0, 0, width, height);
  const halo = bg.createRadialGradient(520, 245, 20, 520, 245, 480);
  halo.addColorStop(0, "#271c30");
  halo.addColorStop(0.6, "#100e18");
  halo.addColorStop(1, "#07070c");
  bg.fillStyle = halo;
  bg.fillRect(0, 0, width, height);
  for (let n = 1; n < 210; n++) {
    const x = (n * 137.508) % 1 * width;
    const y = (n * 113.271) % 1 * height;
    bg.fillStyle = n % 6 === 0 ? "#a890b776" : "#bcb2d428";
    bg.fillRect(x, y, n % 6 === 0 ? 1.6 : 1, n % 6 === 0 ? 1.6 : 1);
  }

  let timestep = 0;
  let spread = false;

  function line(x1, y1, x2, y2, color) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  function panel(image, x, y, size, tint, opacity = 1) {
    ctx.save();
    ctx.translate(x, y);
    ctx.transform(0.65, -0.31, 0.13, 0.92, 0, 0);
    ctx.globalAlpha = opacity;
    ctx.shadowColor = tint;
    ctx.shadowBlur = 19;
    ctx.strokeStyle = tint;
    ctx.strokeRect(-size / 2, -size / 2, size, size);
    ctx.shadowBlur = 0;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(image, -size / 2, -size / 2, size, size);
    ctx.strokeRect(-size / 2, -size / 2, size, size);
    ctx.restore();
  }

  function label(x, y, title, detail) {
    ctx.fillStyle = "#fbecf6";
    ctx.font = "600 21px system-ui, sans-serif";
    ctx.fillText(title, x, y);
    ctx.fillStyle = "#c4b1c9";
    ctx.font = "16px monospace";
    ctx.fillText(detail, x, y + 25);
  }

  function draw(t) {
    timestep = t;
    ctx.drawImage(backdrop, 0, 0);
    const start = spread ? 370 : 425;
    const gap = spread ? 34 : 24;
    const end = start + (maps.length - 1) * gap;
    const stackY = x => 213 + x * 0.085;

    ctx.setLineDash([3, 8]);
    line(75, 178, 1020, 310, "#f4b9dc58");
    for (const offset of [-42, 42]) {
      line(start - 26, stackY(start) + offset, end + 35, stackY(end) + offset, "#bda2e173");
    }
    ctx.setLineDash([]);

    panel(prediction, 929, 286, 154, "#e4b3ec");
    for (let i = maps.length - 1; i >= 0; i--) {
      const x = start + i * gap;
      panel(maps[i].canvas, x, stackY(x), 126 - i * 1.4,
        i % 2 === 0 ? "#e88ab9" : "#a6acf2", spread ? 0.97 : 0.89);
    }
    panel(noisy, 268, 223, 172, "#c7b3ef");
    panel(clean, 102, 170, 199, "#ecb5e8");

    label(46, 29, "Clean digit", "MNIST reference");
    line(246, 335, 246, 358, "#d0b7e699");
    label(192, 382, "Noisy input", `t = ${timestep.toLocaleString("en-US")}`);
    line(548, 136, 548, 166, "#d0b7e699");
    label(477, 103, "Hidden layer", "12 activation maps");
    line(925, 365, 925, 388, "#e8abd8a0");
    label(846, 411, "Predicted noise", "32 × 32");
  }

  spreadControl.addEventListener("click", () => {
    spread = !spread;
    spreadControl.setAttribute("aria-pressed", spread);
    spreadControl.textContent = spread ? "Compact activation planes" : "Spread activation planes";
    if (maps.length) draw(timestep);
  });
  ctx.drawImage(backdrop, 0, 0);
  return draw;
}
