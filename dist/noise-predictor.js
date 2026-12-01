"use strict";

function predictTeachingNoise(model, noisy, timestep, a, s, prediction, unitMaps) {
  const width = 32;
  const input = new Float64Array(12);
  input[9] = a;
  input[10] = s;
  input[11] = timestep / 1000;

  for (let y = 0; y < width; y++) {
    for (let x = 0; x < width; x++) {
      let patchIndex = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const px = x + dx;
          const py = y + dy;
          input[patchIndex++] = px >= 0 && px < width && py >= 0 && py < width
            ? noisy[py * width + px] : 0;
        }
      }
      const i = y * width + x;
      let estimate = model.c;
      for (let unit = 0; unit < model.b.length; unit++) {
        let activation = model.b[unit];
        for (let k = 0; k < input.length; k++) activation += input[k] * model.w[k][unit];
        activation = Math.tanh(activation);
        if (unitMaps) unitMaps[unit][i] = activation;
        estimate += activation * model.v[unit];
      }
      prediction[i] = estimate;
    }
  }
}
