function decodeScores(encoded) {
  const bytes = Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
  return new DataView(bytes.buffer);
}

function drawGrid(canvas, scores, width, height, palette) {
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  const image = context.createImageData(width, height);
  for (let index = 0; index < width * height; index++) {
    const score = scores.getFloat64(index * 8, true);
    const color = Number.isFinite(score)
      ? palette[Math.round(score * (palette.length - 1))]
      : [231, 237, 242];
    image.data.set(color, index * 4);
    image.data[index * 4 + 3] = 255;
  }
  context.putImageData(image, 0, 0);
}

export default function({ parentElement, data }) {
  const { lon, lat, palette, cutoffs, labels } = data;
  const width = lon.length;
  const height = lat.length;
  const map = parentElement.querySelector(".swipe-map");
  const divider = parentElement.querySelector(".swipe-handle");
  const probe = parentElement.querySelector(".swipe-probe");
  const location = parentElement.querySelector("[data-location]");
  const layers = Object.keys(cutoffs).map((model, index) => {
    const side = index === 0 ? "left" : "right";
    parentElement.querySelector(`.swipe-${side}`).textContent = labels[model];
    parentElement.querySelector(`[data-model="${side}"]`).textContent = model;
    return {
      label: labels[model],
      scores: decodeScores(data.scores[model]),
      canvas: parentElement.querySelector(`[data-layer="${side}"]`),
      output: parentElement.querySelector(`[data-score="${side}"]`),
      cutoff: cutoffs[model],
    };
  });
  divider.setAttribute("aria-label", `${layers[0].label} / ${layers[1].label} swipe divider`);
  map.style.setProperty("--map-aspect", data.aspect);
  for (const layer of layers) {
    drawGrid(layer.canvas, layer.scores, width, height, palette);
  }
  const stops = palette.filter((_, index) => index % 32 === 0 || index === palette.length - 1);
  parentElement.querySelector(".swipe-ramp").style.background =
    `linear-gradient(to right, ${stops.map(color => `rgb(${color.join(",")})`).join(", ")})`;

  let split = 50;
  function moveDivider(value) {
    split = Math.round(Math.min(100, Math.max(0, value)));
    map.style.setProperty("--split", `${split}%`);
    divider.setAttribute("aria-valuenow", split);
    divider.setAttribute("aria-valuetext", `${split}% ${layers[0].label}, ${100 - split}% ${layers[1].label}`);
  }
  moveDivider(split);
  divider.onpointerdown = event => {
    if (event.button === 0) divider.setPointerCapture(event.pointerId);
  };
  divider.onpointermove = event => {
    if (!divider.hasPointerCapture(event.pointerId)) return;
    const rect = map.getBoundingClientRect();
    moveDivider(100 * (event.clientX - rect.left) / rect.width);
  };
  divider.onkeydown = event => {
    const positions = { ArrowLeft: split - 2, ArrowRight: split + 2, Home: 0, End: 100 };
    if (!Object.hasOwn(positions, event.key)) return;
    event.preventDefault();
    moveDivider(positions[event.key]);
  };

  let col = Math.floor(width / 2);
  let row = Math.floor(height / 2);
  function inspectCell(x, y) {
    col = Math.min(width - 1, Math.max(0, x));
    row = Math.min(height - 1, Math.max(0, y));
    probe.style.left = `${100 * (col + 0.5) / width}%`;
    probe.style.top = `${100 * (row + 0.5) / height}%`;
    probe.hidden = false;
    location.textContent = `${lat[row].toFixed(5)}°, ${lon[col].toFixed(5)}°`;
    for (const { scores, output, cutoff } of layers) {
      const score = scores.getFloat64((row * width + col) * 8, true);
      output.textContent = Number.isFinite(score)
        ? `${score.toFixed(5)} · ${score > cutoff ? "Flagged" : "Unflagged"} (cutoff ${cutoff})`
        : "Masked";
    }
  }
  map.onclick = event => {
    if (divider.contains(event.target)) return;
    const rect = map.getBoundingClientRect();
    inspectCell(Math.floor((event.clientX - rect.left) * width / rect.width),
                Math.floor((event.clientY - rect.top) * height / rect.height));
  };
  map.onkeydown = event => {
    if (event.target !== map) return;
    const offsets = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],
                      Enter: [0, 0], " ": [0, 0] };
    if (!Object.hasOwn(offsets, event.key)) return;
    event.preventDefault();
    const [dx, dy] = offsets[event.key];
    inspectCell(col + dx, row + dy);
  };
}
