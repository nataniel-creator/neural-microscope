import { hideTooltip, showTooltip, visible } from "./tooltip.js";

const CELL_HEIGHT = 12;
const GUTTER = 40;
const AXIS = 16;
const canvas = document.getElementById("heatmap");
let view = null;

function ramp() {
  const style = getComputedStyle(document.documentElement);
  return [0, 1, 2, 3, 4].map((i) => {
    const hex = style.getPropertyValue(`--ramp-${i}`).trim();
    return [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16));
  });
}

function color(stops, t) {
  const position = t * (stops.length - 1);
  const low = Math.min(Math.floor(position), stops.length - 2);
  const mix = stops[low].map((v, i) => Math.round(v + (stops[low + 1][i] - v) * (position - low)));
  return `rgb(${mix.join(",")})`;
}

function range(values) {
  return values.reduce(([lo, hi], v) => [Math.min(lo, v), Math.max(hi, v)], [Infinity, -Infinity]);
}

export function drawHeatmap(steps, layers, focus, scale) {
  const available = canvas.parentElement.clientWidth - GUTTER;
  const cell = Math.max(8, Math.min(32, Math.floor(available / Math.max(steps.length, 1))));
  const width = GUTTER + cell * Math.max(steps.length, 1);
  const height = CELL_HEIGHT * layers + AXIS;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;

  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  context.font = "10px system-ui, sans-serif";
  context.fillStyle = getComputedStyle(document.body).color;
  for (let layer = 0; layer < layers; layer += 2) {
    context.fillText(`L${layer}`, 4, (layers - layer) * CELL_HEIGHT - 2);
  }
  view = { steps, layers, cell };
  if (!steps.length) return;

  const stops = ramp();
  const global = range(steps.flatMap((s) => s.norms));
  for (let layer = 0; layer < layers; layer++) {
    const [lo, hi] = scale === "global" ? global : range(steps.map((s) => s.norms[layer]));
    steps.forEach((step, x) => {
      context.fillStyle = color(stops, hi > lo ? (step.norms[layer] - lo) / (hi - lo) : 0.5);
      context.fillRect(GUTTER + x * cell, (layers - 1 - layer) * CELL_HEIGHT, cell - 1, CELL_HEIGHT - 1);
    });
  }
  if (focus !== null) {
    context.strokeStyle = getComputedStyle(document.body).color;
    context.lineWidth = 2;
    context.strokeRect(GUTTER + focus * cell, 0, cell - 1, CELL_HEIGHT * layers - 1);
    context.fillStyle = context.strokeStyle;
    context.fillText(String(focus), GUTTER + focus * cell, height - 4);
  }
}

function cellAt(event) {
  if (!view) return null;
  const step = Math.floor((event.offsetX - GUTTER) / view.cell);
  const layer = view.layers - 1 - Math.floor(event.offsetY / CELL_HEIGHT);
  return view.steps[step] && layer >= 0 && layer < view.layers ? { step, layer } : null;
}

export function bindHeatmap(onSelect) {
  canvas.addEventListener("pointermove", (event) => {
    const hit = cellAt(event);
    if (!hit) return hideTooltip();
    const step = view.steps[hit.step];
    const text = `token ${hit.step}  ${visible(step.text)}\nlayer ${hit.layer}\nL2 norm ${step.norms[hit.layer].toFixed(2)}`;
    showTooltip(text, event.clientX, event.clientY);
  });
  canvas.addEventListener("pointerleave", hideTooltip);
  canvas.addEventListener("click", (event) => {
    const hit = cellAt(event);
    if (hit) onSelect(hit.step);
  });
}
