import { clearAttention, drawAttention } from "./attention.js";
import { bindHeatmap, drawHeatmap } from "./heatmap.js";
import { appendToken, focusToken, resetTokens } from "./tokens.js";
import { visible } from "./tooltip.js";

const RECONNECT_MS = 2000;
const $ = (id) => document.getElementById(id);

const state = {
  socket: null,
  info: null,
  running: false,
  prompt: [],
  steps: [],
  pinned: null,
  rows: new Map(),
  requested: new Set(),
};

const selection = () => ({ layer: Number($("layer").value), head: Number($("head").value) });
const rowKey = (step, layer, head) => `${step}:${layer}:${head}`;
const focused = () => state.pinned ?? (state.steps.length ? state.steps.length - 1 : null);
const send = (message) => state.socket.send(JSON.stringify(message));

function setRunning(running) {
  state.running = running;
  $("generate").disabled = running || state.socket?.readyState !== WebSocket.OPEN;
  $("stop").disabled = !running;
}

function resetRun(promptTokens) {
  Object.assign(state, { prompt: promptTokens, steps: [], pinned: null });
  state.rows.clear();
  state.requested.clear();
  resetTokens(promptTokens);
}

let scheduled = false;
function render() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    draw();
  });
}

function draw() {
  if (!state.info) return;
  const step = focused();
  $("follow").hidden = state.pinned === null;
  focusToken(state.pinned);
  drawHeatmap(state.steps, state.info.layers, step, $("scale").value);
  drawNormTable(step);
  drawFocusedAttention(step);
}

function drawNormTable(step) {
  const norms = step === null ? [] : state.steps[step].norms;
  $("norm-table").replaceChildren(...norms.map((norm, layer) => {
    const row = document.createElement("tr");
    for (const value of [layer, norm.toFixed(2)]) row.insertCell().textContent = value;
    return row;
  }));
}

function drawFocusedAttention(step) {
  if (step === null) {
    $("attention-caption").textContent = "";
    return clearAttention();
  }
  const { layer, head } = selection();
  const key = rowKey(step, layer, head);
  const weights = state.rows.get(key);
  if (!weights) {
    // While following a live run, the next frame already carries the new selection.
    const arrivesWithStream = state.running && state.pinned === null;
    if (!arrivesWithStream && !state.requested.has(key)) {
      state.requested.add(key);
      send({ type: "attention", step, layer, head });
    }
    return;
  }
  const context = [...state.prompt, ...state.steps.slice(0, step)].map((t) => t.text);
  const predicted = state.steps[step].text ? `"${visible(state.steps[step].text)}"` : "a non-printing token";
  $("attention-caption").textContent = `Step ${step}: where the last position looked while predicting ${predicted}`;
  drawAttention(context, weights);
}

function inspect(step) {
  state.pinned = step;
  render();
}

const handlers = {
  ready(message) {
    state.info = message;
    $("model").textContent = `${message.model} | ${message.layers} layers, ${message.heads} heads | ${message.device}`;
    for (const [id, count] of [["layer", message.layers], ["head", message.heads]]) {
      $(id).replaceChildren(...Array.from({ length: count }, (_, i) => new Option(i, i)));
    }
    $("max-tokens").value ||= message.max_new_tokens;
    $("temperature").value ||= message.temperature;
    resetRun([]);
    $("status").textContent = "ready";
    setRunning(false);
    render();
  },
  started(message) {
    resetRun(message.prompt_tokens);
    $("status").textContent = "generating";
    render();
  },
  token(message) {
    state.steps.push(message);
    const { layer, head, weights } = message.attention;
    state.rows.set(rowKey(message.step, layer, head), weights);
    appendToken(message, inspect);
    render();
  },
  attention(message) {
    state.rows.set(rowKey(message.step, message.layer, message.head), message.weights);
    render();
  },
  done(message) {
    $("status").textContent = `done: ${message.reason}, ${state.steps.length} tokens`;
    setRunning(false);
    render();
  },
  error(message) {
    $("status").textContent = `error: ${message.message}`;
    if (!state.steps.length) setRunning(false);
  },
};

function connect() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  state.socket = new WebSocket(`${scheme}://${location.host}/ws`);
  state.socket.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    handlers[message.type]?.(message);
  });
  state.socket.addEventListener("close", () => {
    $("status").textContent = "disconnected, retrying";
    setRunning(false);
    setTimeout(connect, RECONNECT_MS);
  });
}

$("controls").addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.running || state.socket.readyState !== WebSocket.OPEN) return;
  setRunning(true);
  send({ type: "select", ...selection() });
  send({
    type: "generate",
    prompt: $("prompt").value,
    max_new_tokens: Number($("max-tokens").value),
    temperature: Number($("temperature").value),
    seed: $("seed").value === "" ? null : Number($("seed").value),
  });
});

$("prompt").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $("controls").requestSubmit();
});
$("stop").addEventListener("click", () => send({ type: "cancel" }));
$("follow").addEventListener("click", () => inspect(null));
$("scale").addEventListener("change", render);
for (const id of ["layer", "head"]) {
  $(id).addEventListener("change", () => {
    send({ type: "select", ...selection() });
    render();
  });
}
window.addEventListener("resize", render);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
bindHeatmap(inspect);
connect();
