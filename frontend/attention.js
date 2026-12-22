import { hideTooltip, showTooltip, visible } from "./tooltip.js";

const NS = "http://www.w3.org/2000/svg";
const SLOT = 26;
const ARC_HEIGHT = 140;
const LABEL_HEIGHT = 90;
const PADDING = 60;
const MIN_RELATIVE_WEIGHT = 0.02;
let drawnLength = 0;
const svg = document.getElementById("attention");

function node(name, attributes, parent) {
  const element = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  parent.append(element);
  return element;
}

export function clearAttention() {
  svg.replaceChildren();
  svg.setAttribute("width", 0);
  svg.setAttribute("height", 0);
}

export function drawAttention(tokens, weights) {
  const previousScroll = svg.parentElement.scrollLeft;
  clearAttention();
  svg.setAttribute("width", PADDING + SLOT * weights.length);
  svg.setAttribute("height", ARC_HEIGHT + LABEL_HEIGHT);

  const peak = Math.max(...weights);
  const query = weights.length - 1;
  const x = (i) => PADDING + SLOT * i;
  const arcs = node("g", {}, svg);
  const nodes = weights.map((weight, i) => {
    const relative = peak > 0 ? weight / peak : 0;
    let arc = null;
    if (relative >= MIN_RELATIVE_WEIGHT) {
      const lift = 24 + (ARC_HEIGHT - 34) * ((query - i) / Math.max(query, 1));
      const path = i === query
        ? `M ${x(i)} ${ARC_HEIGHT} c -18 -36 18 -36 0 0`
        : `M ${x(query)} ${ARC_HEIGHT} C ${x(query)} ${ARC_HEIGHT - lift * 1.3}, ${x(i)} ${ARC_HEIGHT - lift * 1.3}, ${x(i)} ${ARC_HEIGHT}`;
      arc = node("path", { d: path, class: "arc", "stroke-width": 0.5 + 5 * relative, "stroke-opacity": 0.15 + 0.85 * relative }, arcs);
    }

    const group = node("g", { class: i === query ? "node query" : "node" }, svg);
    node("rect", { x: x(i) - 8, y: ARC_HEIGHT + 2, width: 16, height: 6, rx: 2, opacity: 0.08 + 0.92 * relative }, group);
    const label = node("text", { transform: `translate(${x(i) + 4}, ${ARC_HEIGHT + 14}) rotate(-55)`, "text-anchor": "end" }, group);
    const shown = visible(tokens[i]);
    label.textContent = shown.length > 12 ? `${shown.slice(0, 11)}\u2026` : shown;
    node("rect", { x: x(i) - SLOT / 2, y: ARC_HEIGHT, width: SLOT, height: LABEL_HEIGHT, fill: "transparent", opacity: 0 }, group);
    return { group, arc, weight };
  });

  nodes.forEach(({ group, weight }, i) => {
    group.addEventListener("pointermove", (event) => {
      nodes.forEach((other, j) => other.arc?.setAttribute("visibility", i === j ? "visible" : "hidden"));
      showTooltip(`position ${i}  ${visible(tokens[i])}\nweight ${(100 * weight).toFixed(2)}%`, event.clientX, event.clientY);
    });
    group.addEventListener("pointerleave", () => {
      nodes.forEach((other) => other.arc?.removeAttribute("visibility"));
      hideTooltip();
    });
  });
  // A new context length moves to the query end; redraws keep the reader's position.
  svg.parentElement.scrollLeft = weights.length === drawnLength ? previousScroll : svg.parentElement.scrollWidth;
  drawnLength = weights.length;
}
