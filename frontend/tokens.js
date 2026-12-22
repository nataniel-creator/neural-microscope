import { hideTooltip, showTooltip, visible } from "./tooltip.js";

const ENTROPY_CEILING = 4;
const container = document.getElementById("tokens");

export function resetTokens(promptTokens) {
  const spans = promptTokens.map(({ text }) => {
    const span = document.createElement("span");
    span.className = "prompt-token";
    span.textContent = text;
    return span;
  });
  container.replaceChildren(...spans);
}

export function appendToken(frame, onSelect) {
  const button = document.createElement("button");
  const level = Math.min(frame.entropy / ENTROPY_CEILING, 1);
  button.type = "button";
  button.className = "token";
  button.dataset.step = frame.step;
  button.textContent = frame.text.replaceAll("\n", "\u21b5");
  button.style.backgroundColor = `rgba(var(--uncertainty), ${(0.6 * level).toFixed(3)})`;
  button.style.borderBottomWidth = `${(3 * level).toFixed(1)}px`;
  button.setAttribute("aria-label", `${visible(frame.text)}, entropy ${frame.entropy.toFixed(2)}`);

  const describe = () => [
    `entropy ${frame.entropy.toFixed(3)} nats`,
    ...frame.candidates.map((c) =>
      `${c.id === frame.id ? ">" : " "} ${(100 * c.probability).toFixed(1).padStart(5)}%  ${visible(c.text)}`),
  ].join("\n");

  button.addEventListener("pointermove", (e) => showTooltip(describe(), e.clientX, e.clientY));
  button.addEventListener("focus", () => {
    const box = button.getBoundingClientRect();
    showTooltip(describe(), box.left, box.bottom);
  });
  button.addEventListener("pointerleave", hideTooltip);
  button.addEventListener("blur", hideTooltip);
  button.addEventListener("click", () => onSelect(frame.step));
  container.append(button);
  if (frame.text.includes("\n")) container.append("\n".repeat(frame.text.split("\n").length - 1));
}

export function focusToken(step) {
  for (const button of container.querySelectorAll(".token")) {
    button.classList.toggle("focused", Number(button.dataset.step) === step);
  }
}
