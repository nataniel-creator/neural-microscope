const tooltip = document.getElementById("tooltip");

export function visible(text) {
  return text.replaceAll("\n", "\u21b5").replaceAll("\t", "\u21e5").replaceAll(" ", "\u00b7") || "\u2205";
}

export function showTooltip(content, x, y) {
  tooltip.textContent = content;
  tooltip.hidden = false;
  const { width, height } = tooltip.getBoundingClientRect();
  tooltip.style.left = `${Math.max(4, Math.min(x + 12, window.innerWidth - width - 4))}px`;
  tooltip.style.top = `${y + 16 + height > window.innerHeight ? y - height - 8 : y + 16}px`;
}

export function hideTooltip() {
  tooltip.hidden = true;
}
