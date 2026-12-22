import torch
from torch import nn

from backend.metrics import l2_norm


class ForwardCapture:
    """Records, for the last position of one forward pass, per-layer hidden state
    norms and the attention row of every head."""

    def __init__(self, layers: nn.ModuleList):
        self._layers = layers
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._norms: list[float] = []
        self._attention: list[torch.Tensor] = []

    def __enter__(self) -> "ForwardCapture":
        self._norms.clear()
        self._attention.clear()
        for layer in self._layers:
            self._handles.append(layer.register_forward_hook(self._on_layer))
            self._handles.append(layer.self_attn.register_forward_hook(self._on_attention))
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _on_layer(self, module, args, output) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        self._norms.append(l2_norm(hidden[0, -1]))

    def _on_attention(self, module, args, output) -> None:
        weights = output[1]
        if weights is None:
            raise RuntimeError("attention weights unavailable; load the model with eager attention")
        self._attention.append(weights[0, :, -1].detach().float().cpu())

    @property
    def norms(self) -> list[float]:
        return list(self._norms)

    @property
    def attention(self) -> torch.Tensor:
        """Tensor of shape (layers, heads, context_length)."""
        return torch.stack(self._attention)
