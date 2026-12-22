import threading
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from backend import metrics
from backend.hooks import ForwardCapture


@dataclass(frozen=True)
class Candidate:
    token_id: int
    text: str
    probability: float


@dataclass(frozen=True)
class Step:
    index: int
    token_id: int
    text: str
    entropy: float
    candidates: list[Candidate]
    norms: list[float]
    attention: torch.Tensor
    is_eos: bool


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class Engine:
    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        # Hooks live on the shared model, so concurrent forwards would record each other.
        self._forward_lock = threading.Lock()

    @property
    def num_layers(self) -> int:
        return self.model.config.num_hidden_layers

    @property
    def num_heads(self) -> int:
        return self.model.config.num_attention_heads

    @classmethod
    def load(cls, model_id: str, device: str = "auto") -> "Engine":
        device = resolve_device(device)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            attn_implementation="eager",
            dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        ).to(device)
        return cls(model, AutoTokenizer.from_pretrained(model_id))

    def encode(self, prompt: str) -> list[int]:
        return self.tokenizer(prompt)["input_ids"]

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int = 5,
        seed: int | None = None,
    ) -> Iterator[Step]:
        prompt_ids = self.encode(prompt)
        if not prompt_ids:
            raise ValueError("prompt produced no tokens")
        limit = self.model.config.max_position_embeddings
        if len(prompt_ids) + max_new_tokens > limit:
            raise ValueError(f"prompt and max_new_tokens exceed the context limit of {limit}")
        return self._run(prompt_ids, max_new_tokens, temperature, top_k, seed)

    def _run(self, prompt_ids, max_new_tokens, temperature, top_k, seed) -> Iterator[Step]:
        generator = torch.Generator()
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)

        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        capture = ForwardCapture(self.model.model.layers)
        inputs = torch.tensor([prompt_ids], device=self.device)
        cache = None
        generated: list[int] = []
        emitted = ""

        for index in range(max_new_tokens):
            with self._forward_lock, torch.inference_mode(), capture:
                output = self.model(input_ids=inputs, cache=cache, use_cache=True)
            cache = output.cache
            logits = output.logits[0, -1].float().cpu()
            token_id = self._select(logits, temperature, generator)
            generated.append(token_id)

            decoded = self.decode(generated)
            text = ""
            # A token may end inside a multi-byte character; hold it until complete.
            if not decoded.endswith("\ufffd"):
                text, emitted = decoded[len(emitted) :], decoded

            is_eos = token_id in eos_ids
            yield Step(
                index=index,
                token_id=token_id,
                text=text,
                entropy=metrics.entropy(logits),
                candidates=[
                    Candidate(i, self.tokenizer.decode([i]), p)
                    for i, p in metrics.top_k(logits, top_k)
                ],
                norms=capture.norms,
                attention=capture.attention,
                is_eos=is_eos,
            )
            if is_eos:
                return
            inputs = torch.tensor([[token_id]], device=self.device)

    @staticmethod
    def _select(logits: torch.Tensor, temperature: float, generator: torch.Generator) -> int:
        if temperature <= 0:
            return int(logits.argmax())
        probs = torch.softmax(logits / temperature, dim=-1)
        return int(torch.multinomial(probs, 1, generator=generator))
