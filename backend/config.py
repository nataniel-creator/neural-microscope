import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(f"NM_{name}", default)


@dataclass(frozen=True)
class Settings:
    model_id: str = field(default_factory=lambda: _env("MODEL", "Qwen/Qwen2.5-0.5B"))
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))
    max_new_tokens: int = field(default_factory=lambda: int(_env("MAX_NEW_TOKENS", "128")))
    temperature: float = field(default_factory=lambda: float(_env("TEMPERATURE", "0.8")))
    max_prompt_tokens: int = field(
        default_factory=lambda: int(_env("MAX_PROMPT_TOKENS", "1024"))
    )
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
