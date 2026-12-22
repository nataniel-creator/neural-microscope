import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from backend.engine import Engine

VOCAB = 256
LAYERS = 3
HEADS = 4
PROMPT = "abc"


class ByteTokenizer:
    def __call__(self, text):
        return {"input_ids": list(text.encode())}

    def decode(self, token_ids, skip_special_tokens=False):
        ids = [i for i in token_ids if not (skip_special_tokens and i == 0)]
        return bytes(ids).decode(errors="replace")


@pytest.fixture(params=[(Qwen2Config, Qwen2ForCausalLM), (LlamaConfig, LlamaForCausalLM)])
def engine(request):
    config_class, model_class = request.param
    torch.manual_seed(0)
    config = config_class(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=0,
        eos_token_id=0,
        attn_implementation="eager",
    )
    return Engine(model_class(config), ByteTokenizer())


def test_attention_covers_growing_context(engine):
    for step in engine.generate(PROMPT, max_new_tokens=4):
        assert step.attention.shape == (LAYERS, HEADS, len(PROMPT) + step.index)
        assert torch.allclose(step.attention.sum(-1), torch.ones(LAYERS, HEADS), atol=1e-5)


def test_cached_loop_matches_uncached_forward(engine):
    steps = list(engine.generate(PROMPT, max_new_tokens=4))
    ids = engine.encode(PROMPT) + [s.token_id for s in steps]

    for step in steps:
        context = torch.tensor([ids[: len(PROMPT) + step.index]])
        with torch.inference_mode():
            full = engine.model(
                input_ids=context,
                use_cache=False,
                output_attentions=True,
                output_hidden_states=True,
            )
        expected_attention = torch.stack([a[0, :, -1] for a in full.attentions])
        assert torch.allclose(step.attention, expected_attention, atol=1e-5)
        # The final entry of hidden_states is taken after the output norm, so it is excluded.
        expected_norms = [h[0, -1].norm().item() for h in full.hidden_states[1:-1]]
        assert step.norms[:-1] == pytest.approx(expected_norms, rel=1e-4)
        assert len(step.norms) == LAYERS


def test_greedy_matches_transformers_generate(engine):
    ours = [s.token_id for s in engine.generate(PROMPT, max_new_tokens=6)]
    reference = engine.model.generate(
        torch.tensor([engine.encode(PROMPT)]), max_new_tokens=6, do_sample=False, pad_token_id=0
    )

    assert ours == reference[0, len(PROMPT) :].tolist()


def test_seeded_sampling_is_reproducible(engine):
    def run():
        steps = engine.generate(PROMPT, max_new_tokens=6, temperature=1.0, seed=7)
        return [s.token_id for s in steps]

    assert run() == run()


def test_hooks_are_removed_between_steps(engine):
    next(engine.generate(PROMPT, max_new_tokens=4))

    assert not any(module._forward_hooks for module in engine.model.modules())


def test_generation_stops_at_eos(engine, monkeypatch):
    monkeypatch.setattr(engine, "_select", lambda *args: 0)
    steps = list(engine.generate(PROMPT, max_new_tokens=4))

    assert len(steps) == 1
    assert steps[0].is_eos
    assert steps[0].text == ""


def test_multibyte_character_is_emitted_whole(engine, monkeypatch):
    tokens = iter("ż".encode())
    monkeypatch.setattr(engine, "_select", lambda *args: next(tokens))

    assert [s.text for s in engine.generate(PROMPT, max_new_tokens=2)] == ["", "ż"]


@pytest.mark.parametrize("prompt, max_new_tokens", [("", 1), ("abc", 100)])
def test_invalid_request_is_rejected_before_iteration(engine, prompt, max_new_tokens):
    with pytest.raises(ValueError):
        engine.generate(prompt, max_new_tokens=max_new_tokens)
