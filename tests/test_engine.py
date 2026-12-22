from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from conftest import HEADS, LAYERS, PROMPT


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


def test_concurrent_generations_do_not_share_captures(engine):
    def run(prompt):
        return [s.attention for s in engine.generate(prompt, max_new_tokens=8)]

    prompts = ["abc", "defghij"]
    expected = [run(p) for p in prompts]
    with ThreadPoolExecutor(2) as pool:
        actual = list(pool.map(run, prompts))

    for got, want in zip(actual, expected):
        assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
