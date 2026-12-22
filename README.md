# Neural Activation and Attention Microscope

A local diagnostic tool that shows what happens inside a small Transformer while it generates each token.

- Per-token uncertainty: logit entropy and the top-5 candidates.
- L2 norm of the hidden state of every layer, as a layers by tokens heatmap.
- Attention of any layer and head over the preceding tokens, as an interactive graph.

## Data flow

```mermaid
flowchart LR
    UI[Browser] -- "generate, cancel, select, attention" --> WS[FastAPI WebSocket]
    WS --> Loop[Autoregressive loop with KV cache]
    Loop --> Model[Transformer, eager attention]
    Model -- forward hooks --> Capture[Attention rows and hidden state norms]
    Model -- logits --> Metrics[Entropy and top-k]
    Capture --> Frame[Token frame, JSON]
    Metrics --> Frame
    Capture --> History[(Per-connection attention history)]
    Frame --> UI
    History -- on request --> UI
```

## How it works

The engine runs its own decoding loop so that every forward pass can be observed. Forward hooks are attached for the duration of one pass and record, for the last position, the hidden state norm of each layer and the attention row of each head.

Attention weights are only available with the `eager` implementation, which the loader enforces. A token frame carries the attention of the selected layer and head only. The full `layers x heads x context` tensor of every step stays on the server and is sent on request.

Entropy is computed from the raw logits, before temperature is applied, in nats.

## Run

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/nataniel-creator/neural-microscope.git
cd neural-microscope
uv run neural-microscope
```

Open http://127.0.0.1:8000. The first start downloads the model weights from Hugging Face (about 1 GB for the default model).

## Configuration

| Option | Environment variable | Default |
|---|---|---|
| `--model` | `NM_MODEL` | `Qwen/Qwen2.5-0.5B` |
| `--device` | `NM_DEVICE` | `auto` |
| `--host` | | `127.0.0.1` |
| `--port` | | `8000` |
| | `NM_MAX_NEW_TOKENS` | `128` |
| | `NM_MAX_PROMPT_TOKENS` | `1024` |
| | `NM_TEMPERATURE` | `0.8` |
| | `NM_TOP_K` | `5` |

Another model, for example:

```sh
uv run neural-microscope --model HuggingFaceTB/SmolLM2-360M
```

The hooks expect the layer layout of Llama and Qwen2 style models (`model.layers[i].self_attn`).

## Limitations

- The default models are base models: they continue text and do not follow chat instructions.
- Attention weights show where a head reads from. They are not an explanation of why a token was chosen.
- On Windows the default PyTorch wheel is CPU only. GPU use requires installing a CUDA build of PyTorch.
- The server has no authentication. Keep it bound to localhost.

## Development

```sh
uv run pytest
```

Tests use tiny randomly initialised models and need no downloads.

## License

MIT
