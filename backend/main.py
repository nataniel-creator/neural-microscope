import argparse
import asyncio
import contextlib
import logging
import mimetypes
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from backend import protocol
from backend.config import Settings
from backend.engine import Engine, Step

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

log = logging.getLogger("neural_microscope")


class Session:
    """State of one WebSocket connection, including the attention of its last run."""

    def __init__(self, websocket: WebSocket, engine: Engine, settings: Settings):
        self.websocket = websocket
        self.engine = engine
        self.settings = settings
        self.layer = 0
        self.head = 0
        self.history: list[torch.Tensor] = []
        self.running = False
        self.task: asyncio.Task | None = None
        self.cancelled = asyncio.Event()
        self.send_lock = asyncio.Lock()

    async def send(self, message: BaseModel) -> None:
        async with self.send_lock:
            await self.websocket.send_text(message.model_dump_json())

    async def error(self, text: str) -> None:
        await self.send(protocol.Error(message=text))

    async def serve(self) -> None:
        await self.send(
            protocol.Ready(
                model=self.settings.model_id,
                layers=self.engine.num_layers,
                heads=self.engine.num_heads,
                device=str(self.engine.device),
                max_new_tokens=self.settings.max_new_tokens,
                temperature=self.settings.temperature,
            )
        )
        try:
            while True:
                frame = await self.websocket.receive()
                if frame["type"] == "websocket.disconnect":
                    return
                await self.handle(frame.get("text") or "")
        finally:
            self.cancelled.set()
            if self.task:
                await self.task

    async def handle(self, raw: str) -> None:
        try:
            message = protocol.client_message.validate_json(raw)
        except ValidationError as exc:
            first = exc.errors()[0]
            location = ".".join(str(part) for part in first["loc"])
            await self.error(f"invalid message: {location} {first['msg']}".strip())
            return

        match message:
            case protocol.Generate():
                await self.start(message)
            case protocol.Cancel():
                self.cancelled.set()
            case protocol.Select():
                if await self.check_head(message.layer, message.head):
                    self.layer, self.head = message.layer, message.head
            case protocol.AttentionRequest():
                if not await self.check_head(message.layer, message.head):
                    return
                if message.step >= len(self.history):
                    await self.error(f"step {message.step} has not been generated")
                    return
                await self.send(self.row(message.step, message.layer, message.head))

    async def check_head(self, layer: int, head: int) -> bool:
        if layer < self.engine.num_layers and head < self.engine.num_heads:
            return True
        await self.error(f"layer {layer}, head {head} is out of range")
        return False

    async def start(self, request: protocol.Generate) -> None:
        if self.running:
            await self.error("generation already running")
            return

        prompt_ids = self.engine.encode(request.prompt)
        if len(prompt_ids) > self.settings.max_prompt_tokens:
            await self.error(f"prompt exceeds {self.settings.max_prompt_tokens} tokens")
            return

        temperature = request.temperature
        try:
            steps = self.engine.generate(
                request.prompt,
                max_new_tokens=request.max_new_tokens or self.settings.max_new_tokens,
                temperature=self.settings.temperature if temperature is None else temperature,
                top_k=self.settings.top_k,
                seed=request.seed,
            )
        except ValueError as exc:
            await self.error(str(exc))
            return

        self.history = []
        self.cancelled.clear()
        self.running = True
        await self.send(
            protocol.Started(
                prompt_tokens=[
                    protocol.TokenRef(id=i, text=self.engine.tokenizer.decode([i]))
                    for i in prompt_ids
                ]
            )
        )
        self.task = asyncio.create_task(self.stream(steps))

    async def stream(self, steps: Iterator[Step]) -> None:
        reason = "length"
        try:
            while True:
                if self.cancelled.is_set():
                    reason = "cancelled"
                    break
                step = await asyncio.to_thread(next, steps, None)
                if step is None:
                    break
                self.history.append(step.attention)
                await self.send(self.frame(step))
                if step.is_eos:
                    reason = "eos"
        except WebSocketDisconnect:
            return
        except Exception:
            log.exception("generation failed")
            reason = "error"
            with contextlib.suppress(Exception):
                await self.error("generation failed")
        finally:
            self.running = False
        with contextlib.suppress(Exception):
            await self.send(protocol.Done(reason=reason))

    def row(self, step: int, layer: int, head: int) -> protocol.AttentionRow:
        weights = self.history[step][layer, head].tolist()
        return protocol.AttentionRow(
            step=step, layer=layer, head=head, weights=[round(w, 5) for w in weights]
        )

    def frame(self, step: Step) -> protocol.Token:
        return protocol.Token(
            step=step.index,
            id=step.token_id,
            text=step.text,
            entropy=step.entropy,
            candidates=[
                protocol.CandidateToken(id=c.token_id, text=c.text, probability=c.probability)
                for c in step.candidates
            ],
            norms=step.norms,
            attention=self.row(step.index, self.layer, self.head),
        )


def same_origin(websocket: WebSocket) -> bool:
    """Rejects pages from other sites; clients without an Origin header are allowed."""
    origin = websocket.headers.get("origin")
    return origin is None or urlsplit(origin).netloc == websocket.headers.get("host")


def create_app(engine: Engine, settings: Settings, frontend_dir: Path = FRONTEND_DIR) -> FastAPI:
    # Some Windows registries map .js to text/plain, which browsers refuse to run as a module.
    mimetypes.add_type("text/javascript", ".js")
    app = FastAPI(title="Neural Microscope")

    @app.websocket("/ws")
    async def stream(websocket: WebSocket) -> None:
        if not same_origin(websocket):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        with contextlib.suppress(WebSocketDisconnect):
            await Session(websocket, engine, settings).serve()

    if frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
    return app


def main() -> None:
    defaults = Settings()
    parser = argparse.ArgumentParser(prog="neural-microscope")
    parser.add_argument("--model", default=defaults.model_id)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = replace(defaults, model_id=args.model, device=args.device)
    log.info("loading %s", settings.model_id)
    engine = Engine.load(settings.model_id, settings.device)
    uvicorn.run(create_app(engine, settings), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
