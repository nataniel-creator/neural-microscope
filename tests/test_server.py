import time

import pytest
from conftest import HEADS, LAYERS, PROMPT
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.config import Settings
from backend.main import FRONTEND_DIR, create_app


@pytest.fixture
def client(engine, monkeypatch, tmp_path):
    def select(*args):
        time.sleep(0.02)
        return 65

    monkeypatch.setattr(engine, "_select", select)
    settings = Settings(model_id="tiny", max_new_tokens=4, max_prompt_tokens=16)
    with TestClient(create_app(engine, settings, tmp_path)) as client:
        yield client


@pytest.fixture
def socket(client):
    with client.websocket_connect("/ws") as socket:
        assert socket.receive_json()["type"] == "ready"
        yield socket


def generate(socket, **fields):
    socket.send_json({"type": "generate", "prompt": PROMPT, **fields})


def collect(socket):
    frames = [socket.receive_json()]
    while frames[-1]["type"] != "done":
        frames.append(socket.receive_json())
    return frames


def test_stream_has_one_frame_per_token(socket):
    generate(socket)
    started, *tokens, done = collect(socket)

    assert [t["text"] for t in started["prompt_tokens"]] == list(PROMPT)
    assert [t["step"] for t in tokens] == [0, 1, 2, 3]
    assert [len(t["attention"]["weights"]) for t in tokens] == [3, 4, 5, 6]
    assert all(len(t["norms"]) == LAYERS and len(t["candidates"]) == 5 for t in tokens)
    assert done["reason"] == "length"


def test_selected_head_is_streamed_and_history_is_served(socket):
    socket.send_json({"type": "select", "layer": 2, "head": 1})
    generate(socket)
    token = collect(socket)[1]
    assert (token["attention"]["layer"], token["attention"]["head"]) == (2, 1)

    socket.send_json({"type": "attention", "step": 0, "layer": 2, "head": 1})
    assert socket.receive_json() == token["attention"]


@pytest.mark.parametrize(
    "message",
    [
        {"type": "unknown"},
        {"type": "generate", "prompt": ""},
        {"type": "generate", "prompt": "x" * 17},
        {"type": "generate", "prompt": "abc", "max_new_tokens": 100},
        {"type": "select", "layer": LAYERS, "head": 0},
        {"type": "attention", "step": 0, "layer": 0, "head": HEADS},
        {"type": "attention", "step": 9, "layer": 0, "head": 0},
    ],
)
def test_invalid_request_keeps_connection_open(socket, message):
    socket.send_json(message)
    assert socket.receive_json()["type"] == "error"

    generate(socket, max_new_tokens=1)
    assert collect(socket)[-1]["reason"] == "length"


def test_malformed_and_binary_frames_are_reported(socket):
    socket.send_text("{")
    assert socket.receive_json()["type"] == "error"
    socket.send_bytes(b"\x00")
    assert socket.receive_json()["type"] == "error"


def test_cancel_stops_generation_and_keeps_history(socket):
    generate(socket, max_new_tokens=50)
    socket.receive_json()
    socket.receive_json()
    socket.send_json({"type": "cancel"})
    rest = collect(socket)

    assert rest[-1]["reason"] == "cancelled"
    assert len(rest) < 20
    socket.send_json({"type": "attention", "step": 0, "layer": 0, "head": 0})
    assert socket.receive_json()["type"] == "attention"


def test_second_request_is_rejected_while_running(socket):
    generate(socket, max_new_tokens=8)
    generate(socket)
    frames = collect(socket)

    assert [f["message"] for f in frames if f["type"] == "error"] == ["generation already running"]
    assert sum(f["type"] == "token" for f in frames) == 8


def test_disconnect_during_generation_leaves_server_usable(client):
    with client.websocket_connect("/ws") as socket:
        socket.receive_json()
        generate(socket, max_new_tokens=50)
        socket.receive_json()

    with client.websocket_connect("/ws") as socket:
        socket.receive_json()
        generate(socket, max_new_tokens=2)
        assert collect(socket)[-1]["reason"] == "length"


def test_foreign_origin_is_rejected(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "http://example.com"}) as socket:
            socket.receive_json()


@pytest.mark.parametrize("path", sorted(p.name for p in FRONTEND_DIR.iterdir()))
def test_frontend_files_are_served(engine, path):
    client = TestClient(create_app(engine, Settings(model_id="tiny")))
    response = client.get(f"/{path}")

    assert response.status_code == 200
    if path.endswith(".js"):
        assert response.headers["content-type"].startswith("text/javascript")
