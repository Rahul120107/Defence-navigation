"""Tests for Render single-port reverse proxy and bridge URL adaptation."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
import urllib.request

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
import uvicorn

try:
    from websockets.asyncio.client import connect as ws_connect
except ImportError:  # pragma: no cover
    from websockets import connect as ws_connect  # type: ignore[no-redef]

from aircraft_sim.bridge import get_bridge_client_urls, get_simulation_bridge
from aircraft_sim.flight_scene import build_flight_simulator_html
from aircraft_sim.nv_lab import build_nv_lab_3d_html, build_nv_lab_live_panel_html
from server import create_proxy_app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http(url: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1):
                return
        except Exception:
            time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {url}")


def test_bridge_client_urls_local_and_public_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BRIDGE_PUBLIC_PATH", raising=False)
    src_local, js_local = get_bridge_client_urls(8765)
    assert src_local == "http://127.0.0.1:8765/three.min.js"
    assert ":8765/ws" in js_local

    html_local = build_flight_simulator_html(8765)
    assert "http://127.0.0.1:8765/three.min.js" in html_local

    monkeypatch.setenv("BRIDGE_PUBLIC_PATH", "/bridge")
    src_pub, js_pub = get_bridge_client_urls(8765)
    assert src_pub == "/bridge/three.min.js"
    assert "/bridge/ws" in js_pub
    assert "wss:" in js_pub

    for html in (
        build_flight_simulator_html(8765),
        build_nv_lab_live_panel_html(8765),
        build_nv_lab_3d_html(8765, {}),
    ):
        assert "/bridge/three.min.js" in html
        assert "127.0.0.1:8765" not in html


def test_proxy_app_routes_bridge_http_and_websocket() -> None:
    bridge = get_simulation_bridge()
    bridge_port = bridge.ensure_started()

    dummy_st_port = _free_port()
    proxy_port = _free_port()

    stub_app = Starlette(
        routes=[
            Route("/_stcore/health", lambda _r: PlainTextResponse("ok")),
            Route("/", lambda _r: PlainTextResponse("streamlit-root-ok")),
        ]
    )
    stub_srv = uvicorn.Server(
        uvicorn.Config(stub_app, host="127.0.0.1", port=dummy_st_port, log_level="error")
    )
    stub_thread = threading.Thread(target=stub_srv.run, daemon=True)
    stub_thread.start()

    proxy_app = create_proxy_app(streamlit_port=dummy_st_port, bridge_port=bridge_port)
    proxy_srv = uvicorn.Server(
        uvicorn.Config(proxy_app, host="127.0.0.1", port=proxy_port, log_level="error")
    )
    proxy_thread = threading.Thread(target=proxy_srv.run, daemon=True)
    proxy_thread.start()

    try:
        _wait_http(f"http://127.0.0.1:{dummy_st_port}/_stcore/health")
        _wait_http(f"http://127.0.0.1:{proxy_port}/healthz")

        with urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/healthz", timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["status"] == "ok"

        with urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/", timeout=5) as r:
            assert r.read().decode("utf-8") == "streamlit-root-ok"

        with urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/bridge/three.min.js", timeout=5) as r:
            assert len(r.read()) > 10000

        with urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/bridge/state", timeout=5) as r:
            assert "time_s" in json.loads(r.read().decode("utf-8"))

        async def _ws_check() -> None:
            async with ws_connect(f"ws://127.0.0.1:{proxy_port}/bridge/ws") as ws:
                snapshot = json.loads(await ws.recv())
                assert "airspeed_mps" in snapshot
                await ws.send(json.dumps({"type": "control", "throttle": 0.62}))
                updated = json.loads(await ws.recv())
                assert updated["throttle"] == pytest.approx(0.62, abs=1e-4)

        asyncio.run(_ws_check())
    finally:
        proxy_srv.should_exit = True
        stub_srv.should_exit = True
        proxy_thread.join(timeout=2.0)
        stub_thread.join(timeout=2.0)
