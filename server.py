"""Single-port Render/cloud entrypoint for the NV-Center Simulation Dashboard.

Runs Streamlit on an internal localhost port and exposes a unified Starlette +
Uvicorn HTTP/WebSocket proxy on ``0.0.0.0:$PORT`` so both Streamlit and the
real-time Flight Simulator / NV-Lab SimulationBridge share one public port
and HTTPS/WSS origin:
- ``/healthz`` -> health check for Render
- ``/bridge/*`` -> proxied to SimulationBridge (HTTP + ``/bridge/ws``)
- ``/*`` -> proxied to Streamlit (HTTP + ``/_stcore/stream`` WebSocket)
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path
import socket
import subprocess
import sys
from typing import Iterable

import requests
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect
import uvicorn

try:
    from websockets.asyncio.client import connect as ws_connect
except ImportError:  # pragma: no cover - fallback for websockets < 14
    from websockets import connect as ws_connect  # type: ignore[no-redef]


ROOT_DIR = Path(__file__).resolve().parent
APP_PATH = ROOT_DIR / "app.py"

_HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "content-encoding",
    "host",
})


def _can_bind(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _pick_internal_port(preferred: int, search_end: int, excluded: set[int]) -> int:
    for candidate in [preferred, *range(preferred + 1, search_end + 1)]:
        if candidate not in excluded and candidate > 0 and _can_bind(candidate):
            return candidate
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _filter_headers(items: Iterable[tuple[str, str]]) -> dict[str, str]:
    return {
        k: v for k, v in items
        if k.lower() not in _HOP_BY_HOP_HEADERS
    }


def create_proxy_app(
    streamlit_port: int,
    bridge_port: int,
    streamlit_proc: subprocess.Popen[bytes] | None = None,
) -> Starlette:
    """Create the unified ASGI reverse-proxy application."""
    st_http = f"http://127.0.0.1:{streamlit_port}"
    st_ws = f"ws://127.0.0.1:{streamlit_port}"
    br_http = f"http://127.0.0.1:{bridge_port}"
    br_ws = f"ws://127.0.0.1:{bridge_port}"

    http_session = requests.Session()

    def _do_http_request(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes,
    ) -> requests.Response:
        return http_session.request(
            method=method,
            url=url,
            headers=headers,
            data=body or None,
            allow_redirects=False,
            timeout=30.0,
        )

    async def _proxy_http(request: Request, base_url: str, target_path: str) -> Response:
        clean_path = target_path.lstrip("/")
        url = f"{base_url}/{clean_path}" if clean_path else f"{base_url}/"
        if request.url.query:
            url = f"{url}?{request.url.query}"

        req_headers = _filter_headers(request.headers.items())
        req_headers["accept-encoding"] = "identity"
        body = await request.body()

        try:
            upstream = await asyncio.to_thread(
                _do_http_request, request.method, url, req_headers, body
            )
        except requests.RequestException as exc:
            return JSONResponse(
                {"error": "Upstream service unavailable", "detail": str(exc)},
                status_code=503,
            )

        resp_headers = _filter_headers(upstream.headers.items())
        resp = Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=resp_headers,
        )
        raw_headers = getattr(upstream.raw, "headers", None)
        if raw_headers is not None and hasattr(raw_headers, "getlist"):
            for cookie in raw_headers.getlist("set-cookie"):
                resp.headers.append("set-cookie", cookie)
        return resp

    async def _proxy_websocket(
        client_ws: WebSocket,
        ws_base_url: str,
        target_path: str,
    ) -> None:
        clean_path = target_path.lstrip("/")
        url = f"{ws_base_url}/{clean_path}" if clean_path else f"{ws_base_url}/"
        if client_ws.url.query:
            url = f"{url}?{client_ws.url.query}"

        raw_proto = client_ws.headers.get("sec-websocket-protocol", "")
        subprotocols = [p.strip() for p in raw_proto.split(",") if p.strip()]
        extra_headers: dict[str, str] = {}
        cookie_hdr = client_ws.headers.get("cookie")
        if cookie_hdr:
            extra_headers["Cookie"] = cookie_hdr

        connect_kwargs: dict[str, object] = {
            "max_size": None,
            "open_timeout": 10.0,
        }
        if subprotocols:
            connect_kwargs["subprotocols"] = subprotocols
        if extra_headers:
            connect_kwargs["additional_headers"] = extra_headers

        try:
            async with ws_connect(url, **connect_kwargs) as upstream_ws:
                negotiated = getattr(upstream_ws, "subprotocol", None)
                await client_ws.accept(subprotocol=negotiated)

                async def client_to_upstream() -> None:
                    while True:
                        msg = await client_ws.receive()
                        msg_type = msg.get("type")
                        if msg_type == "websocket.disconnect":
                            break
                        if msg.get("text") is not None:
                            await upstream_ws.send(msg["text"])
                        elif msg.get("bytes") is not None:
                            await upstream_ws.send(msg["bytes"])

                async def upstream_to_client() -> None:
                    async for payload in upstream_ws:
                        if isinstance(payload, bytes):
                            await client_ws.send_bytes(payload)
                        else:
                            await client_ws.send_text(payload)

                t_up = asyncio.create_task(client_to_upstream())
                t_dn = asyncio.create_task(upstream_to_client())
                done, pending = await asyncio.wait(
                    {t_up, t_dn},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
                for task in done:
                    with contextlib.suppress(WebSocketDisconnect, BaseException):
                        task.result()
        except Exception:
            with contextlib.suppress(Exception):
                await client_ws.close(code=1011)

    async def healthz(_request: Request) -> JSONResponse:
        if streamlit_proc is not None and streamlit_proc.poll() is not None:
            return JSONResponse({"status": "error", "detail": "streamlit exited"}, status_code=503)
        try:
            resp = await asyncio.to_thread(
                http_session.get, f"{st_http}/_stcore/health", timeout=2.0
            )
            if resp.status_code == 200:
                return JSONResponse({"status": "ok"})
        except requests.RequestException:
            pass
        return JSONResponse({"status": "starting"}, status_code=503)

    async def bridge_http_proxy(request: Request) -> Response:
        return await _proxy_http(request, br_http, request.path_params.get("path", ""))

    async def bridge_ws_proxy(websocket: WebSocket) -> None:
        await _proxy_websocket(websocket, br_ws, websocket.path_params.get("path", ""))

    async def streamlit_http_proxy(request: Request) -> Response:
        return await _proxy_http(request, st_http, request.path_params.get("path", ""))

    async def streamlit_ws_proxy(websocket: WebSocket) -> None:
        await _proxy_websocket(websocket, st_ws, websocket.path_params.get("path", ""))

    methods = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]
    return Starlette(
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            WebSocketRoute("/bridge/{path:path}", bridge_ws_proxy),
            Route("/bridge/{path:path}", bridge_http_proxy, methods=methods),
            Route("/", streamlit_http_proxy, methods=methods),
            WebSocketRoute("/{path:path}", streamlit_ws_proxy),
            Route("/{path:path}", streamlit_http_proxy, methods=methods),
        ]
    )


def _launch_streamlit(streamlit_port: int, bridge_port: int) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env["BRIDGE_PORT"] = str(bridge_port)
    env["BRIDGE_PUBLIC_PATH"] = "/bridge"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(streamlit_port),
        "--server.headless",
        "true",
        "--server.enableCORS",
        "false",
        "--server.enableXsrfProtection",
        "false",
        "--browser.gatherUsageStats",
        "false",
    ]
    return subprocess.Popen(cmd, cwd=str(ROOT_DIR), env=env)


def main() -> None:
    public_port = int(os.environ.get("PORT", "8501"))
    excluded = {public_port}
    streamlit_port = _pick_internal_port(8502, 8599, excluded)
    excluded.add(streamlit_port)
    bridge_port = _pick_internal_port(8765, 8799, excluded)

    streamlit_proc = _launch_streamlit(streamlit_port, bridge_port)
    app = create_proxy_app(streamlit_port, bridge_port, streamlit_proc=streamlit_proc)

    try:
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=public_port,
            log_level="info",
            proxy_headers=True,
            forwarded_allow_ips="*",
        )
    finally:
        if streamlit_proc.poll() is None:
            streamlit_proc.terminate()
            try:
                streamlit_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                streamlit_proc.kill()


if __name__ == "__main__":
    main()
