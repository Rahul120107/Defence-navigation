"""
Real-Time HTTP + WebSocket Bridge for the 3D Three.js Flight Simulator.

Runs a lightweight Starlette + Uvicorn server in a daemon thread sharing the
live AircraftPhysicsSimulator instance with Streamlit:
- Serves bundled Three.js (/three.min.js) locally with zero CDN dependency
- Streams 20 Hz physics state, sensor & navigation telemetry over WebSocket (/ws)
- Applies live GUI and keyboard flight controls directly to AircraftPhysicsSimulator
- Maintains a single physics ticker synchronized with Simulation Speed & Pause/Resume
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import socket
import threading
import time
from typing import Any

import numpy as np
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect
import uvicorn

from aircraft_sim.nv_lab import NVLabConfig, NVLabEngine
from aircraft_sim.simulator import AircraftPhysicsSimulator
from aircraft_sim.south_india_geo import get_dem_grid_dict, load_south_india_geojson


_STATIC_DIR = Path(__file__).resolve().parent / "static"
_THREE_JS_PATH = _STATIC_DIR / "three.min.js"


def _can_bind_port(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _find_free_port(start: int = 8765, end: int = 8799) -> int:
    env_port = os.environ.get("BRIDGE_PORT", "").strip()
    if env_port.isdigit():
        candidate = int(env_port)
        if candidate > 0 and _can_bind_port(candidate):
            return candidate
    for port in range(start, end + 1):
        if _can_bind_port(port):
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def get_bridge_client_urls(bridge_port: int) -> tuple[str, str]:
    """Return (three_js_src, js_endpoints_snippet) for embedded 3D/WS HTML panels.

    When BRIDGE_PUBLIC_PATH is set (e.g. '/bridge' behind a single-port cloud
    reverse proxy like Render), the browser loads assets and WebSockets over the
    same HTTPS/WSS origin instead of hitting a separate localhost port.
    """
    public_path = os.environ.get("BRIDGE_PUBLIC_PATH", "").strip().rstrip("/")
    if public_path:
        three_js_src = f"{public_path}/three.min.js"
        js_snippet = (
            "  const _bridgeOrigin = (() => {\n"
            "    try {\n"
            "      const pLoc = window.parent && window.parent.location;\n"
            "      if (pLoc && pLoc.origin && pLoc.origin !== 'null') return pLoc.origin;\n"
            "    } catch (e) {}\n"
            "    if (window.location.origin && window.location.origin !== 'null') return window.location.origin;\n"
            "    if (document.referrer) {\n"
            "      try { return new URL(document.referrer).origin; } catch (e) {}\n"
            "    }\n"
            "    return 'http://127.0.0.1';\n"
            "  })();\n"
            "  const _wsOrigin = _bridgeOrigin.replace(/^https:/, 'wss:').replace(/^http:/, 'ws:');\n"
            f"  const BRIDGE_HTTP = `${{_bridgeOrigin}}{public_path}`;\n"
            f"  const BRIDGE_WS = `${{_wsOrigin}}{public_path}/ws`;"
        )
        return three_js_src, js_snippet

    three_js_src = f"http://127.0.0.1:{bridge_port}/three.min.js"
    js_snippet = (
        f"  const BRIDGE_HTTP = `http://${{window.location.hostname || '127.0.0.1'}}:{bridge_port}`;\n"
        f"  const BRIDGE_WS = `ws://${{window.location.hostname || '127.0.0.1'}}:{bridge_port}/ws`;"
    )
    return three_js_src, js_snippet


class SimulationBridge:
    """Thread-safe controller & WebSocket/HTTP server bound to the active simulator."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.sim: AircraftPhysicsSimulator = AircraftPhysicsSimulator()
        self.nv_lab: NVLabEngine = NVLabEngine(
            NVLabConfig(coupled_to_flight=True, axis_mode="All 4 <111> Axes")
        )
        self.running: bool = False
        self.sim_speed: float = 1.0
        self.port: int = 0
        self._started: bool = False
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._sync_nv_lab(dt_s=0.0)

    def attach_simulator(self, sim: AircraftPhysicsSimulator) -> None:
        with self._lock:
            self.sim = sim
            self._sync_nv_lab(dt_s=0.0)

    def _sync_nv_lab(self, dt_s: float = 0.05) -> None:
        """Update synchronized NV-Center ODMR state from live sensor-frame magnetic field."""
        rec = self.sim.latest_record()
        flight_b_ut = None
        if rec:
            flight_b_ut = np.array([
                float(rec.get("meas_nv_bx_ut", 0.0)),
                float(rec.get("meas_nv_by_ut", 0.0)),
                float(rec.get("meas_nv_bz_ut", 0.0)),
            ], dtype=float)
        self.nv_lab.evaluate_step(
            dt_s=dt_s,
            flight_b_body_ut=flight_b_ut,
            sync_time_s=float(self.sim.time_s),
            n_points=140,
        )

    def get_payload(self) -> dict[str, Any]:
        with self._lock:
            payload = self.sim.get_hud_payload(trail_points=140)
            payload["running"] = bool(self.running)
            payload["sim_speed"] = float(self.sim_speed)
            payload["nv_lab"] = self.nv_lab.last_eval
            return payload

    def apply_message(self, msg: dict[str, Any]) -> None:
        """Apply incoming keyboard/HUD flight control or command message to the physics engine."""
        with self._lock:
            sim = self.sim
            msg_type = msg.get("type", "control")

            if msg_type == "command":
                action = msg.get("action")
                if action == "pause":
                    self.running = False
                elif action in ("resume", "start"):
                    self.running = True
                elif action == "toggle_pause":
                    self.running = not self.running
                elif action == "reset":
                    self.running = False
                    sim.reset(sim.config, clear_stick=True)
                    self.nv_lab.reset()
                    self._sync_nv_lab(dt_s=0.0)
                elif action == "step":
                    n = int(msg.get("steps", msg.get("n", max(1, int(round(1.0 / max(sim.config.dt_s, 1e-3)))))))
                    sim.step(n)
                    self._sync_nv_lab(dt_s=n * float(sim.config.dt_s))

                if "sim_speed" in msg:
                    self.sim_speed = float(np.clip(float(msg["sim_speed"]), 0.25, 100.0))
                return

            if msg_type == "nv_lab":
                cfg = self.nv_lab.cfg
                if "coupled_to_flight" in msg:
                    cfg.coupled_to_flight = bool(msg["coupled_to_flight"])
                if "b_strength_ut" in msg:
                    cfg.b_strength_ut = float(np.clip(float(msg["b_strength_ut"]), 0.0, 500.0))
                if "b_azimuth_deg" in msg:
                    cfg.b_azimuth_deg = float(msg["b_azimuth_deg"]) % 360.0
                if "b_elevation_deg" in msg:
                    cfg.b_elevation_deg = float(np.clip(float(msg["b_elevation_deg"]), -85.0, 85.0))
                if "mw_freq_ghz" in msg:
                    cfg.mw_freq_ghz = float(np.clip(float(msg["mw_freq_ghz"]), 2.80, 2.94))
                if "auto_sweep_mw" in msg:
                    cfg.auto_sweep_mw = bool(msg["auto_sweep_mw"])
                if "mw_power_dbm" in msg:
                    cfg.mw_power_dbm = float(np.clip(float(msg["mw_power_dbm"]), -20.0, 20.0))
                if "laser_power_pct" in msg:
                    cfg.laser_power_pct = float(np.clip(float(msg["laser_power_pct"]), 10.0, 100.0))
                if "axis_mode" in msg:
                    cfg.axis_mode = str(msg["axis_mode"])
                if "noise_nt" in msg:
                    cfg.noise_nt = float(np.clip(float(msg["noise_nt"]), 0.5, 200.0))
                if "duration_ms" in msg:
                    cfg.duration_ms = float(np.clip(float(msg["duration_ms"]), 1.0, 500.0))
                self._sync_nv_lab(dt_s=0.0)
                return

            # Continuous control updates (affecting actual flight dynamics engine)
            ctrl = sim.config.controls
            if "throttle" in msg:
                ctrl.throttle = float(np.clip(float(msg["throttle"]), 0.0, 1.0))
            if "aileron_cmd" in msg:
                ctrl.aileron_cmd = float(np.clip(float(msg["aileron_cmd"]), -1.0, 1.0))
            if "elevator_cmd" in msg:
                ctrl.elevator_cmd = float(np.clip(float(msg["elevator_cmd"]), -1.0, 1.0))
            if "rudder_cmd" in msg:
                ctrl.rudder_cmd = float(np.clip(float(msg["rudder_cmd"]), -1.0, 1.0))
            if "roll_trim" in msg:
                ctrl.roll_trim = float(np.clip(float(msg["roll_trim"]), -0.5, 0.5))
            if "pitch_trim" in msg:
                ctrl.pitch_trim = float(np.clip(float(msg["pitch_trim"]), -0.5, 0.5))
            if "rudder_trim" in msg:
                ctrl.rudder_trim = float(np.clip(float(msg["rudder_trim"]), -0.5, 0.5))
            if "control_sensitivity" in msg:
                ctrl.control_sensitivity = float(np.clip(float(msg["control_sensitivity"]), 0.2, 2.5))
            if "max_deflection" in msg:
                ctrl.max_deflection = float(np.clip(float(msg["max_deflection"]), 0.2, 1.0))
            if "auto_level" in msg:
                ctrl.auto_level = bool(msg["auto_level"])
            if "level_wings_assist" in msg:
                ctrl.level_wings_assist = bool(msg["level_wings_assist"])
            if "control_mode" in msg:
                ctrl.control_mode = str(msg["control_mode"])
            if "target_pitch_deg" in msg:
                ctrl.target_pitch_deg = float(np.clip(float(msg["target_pitch_deg"]), -35.0, 35.0))
            if "target_roll_deg" in msg:
                ctrl.target_roll_deg = float(np.clip(float(msg["target_roll_deg"]), -60.0, 60.0))
            if "target_yaw_rate_deg_s" in msg:
                ctrl.target_yaw_rate_deg_s = float(np.clip(float(msg["target_yaw_rate_deg_s"]), -45.0, 45.0))
            if "coordinated_turn" in msg:
                ctrl.coordinated_turn = bool(msg["coordinated_turn"])

            if "gnss_enabled" in msg:
                sim.config.navigation.gnss_enabled = bool(msg["gnss_enabled"])
            if "sim_speed" in msg:
                self.sim_speed = float(np.clip(float(msg["sim_speed"]), 0.25, 100.0))

    def broadcast_payload(self) -> None:
        """Schedule an out-of-band broadcast of the latest payload to all WS clients."""
        loop = self._loop
        if loop is None or not self._clients:
            return
        try:
            payload_str = json.dumps(self.get_payload())
        except Exception:
            return

        async def _send_all() -> None:
            stale = []
            for client in list(self._clients):
                try:
                    await client.send_text(payload_str)
                except Exception:
                    stale.append(client)
            for client in stale:
                self._clients.discard(client)

        try:
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(_send_all(), loop)
        except Exception:
            pass

    def ensure_started(self) -> int:
        """Start the daemon HTTP/WebSocket server if not already running; return port."""
        with self._lock:
            if self._started and self.port > 0:
                return self.port
            self.port = _find_free_port()
            self._started = True

            ready_evt = threading.Event()
            self._thread = threading.Thread(
                target=self._run_server,
                args=(self.port, ready_evt),
                daemon=True,
                name="aircraft-sim-bridge",
            )
            self._thread.start()
            ready_evt.wait(timeout=4.0)
            return self.port

    def _run_server(self, port: int, ready_evt: threading.Event) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop

        bridge = self

        async def get_health(_request):
            return JSONResponse({"status": "ok"})

        async def get_three_js(_request):
            if _THREE_JS_PATH.is_file():
                return FileResponse(str(_THREE_JS_PATH), media_type="application/javascript")
            return JSONResponse({"error": "three.min.js not found"}, status_code=404)

        async def get_state(_request):
            return JSONResponse(bridge.get_payload())

        async def get_states_geojson(_request):
            try:
                return JSONResponse(load_south_india_geojson())
            except Exception as exc:
                return JSONResponse({"error": str(exc)}, status_code=500)

        async def get_dem_json(_request):
            try:
                return JSONResponse(get_dem_grid_dict(stride=2))
            except Exception as exc:
                return JSONResponse({"error": str(exc)}, status_code=500)

        async def broadcast_payload():
            if not bridge._clients:
                return
            payload_str = json.dumps(bridge.get_payload())
            stale = []
            for client in list(bridge._clients):
                try:
                    await client.send_text(payload_str)
                except Exception:
                    stale.append(client)
            for client in stale:
                bridge._clients.discard(client)

        async def post_control(request):
            try:
                data = await request.json()
                bridge.apply_message(data)
                await broadcast_payload()
            except Exception as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            return JSONResponse(bridge.get_payload())

        async def ws_endpoint(websocket: WebSocket):
            await websocket.accept()
            bridge._clients.add(websocket)
            try:
                # Immediately push initial snapshot
                await websocket.send_text(json.dumps(bridge.get_payload()))
                while True:
                    raw = await websocket.receive_text()
                    data = json.loads(raw)
                    bridge.apply_message(data)
                    # Broadcast synchronized update to ALL clients (Flight + NV Lab)
                    await broadcast_payload()
            except (WebSocketDisconnect, Exception):
                pass
            finally:
                bridge._clients.discard(websocket)

        async def physics_ticker():
            tick_interval = 0.025  # 40 Hz smooth broadcast cadence driven by 120 Hz fixed-substep accumulator
            accum_s = 0.0
            last_wall = time.perf_counter()
            while True:
                await asyncio.sleep(tick_interval)
                now = time.perf_counter()
                wall_dt = min(max(now - last_wall, 0.0), 0.10)  # Clamp tab-inactivity gaps safely
                last_wall = now

                stepped = False
                with bridge._lock:
                    if bridge.running:
                        accum_s += wall_dt * bridge.sim_speed
                        dt = max(float(bridge.sim.config.dt_s), 1e-3)
                        n_steps = int(accum_s / dt)
                        if n_steps > 0:
                            n_steps = min(n_steps, 120)
                            accum_s -= n_steps * dt
                            bridge.sim.step(n_steps)
                            bridge._sync_nv_lab(dt_s=n_steps * dt)
                            stepped = True
                    else:
                        accum_s = 0.0
                        if bridge.nv_lab.cfg.auto_sweep_mw and bridge._clients:
                            bridge._sync_nv_lab(dt_s=tick_interval)
                            stepped = True

                if stepped and bridge._clients:
                    # Cap steps per broadcast nicely when high sim_speed is selected
                    payload_str = json.dumps(bridge.get_payload())
                    stale = []
                    for client in list(bridge._clients):
                        try:
                            await client.send_text(payload_str)
                        except Exception:
                            stale.append(client)
                    for client in stale:
                        bridge._clients.discard(client)

        app = Starlette(
            routes=[
                Route("/health", get_health, methods=["GET"]),
                Route("/three.min.js", get_three_js, methods=["GET"]),
                Route("/state", get_state, methods=["GET"]),
                Route("/control", post_control, methods=["POST"]),
                Route("/geo/states.geojson", get_states_geojson, methods=["GET"]),
                Route("/geo/dem.json", get_dem_json, methods=["GET"]),
                WebSocketRoute("/ws", ws_endpoint),
            ]
        )
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )

        config = uvicorn.Config(
            app=app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            access_log=False,
            ws="websockets",
        )
        server = uvicorn.Server(config)

        async def serve_all():
            ticker_task = asyncio.create_task(physics_ticker())
            ready_evt.set()
            try:
                await server.serve()
            finally:
                ticker_task.cancel()

        loop.run_until_complete(serve_all())


_BRIDGE_SINGLETON: SimulationBridge | None = None
_BRIDGE_SINGLETON_LOCK = threading.Lock()


def get_simulation_bridge() -> SimulationBridge:
    """Get or create the process-wide SimulationBridge singleton."""
    global _BRIDGE_SINGLETON
    with _BRIDGE_SINGLETON_LOCK:
        if _BRIDGE_SINGLETON is None:
            _BRIDGE_SINGLETON = SimulationBridge()
        return _BRIDGE_SINGLETON
