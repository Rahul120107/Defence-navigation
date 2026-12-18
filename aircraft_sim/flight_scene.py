"""
High-Quality Three.js South India 3D Geographical Flight Simulator Component.

Features:
- Realistic 3D jet/UAV aircraft (LatheGeometry fuselage, NACA-cambered ExtrudeGeometry
  swept wings, dihedral, winglets, turbofan pods, reflective glass canopy, animated
  ailerons/elevator/rudder, spinning fan, throttle-dependent afterburner glow,
  wingtip trails, PMREM metallic reflections, shadows)
- High-resolution South India SRTM DEM terrain + multi-zoom ESRI World Imagery
  satellite tiles + real GeoJSON state boundaries (AP, TS, KA, TN, KL) + major cities
- Soft procedural volumetric-style drifting cloud layers + terrain cloud shadows
- 4 Smooth Camera Modes: Chase (1), Cockpit with instruments (2), External (3), Free (4)
- Bug-free keyboard & slider flight controls (no repeat accumulation, instant neutral
  return on keyup/blur/focus-loss, separate control command vs aircraft attitude,
  plus trim, sensitivity, max deflection, level-wings assist, and auto-level mode)
"""

from __future__ import annotations


def build_flight_simulator_html(bridge_port: int) -> str:
    """Build static HTML/CSS/JS string parameterized only by bridge_port."""
    from aircraft_sim.bridge import get_bridge_client_urls

    three_js_src, bridge_endpoints_js = get_bridge_client_urls(bridge_port)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; user-select: none; }}
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%;
    overflow: hidden; background: #07111e;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    color: #e2e8f0;
  }}
  #sim-root {{ position: relative; width: 100%; height: 100vh; overflow: hidden; outline: none; }}
  #gl-canvas {{ display: block; width: 100%; height: 100%; }}
  .hud-layer {{ position: absolute; inset: 0; pointer-events: none; }}
  .hud-panel {{
    background: rgba(7, 15, 28, 0.72);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid rgba(56, 189, 248, 0.30);
    border-radius: 10px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.42);
  }}
  .interactive {{ pointer-events: auto; }}

  /* Top Bar */
  #hud-top {{
    position: absolute; top: 10px; left: 12px; right: 12px;
    display: flex; align-items: flex-start; justify-content: space-between;
    gap: 10px; flex-wrap: wrap;
  }}
  .status-strip {{
    display: flex; align-items: center; gap: 11px; padding: 6px 12px;
    font-size: 12px; letter-spacing: 0.25px; flex-wrap: wrap;
  }}
  .pill {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 11px;
  }}
  .pill-run {{ background: rgba(34, 197, 94, 0.22); color: #4ade80; border: 1px solid rgba(74, 222, 128, 0.45); }}
  .pill-pause {{ background: rgba(250, 204, 21, 0.20); color: #fde047; border: 1px solid rgba(250, 204, 21, 0.45); }}
  .pill-gnss-on {{ background: rgba(56, 189, 248, 0.22); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.5); cursor: pointer; }}
  .pill-gnss-off {{ background: rgba(239, 68, 68, 0.24); color: #fca5a5; border: 1px solid rgba(248, 113, 113, 0.55); cursor: pointer; }}
  .pill-cam {{ background: rgba(168, 85, 247, 0.22); color: #d8b4fe; border: 1px solid rgba(192, 132, 252, 0.45); }}
  .pill-reg {{ background: rgba(16, 185, 129, 0.20); color: #6ee7b7; border: 1px solid rgba(52, 211, 153, 0.45); }}

  /* Geo Nav Top Center */
  #hud-compass {{
    position: absolute; top: 52px; left: 50%; transform: translateX(-50%);
    padding: 6px 16px; text-align: center; min-width: 360px;
  }}
  .hdg-val {{ font-size: 15px; font-weight: 800; color: #38bdf8; font-variant-numeric: tabular-nums; }}
  .geo-coords {{ font-size: 12px; font-weight: 700; color: #f8fafc; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .dest-line {{ font-size: 11px; color: #93c5fd; margin-top: 2px; font-variant-numeric: tabular-nums; }}

  /* South India Mini-Map */
  #geo-minimap-wrap {{
    position: absolute; top: 52px; right: 12px;
    padding: 8px; display: flex; flex-direction: column; gap: 5px;
  }}
  #geo-minimap-hdr {{
    display: flex; justify-content: space-between; align-items: center;
    font-size: 10.5px; font-weight: 700; color: #7dd3fc;
  }}
  #geo-map-canvas {{
    display: block; border-radius: 6px;
    background: #06182c; border: 1px solid rgba(56, 189, 248, 0.25);
  }}

  /* Center HUD */
  #hud-center-grid {{
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    display: flex; align-items: center; gap: 22px;
  }}
  .tape-box {{ width: 122px; padding: 8px 10px; text-align: center; }}
  .tape-label {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.8px; color: #94a3b8; }}
  .tape-primary {{ font-size: 22px; font-weight: 800; color: #38bdf8; font-variant-numeric: tabular-nums; line-height: 1.15; }}
  .tape-secondary {{ font-size: 11.5px; color: #cbd5e1; margin-top: 3px; font-variant-numeric: tabular-nums; }}

  #horizon-wrap {{
    width: 192px; height: 192px; position: relative;
    border-radius: 50%;
    border: 1.5px solid rgba(56, 189, 248, 0.35);
    background: radial-gradient(circle, rgba(15, 32, 54, 0.24) 0%, rgba(8, 17, 31, 0.05) 70%);
    overflow: hidden;
  }}
  #horizon-svg {{ width: 100%; height: 100%; display: block; }}
  .att-readout {{
    position: absolute; bottom: 8px; left: 50%; transform: translateX(-50%);
    font-size: 10.5px; font-weight: 700; color: #7dd3fc;
    background: rgba(7, 17, 30, 0.72); padding: 2px 7px; border-radius: 5px;
    white-space: nowrap; font-variant-numeric: tabular-nums;
  }}

  /* Cockpit Instrument Glare Shield (shown only in Cockpit camera mode) */
  #cockpit-panel {{
    display: none;
    position: absolute; bottom: 0; left: 50%; transform: translateX(-50%);
    width: 560px; max-width: 72vw; height: 112px;
    background: linear-gradient(180deg, #111827 0%, #090d16 100%);
    border-top: 2px solid #334155; border-left: 2px solid #1e293b; border-right: 2px solid #1e293b;
    border-radius: 26px 26px 0 0; padding: 10px 20px;
    box-shadow: 0 -10px 30px rgba(0,0,0,0.65);
  }}
  .cockpit-gauges {{
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; height: 100%;
  }}
  .mfd-card {{
    background: #030712; border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 6px; padding: 6px 8px; text-align: center;
    display: flex; flex-direction: column; justify-content: center;
  }}
  .mfd-lbl {{ font-size: 9px; color: #64748b; text-transform: uppercase; letter-spacing: 0.7px; }}
  .mfd-val {{ font-size: 15px; font-weight: 800; color: #38bdf8; font-variant-numeric: tabular-nums; margin-top: 2px; }}
  .mfd-sub {{ font-size: 9.5px; color: #94a3b8; margin-top: 1px; font-variant-numeric: tabular-nums; }}

  /* Bottom Left Flight Controls */
  #hud-controls {{
    position: absolute; bottom: 12px; left: 12px;
    width: 344px; padding: 10px 13px;
  }}
  .ctrl-title {{
    font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.7px; color: #7dd3fc; margin-bottom: 6px;
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
  }}
  .ctrl-row {{
    display: grid; grid-template-columns: 74px 1fr 56px; align-items: center;
    gap: 8px; margin-bottom: 4px; font-size: 11.5px;
  }}
  .ctrl-row input[type=range] {{ width: 100%; accent-color: #38bdf8; cursor: pointer; height: 4px; }}
  .ctrl-num {{ text-align: right; font-variant-numeric: tabular-nums; font-weight: 700; color: #e2e8f0; font-size: 11.5px; }}
  .trim-row {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
    margin-top: 5px; padding-top: 5px; border-top: 1px solid rgba(148,163,184,0.18);
    font-size: 10.5px; color: #cbd5e1;
  }}
  .kbd-hint {{
    margin-top: 5px; padding-top: 5px;
    border-top: 1px solid rgba(148, 163, 184, 0.2);
    font-size: 10px; color: #94a3b8; line-height: 1.4;
  }}
  kbd {{
    background: rgba(30, 41, 59, 0.9); border: 1px solid rgba(148, 163, 184, 0.35);
    border-radius: 3px; padding: 0 4px; font-size: 9.5px; color: #f8fafc;
  }}

  /* Bottom Right Action & Camera Bar */
  #hud-actions {{
    position: absolute; bottom: 12px; right: 12px;
    padding: 10px 13px; display: flex; flex-direction: column; gap: 7px;
    min-width: 356px;
  }}
  .btn-group {{ display: flex; gap: 5px; flex-wrap: wrap; align-items: center; }}
  .sim-btn {{
    background: rgba(30, 41, 59, 0.88); color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-radius: 6px; padding: 5px 9px; font-size: 11px; font-weight: 600;
    cursor: pointer; transition: all 0.12s ease;
  }}
  .sim-btn:hover {{ background: rgba(56, 189, 248, 0.25); border-color: #38bdf8; }}
  .sim-btn.active {{ background: rgba(56, 189, 248, 0.35); border-color: #38bdf8; color: #ffffff; }}
  .sim-btn.primary {{ background: rgba(34, 197, 94, 0.28); border-color: #4ade80; color: #bbf7d0; }}
  .sim-btn.warn {{ background: rgba(245, 158, 11, 0.25); border-color: #fbbf24; color: #fef08a; }}
  .sim-select {{
    background: rgba(15, 23, 42, 0.92); color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.4);
    border-radius: 6px; padding: 5px 7px; font-size: 11px; cursor: pointer;
  }}
  .pill-ws-ok {{ background: rgba(16, 185, 129, 0.16); color: #6ee7b7; border: 1px solid rgba(52, 211, 153, 0.35); }}
  .pill-ws-err {{ background: rgba(239, 68, 68, 0.24); color: #fca5a5; border: 1px solid rgba(248, 113, 113, 0.55); }}
  #sim-banner {{
    position: absolute; top: 108px; left: 50%; transform: translateX(-50%);
    background: rgba(127, 29, 29, 0.88); color: #fee2e2;
    border: 1px solid rgba(248, 113, 113, 0.7); border-radius: 8px;
    padding: 6px 14px; font-size: 12px; font-weight: 600;
    box-shadow: 0 6px 18px rgba(0,0,0,0.45); z-index: 50; max-width: 520px; text-align: center;
  }}
  #hud-diag {{
    position: absolute; top: 104px; left: 12px;
    padding: 8px 11px; font-size: 10.5px; line-height: 1.42;
    min-width: 245px; font-variant-numeric: tabular-nums; z-index: 40;
  }}
  #hud-diag-hdr {{
    font-weight: 800; color: #38bdf8; margin-bottom: 4px; letter-spacing: 0.4px;
    border-bottom: 1px solid rgba(56, 189, 248, 0.25); padding-bottom: 2px;
  }}
  .diag-row {{ display: flex; justify-content: space-between; gap: 10px; color: #cbd5e1; }}
  .diag-val {{ color: #f8fafc; font-weight: 700; }}
</style>
</head>
<body>
<div id="sim-root" tabindex="0">
  <canvas id="gl-canvas"></canvas>
  <div id="sim-banner" style="display:none;"></div>
  <div id="hud-diag" class="hud-panel" style="display:none;">
    <div id="hud-diag-hdr">FLIGHT STABILITY DIAGNOSTICS</div>
    <div class="diag-row"><span>Physics dt / Render</span><span id="dg-dt" class="diag-val">8.33 ms / 60 FPS</span></div>
    <div class="diag-row"><span>Airspeed (Va)</span><span id="dg-va" class="diag-val">45.0 m/s</span></div>
    <div class="diag-row"><span>AoA α / Sideslip β</span><span id="dg-ab" class="diag-val">+0.0° / +0.0°</span></div>
    <div class="diag-row"><span>Rates p / q / r</span><span id="dg-pqr" class="diag-val">0.0, 0.0, 0.0 °/s</span></div>
    <div class="diag-row"><span>Ang Accel ṗ/q̇/ṙ</span><span id="dg-acc" class="diag-val">0.0, 0.0, 0.0 °/s²</span></div>
    <div class="diag-row"><span>L / D / T [N]</span><span id="dg-ldt" class="diag-val">245 / 24 / 25</span></div>
    <div class="diag-row"><span>Turbulence</span><span id="dg-turb" class="diag-val">0.00 m/s</span></div>
    <div class="diag-row"><span>Surfaces A / E / R</span><span id="dg-surf" class="diag-val">0% / 0% / 0%</span></div>
  </div>

  <div class="hud-layer">
    <!-- Top Bar -->
    <div id="hud-top">
      <div class="hud-panel status-strip">
        <span id="pill-status" class="pill pill-pause">PAUSED</span>
        <span id="pill-region" class="pill pill-reg">Karnataka</span>
        <span><b>TIME</b> <span id="val-time">0.00 s</span></span>
        <span><b>WIND</b> <span id="val-wind">0.0 m/s @ 0°</span></span>
        <span><b>THR</b> <span id="val-thr-top">25%</span></span>
      </div>
      <div class="hud-panel status-strip interactive">
        <span id="pill-ws" class="pill pill-ws-ok" title="Simulation telemetry link">LINK: CONNECTING</span>
        <span id="pill-gnss" class="pill pill-gnss-off" title="Click to toggle GNSS ON/OFF">GNSS: OFF (DENIED)</span>
        <span id="pill-cam" class="pill pill-cam">CAM: CHASE</span>
        <span style="font-size:11px;color:#94a3b8;">Click 3D view for keys</span>
      </div>
    </div>

    <!-- Geographic Coordinates & Destination HUD -->
    <div id="hud-compass" class="hud-panel">
      <div class="hdg-val">
        HDG <span id="val-hdg">011°</span> <span id="val-card" style="font-size:12px;color:#94a3b8;">N</span>
        · TRK <span id="val-trk">011°</span>
      </div>
      <div class="geo-coords" id="val-latlon">12.9716° N, 77.5946° E</div>
      <div class="dest-line" id="val-dest">DEST: Hyderabad · 500.0 km · BRG 011°</div>
    </div>

    <!-- South India Live Geographic Map HUD -->
    <div id="geo-minimap-wrap" class="hud-panel interactive">
      <div id="geo-minimap-hdr">
        <span>SOUTH INDIA MAP (AP · TS · KA · TN · KL)</span>
        <button id="btn-map-size" class="sim-btn" style="padding:1px 7px;font-size:10px;">Expand</button>
      </div>
      <canvas id="geo-map-canvas" width="248" height="254"></canvas>
    </div>

    <!-- Center HUD (Airspeed | Artificial Horizon | Altitude) -->
    <div id="hud-center-grid">
      <div class="hud-panel tape-box">
        <div class="tape-label">Airspeed (Va)</div>
        <div class="tape-primary" id="val-va">45.0</div>
        <div class="tape-label" style="margin-top:1px;">m/s</div>
        <div class="tape-secondary">GS: <b id="val-vg">45.0</b> m/s</div>
      </div>

      <div id="horizon-wrap">
        <svg id="horizon-svg" viewBox="-100 -100 200 200">
          <defs><clipPath id="hud-clip"><circle cx="0" cy="0" r="95"/></clipPath></defs>
          <g clip-path="url(#hud-clip)">
            <g id="horizon-rot">
              <rect x="-200" y="-220" width="400" height="220" fill="rgba(56,189,248,0.12)"/>
              <rect x="-200" y="0" width="400" height="220" fill="rgba(180,83,9,0.16)"/>
              <line x1="-140" y1="0" x2="140" y2="0" stroke="#38bdf8" stroke-width="2"/>
              <line x1="-32" y1="-25" x2="32" y2="-25" stroke="rgba(125,211,252,0.75)" stroke-width="1.3"/>
              <line x1="-20" y1="-50" x2="20" y2="-50" stroke="rgba(125,211,252,0.65)" stroke-width="1.2"/>
              <line x1="-32" y1="25" x2="32" y2="25" stroke="rgba(251,191,36,0.75)" stroke-width="1.3" stroke-dasharray="4 3"/>
              <line x1="-20" y1="50" x2="20" y2="50" stroke="rgba(251,191,36,0.65)" stroke-width="1.2" stroke-dasharray="4 3"/>
            </g>
          </g>
          <path d="M -32 0 L -10 0 L 0 8 L 10 0 L 32 0" fill="none" stroke="#facc15" stroke-width="2.5" stroke-linecap="round"/>
          <circle cx="0" cy="0" r="2.5" fill="#facc15"/>
        </svg>
        <div class="att-readout" id="val-att">P +0.0° | R +0.0°</div>
      </div>

      <div class="hud-panel tape-box">
        <div class="tape-label">Alt (AMSL)</div>
        <div class="tape-primary" id="val-alt">1500</div>
        <div class="tape-secondary">AGL: <b id="val-agl">592</b> m</div>
        <div class="tape-secondary">V/S: <b id="val-vs">+0.0</b> m/s</div>
      </div>
    </div>

    <!-- Cockpit Instrument Glare Shield (visible in Cockpit Mode) -->
    <div id="cockpit-panel">
      <div class="cockpit-gauges">
        <div class="mfd-card"><div class="mfd-lbl">ASI</div><div class="mfd-val" id="mfd-va">45.0</div><div class="mfd-sub">m/s</div></div>
        <div class="mfd-card"><div class="mfd-lbl">ATT</div><div class="mfd-val" id="mfd-att">+0 / +0</div><div class="mfd-sub">Pitch/Roll°</div></div>
        <div class="mfd-card"><div class="mfd-lbl">ALT</div><div class="mfd-val" id="mfd-alt">1500</div><div class="mfd-sub" id="mfd-agl">AGL 592m</div></div>
        <div class="mfd-card"><div class="mfd-lbl">HDG</div><div class="mfd-val" id="mfd-hdg">011°</div><div class="mfd-sub" id="mfd-trk">TRK 011°</div></div>
        <div class="mfd-card"><div class="mfd-lbl">NV-MAG</div><div class="mfd-val" id="mfd-mag">40.8</div><div class="mfd-sub">µT Meas</div></div>
      </div>
    </div>

    <!-- Bottom Left Flight Controls (Stick + Trim + Sensitivity) -->
    <div id="hud-controls" class="hud-panel interactive">
      <div class="ctrl-title">
        <span>Flight Controls</span>
        <div style="display:flex;gap:4px;">
          <button id="btn-autolevel" class="sim-btn" style="padding:2px 7px;font-size:10px;">Auto-Level: OFF</button>
          <button id="btn-level" class="sim-btn" style="padding:2px 7px;font-size:10px;">Level Wings</button>
        </div>
      </div>
      <div class="ctrl-row">
        <span>Throttle</span>
        <input id="sl-throttle" type="range" min="0" max="100" step="1" value="25" />
        <span class="ctrl-num" id="lbl-throttle">25%</span>
      </div>
      <div class="ctrl-row">
        <span>Pitch Stick</span>
        <input id="sl-elev" type="range" min="-100" max="100" step="5" value="0" />
        <span class="ctrl-num" id="lbl-elev">0%</span>
      </div>
      <div class="ctrl-row">
        <span>Roll Stick</span>
        <input id="sl-ail" type="range" min="-100" max="100" step="5" value="0" />
        <span class="ctrl-num" id="lbl-ail">0%</span>
      </div>
      <div class="ctrl-row">
        <span>Rudder</span>
        <input id="sl-rud" type="range" min="-100" max="100" step="5" value="0" />
        <span class="ctrl-num" id="lbl-rud">0%</span>
      </div>
      <div class="trim-row">
        <label>P-Trim <input id="sl-ptrim" type="range" min="-30" max="30" step="2" value="0" style="width:70px;vertical-align:middle;" /> <span id="lbl-ptrim">0%</span></label>
        <label>Sens <input id="sl-sens" type="range" min="30" max="200" step="10" value="100" style="width:70px;vertical-align:middle;" /> <span id="lbl-sens">1.0x</span></label>
      </div>
      <div class="kbd-hint">
        <kbd>W</kbd>/<kbd>S</kbd> or <kbd>↑</kbd>/<kbd>↓</kbd> Pitch · <kbd>A</kbd>/<kbd>D</kbd> or <kbd>←</kbd>/<kbd>→</kbd> Roll ·
        <kbd>Q</kbd>/<kbd>E</kbd> Rudder · <kbd>+</kbd>/<kbd>-</kbd> Thr · <kbd>Space</kbd> Pause · <kbd>1</kbd>-<kbd>4</kbd> Cam
      </div>
    </div>

    <!-- Bottom Right Actions & 4 Camera Modes -->
    <div id="hud-actions" class="hud-panel interactive">
      <div class="btn-group">
        <button id="btn-play" class="sim-btn primary">▶ Play / Resume</button>
        <button id="btn-pause" class="sim-btn warn">⏸ Pause</button>
        <button id="btn-reset" class="sim-btn">🔄 Reset</button>
        <select id="sel-speed" class="sim-select" title="Simulation Speed">
          <option value="0.5">0.5x</option>
          <option value="1" selected>1x</option>
          <option value="2">2x</option>
          <option value="5">5x</option>
          <option value="10">10x</option>
          <option value="25">25x</option>
          <option value="50">50x</option>
        </select>
      </div>
      <div class="btn-group">
        <button id="cam-chase" class="sim-btn active">🎥 Chase</button>
        <button id="cam-cockpit" class="sim-btn">🪖 Cockpit</button>
        <button id="cam-external" class="sim-btn">✈️ External</button>
        <button id="cam-free" class="sim-btn">🛰️ Free</button>
        <button id="btn-sat" class="sim-btn active">Sat: ON</button>
        <button id="btn-trails" class="sim-btn active">Trails: ON</button>
        <button id="btn-diag" class="sim-btn" title="Toggle Flight Stability Diagnostics">Diag: OFF</button>
        <select id="sel-gfx" class="sim-select" title="Graphics Quality">
          <option value="low">GFX: Low</option>
          <option value="med">GFX: Med</option>
          <option value="high" selected>GFX: High</option>
          <option value="ultra">GFX: Ultra</option>
        </select>
      </div>
    </div>
  </div>
</div>

<script src="{three_js_src}"></script>
<script>
(() => {{
  const bannerEl = document.getElementById('sim-banner');
  function showBanner(msg) {{
    if (!bannerEl) return;
    if (!msg) {{ bannerEl.style.display = 'none'; bannerEl.textContent = ''; return; }}
    bannerEl.textContent = msg;
    bannerEl.style.display = 'block';
  }}
  if (typeof THREE === 'undefined') {{
    showBanner('Failed to load Three.js 3D engine from simulation bridge. Check local bridge server and reload.');
    return;
  }}
{bridge_endpoints_js}
  const DEG = Math.PI / 180;
  const WGS84_A = 6378137.0;
  const WGS84_E2 = 6.69437999014e-3;

  function latLonToLocalXZ(originLat, originLon, lat, lon) {{
    const latMid = 0.5 * (originLat + lat) * DEG;
    const s = Math.sin(latMid);
    const denom = 1.0 - WGS84_E2 * s * s;
    const rN = WGS84_A / Math.sqrt(denom);
    const rM = WGS84_A * (1.0 - WGS84_E2) / Math.pow(denom, 1.5);
    return [(lon - originLon) * DEG * rN * Math.cos(latMid), -(lat - originLat) * DEG * rM];
  }}

  function localXZToLatLon(originLat, originLon, wx, wz) {{
    const dNorth = -wz, dEast = wx;
    const latR = originLat * DEG;
    const s = Math.sin(latR);
    const denom = 1.0 - WGS84_E2 * s * s;
    const rN = WGS84_A / Math.sqrt(denom);
    const rM = WGS84_A * (1.0 - WGS84_E2) / Math.pow(denom, 1.5);
    const lat = originLat + (dNorth / rM) / DEG;
    const cosLat = Math.max(Math.cos(0.5 * (originLat + lat) * DEG), 1e-6);
    const lon = originLon + (dEast / (rN * cosLat)) / DEG;
    return [lat, lon];
  }}

  let latestState = {{
    time_s: 0, pos_north_m: 0, pos_east_m: 0, altitude_m: 1500,
    terrain_elev_m: 908, altitude_agl_m: 592,
    lat_deg: 12.9716, lon_deg: 77.5946,
    origin_city: 'Bengaluru', origin_lat_deg: 12.9716, origin_lon_deg: 77.5946,
    destination_city: 'Hyderabad', destination_lat_deg: 17.3850, destination_lon_deg: 78.4867,
    distance_to_dest_m: 500000, bearing_to_dest_deg: 10.9,
    current_region: 'Karnataka',
    airspeed_mps: 45, ground_speed_mps: 45, vertical_speed_mps: 0,
    vel_north_mps: 44, vel_east_mps: 8, vel_down_mps: 0,
    heading_deg: 11, ground_track_deg: 11, pitch_deg: 0, roll_deg: 0,
    wind_speed_mps: 5, wind_direction_deg: 0,
    throttle: 0.25, aileron_cmd: 0, elevator_cmd: 0, rudder_cmd: 0,
    pitch_trim: 0, control_sensitivity: 1.0, auto_level: false,
    meas_nv_mag_ut: 40.8,
    gnss_enabled: false, running: false, sim_speed: 1.0,
    trail_truth: [], trail_ekf: [], trail_ins: [],
    trail_geo_truth: [], trail_geo_ekf: [], trail_geo_ins: [],
  }};

  let demData = null, geoJsonData = null, builtGeoOriginKey = '';
  let visualPos = new THREE.Vector3(0, 1500, 0);
  let lastPacketTime = performance.now();

  let cameraMode = 'chase'; // 'chase' | 'cockpit' | 'external' | 'free'
  let showTrails = true, showSatellite = true, mapExpanded = false;
  let freeYaw = 0.65, freePitch = 0.34, freeDist = 34.0;
  let isDragging = false, prevMouseX = 0, prevMouseY = 0;

  // Smooth camera transition vectors
  const camPosSmooth = new THREE.Vector3(0, 1506, 22);
  const camLookSmooth = new THREE.Vector3(0, 1500, -10);

  // -----------------------------------------------------------------------
  // Three.js Renderer, Tone Mapping, Shadows & PMREM Environment Reflections
  // -----------------------------------------------------------------------
  const rootEl = document.getElementById('sim-root');
  const canvas = document.getElementById('gl-canvas');
  const renderer = new THREE.WebGLRenderer({{ canvas, antialias: true, powerPreference: 'high-performance' }});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x6eb4e8);
  scene.fog = new THREE.FogExp2(0x9bcdf0, 0.000014);

  const camera = new THREE.PerspectiveCamera(58, window.innerWidth / window.innerHeight, 0.3, 450000);

  // Procedural sky/earth PMREM reflection environment for realistic metallic aircraft & canopy
  const pmremGen = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.add(new THREE.Mesh(
    new THREE.SphereGeometry(50, 16, 12),
    new THREE.ShaderMaterial({{
      side: THREE.BackSide,
      vertexShader: 'varying vec3 vP; void main(){{ vP=position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }}',
      fragmentShader: `
        varying vec3 vP;
        void main(){{
          float y = normalize(vP).y;
          vec3 col = y > 0.0 ? mix(vec3(0.7,0.85,0.98), vec3(0.12,0.34,0.68), pow(y,0.5))
                             : mix(vec3(0.45,0.48,0.40), vec3(0.14,0.20,0.16), clamp(-y*2.0,0.0,1.0));
          gl_FragColor = vec4(col, 1.0);
        }}
      `,
    }})
  ));
  scene.environment = pmremGen.fromScene(envScene, 0.04).texture;
  pmremGen.dispose();

  scene.add(new THREE.HemisphereLight(0xdbeafe, 0x3b4d36, 0.90));
  const sunLight = new THREE.DirectionalLight(0xfffbeb, 1.55);
  sunLight.position.set(14000, 32000, -10000);
  sunLight.castShadow = true;
  scene.add(sunLight);

  // Atmospheric Rayleigh Sky Dome
  const skyDome = new THREE.Mesh(
    new THREE.SphereGeometry(290000, 28, 18),
    new THREE.ShaderMaterial({{
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: {{
        topColor: {{ value: new THREE.Color(0x0b3a76) }},
        horizonColor: {{ value: new THREE.Color(0xa6d6f6) }},
        bottomColor: {{ value: new THREE.Color(0x1e293b) }},
        sunDir: {{ value: new THREE.Vector3(0.42, 0.86, -0.28).normalize() }},
      }},
      vertexShader: `
        varying vec3 vWorldPos;
        void main() {{
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }}
      `,
      fragmentShader: `
        uniform vec3 topColor; uniform vec3 horizonColor; uniform vec3 bottomColor; uniform vec3 sunDir;
        varying vec3 vWorldPos;
        void main() {{
          vec3 dir = normalize(vWorldPos - cameraPosition);
          float h = dir.y;
          vec3 col = h >= 0.0
            ? mix(horizonColor, topColor, pow(clamp(h, 0.0, 1.0), 0.50))
            : mix(horizonColor, bottomColor, clamp(-h * 3.0, 0.0, 1.0));
          float sunDot = max(dot(dir, sunDir), 0.0);
          col += vec3(1.0, 0.92, 0.72) * pow(sunDot, 220.0) * 1.2 + vec3(0.9, 0.85, 0.7) * pow(sunDot, 18.0) * 0.22;
          gl_FragColor = vec4(col, 1.0);
        }}
      `,
    }})
  );
  scene.add(skyDome);

  // -----------------------------------------------------------------------
  // South India DEM Terrain + Multi-Zoom ESRI Satellite Imagery + GeoJSON
  // -----------------------------------------------------------------------
  function sampleDemElev(lat, lon) {{
    if (!demData) return 0;
    const lats = demData.lats, lons = demData.lons, elev = demData.elev_m;
    if (lat < lats[0] || lat > lats[lats.length - 1] || lon < lons[0] || lon > lons[lons.length - 1]) return 0;
    const dLat = (lats[lats.length - 1] - lats[0]) / (lats.length - 1);
    const dLon = (lons[lons.length - 1] - lons[0]) / (lons.length - 1);
    const fLat = (lat - lats[0]) / dLat, fLon = (lon - lons[0]) / dLon;
    const i0 = Math.max(0, Math.min(lats.length - 2, Math.floor(fLat)));
    const j0 = Math.max(0, Math.min(lons.length - 2, Math.floor(fLon)));
    const tLat = fLat - i0, tLon = fLon - j0;
    const e0 = elev[i0][j0] * (1 - tLon) + elev[i0][j0 + 1] * tLon;
    const e1 = elev[i0 + 1][j0] * (1 - tLon) + elev[i0 + 1][j0 + 1] * tLon;
    return Math.max(0, e0 * (1 - tLat) + e1 * tLat);
  }}

  function hypsometricColor(h, lat, lon, cOut) {{
    if (h <= 0.8) cOut.setRGB(0.05, 0.24, 0.44);
    else {{
      // Subtle micro-relief detail variation so terrain never looks flat
      const tex = 0.03 * Math.sin(lat * 45.0) * Math.cos(lon * 45.0);
      if (h < 60) cOut.setRGB(0.18 + tex, 0.43 + tex, 0.23);
      else if (h < 350) cOut.setRGB(0.28 + tex, 0.46 + tex, 0.24);
      else if (h < 780) cOut.setRGB(0.44 + tex, 0.45 + tex, 0.26);
      else if (h < 1400) cOut.setRGB(0.45 + tex, 0.36, 0.24);
      else cOut.setRGB(0.60, 0.52, 0.45);
    }}
  }}

  const southIndiaGroup = new THREE.Group();
  scene.add(southIndiaGroup);

  const LOCAL_SPAN_M = 68000, LOCAL_SEG = 96;
  const localGeo = new THREE.PlaneGeometry(LOCAL_SPAN_M, LOCAL_SPAN_M, LOCAL_SEG, LOCAL_SEG);
  localGeo.rotateX(-Math.PI / 2);
  const localTerrainMesh = new THREE.Mesh(localGeo, new THREE.MeshStandardMaterial({{ vertexColors: true, roughness: 0.92, metalness: 0.04 }}));
  scene.add(localTerrainMesh);

  let lastLocalX = 1e12, lastLocalZ = 1e12, lastLocalOrigin = '';
  function updateLocalDemPatch(wx, wz, oLat, oLon) {{
    if (!demData) return;
    const snap = 2500;
    const cx = Math.round(wx / snap) * snap, cz = Math.round(wz / snap) * snap;
    const oKey = `${{oLat.toFixed(3)}},${{oLon.toFixed(3)}}`;
    if (cx === lastLocalX && cz === lastLocalZ && oKey === lastLocalOrigin) return;
    lastLocalX = cx; lastLocalZ = cz; lastLocalOrigin = oKey;
    localTerrainMesh.position.set(cx, 0, cz);
    const pos = localGeo.attributes.position;
    let cols = localGeo.attributes.color;
    if (!cols) {{
      cols = new THREE.BufferAttribute(new Float32Array(pos.count * 3), 3);
      localGeo.setAttribute('color', cols);
    }}
    const col = new THREE.Color();
    for (let i = 0; i < pos.count; i++) {{
      const [la, lo] = localXZToLatLon(oLat, oLon, cx + pos.getX(i), cz + pos.getZ(i));
      const h = sampleDemElev(la, lo);
      pos.setY(i, h);
      hypsometricColor(h, la, lo, col);
      cols.setXYZ(i, col.r, col.g, col.b);
    }}
    pos.needsUpdate = true; cols.needsUpdate = true;
    localGeo.computeVertexNormals();
  }}

  // Multi-Zoom ESRI Satellite Tile Engine (z=12 high-detail near aircraft + z=10 wide area)
  const satTileGroup = new THREE.Group();
  scene.add(satTileGroup);
  const tileCache = new Map();

  function latLonToTile(lat, lon, z) {{
    const n = Math.pow(2, z);
    const x = Math.floor((lon + 180) / 360 * n);
    const latR = lat * DEG;
    const y = Math.floor((1 - Math.log(Math.tan(latR) + 1 / Math.cos(latR)) / Math.PI) / 2 * n);
    return [x, y];
  }}
  function tileToLatLon(tx, ty, z) {{
    const n = Math.pow(2, z);
    const lon = tx / n * 360 - 180;
    const lat = Math.atan(Math.sinh(Math.PI * (1 - 2 * ty / n))) / DEG;
    return [lat, lon];
  }}

  let lastSatKey = '';
  function ensureTileRing(lat, lon, oLat, oLon, z, radius, yOffset, wanted) {{
    const [cxT, cyT] = latLonToTile(lat, lon, z);
    for (let dy = -radius; dy <= radius; dy++) {{
      for (let dx = -radius; dx <= radius; dx++) {{
        const tx = cxT + dx, ty = cyT + dy;
        const tKey = `${{z}}_${{tx}}_${{ty}}`;
        wanted.add(tKey);
        if (tileCache.has(tKey)) continue;

        const [latN, lonW] = tileToLatLon(tx, ty, z);
        const [latS, lonE] = tileToLatLon(tx + 1, ty + 1, z);
        const [x0, z0] = latLonToLocalXZ(oLat, oLon, latN, lonW);
        const [x1, z1] = latLonToLocalXZ(oLat, oLon, latS, lonE);

        const w = Math.abs(x1 - x0), d = Math.abs(z1 - z0);
        const tGeo = new THREE.PlaneGeometry(w, d, 14, 14);
        tGeo.rotateX(-Math.PI / 2);
        const midX = 0.5 * (x0 + x1), midZ = 0.5 * (z0 + z1);
        const pos = tGeo.attributes.position;
        for (let i = 0; i < pos.count; i++) {{
          const [pLat, pLon] = localXZToLatLon(oLat, oLon, midX + pos.getX(i), midZ + pos.getZ(i));
          pos.setY(i, sampleDemElev(pLat, pLon) + yOffset);
        }}
        tGeo.computeVertexNormals();

        const loader = new THREE.TextureLoader();
        loader.setCrossOrigin('anonymous');
        const url = `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${{z}}/${{ty}}/${{tx}}`;
        const mat = new THREE.MeshStandardMaterial({{ color: 0xffffff, roughness: 0.90, metalness: 0.04, transparent: true, opacity: 0.0 }});
        const mesh = new THREE.Mesh(tGeo, mat);
        mesh.position.set(midX, 0, midZ);
        loader.load(url, (tex) => {{
          tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
          mat.map = tex; mat.opacity = 0.98; mat.needsUpdate = true;
        }}, undefined, () => {{}});
        satTileGroup.add(mesh);
        tileCache.set(tKey, mesh);
      }}
    }}
  }}

  function updateSatelliteTiles(lat, lon, oLat, oLon) {{
    satTileGroup.visible = showSatellite;
    if (!showSatellite || !demData) return;
    const maxZoom = (gfxQuality === 'low') ? 10 : ((gfxQuality === 'med') ? 11 : 12);
    const [cxZ, cyZ] = latLonToTile(lat, lon, maxZoom);
    const key = `${{gfxQuality}}_${{cxZ}}_${{cyZ}}_${{oLat.toFixed(2)}}_${{oLon.toFixed(2)}}`;
    if (key === lastSatKey) return;
    lastSatKey = key;

    const wanted = new Set();
    ensureTileRing(lat, lon, oLat, oLon, 10, 1, 2.0, wanted);
    if (maxZoom >= 11) ensureTileRing(lat, lon, oLat, oLon, maxZoom, 1, 4.2, wanted);
    for (const [k, mesh] of tileCache.entries()) {{
      if (!wanted.has(k)) {{
        satTileGroup.remove(mesh);
        if (mesh.material && mesh.material.map) mesh.material.map.dispose();
        mesh.geometry.dispose(); mesh.material.dispose();
        tileCache.delete(k);
      }}
    }}
  }}

  function buildSouthIndia3DLayer(oLat, oLon) {{
    if (!demData || !geoJsonData) return;
    const key = `${{oLat.toFixed(3)}},${{oLon.toFixed(3)}}`;
    if (key === builtGeoOriginKey) return;
    builtGeoOriginKey = key;
    while (southIndiaGroup.children.length > 0) {{
      const ch = southIndiaGroup.children.pop();
      if (ch.geometry) ch.geometry.dispose();
    }}

    const lats = demData.lats, lons = demData.lons, elev = demData.elev_m;
    const nLat = lats.length, nLon = lons.length;
    const regGeo = new THREE.BufferGeometry();
    const verts = new Float32Array(nLat * nLon * 3), cols = new Float32Array(nLat * nLon * 3);
    const col = new THREE.Color();
    let ptr = 0;
    for (let i = 0; i < nLat; i++) {{
      for (let j = 0; j < nLon; j++) {{
        const [wx, wz] = latLonToLocalXZ(oLat, oLon, lats[i], lons[j]);
        const h = elev[i][j];
        verts[ptr] = wx; verts[ptr + 1] = h - 18.0; verts[ptr + 2] = wz;
        hypsometricColor(h, lats[i], lons[j], col);
        cols[ptr] = col.r; cols[ptr + 1] = col.g; cols[ptr + 2] = col.b;
        ptr += 3;
      }}
    }}
    const indices = [];
    for (let i = 0; i < nLat - 1; i++) {{
      for (let j = 0; j < nLon - 1; j++) {{
        const a = i * nLon + j, b = a + 1, c = (i + 1) * nLon + j, d = c + 1;
        indices.push(a, b, c, b, d, c);
      }}
    }}
    regGeo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    regGeo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    regGeo.setIndex(indices);
    regGeo.computeVertexNormals();
    southIndiaGroup.add(new THREE.Mesh(regGeo, new THREE.MeshStandardMaterial({{ vertexColors: true, roughness: 0.94, metalness: 0.03 }})));

    // GeoJSON State Borders & Coastlines
    const stateColors = {{ 'Karnataka': 0x38bdf8, 'Telangana': 0xfacc15, 'Andhra Pradesh': 0xf97316, 'Tamil Nadu': 0xc084fc, 'Kerala': 0x34d399 }};
    for (const feat of geoJsonData.features || []) {{
      const stName = feat.properties?.ST_NM || '';
      const lineMat = new THREE.LineBasicMaterial({{ color: stateColors[stName] || 0xf8fafc }});
      const geom = feat.geometry || {{}};
      const polys = geom.type === 'Polygon' ? [geom.coordinates] : (geom.coordinates || []);
      for (const poly of polys) {{
        const ring = poly[0] || [];
        if (ring.length < 2) continue;
        const pts = [];
        for (let k = 0; k < ring.length; k += 2) {{
          const lo = ring[k][0], la = ring[k][1];
          const [wx, wz] = latLonToLocalXZ(oLat, oLon, la, lo);
          pts.push(new THREE.Vector3(wx, sampleDemElev(la, lo) + 42.0, wz));
        }}
        if (ring.length > 1) {{
          const lo = ring[ring.length - 1][0], la = ring[ring.length - 1][1];
          const [wx, wz] = latLonToLocalXZ(oLat, oLon, la, lo);
          pts.push(new THREE.Vector3(wx, sampleDemElev(la, lo) + 42.0, wz));
        }}
        southIndiaGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), lineMat));
      }}
    }}

    // City Beacons
    for (const c of demData.cities || []) {{
      const [cx, cz] = latLonToLocalXZ(oLat, oLon, c.lat, c.lon);
      const isDest = c.name === latestState.destination_city;
      const isOrig = c.name === latestState.origin_city;
      const beamH = isDest ? 4200 : 1500;
      const beam = new THREE.Mesh(
        new THREE.CylinderGeometry(isDest ? 90 : 40, isDest ? 170 : 70, beamH, 12),
        new THREE.MeshBasicMaterial({{ color: isDest ? 0xfacc15 : (isOrig ? 0x22c55e : 0x38bdf8), transparent: true, opacity: isDest ? 0.65 : 0.35 }})
      );
      beam.position.set(cx, c.elev_m + beamH * 0.5, cz);
      southIndiaGroup.add(beam);
    }}
  }}

  // -----------------------------------------------------------------------
  // Soft Procedural Volumetric-Style Clouds + Ground Cloud Shadows
  // -----------------------------------------------------------------------
  function createSoftCloudTexture(isShadow) {{
    const c = document.createElement('canvas');
    c.width = 128; c.height = 128;
    const ctx = c.getContext('2d');
    const g = ctx.createRadialGradient(64, 64, 6, 64, 64, 60);
    if (isShadow) {{
      g.addColorStop(0, 'rgba(10, 20, 35, 0.32)');
      g.addColorStop(0.55, 'rgba(10, 20, 35, 0.14)');
      g.addColorStop(1, 'rgba(10, 20, 35, 0.0)');
    }} else {{
      g.addColorStop(0, 'rgba(255, 255, 255, 0.88)');
      g.addColorStop(0.45, 'rgba(241, 247, 255, 0.52)');
      g.addColorStop(1, 'rgba(241, 247, 255, 0.0)');
    }}
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 128, 128);
    return new THREE.CanvasTexture(c);
  }}
  const cloudTex = createSoftCloudTexture(false);
  const shadowTex = createSoftCloudTexture(true);
  const cloudSpriteMat = new THREE.SpriteMaterial({{ map: cloudTex, transparent: true, depthWrite: false, opacity: 0.78 }});
  const shadowMat = new THREE.MeshBasicMaterial({{ map: shadowTex, transparent: true, depthWrite: false }});
  const shadowPlaneGeo = new THREE.PlaneGeometry(1, 1);
  shadowPlaneGeo.rotateX(-Math.PI / 2);

  const cloudPairs = [];
  for (let i = 0; i < 36; i++) {{
    const grp = new THREE.Group();
    const puffs = 5;
    for (let p = 0; p < puffs; p++) {{
      const sp = new THREE.Sprite(cloudSpriteMat);
      const sx = 680 + ((i * 89 + p * 113) % 580);
      const sy = 210 + ((i * 41 + p * 37) % 140);
      sp.scale.set(sx, sy, 1);
      sp.position.set((p - 2) * 240, ((p % 2) * 45) - 20, ((p * 73) % 240) - 120);
      grp.add(sp);
    }}
    const ang = (i / 36) * Math.PI * 2;
    const rad = 3500 + ((i * 787) % 25000);
    const cx = Math.cos(ang) * rad, cz = Math.sin(ang) * rad;
    const cy = 2600 + ((i * 197) % 1900);
    grp.position.set(cx, cy, cz);
    scene.add(grp);

    const sh = new THREE.Mesh(shadowPlaneGeo, shadowMat);
    sh.scale.set(1600, 1, 1200);
    sh.position.set(cx, 100, cz);
    scene.add(sh);
    cloudPairs.push({{ cloud: grp, shadow: sh }});
  }}

  function updateCloudsAndShadows(wx, wz, oLat, oLon, windSpd, windDir, dt) {{
    const toRad = (windDir + 180.0) * DEG;
    const wX = windSpd * Math.sin(toRad) * dt;
    const wZ = -windSpd * Math.cos(toRad) * dt;
    for (const item of cloudPairs) {{
      item.cloud.position.x += wX;
      item.cloud.position.z += wZ;
      if (item.cloud.position.x - wx > 28000) item.cloud.position.x -= 56000;
      if (item.cloud.position.x - wx < -28000) item.cloud.position.x += 56000;
      if (item.cloud.position.z - wz > 28000) item.cloud.position.z -= 56000;
      if (item.cloud.position.z - wz < -28000) item.cloud.position.z += 56000;

      const [la, lo] = localXZToLatLon(oLat, oLon, item.cloud.position.x, item.cloud.position.z);
      const groundH = sampleDemElev(la, lo);
      item.shadow.position.set(item.cloud.position.x, groundH + 14.0, item.cloud.position.z);
    }}
  }}

  // -----------------------------------------------------------------------
  // High-Detail Realistic 3D Aircraft Model (Nose = -Z, Right = +X, Up = +Y)
  // -----------------------------------------------------------------------
  const aircraftGroup = new THREE.Group();

  const skinMat = new THREE.MeshStandardMaterial({{ color: 0xe6edf5, metalness: 0.62, roughness: 0.24 }});
  const liveryMat = new THREE.MeshStandardMaterial({{ color: 0x0284c7, metalness: 0.48, roughness: 0.28 }});
  const carbonMat = new THREE.MeshStandardMaterial({{ color: 0x1e293b, metalness: 0.72, roughness: 0.34 }});
  const canopyMat = new THREE.MeshPhysicalMaterial({{
    color: 0x7dd3fc, metalness: 0.15, roughness: 0.08,
    transparent: true, opacity: 0.56, clearcoat: 1.0, clearcoatRoughness: 0.06,
  }});

  // Smooth LatheGeometry tapered fuselage (nose at -Z, tail at +Z)
  const fusePts = [
    new THREE.Vector2(0.01, -4.6),
    new THREE.Vector2(0.18, -4.1),
    new THREE.Vector2(0.38, -3.2),
    new THREE.Vector2(0.55, -2.0),
    new THREE.Vector2(0.60, -0.5),
    new THREE.Vector2(0.56, 1.5),
    new THREE.Vector2(0.42, 3.2),
    new THREE.Vector2(0.28, 4.1),
  ];
  const fuseGeo = new THREE.LatheGeometry(fusePts, 28);
  fuseGeo.rotateX(Math.PI / 2);
  const fuseMesh = new THREE.Mesh(fuseGeo, skinMat);
  fuseMesh.scale.set(0.95, 1.04, 1.0);
  aircraftGroup.add(fuseMesh);

  // Nose Radome Accent
  const radomeGeo = new THREE.ConeGeometry(0.37, 1.25, 24);
  radomeGeo.rotateX(-Math.PI / 2);
  const radome = new THREE.Mesh(radomeGeo, carbonMat);
  radome.position.set(0, -0.02, -3.95);
  aircraftGroup.add(radome);

  // Tinted Glass Canopy + Canopy Arch Frame
  const canopyGeo = new THREE.SphereGeometry(0.48, 22, 14, 0, Math.PI * 2, 0, Math.PI * 0.58);
  const canopy = new THREE.Mesh(canopyGeo, canopyMat);
  canopy.scale.set(0.86, 0.90, 2.7);
  canopy.position.set(0, 0.36, -1.55);
  aircraftGroup.add(canopy);

  const arch = new THREE.Mesh(new THREE.TorusGeometry(0.41, 0.032, 8, 20, Math.PI), carbonMat);
  arch.position.set(0, 0.36, -1.35);
  aircraftGroup.add(arch);

  // Airfoil cross-section helper for swept wings & tailplanes
  function makeSweptWing(spanHalf, rootChord, tipChord, sweepBack, dihedralDeg, thickness) {{
    const shape = new THREE.Shape();
    shape.moveTo(0, 0);
    shape.lineTo(rootChord * 0.32, thickness);
    shape.lineTo(rootChord, 0.01);
    shape.lineTo(rootChord * 0.4, -thickness * 0.35);
    shape.closePath();

    const geo = new THREE.ExtrudeGeometry(shape, {{ depth: spanHalf, bevelEnabled: false, steps: 8 }});
    // Map local extrude (x=chord along +X, y=thick, z=span along +Z) -> aircraft wing
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {{
      const ch = pos.getX(i);
      const th = pos.getY(i);
      const sp = pos.getZ(i);
      const t = sp / spanHalf;
      const taper = 1.0 - t * (1.0 - tipChord / rootChord);
      const zWorld = ch * taper + t * sweepBack - rootChord * 0.45;
      const yWorld = th * taper + sp * Math.tan(dihedralDeg * DEG);
      pos.setXYZ(i, sp, yWorld, zWorld);
    }}
    geo.computeVertexNormals();
    return geo;
  }}

  const wingRGeo = makeSweptWing(5.2, 2.05, 0.72, 1.35, 3.5, 0.14);
  const wingR = new THREE.Mesh(wingRGeo, skinMat);
  wingR.position.set(0.32, -0.08, -0.35);
  aircraftGroup.add(wingR);

  const wingL = wingR.clone();
  wingL.scale.x = -1;
  wingL.position.set(-0.32, -0.08, -0.35);
  aircraftGroup.add(wingL);

  // Winglets + Nav Lights
  const wingletGeo = new THREE.BoxGeometry(0.08, 0.76, 0.68);
  const wL = new THREE.Mesh(wingletGeo, liveryMat);
  wL.position.set(-5.48, 0.56, 1.05); wL.rotation.z = 0.24;
  aircraftGroup.add(wL);
  const wR = new THREE.Mesh(wingletGeo, liveryMat);
  wR.position.set(5.48, 0.56, 1.05); wR.rotation.z = -0.24;
  aircraftGroup.add(wR);

  const navRed = new THREE.Mesh(new THREE.SphereGeometry(0.09, 10, 10), new THREE.MeshBasicMaterial({{ color: 0xef4444 }}));
  navRed.position.set(-5.55, 0.94, 1.05);
  aircraftGroup.add(navRed);
  const navGreen = new THREE.Mesh(new THREE.SphereGeometry(0.09, 10, 10), new THREE.MeshBasicMaterial({{ color: 0x22c55e }}));
  navGreen.position.set(5.55, 0.94, 1.05);
  aircraftGroup.add(navGreen);

  // Pivoted Animated Ailerons (pivot at hinge line)
  const aileronLPivot = new THREE.Group();
  aileronLPivot.position.set(-3.7, 0.10, 1.25);
  aileronLPivot.rotation.y = -0.22;
  const aileronLMesh = new THREE.Mesh(new THREE.BoxGeometry(2.1, 0.05, 0.34), liveryMat);
  aileronLMesh.position.set(0, 0, 0.17);
  aileronLPivot.add(aileronLMesh);
  aircraftGroup.add(aileronLPivot);

  const aileronRPivot = new THREE.Group();
  aileronRPivot.position.set(3.7, 0.10, 1.25);
  aileronRPivot.rotation.y = 0.22;
  const aileronRMesh = new THREE.Mesh(new THREE.BoxGeometry(2.1, 0.05, 0.34), liveryMat);
  aileronRMesh.position.set(0, 0, 0.17);
  aileronRPivot.add(aileronRMesh);
  aircraftGroup.add(aileronRPivot);

  // Horizontal Tailplanes + Pivoted Elevator
  const hStabR = new THREE.Mesh(makeSweptWing(1.85, 1.05, 0.45, 0.65, 2.0, 0.08), skinMat);
  hStabR.position.set(0.18, 0.08, 3.0);
  aircraftGroup.add(hStabR);
  const hStabL = hStabR.clone();
  hStabL.scale.x = -1;
  hStabL.position.set(-0.18, 0.08, 3.0);
  aircraftGroup.add(hStabL);

  const elevatorPivot = new THREE.Group();
  elevatorPivot.position.set(0, 0.12, 3.72);
  const elevMesh = new THREE.Mesh(new THREE.BoxGeometry(3.2, 0.05, 0.28), liveryMat);
  elevMesh.position.set(0, 0, 0.14);
  elevatorPivot.add(elevMesh);
  aircraftGroup.add(elevatorPivot);

  // Swept Vertical Fin + Pivoted Rudder
  const vFinShape = new THREE.Shape();
  vFinShape.moveTo(0, 0);
  vFinShape.lineTo(1.5, 0);
  vFinShape.lineTo(1.85, 1.65);
  vFinShape.lineTo(1.15, 1.65);
  vFinShape.closePath();
  const vFinGeo = new THREE.ExtrudeGeometry(vFinShape, {{ depth: 0.09, bevelEnabled: false }});
  vFinGeo.rotateY(-Math.PI / 2);
  const vFinMesh = new THREE.Mesh(vFinGeo, liveryMat);
  vFinMesh.position.set(0.045, 0.28, 2.35);
  aircraftGroup.add(vFinMesh);

  const rudderPivot = new THREE.Group();
  rudderPivot.position.set(0, 1.05, 3.92);
  const rudderMesh = new THREE.Mesh(new THREE.BoxGeometry(0.07, 1.35, 0.42), carbonMat);
  rudderMesh.position.set(0, 0, 0.21);
  rudderPivot.add(rudderMesh);
  aircraftGroup.add(rudderPivot);

  // Rear Jet Nozzle + Spinning Turbine + Dynamic Exhaust Plume
  const nozzle = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.34, 0.45, 20), carbonMat);
  nozzle.rotation.x = Math.PI / 2;
  nozzle.position.set(0, 0, 4.18);
  aircraftGroup.add(nozzle);

  const turbineGroup = new THREE.Group();
  turbineGroup.position.set(0, 0, 4.12);
  for (let b = 0; b < 8; b++) {{
    const blade = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.48, 0.02), skinMat);
    blade.rotation.z = (b / 8) * Math.PI;
    turbineGroup.add(blade);
  }}
  aircraftGroup.add(turbineGroup);

  const exhaustMat = new THREE.MeshBasicMaterial({{ color: 0xfb923c, transparent: true, opacity: 0.7 }});
  const exhaust = new THREE.Mesh(new THREE.ConeGeometry(0.24, 1.8, 16), exhaustMat);
  exhaust.rotation.x = Math.PI / 2;
  exhaust.position.set(0, 0, 5.15);
  aircraftGroup.add(exhaust);

  // Level-of-Detail (LOD) wrapper: detailed airframe close-up, simplified silhouette far away
  const aircraftLOD = new THREE.LOD();
  aircraftLOD.addLevel(aircraftGroup, 0);

  const farGroup = new THREE.Group();
  const farFuse = new THREE.Mesh(new THREE.ConeGeometry(0.65, 8.5, 8), skinMat);
  farFuse.rotation.x = -Math.PI / 2;
  farGroup.add(farFuse);
  const farWing = new THREE.Mesh(new THREE.BoxGeometry(10.5, 0.14, 1.5), liveryMat);
  farGroup.add(farWing);
  aircraftLOD.addLevel(farGroup, 140);
  scene.add(aircraftLOD);

  // 3D Trajectory Ribbons (pre-allocated Float32Array avoids GC churn)
  const MAX_TRAIL_PTS = 1200;
  function makeTrailLine(color) {{
    const geom = new THREE.BufferGeometry();
    const arr = new Float32Array(MAX_TRAIL_PTS * 3);
    const attr = new THREE.BufferAttribute(arr, 3);
    attr.setUsage(THREE.DynamicDrawUsage);
    geom.setAttribute('position', attr);
    geom.setDrawRange(0, 0);
    const line = new THREE.Line(geom, new THREE.LineBasicMaterial({{ color, transparent: true, opacity: 0.9 }}));
    line.frustumCulled = false;
    scene.add(line);
    return line;
  }}
  const trailTruthLine = makeTrailLine(0x22c55e);
  const trailEkfLine = makeTrailLine(0x38bdf8);
  const trailInsLine = makeTrailLine(0xef4444);

  function updateTrailGeometry(line, pts) {{
    const count = pts ? Math.min(pts.length, MAX_TRAIL_PTS) : 0;
    line.visible = showTrails && count >= 2;
    if (!line.visible) {{
      line.geometry.setDrawRange(0, 0);
      return;
    }}
    const attr = line.geometry.getAttribute('position');
    const arr = attr.array;
    const offset = pts.length - count;
    for (let i = 0; i < count; i++) {{
      const p = pts[offset + i];
      arr[i * 3] = p[0]; arr[i * 3 + 1] = p[1]; arr[i * 3 + 2] = p[2];
    }}
    attr.needsUpdate = true;
    line.geometry.setDrawRange(0, count);
  }}

  // -----------------------------------------------------------------------
  // South India Geographic Mini-Map Renderer
  // -----------------------------------------------------------------------
  const mapCanvas = document.getElementById('geo-map-canvas');
  const mapCtx = mapCanvas.getContext('2d');
  function geoToCanvas(lat, lon, w, h) {{
    return [((lon - 73.2) / 12.0) * w, (1.0 - (lat - 7.5) / 13.0) * h];
  }}

  function drawSouthIndiaMiniMap(s) {{
    const w = mapCanvas.width, h = mapCanvas.height;
    mapCtx.clearRect(0, 0, w, h);
    mapCtx.fillStyle = '#061a30';
    mapCtx.fillRect(0, 0, w, h);

    if (geoJsonData) {{
      const fillCols = {{ 'Karnataka': 'rgba(56,189,248,0.16)', 'Telangana': 'rgba(250,204,21,0.16)', 'Andhra Pradesh': 'rgba(249,115,22,0.16)', 'Tamil Nadu': 'rgba(192,132,252,0.16)', 'Kerala': 'rgba(52,211,153,0.18)' }};
      const strokeCols = {{ 'Karnataka': '#38bdf8', 'Telangana': '#facc15', 'Andhra Pradesh': '#f97316', 'Tamil Nadu': '#c084fc', 'Kerala': '#34d399' }};
      for (const feat of geoJsonData.features || []) {{
        const stName = feat.properties?.ST_NM || '';
        const geom = feat.geometry || {{}};
        const polys = geom.type === 'Polygon' ? [geom.coordinates] : (geom.coordinates || []);
        mapCtx.fillStyle = fillCols[stName] || 'rgba(148,163,184,0.12)';
        mapCtx.strokeStyle = strokeCols[stName] || '#cbd5e1';
        mapCtx.lineWidth = 1.2;
        for (const poly of polys) {{
          const ring = poly[0] || [];
          if (ring.length < 3) continue;
          mapCtx.beginPath();
          for (let i = 0; i < ring.length; i++) {{
            const [px, py] = geoToCanvas(ring[i][1], ring[i][0], w, h);
            if (i === 0) mapCtx.moveTo(px, py); else mapCtx.lineTo(px, py);
          }}
          mapCtx.closePath(); mapCtx.fill(); mapCtx.stroke();
        }}
      }}
    }}

    if (s.origin_lat_deg && s.destination_lat_deg) {{
      const [ox, oy] = geoToCanvas(s.origin_lat_deg, s.origin_lon_deg, w, h);
      const [dx, dy] = geoToCanvas(s.destination_lat_deg, s.destination_lon_deg, w, h);
      mapCtx.save(); mapCtx.setLineDash([4, 4]);
      mapCtx.strokeStyle = 'rgba(250,204,21,0.75)'; mapCtx.lineWidth = 1.4;
      mapCtx.beginPath(); mapCtx.moveTo(ox, oy); mapCtx.lineTo(dx, dy); mapCtx.stroke();
      mapCtx.restore();
    }}

    if (demData && demData.cities) {{
      mapCtx.font = mapExpanded ? '10px Segoe UI' : '8.5px Segoe UI';
      const priority = new Set(['Bengaluru', 'Hyderabad', 'Chennai', 'Kochi', 'Visakhapatnam', 'Thiruvananthapuram', 'Vijayawada', 'Madurai']);
      for (const c of demData.cities) {{
        if (!mapExpanded && !priority.has(c.name) && c.name !== s.origin_city && c.name !== s.destination_city) continue;
        const [cx, cy] = geoToCanvas(c.lat, c.lon, w, h);
        const isDest = c.name === s.destination_city;
        mapCtx.fillStyle = isDest ? '#facc15' : '#e2e8f0';
        mapCtx.beginPath(); mapCtx.arc(cx, cy, isDest ? 3.5 : 2.1, 0, Math.PI * 2); mapCtx.fill();
        mapCtx.fillStyle = isDest ? '#fef08a' : '#cbd5e1';
        mapCtx.fillText(c.name, cx + 4, cy + 3);
      }}
    }}

    function drawGeoTrail(pts, color, dashed) {{
      if (!pts || pts.length < 2) return;
      mapCtx.save();
      if (dashed) mapCtx.setLineDash([3, 3]);
      mapCtx.strokeStyle = color; mapCtx.lineWidth = 1.6;
      mapCtx.beginPath();
      for (let i = 0; i < pts.length; i++) {{
        const [px, py] = geoToCanvas(pts[i][0], pts[i][1], w, h);
        if (i === 0) mapCtx.moveTo(px, py); else mapCtx.lineTo(px, py);
      }}
      mapCtx.stroke(); mapCtx.restore();
    }}
    drawGeoTrail(s.trail_geo_ins, '#ef4444', true);
    drawGeoTrail(s.trail_geo_ekf, '#38bdf8', false);
    drawGeoTrail(s.trail_geo_truth, '#22c55e', false);

    const [ax, ay] = geoToCanvas(s.lat_deg || 12.9716, s.lon_deg || 77.5946, w, h);
    mapCtx.save(); mapCtx.translate(ax, ay); mapCtx.rotate((s.heading_deg || 0) * DEG);
    mapCtx.fillStyle = '#facc15';
    mapCtx.beginPath(); mapCtx.moveTo(0, -7); mapCtx.lineTo(5, 5); mapCtx.lineTo(0, 2); mapCtx.lineTo(-5, 5); mapCtx.closePath();
    mapCtx.fill(); mapCtx.restore();
  }}

  document.getElementById('btn-map-size').addEventListener('click', (e) => {{
    mapExpanded = !mapExpanded;
    mapCanvas.width = mapExpanded ? 420 : 248;
    mapCanvas.height = mapExpanded ? 440 : 254;
    e.target.textContent = mapExpanded ? 'Shrink' : 'Expand';
    drawSouthIndiaMiniMap(latestState);
  }});

  Promise.all([
    fetch(`${{BRIDGE_HTTP}}/geo/dem.json`).then(r => {{ if (!r.ok) throw new Error(`DEM HTTP ${{r.status}}`); return r.json(); }}),
    fetch(`${{BRIDGE_HTTP}}/geo/states.geojson`).then(r => {{ if (!r.ok) throw new Error(`GeoJSON HTTP ${{r.status}}`); return r.json(); }}),
  ]).then(([dem, geo]) => {{
    demData = dem; geoJsonData = geo;
    buildSouthIndia3DLayer(latestState.origin_lat_deg || 12.9716, latestState.origin_lon_deg || 77.5946);
    drawSouthIndiaMiniMap(latestState);
  }}).catch((err) => {{
    showBanner(`South India geo dataset warning: ${{err?.message || 'unavailable'}} — using flat terrain fallback.`);
  }});

  // -----------------------------------------------------------------------
  // WebSocket + Synchronized Flight Controls (Part B: ZERO Stuck Keys!)
  // -----------------------------------------------------------------------
  const slThrottle = document.getElementById('sl-throttle');
  const slElev = document.getElementById('sl-elev');
  const slAil = document.getElementById('sl-ail');
  const slRud = document.getElementById('sl-rud');
  const slPTrim = document.getElementById('sl-ptrim');
  const slSens = document.getElementById('sl-sens');
  const selSpeed = document.getElementById('sel-speed');
  const wsPill = document.getElementById('pill-ws');

  let ws = null;
  let prevTimeS = -1;
  let snapVisualOnNextFrame = true;
  let showDiag = false;
  let fpsAvg = 60.0;
  let prevPhysSnap = null;
  let currPhysSnap = null;
  let currSnapWallMs = performance.now();
  let snapIntervalMs = 25.0;

  function stateToPos(s) {{
    return new THREE.Vector3(s.pos_east_m || 0, Math.max(5.0, s.altitude_m || 1500), -(s.pos_north_m || 0));
  }}
  function stateToQuat(s) {{
    const pitchRad = (s.pitch_deg || 0) * DEG;
    const hdgRad = (s.heading_deg || 0) * DEG;
    const rollRad = (s.roll_deg || 0) * DEG;
    return new THREE.Quaternion().setFromEuler(new THREE.Euler(pitchRad, -hdgRad, -rollRad, 'YXZ'));
  }}
  function ingestStateSnapshot(s) {{
    const nowMs = performance.now();
    const tNow = s.time_s ?? 0;
    const isReset = (prevTimeS < 0 || tNow < prevTimeS || (tNow === 0 && prevTimeS > 0));
    if (isReset || !currPhysSnap) {{
      prevPhysSnap = s;
      currPhysSnap = s;
      snapVisualOnNextFrame = true;
    }} else if (tNow > (currPhysSnap.time_s ?? -1)) {{
      prevPhysSnap = currPhysSnap;
      currPhysSnap = s;
      snapIntervalMs = Math.max(12.0, Math.min(nowMs - currSnapWallMs, 100.0));
      currSnapWallMs = nowMs;
    }} else {{
      currPhysSnap = s;
    }}
    latestState = s;
    lastPacketTime = nowMs;
    updateHUD(s);
  }}
  function sendBridge(obj) {{
    if (ws && ws.readyState === WebSocket.OPEN) {{
      ws.send(JSON.stringify(obj));
    }} else {{
      fetch(`${{BRIDGE_HTTP}}/control`, {{
        method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(obj),
      }}).catch(() => {{}});
    }}
  }}

  function connectWS() {{
    ws = new WebSocket(BRIDGE_WS);
    ws.onopen = () => {{
      if (wsPill) {{ wsPill.textContent = 'LINK: LIVE'; wsPill.className = 'pill pill-ws-ok'; }}
    }};
    ws.onmessage = (evt) => {{
      try {{
        ingestStateSnapshot(JSON.parse(evt.data));
      }} catch (_e) {{}}
    }};
    ws.onerror = () => {{
      if (wsPill) {{ wsPill.textContent = 'LINK: RETRY'; wsPill.className = 'pill pill-ws-err'; }}
    }};
    ws.onclose = () => {{
      if (wsPill) {{ wsPill.textContent = 'LINK: RECONNECT'; wsPill.className = 'pill pill-ws-err'; }}
      setTimeout(connectWS, 800);
    }};
  }}
  connectWS();

  setInterval(() => {{
    if (!ws || ws.readyState !== WebSocket.OPEN) {{
      fetch(`${{BRIDGE_HTTP}}/state`).then(r => r.json()).then(s => {{
        ingestStateSnapshot(s);
      }}).catch(() => {{}});
    }}
  }}, 400);

  // Track active pressed keys (Set prevents key-repeat accumulation!)
  const activeKeys = new Set();
  let autoLevelActive = false;

  function computeStickFromKeys() {{
    let elev = 0.0, ail = 0.0, rud = 0.0;
    if (activeKeys.has('w') || activeKeys.has('arrowup')) elev += 1.0;
    if (activeKeys.has('s') || activeKeys.has('arrowdown')) elev -= 1.0;
    if (activeKeys.has('d') || activeKeys.has('arrowright')) ail += 1.0;
    if (activeKeys.has('a') || activeKeys.has('arrowleft')) ail -= 1.0;
    if (activeKeys.has('e')) rud += 1.0;
    if (activeKeys.has('q')) rud -= 1.0;
    return {{
      elevator_cmd: Math.max(-1, Math.min(1, elev)),
      aileron_cmd: Math.max(-1, Math.min(1, ail)),
      rudder_cmd: Math.max(-1, Math.min(1, rud)),
    }};
  }}

  function pushKeyboardControls() {{
    const cmd = computeStickFromKeys();
    slElev.value = Math.round(cmd.elevator_cmd * 100);
    slAil.value = Math.round(cmd.aileron_cmd * 100);
    slRud.value = Math.round(cmd.rudder_cmd * 100);
    document.getElementById('lbl-elev').textContent = `${{slElev.value}}%`;
    document.getElementById('lbl-ail').textContent = `${{slAil.value}}%`;
    document.getElementById('lbl-rud').textContent = `${{slRud.value}}%`;
    sendBridge({{
      type: 'control',
      control_mode: 'direct_stick',
      target_pitch_deg: 0.0,
      target_roll_deg: 0.0,
      elevator_cmd: cmd.elevator_cmd,
      aileron_cmd: cmd.aileron_cmd,
      rudder_cmd: cmd.rudder_cmd,
    }});
  }}

  function clearAllKeys() {{
    if (activeKeys.size === 0) return;
    activeKeys.clear();
    pushKeyboardControls();
  }}

  rootEl.addEventListener('mousedown', () => rootEl.focus());
  window.addEventListener('blur', clearAllKeys);
  document.addEventListener('visibilitychange', () => {{
    if (document.hidden) clearAllKeys();
  }});

  window.addEventListener('keydown', (e) => {{
    const k = e.key.toLowerCase();
    if ([' ', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(k)) e.preventDefault();
    if (e.repeat) return; // NEVER allow repeated keydown events to accumulate input!

    if (k === ' ') {{ sendBridge({{ type: 'command', action: 'toggle_pause' }}); return; }}
    if (k === '1') {{ setCameraMode('chase'); return; }}
    if (k === '2') {{ setCameraMode('cockpit'); return; }}
    if (k === '3') {{ setCameraMode('external'); return; }}
    if (k === '4') {{ setCameraMode('free'); return; }}
    if (k === 'c') {{
      const order = ['chase', 'cockpit', 'external', 'free'];
      setCameraMode(order[(order.indexOf(cameraMode) + 1) % 4]);
      return;
    }}
    if (k === '=' || k === '+') {{
      const t = Math.min(100, Number(slThrottle.value) + 5);
      slThrottle.value = t;
      document.getElementById('lbl-throttle').textContent = `${{t}}%`;
      sendBridge({{ type: 'control', throttle: t / 100 }});
      return;
    }}
    if (k === '-' || k === '_') {{
      const t = Math.max(0, Number(slThrottle.value) - 5);
      slThrottle.value = t;
      document.getElementById('lbl-throttle').textContent = `${{t}}%`;
      sendBridge({{ type: 'control', throttle: t / 100 }});
      return;
    }}

    if (['w', 's', 'a', 'd', 'q', 'e', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(k)) {{
      activeKeys.add(k);
      pushKeyboardControls();
    }}
  }});

  window.addEventListener('keyup', (e) => {{
    const k = e.key.toLowerCase();
    if (activeKeys.has(k)) {{
      activeKeys.delete(k);
      pushKeyboardControls();
    }}
  }});

  // GUI Sliders (synchronized & spring-centered on pointer release)
  slThrottle.addEventListener('input', () => {{
    document.getElementById('lbl-throttle').textContent = `${{slThrottle.value}}%`;
    sendBridge({{ type: 'control', throttle: Number(slThrottle.value) / 100 }});
  }});

  function bindSpringSlider(sliderEl, labelEl, fieldName) {{
    sliderEl.addEventListener('input', () => {{
      labelEl.textContent = `${{sliderEl.value}}%`;
      sendBridge({{ type: 'control', control_mode: 'direct_stick', target_pitch_deg: 0, target_roll_deg: 0, [fieldName]: Number(sliderEl.value) / 100 }});
    }});
    const recenter = () => {{
      if (activeKeys.size > 0) return;
      sliderEl.value = 0;
      labelEl.textContent = '0%';
      sendBridge({{ type: 'control', [fieldName]: 0.0 }});
    }};
    sliderEl.addEventListener('pointerup', recenter);
    sliderEl.addEventListener('change', recenter);
  }}
  bindSpringSlider(slElev, document.getElementById('lbl-elev'), 'elevator_cmd');
  bindSpringSlider(slAil, document.getElementById('lbl-ail'), 'aileron_cmd');
  bindSpringSlider(slRud, document.getElementById('lbl-rud'), 'rudder_cmd');

  slPTrim.addEventListener('input', () => {{
    document.getElementById('lbl-ptrim').textContent = `${{slPTrim.value}}%`;
    sendBridge({{ type: 'control', pitch_trim: Number(slPTrim.value) / 100 }});
  }});
  slSens.addEventListener('input', () => {{
    const sVal = Number(slSens.value) / 100;
    document.getElementById('lbl-sens').textContent = `${{sVal.toFixed(1)}}x`;
    sendBridge({{ type: 'control', control_sensitivity: sVal }});
  }});

  document.getElementById('btn-autolevel').addEventListener('click', (e) => {{
    autoLevelActive = !autoLevelActive;
    e.target.textContent = autoLevelActive ? 'Auto-Level: ON' : 'Auto-Level: OFF';
    e.target.classList.toggle('active', autoLevelActive);
    sendBridge({{ type: 'control', auto_level: autoLevelActive }});
  }});

  // Momentary Level-Wings Assist while held, or quick 1.5s wing-level assist on click
  const btnLevel = document.getElementById('btn-level');
  btnLevel.addEventListener('click', () => {{
    sendBridge({{ type: 'control', level_wings_assist: true, aileron_cmd: 0, elevator_cmd: 0, rudder_cmd: 0 }});
    setTimeout(() => sendBridge({{ type: 'control', level_wings_assist: false }}), 1800);
  }});

  document.getElementById('pill-gnss').addEventListener('click', () => {{
    sendBridge({{ type: 'control', gnss_enabled: !latestState.gnss_enabled }});
  }});
  document.getElementById('btn-play').addEventListener('click', () => {{
    sendBridge({{ type: 'command', action: 'resume', sim_speed: Number(selSpeed.value) }});
  }});
  document.getElementById('btn-pause').addEventListener('click', () => {{
    sendBridge({{ type: 'command', action: 'pause' }});
  }});
  document.getElementById('btn-reset').addEventListener('click', () => {{
    clearAllKeys();
    sendBridge({{ type: 'command', action: 'reset' }});
  }});
  selSpeed.addEventListener('change', () => {{
    sendBridge({{ type: 'command', sim_speed: Number(selSpeed.value) }});
  }});

  function setCameraMode(mode) {{
    cameraMode = mode;
    document.getElementById('pill-cam').textContent = `CAM: ${{mode.toUpperCase()}}`;
    document.getElementById('cam-chase').classList.toggle('active', mode === 'chase');
    document.getElementById('cam-cockpit').classList.toggle('active', mode === 'cockpit');
    document.getElementById('cam-external').classList.toggle('active', mode === 'external');
    document.getElementById('cam-free').classList.toggle('active', mode === 'free');
    document.getElementById('cockpit-panel').style.display = (mode === 'cockpit') ? 'block' : 'none';
  }}
  document.getElementById('cam-chase').addEventListener('click', () => setCameraMode('chase'));
  document.getElementById('cam-cockpit').addEventListener('click', () => setCameraMode('cockpit'));
  document.getElementById('cam-external').addEventListener('click', () => setCameraMode('external'));
  document.getElementById('cam-free').addEventListener('click', () => setCameraMode('free'));

  document.getElementById('btn-sat').addEventListener('click', (e) => {{
    showSatellite = !showSatellite;
    e.target.textContent = showSatellite ? 'Sat: ON' : 'Sat: OFF';
    e.target.classList.toggle('active', showSatellite);
    satTileGroup.visible = showSatellite;
  }});

  let gfxQuality = 'high';
  const selGfx = document.getElementById('sel-gfx');
  function applyGraphicsQuality(q) {{
    gfxQuality = q;
    const dpr = window.devicePixelRatio || 1;
    if (q === 'low') {{
      renderer.setPixelRatio(0.85);
      renderer.shadowMap.enabled = false;
      cloudPairs.forEach((c, idx) => {{ c.cloud.visible = idx < 14; c.shadow.visible = false; }});
    }} else if (q === 'med') {{
      renderer.setPixelRatio(Math.min(dpr, 1.15));
      renderer.shadowMap.enabled = true;
      cloudPairs.forEach((c, idx) => {{ c.cloud.visible = idx < 24; c.shadow.visible = true; }});
    }} else if (q === 'high') {{
      renderer.setPixelRatio(Math.min(dpr, 1.6));
      renderer.shadowMap.enabled = true;
      cloudPairs.forEach((c) => {{ c.cloud.visible = true; c.shadow.visible = true; }});
    }} else {{
      renderer.setPixelRatio(Math.min(dpr, 2.0));
      renderer.shadowMap.enabled = true;
      cloudPairs.forEach((c) => {{ c.cloud.visible = true; c.shadow.visible = true; }});
    }}
    renderer.setSize(window.innerWidth, window.innerHeight);
    lastSatKey = '';
  }}
  selGfx.addEventListener('change', () => applyGraphicsQuality(selGfx.value));

  document.getElementById('btn-trails').addEventListener('click', (e) => {{
    showTrails = !showTrails;
    e.target.textContent = showTrails ? 'Trails: ON' : 'Trails: OFF';
    e.target.classList.toggle('active', showTrails);
    updateTrailGeometry(trailTruthLine, latestState.trail_truth);
    updateTrailGeometry(trailEkfLine, latestState.trail_ekf);
    updateTrailGeometry(trailInsLine, latestState.trail_ins);
  }});
  document.getElementById('btn-diag').addEventListener('click', (e) => {{
    showDiag = !showDiag;
    e.target.textContent = showDiag ? 'Diag: ON' : 'Diag: OFF';
    e.target.classList.toggle('active', showDiag);
    const dg = document.getElementById('hud-diag');
    if (dg) dg.style.display = showDiag ? 'block' : 'none';
  }});

  // Free Camera Drag & Zoom
  canvas.addEventListener('mousedown', (e) => {{ isDragging = true; prevMouseX = e.clientX; prevMouseY = e.clientY; }});
  window.addEventListener('mouseup', () => {{ isDragging = false; }});
  window.addEventListener('mousemove', (e) => {{
    if (!isDragging || cameraMode !== 'free') return;
    freeYaw -= (e.clientX - prevMouseX) * 0.007;
    freePitch = Math.max(-0.35, Math.min(1.45, freePitch + (e.clientY - prevMouseY) * 0.007));
    prevMouseX = e.clientX; prevMouseY = e.clientY;
  }});
  canvas.addEventListener('wheel', (e) => {{
    if (cameraMode !== 'free') return;
    e.preventDefault();
    freeDist = Math.max(10, Math.min(260, freeDist + e.deltaY * 0.05));
  }}, {{ passive: false }});

  window.addEventListener('resize', () => {{
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  }});

  function cardinalDir(deg) {{
    const dirs = ['N','NE','E','SE','S','SW','W','NW'];
    return dirs[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
  }}

  function updateHUD(s) {{
    const tNow = s.time_s ?? 0;
    if (prevTimeS < 0 || tNow < prevTimeS || (tNow === 0 && prevTimeS > 0)) {{
      snapVisualOnNextFrame = true;
    }}
    prevTimeS = tNow;

    if (s.last_error) {{
      showBanner(`Simulation error: ${{s.last_error}}`);
    }} else if (bannerEl && bannerEl.textContent.startsWith('Simulation error:')) {{
      showBanner('');
    }}

    if (typeof s.auto_level === 'boolean' && s.auto_level !== autoLevelActive) {{
      autoLevelActive = s.auto_level;
      const btnAL = document.getElementById('btn-autolevel');
      if (btnAL) {{
        btnAL.textContent = autoLevelActive ? 'Auto-Level: ON' : 'Auto-Level: OFF';
        btnAL.classList.toggle('active', autoLevelActive);
      }}
    }}

    const pillStatus = document.getElementById('pill-status');
    pillStatus.textContent = s.running ? 'FLYING' : 'PAUSED';
    pillStatus.className = s.running ? 'pill pill-run' : 'pill pill-pause';
    document.getElementById('pill-region').textContent = s.current_region || 'South India';

    const gnssPill = document.getElementById('pill-gnss');
    gnssPill.textContent = s.gnss_enabled ? 'GNSS: ON' : 'GNSS: OFF (DENIED)';
    gnssPill.className = s.gnss_enabled ? 'pill pill-gnss-on' : 'pill pill-gnss-off';

    document.getElementById('val-time').textContent = `${{(s.time_s ?? 0).toFixed(2)}} s`;
    document.getElementById('val-wind').textContent = `${{(s.wind_speed_mps ?? 0).toFixed(1)}} m/s @ ${{(s.wind_direction_deg ?? 0).toFixed(0)}}°`;
    document.getElementById('val-thr-top').textContent = `${{Math.round((s.throttle ?? 0) * 100)}}%`;

    const hdg = ((s.heading_deg ?? 0) % 360 + 360) % 360;
    const trk = ((s.ground_track_deg ?? hdg) % 360 + 360) % 360;
    document.getElementById('val-hdg').textContent = `${{String(Math.round(hdg)).padStart(3, '0')}}°`;
    document.getElementById('val-card').textContent = cardinalDir(hdg);
    document.getElementById('val-trk').textContent = `${{String(Math.round(trk)).padStart(3, '0')}}°`;

    const lat = s.lat_deg ?? 12.9716, lon = s.lon_deg ?? 77.5946;
    document.getElementById('val-latlon').textContent = `${{lat.toFixed(4)}}° N, ${{lon.toFixed(4)}}° E`;
    const distKm = (s.distance_to_dest_m ?? 0) / 1000.0;
    document.getElementById('val-dest').textContent = `DEST: ${{s.destination_city || 'Hyderabad'}} · ${{distKm.toFixed(2)}} km · BRG ${{String(Math.round(s.bearing_to_dest_deg ?? 0)).padStart(3, '0')}}°`;

    document.getElementById('val-va').textContent = (s.airspeed_mps ?? 0).toFixed(1);
    document.getElementById('val-vg').textContent = (s.ground_speed_mps ?? 0).toFixed(1);
    document.getElementById('val-alt').textContent = (s.altitude_m ?? 0).toFixed(0);
    document.getElementById('val-agl').textContent = (s.altitude_agl_m ?? 0).toFixed(0);
    const vs = s.vertical_speed_mps ?? 0;
    document.getElementById('val-vs').textContent = `${{vs >= 0 ? '+' : ''}}${{vs.toFixed(1)}}`;

    const pDeg = s.pitch_deg ?? 0, rDeg = s.roll_deg ?? 0;
    document.getElementById('val-att').textContent = `P ${{pDeg >= 0 ? '+' : ''}}${{pDeg.toFixed(1)}}° | R ${{rDeg >= 0 ? '+' : ''}}${{rDeg.toFixed(1)}}°`;
    document.getElementById('horizon-rot').setAttribute('transform', `rotate(${{-rDeg}}) translate(0, ${{pDeg * 2.4}})`);

    // Cockpit MFDs
    document.getElementById('mfd-va').textContent = (s.airspeed_mps ?? 0).toFixed(1);
    document.getElementById('mfd-att').textContent = `${{pDeg >= 0 ? '+' : ''}}${{pDeg.toFixed(0)}} / ${{rDeg >= 0 ? '+' : ''}}${{rDeg.toFixed(0)}}`;
    document.getElementById('mfd-alt').textContent = (s.altitude_m ?? 0).toFixed(0);
    document.getElementById('mfd-agl').textContent = `AGL ${{(s.altitude_agl_m ?? 0).toFixed(0)}}m`;
    document.getElementById('mfd-hdg').textContent = `${{String(Math.round(hdg)).padStart(3, '0')}}°`;
    document.getElementById('mfd-trk').textContent = `TRK ${{String(Math.round(trk)).padStart(3, '0')}}°`;
    document.getElementById('mfd-mag').textContent = (s.meas_nv_mag_ut ?? 40.8).toFixed(2);

    if (document.activeElement !== slThrottle) {{
      slThrottle.value = Math.round((s.throttle ?? 0.25) * 100);
      document.getElementById('lbl-throttle').textContent = `${{slThrottle.value}}%`;
    }}
    if (s.sim_speed && String(selSpeed.value) !== String(s.sim_speed)) {{
      for (const opt of selSpeed.options) {{
        if (Math.abs(Number(opt.value) - s.sim_speed) < 0.05) selSpeed.value = opt.value;
      }}
    }}
    if (s.origin_lat_deg && s.origin_lon_deg) {{
      buildSouthIndia3DLayer(s.origin_lat_deg, s.origin_lon_deg);
    }}
    updateTrailGeometry(trailTruthLine, s.trail_truth);
    updateTrailGeometry(trailEkfLine, s.trail_ekf);
    updateTrailGeometry(trailInsLine, s.trail_ins);
    drawSouthIndiaMiniMap(s);

    if (showDiag) {{
      const pdtMs = ((s.physics_dt_s ?? (1.0 / 120.0)) * 1000.0).toFixed(2);
      document.getElementById('dg-dt').textContent = `${{pdtMs}} ms / ${{Math.round(fpsAvg)}} FPS`;
      document.getElementById('dg-va').textContent = `${{(s.airspeed_mps ?? 0).toFixed(2)}} m/s`;
      document.getElementById('dg-ab').textContent = `${{(s.alpha_deg ?? 0).toFixed(1)}}° / ${{(s.beta_deg ?? 0).toFixed(1)}}°`;
      document.getElementById('dg-pqr').textContent = `${{(s.p_deg_s ?? 0).toFixed(1)}}, ${{(s.q_deg_s ?? 0).toFixed(1)}}, ${{(s.r_deg_s ?? 0).toFixed(1)}} °/s`;
      document.getElementById('dg-acc').textContent = `${{(s.ang_accel_p_deg_s2 ?? 0).toFixed(1)}}, ${{(s.ang_accel_q_deg_s2 ?? 0).toFixed(1)}}, ${{(s.ang_accel_r_deg_s2 ?? 0).toFixed(1)}} °/s²`;
      document.getElementById('dg-ldt').textContent = `${{Math.round(s.lift_n ?? 0)}} / ${{Math.round(s.drag_n ?? 0)}} / ${{Math.round(s.thrust_n ?? 0)}}`;
      document.getElementById('dg-turb').textContent = `${{(s.turbulence_mps ?? 0).toFixed(3)}} m/s`;
      document.getElementById('dg-surf').textContent = `${{Math.round((s.surf_aileron ?? 0)*100)}}% / ${{Math.round((s.surf_elevator ?? 0)*100)}}% / ${{Math.round((s.surf_rudder ?? 0)*100)}}%`;
    }}
  }}

  // -----------------------------------------------------------------------
  // 60 FPS Render Loop (Independent of 120 Hz Fixed Physics Substep)
  // -----------------------------------------------------------------------
  let prevFrameTs = performance.now();
  function animate() {{
    requestAnimationFrame(animate);
    const now = performance.now();
    const rawDt = Math.max((now - prevFrameTs) / 1000.0, 1e-4);
    const frameDt = Math.min(rawDt, 0.05);
    prevFrameTs = now;
    fpsAvg = fpsAvg * 0.92 + (1.0 / rawDt) * 0.08;

    const s = currPhysSnap || latestState;
    const prevS = prevPhysSnap || s;
    const posPrev = stateToPos(prevS);
    const posCurr = stateToPos(s);
    const qPrev = stateToQuat(prevS);
    const qCurr = stateToQuat(s);

    const interpAlpha = s.running ? Math.min(Math.max((now - currSnapWallMs) / Math.max(snapIntervalMs, 12.0), 0.0), 1.0) : 1.0;
    const interpPos = posPrev.clone().lerp(posCurr, interpAlpha);
    const interpQuat = qPrev.clone().slerp(qCurr, interpAlpha);

    const pitchRad = (s.pitch_deg || 0) * DEG;
    const hdgRad = (s.heading_deg || 0) * DEG;

    if (snapVisualOnNextFrame) {{
      visualPos.copy(posCurr);
      aircraftLOD.quaternion.copy(qCurr);
      const horizQuatSnap = new THREE.Quaternion().setFromEuler(new THREE.Euler(pitchRad * 0.30, -hdgRad, 0, 'YXZ'));
      camPosSmooth.copy(visualPos).add(new THREE.Vector3(0, 4.4, 16.5).applyQuaternion(horizQuatSnap));
      camLookSmooth.copy(visualPos).add(new THREE.Vector3(0, 0.7, -18.0).applyQuaternion(horizQuatSnap));
      snapVisualOnNextFrame = false;
    }} else {{
      const visSmooth = 1.0 - Math.exp(-26.0 * frameDt);
      visualPos.lerp(interpPos, visSmooth);
      aircraftLOD.quaternion.slerp(interpQuat, visSmooth);
    }}
    aircraftLOD.position.copy(visualPos);
    aircraftLOD.update(camera);

    // Animated flight controls from rate-limited Python actuator states & engine effects
    const thr = s.throttle ?? 0.34;
    turbineGroup.rotation.z += (0.2 + thr * 1.4);
    exhaust.scale.set(0.65 + thr * 0.7, 0.65 + thr * 0.7, 0.3 + thr * 1.6);
    exhaustMat.opacity = 0.12 + thr * 0.85;
    const ailCmd = s.surf_aileron ?? s.aileron_cmd ?? 0;
    const elevCmd = s.surf_elevator ?? s.elevator_cmd ?? 0;
    const rudCmd = s.surf_rudder ?? s.rudder_cmd ?? 0;
    aileronLPivot.rotation.x = -ailCmd * 0.42;
    aileronRPivot.rotation.x = ailCmd * 0.42;
    elevatorPivot.rotation.x = elevCmd * 0.42;
    rudderPivot.rotation.y = -rudCmd * 0.42;

    const oLat = s.origin_lat_deg || 12.9716, oLon = s.origin_lon_deg || 77.5946;
    updateLocalDemPatch(visualPos.x, visualPos.z, oLat, oLon);
    updateSatelliteTiles(s.lat_deg || oLat, s.lon_deg || oLon, oLat, oLon);
    updateCloudsAndShadows(visualPos.x, visualPos.z, oLat, oLon, s.wind_speed_mps || 0, s.wind_direction_deg || 0, frameDt * (s.running ? Math.min(s.sim_speed || 1, 10) : 0.1));
    skyDome.position.copy(visualPos);

    // Frame-rate-independent smooth camera damping (no attitude jumps or shake)
    const camPosAlpha = 1.0 - Math.exp(-8.5 * frameDt);
    const camLookAlpha = 1.0 - Math.exp(-12.0 * frameDt);
    if (cameraMode === 'cockpit') {{
      aircraftLOD.visible = true;
      aircraftLOD.updateMatrixWorld(true);
      const eyeLocal = new THREE.Vector3(0, 0.68, -1.65);
      const lookLocal = new THREE.Vector3(0, 0.48, -60.0);
      const upLocal = new THREE.Vector3(0, 1, 0).applyQuaternion(aircraftLOD.quaternion);
      camera.position.copy(eyeLocal.applyMatrix4(aircraftLOD.matrixWorld));
      camera.up.copy(upLocal);
      camera.lookAt(lookLocal.applyMatrix4(aircraftLOD.matrixWorld));
    }} else if (cameraMode === 'chase') {{
      aircraftLOD.visible = true;
      camera.up.set(0, 1, 0);
      const horizQuat = new THREE.Quaternion().setFromEuler(new THREE.Euler(pitchRad * 0.30, -hdgRad, 0, 'YXZ'));
      const desiredCam = visualPos.clone().add(new THREE.Vector3(0, 4.4, 16.5).applyQuaternion(horizQuat));
      const desiredLook = visualPos.clone().add(new THREE.Vector3(0, 0.7, -18.0).applyQuaternion(horizQuat));
      camPosSmooth.lerp(desiredCam, camPosAlpha);
      camLookSmooth.lerp(desiredLook, camLookAlpha);
      camera.position.copy(camPosSmooth);
      camera.lookAt(camLookSmooth);
    }} else if (cameraMode === 'external') {{
      aircraftLOD.visible = true;
      camera.up.set(0, 1, 0);
      const extQuat = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, -hdgRad, 0, 'YXZ'));
      const desiredCam = visualPos.clone().add(new THREE.Vector3(14.0, 4.2, -10.5).applyQuaternion(extQuat));
      camPosSmooth.lerp(desiredCam, camPosAlpha);
      camLookSmooth.lerp(visualPos, camLookAlpha);
      camera.position.copy(camPosSmooth);
      camera.lookAt(camLookSmooth);
    }} else {{
      aircraftLOD.visible = true;
      camera.up.set(0, 1, 0);
      const ox = freeDist * Math.cos(freePitch) * Math.sin(freeYaw);
      const oy = freeDist * Math.sin(freePitch);
      const oz = freeDist * Math.cos(freePitch) * Math.cos(freeYaw);
      const desiredCam = new THREE.Vector3(visualPos.x + ox, Math.max(2.0, visualPos.y + oy), visualPos.z + oz);
      camPosSmooth.lerp(desiredCam, 1.0 - Math.exp(-14.0 * frameDt));
      camLookSmooth.lerp(visualPos, 1.0 - Math.exp(-14.0 * frameDt));
      camera.position.copy(camPosSmooth);
      camera.lookAt(camLookSmooth);
    }}

    renderer.render(scene, camera);
  }}
  animate();
}})();
</script>
</body>
</html>
"""
