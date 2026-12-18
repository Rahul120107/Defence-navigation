"""
Plotly Visualizations for the Real-Time Aircraft Physics Simulation.

Includes:
- 3D Aircraft Flight Trajectory (Ground Truth vs INS vs EKF) + 2D Top-Down Track
- 3D Aircraft Attitude & Orientation Visualizer (FRD airframe in NED space)
- Altitude & Direction HUD (Artificial Horizon + Compass Rose)
- NV-Center ODMR Resonance Spectrum Plot
- All 11 Real-Time Time-Series Charts against Simulation Time
"""

from __future__ import annotations

import logging
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import DEG_TO_RAD, RAD_TO_DEG, euler_to_dcm_nb
from aircraft_sim.sensors import simulate_odmr_spectrum_curve
from aircraft_sim.south_india_geo import SOUTH_INDIA_CITIES, load_south_india_geojson

_logger = logging.getLogger(__name__)

_WAITING_MSG = "Waiting for simulation data. Start the aircraft simulation to generate readings."

_CHART_LAYOUT = dict(
    template="plotly_dark",
    margin=dict(l=46, r=14, t=36, b=36),
    height=235,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=10)),
    font=dict(size=11),
)


def _extract_clean_xy(df: pd.DataFrame, y_col: str) -> tuple[list[float], list[float]]:
    """
    Extract monotonically increasing finite (time_s, y) pairs as Python float lists.
    Skips and logs invalid/non-finite samples without fabricating values.
    """
    if df is None or df.empty or "time_s" not in df.columns or y_col not in df.columns:
        return [], []

    xs: list[float] = []
    ys: list[float] = []
    skipped_invalid = 0
    prev_t = -math.inf

    for raw_t, raw_y in zip(df["time_s"].tolist(), df[y_col].tolist()):
        try:
            t_val = float(raw_t)
            y_val = float(raw_y)
        except (TypeError, ValueError):
            skipped_invalid += 1
            continue
        if not (math.isfinite(t_val) and math.isfinite(y_val)) or t_val < 0.0:
            skipped_invalid += 1
            continue
        if t_val <= prev_t:
            continue
        xs.append(t_val)
        ys.append(y_val)
        prev_t = t_val

    if skipped_invalid > 0:
        _logger.warning("Skipped %d invalid sample(s) while plotting column '%s'", skipped_invalid, y_col)
    return xs, ys


def _compute_y_range(y_values: list[float]) -> list[float]:
    """Compute a valid per-chart Y-axis range handling constant and signed values."""
    if not y_values:
        return [0.0, 1.0]
    y_min = min(y_values)
    y_max = max(y_values)
    span = y_max - y_min
    if span <= 1e-9:
        pad = max(abs(y_min) * 0.08, 0.5)
        return [y_min - pad, y_max + pad]
    pad = span * 0.08
    return [y_min - pad, y_max + pad]


def _line_chart(
    df: pd.DataFrame,
    title: str,
    y_title: str,
    series: list[tuple[str, str, str]],
) -> go.Figure:
    """Create a multi-trace Plotly time-series chart with safe non-negative time axes."""
    fig = go.Figure()
    all_t: list[float] = []
    all_y: list[float] = []

    for col, label, color in series:
        xs, ys = _extract_clean_xy(df, col)
        all_t.extend(xs)
        all_y.extend(ys)
        mode = "lines+markers" if len(xs) == 1 else "lines"
        marker = dict(size=7, color=color) if len(xs) == 1 else None
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode=mode,
                name=label,
                line=dict(color=color, width=2),
                marker=marker,
            )
        )

    if not all_t:
        x_range = [0.0, 1.0]
        y_range = [0.0, 1.0]
        fig.add_annotation(
            text=_WAITING_MSG,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=11, color="#94a3b8"),
        )
    else:
        t_max = max(all_t)
        x_max = max(t_max, 1.0) if t_max <= 1.0 else t_max * 1.02
        x_range = [0.0, x_max]
        y_range = _compute_y_range(all_y)

    fig.update_layout(
        **_CHART_LAYOUT,
        title=dict(text=title, font=dict(size=13)),
        xaxis=dict(title="Time [s]", range=x_range, rangemode="nonnegative", showgrid=True),
        yaxis=dict(title=y_title, range=y_range, showgrid=True),
    )
    return fig


def plot_aircraft_3d_orientation(
    roll_deg: float,
    pitch_deg: float,
    heading_deg: float,
    wind_dir_deg: float,
    wind_speed_mps: float,
) -> go.Figure:
    """
    Render a 3D airframe wireframe oriented by (roll, pitch, heading) in NED-up display space
    (North=+X, East=+Y, Up=+Z) along with wind direction vector.
    """
    r_nb = euler_to_dcm_nb(roll_deg * DEG_TO_RAD, pitch_deg * DEG_TO_RAD, heading_deg * DEG_TO_RAD)

    # Convert NED [N, E, D] -> Display [North, East, Up = -D]
    def to_display(v_body: np.ndarray) -> np.ndarray:
        v_ned = r_nb @ v_body
        return np.array([v_ned[0], v_ned[1], -v_ned[2]], dtype=float)

    # Airframe geometry in Body FRD [Forward, Right, Down]
    nose = to_display(np.array([1.2, 0.0, 0.0]))
    tail = to_display(np.array([-1.0, 0.0, 0.0]))
    wing_r = to_display(np.array([0.05, 1.35, 0.0]))
    wing_l = to_display(np.array([0.05, -1.35, 0.0]))
    wing_root = to_display(np.array([0.15, 0.0, 0.0]))
    h_tail_r = to_display(np.array([-0.9, 0.45, 0.0]))
    h_tail_l = to_display(np.array([-0.9, -0.45, 0.0]))
    v_tail_top = to_display(np.array([-0.95, 0.0, -0.42]))

    fig = go.Figure()

    # Fuselage
    fig.add_trace(go.Scatter3d(
        x=[tail[0], nose[0]], y=[tail[1], nose[1]], z=[tail[2], nose[2]],
        mode="lines+markers", name="Fuselage",
        line=dict(color="#38bdf8", width=7), marker=dict(size=[3, 5], color="#facc15"),
    ))
    # Main Wing
    fig.add_trace(go.Scatter3d(
        x=[wing_l[0], wing_root[0], wing_r[0]],
        y=[wing_l[1], wing_root[1], wing_r[1]],
        z=[wing_l[2], wing_root[2], wing_r[2]],
        mode="lines", name="Main Wing",
        line=dict(color="#f97316", width=6),
    ))
    # Horizontal & Vertical Stabilizers
    fig.add_trace(go.Scatter3d(
        x=[h_tail_l[0], tail[0], h_tail_r[0]],
        y=[h_tail_l[1], tail[1], h_tail_r[1]],
        z=[h_tail_l[2], tail[2], h_tail_r[2]],
        mode="lines", name="Tailplane",
        line=dict(color="#a855f7", width=4),
    ))
    fig.add_trace(go.Scatter3d(
        x=[tail[0], v_tail_top[0]], y=[tail[1], v_tail_top[1]], z=[tail[2], v_tail_top[2]],
        mode="lines", name="Fin",
        line=dict(color="#a855f7", width=4),
    ))

    # Wind vector (scaled to fit box)
    if wind_speed_mps > 0.1:
        to_rad = (wind_dir_deg + 180.0) * DEG_TO_RAD
        w_n = 1.2 * np.cos(to_rad)
        w_e = 1.2 * np.sin(to_rad)
        fig.add_trace(go.Scatter3d(
            x=[-w_n * 0.6, w_n * 0.6], y=[-w_e * 0.6, w_e * 0.6], z=[-1.1, -1.1],
            mode="lines+markers", name=f"Wind ({wind_speed_mps:.1f} m/s)",
            line=dict(color="#22c55e", width=4, dash="dash"), marker=dict(size=[2, 5]),
        ))

    fig.update_layout(
        template="plotly_dark",
        title=dict(text=f"3D Aircraft Attitude (Hdg {heading_deg:.1f}° | Pitch {pitch_deg:.1f}° | Roll {roll_deg:.1f}°)", font=dict(size=13)),
        height=310,
        margin=dict(l=0, r=0, t=34, b=0),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=0.0, x=0.0, font=dict(size=9)),
        scene=dict(
            xaxis=dict(title="North", range=[-1.6, 1.6]),
            yaxis=dict(title="East", range=[-1.6, 1.6]),
            zaxis=dict(title="Up", range=[-1.4, 1.4]),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.55, y=1.35, z=0.85)),
        ),
    )
    return fig


def plot_attitude_compass_hud(
    roll_deg: float,
    pitch_deg: float,
    heading_deg: float,
    wind_dir_deg: float,
    altitude_m: float,
) -> go.Figure:
    """
    Compact Artificial Horizon + Heading Compass Polar/2D HUD display.
    """
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "xy"}, {"type": "polar"}]],
        subplot_titles=("Artificial Horizon", f"Heading {heading_deg:.1f}° | Alt {altitude_m:.1f} m"),
    )

    # Artificial horizon line rotated by -roll and shifted by -pitch
    roll_r = -roll_deg * DEG_TO_RAD
    y_shift = -np.clip(pitch_deg, -45.0, 45.0) / 30.0
    dx = 0.9 * np.cos(roll_r)
    dy = 0.9 * np.sin(roll_r)
    fig.add_trace(
        go.Scatter(
            x=[-dx, dx], y=[y_shift - dy, y_shift + dy],
            mode="lines", line=dict(color="#38bdf8", width=3), name="Horizon", showlegend=False,
        ),
        row=1, col=1,
    )
    # Fixed aircraft reticle
    fig.add_trace(
        go.Scatter(
            x=[-0.35, -0.1, 0.0, 0.1, 0.35], y=[0.0, 0.0, -0.06, 0.0, 0.0],
            mode="lines", line=dict(color="#facc15", width=3), name="Aircraft", showlegend=False,
        ),
        row=1, col=1,
    )
    fig.update_xaxes(range=[-1.0, 1.0], showticklabels=False, zeroline=False, row=1, col=1)
    fig.update_yaxes(range=[-1.0, 1.0], showticklabels=False, zeroline=False, row=1, col=1)

    # Heading compass pointer & Wind FROM arrow
    fig.add_trace(
        go.Scatterpolar(
            r=[0.0, 0.95], theta=[heading_deg, heading_deg],
            mode="lines+markers", line=dict(color="#38bdf8", width=4),
            marker=dict(size=[4, 10]), name="Heading",
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatterpolar(
            r=[0.95, 0.35], theta=[wind_dir_deg, wind_dir_deg],
            mode="lines+markers", line=dict(color="#22c55e", width=2, dash="dot"),
            marker=dict(size=[8, 4]), name="Wind From",
        ),
        row=1, col=2,
    )

    fig.update_layout(
        template="plotly_dark",
        height=240,
        margin=dict(l=20, r=20, t=35, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, x=0.5, xanchor="center", font=dict(size=10)),
        polar=dict(
            angularaxis=dict(direction="clockwise", rotation=90, dtick=45),
            radialaxis=dict(visible=False, range=[0, 1.05]),
        ),
    )
    return fig


def plot_trajectories_comparison(df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """
    Build 3D Trajectory and 2D Top-Down (East vs North) Trajectory figures comparing:
    - Ground-Truth Trajectory
    - IMU/INS Estimated Trajectory
    - EKF Fused Trajectory
    """
    fig_3d = go.Figure()
    fig_2d = go.Figure()

    if not df.empty:
        mode_traj = "lines+markers" if len(df) == 1 else "lines"
        # Ground Truth
        fig_3d.add_trace(go.Scatter3d(
            x=df["pos_east_m"].tolist(), y=df["pos_north_m"].tolist(), z=df["altitude_m"].tolist(),
            mode=mode_traj, name="Ground Truth", line=dict(color="#22c55e", width=5),
        ))
        fig_3d.add_trace(go.Scatter3d(
            x=[float(df["pos_east_m"].iloc[-1])], y=[float(df["pos_north_m"].iloc[-1])], z=[float(df["altitude_m"].iloc[-1])],
            mode="markers", name="True Pos", marker=dict(size=6, color="#22c55e"), showlegend=False,
        ))
        # INS
        fig_3d.add_trace(go.Scatter3d(
            x=df["ins_east_m"].tolist(), y=df["ins_north_m"].tolist(), z=df["ins_altitude_m"].tolist(),
            mode=mode_traj, name="IMU / INS", line=dict(color="#ef4444", width=3, dash="dash"),
        ))
        # EKF
        fig_3d.add_trace(go.Scatter3d(
            x=df["ekf_east_m"].tolist(), y=df["ekf_north_m"].tolist(), z=df["ekf_altitude_m"].tolist(),
            mode=mode_traj, name="EKF Fused", line=dict(color="#38bdf8", width=4),
        ))

        # 2D Top-down (X = East, Y = North)
        fig_2d.add_trace(go.Scatter(
            x=df["pos_east_m"].tolist(), y=df["pos_north_m"].tolist(),
            mode=mode_traj, name="Ground Truth", line=dict(color="#22c55e", width=3),
        ))
        fig_2d.add_trace(go.Scatter(
            x=df["ins_east_m"].tolist(), y=df["ins_north_m"].tolist(),
            mode=mode_traj, name="IMU / INS", line=dict(color="#ef4444", width=2, dash="dash"),
        ))
        fig_2d.add_trace(go.Scatter(
            x=df["ekf_east_m"].tolist(), y=df["ekf_north_m"].tolist(),
            mode=mode_traj, name="EKF Fused", line=dict(color="#38bdf8", width=2.5),
        ))

    fig_3d.update_layout(
        template="plotly_dark",
        title=dict(text="3D Trajectory: Ground Truth vs INS vs EKF", font=dict(size=13)),
        height=340,
        margin=dict(l=0, r=0, t=34, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=0.0, x=0.0, font=dict(size=10)),
        scene=dict(
            xaxis_title="East [m]",
            yaxis_title="North [m]",
            zaxis_title="Altitude [m]",
        ),
    )

    fig_2d.update_layout(
        template="plotly_dark",
        title=dict(text="Top-Down Ground Track (East vs North)", font=dict(size=13)),
        height=260,
        margin=dict(l=45, r=15, t=34, b=36),
        xaxis_title="East [m]",
        yaxis_title="North [m]",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=1.0, xanchor="right", font=dict(size=10)),
    )
    return fig_3d, fig_2d


def plot_south_india_geo_map(
    df: pd.DataFrame,
    origin_city: str,
    dest_city: str,
) -> go.Figure:
    """
    Plot South India geographic map with real GeoJSON state boundaries
    (Andhra Pradesh, Telangana, Karnataka, Tamil Nadu, Kerala), major cities,
    planned corridor, and Ground-Truth vs INS vs EKF geographic trajectories.
    """
    fig = go.Figure()
    geo = load_south_india_geojson()
    state_colors = {
        "Karnataka": "#38bdf8",
        "Telangana": "#facc15",
        "Andhra Pradesh": "#f97316",
        "Tamil Nadu": "#c084fc",
        "Kerala": "#34d399",
    }

    for feat in geo.get("features", []):
        st_name = feat.get("properties", {}).get("ST_NM", "State")
        geom = feat.get("geometry", {})
        polys = [geom.get("coordinates", [])] if geom.get("type") == "Polygon" else geom.get("coordinates", [])
        color = state_colors.get(st_name, "#94a3b8")
        first_poly = True
        for poly in polys:
            ring = poly[0] if poly else []
            if len(ring) < 3:
                continue
            lons = [pt[0] for pt in ring[::3]] + [ring[0][0]]
            lats = [pt[1] for pt in ring[::3]] + [ring[0][1]]
            fig.add_trace(go.Scatter(
                x=lons,
                y=lats,
                mode="lines",
                fill="toself",
                fillcolor="rgba(30, 58, 95, 0.28)",
                line=dict(color=color, width=1.4),
                name=st_name,
                legendgroup=st_name,
                showlegend=first_poly,
                hoverinfo="name",
            ))
            first_poly = False

    # Major Cities
    city_lons = [c.lon_deg for c in SOUTH_INDIA_CITIES.values()]
    city_lats = [c.lat_deg for c in SOUTH_INDIA_CITIES.values()]
    city_names = [c.name for c in SOUTH_INDIA_CITIES.values()]
    fig.add_trace(go.Scatter(
        x=city_lons,
        y=city_lats,
        mode="markers+text",
        text=city_names,
        textposition="top right",
        textfont=dict(size=9, color="#cbd5e1"),
        marker=dict(size=5, color="#e2e8f0"),
        name="Major Cities",
    ))

    # Origin -> Destination Line
    if origin_city in SOUTH_INDIA_CITIES and dest_city in SOUTH_INDIA_CITIES:
        oc = SOUTH_INDIA_CITIES[origin_city]
        dc = SOUTH_INDIA_CITIES[dest_city]
        fig.add_trace(go.Scatter(
            x=[oc.lon_deg, dc.lon_deg],
            y=[oc.lat_deg, dc.lat_deg],
            mode="lines+markers",
            line=dict(color="#facc15", width=1.6, dash="dot"),
            marker=dict(size=8, color=["#22c55e", "#facc15"]),
            name=f"Route: {origin_city} -> {dest_city}",
        ))

    if not df.empty and "lat_deg" in df.columns and "lon_deg" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["ins_lon_deg"], y=df["ins_lat_deg"],
            mode="lines", name="INS Track", line=dict(color="#ef4444", width=2, dash="dash"),
        ))
        fig.add_trace(go.Scatter(
            x=df["ekf_lon_deg"], y=df["ekf_lat_deg"],
            mode="lines", name="EKF Track", line=dict(color="#38bdf8", width=2.5),
        ))
        fig.add_trace(go.Scatter(
            x=df["lon_deg"], y=df["lat_deg"],
            mode="lines+markers", name="Ground Truth",
            line=dict(color="#22c55e", width=3),
            marker=dict(size=[0] * max(len(df) - 1, 0) + [9], color="#facc15"),
        ))

    fig.update_layout(
        template="plotly_dark",
        title=dict(text="South India Geographic Navigation Map (WGS84 Lat/Lon)", font=dict(size=14)),
        height=470,
        margin=dict(l=45, r=15, t=38, b=38),
        xaxis_title="Longitude [°E]",
        yaxis_title="Latitude [°N]",
        xaxis=dict(range=[73.5, 85.0]),
        yaxis=dict(range=[7.8, 20.0], scaleanchor="x", scaleratio=1.03),
        legend=dict(font=dict(size=10)),
    )
    return fig


def plot_odmr_live_spectrum(odmr_freqs_ghz: np.ndarray) -> go.Figure:
    """Plot instantaneous NV-center 4-axis CW-ODMR resonance spectrum."""
    freqs_ghz, fluor = simulate_odmr_spectrum_curve(odmr_freqs_ghz)
    freqs_list = [float(v) for v in freqs_ghz]
    fluor_list = [float(v) for v in fluor]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=freqs_list, y=fluor_list, mode="lines", name="ODMR Fluorescence",
        line=dict(color="#c084fc", width=2),
    ))
    fig.update_layout(
        **_CHART_LAYOUT,
        title=dict(text="Live NV-Center ODMR Resonance Spectrum", font=dict(size=13)),
        xaxis=dict(title="Microwave Frequency [GHz]", range=[min(freqs_list), max(freqs_list)] if freqs_list else [2.84, 2.90]),
        yaxis=dict(title="Normalized Fluorescence", range=_compute_y_range(fluor_list)),
    )
    return fig


def build_all_timeseries_charts(df: pd.DataFrame) -> list[tuple[str, go.Figure]]:
    """
    Build all 11 required time-dependent charts plus Navigation Position Error chart.
    """
    charts = [
        ("1. Airspeed vs Time", _line_chart(
            df, "1. Airspeed vs Time", "Airspeed [m/s]",
            [("airspeed_mps", "True Airspeed", "#38bdf8"), ("meas_airspeed_mps", "Pitot Sensor", "#94a3b8")],
        )),
        ("2. Ground Speed vs Time", _line_chart(
            df, "2. Ground Speed vs Time", "Ground Speed [m/s]",
            [("ground_speed_mps", "Ground Speed", "#22c55e")],
        )),
        ("3. Altitude vs Time", _line_chart(
            df, "3. Altitude vs Time", "Altitude [m]",
            [
                ("altitude_m", "True Alt", "#22c55e"),
                ("meas_baro_altitude_m", "Baro", "#facc15"),
                ("ins_altitude_m", "INS", "#ef4444"),
                ("ekf_altitude_m", "EKF", "#38bdf8"),
            ],
        )),
        ("4. Wind Speed vs Time", _line_chart(
            df, "4. Wind Speed vs Time", "Speed [m/s]",
            [("wind_speed_mps", "Total Wind", "#14b8a6"), ("turbulence_mps", "Turbulence", "#f97316")],
        )),
        ("5. Lift vs Time", _line_chart(
            df, "5. Lift vs Time", "Force [N]",
            [("lift_n", "Lift", "#38bdf8"), ("weight_n", "Weight", "#94a3b8")],
        )),
        ("6. Drag vs Time", _line_chart(
            df, "6. Drag vs Time", "Force [N]",
            [("drag_n", "Drag", "#f97316")],
        )),
        ("7. Thrust vs Time", _line_chart(
            df, "7. Thrust vs Time", "Force [N]",
            [("thrust_n", "Thrust", "#a855f7")],
        )),
        ("8. Acceleration vs Time", _line_chart(
            df, "8. Acceleration vs Time", "Accel [m/s²]",
            [
                ("accel_x_mps2", "a_N", "#38bdf8"),
                ("accel_y_mps2", "a_E", "#22c55e"),
                ("accel_z_mps2", "a_D", "#ef4444"),
            ],
        )),
        ("9. Heading vs Time", _line_chart(
            df, "9. Heading vs Time", "Heading [deg]",
            [("heading_deg", "True Heading", "#22c55e"), ("ground_track_deg", "Ground Track", "#facc15"), ("ekf_heading_deg", "EKF Heading", "#38bdf8")],
        )),
        ("10. Pitch vs Time", _line_chart(
            df, "10. Pitch vs Time", "Pitch [deg]",
            [("pitch_deg", "Pitch", "#facc15")],
        )),
        ("11. Roll vs Time", _line_chart(
            df, "11. Roll vs Time", "Roll [deg]",
            [("roll_deg", "Roll", "#f472b6")],
        )),
        ("12. Magnetic Field Strength vs Time", _line_chart(
            df, "12. Magnetic Field Strength vs Time", "Field [µT]",
            [("mag_mag_ut", "|B| True", "#c084fc"), ("meas_nv_mag_ut", "|B| NV Meas", "#38bdf8")],
        )),
        ("13. Navigation 3D Position Error (INS vs EKF)", _line_chart(
            df, "13. Navigation Position Error (INS vs EKF)", "3D Error [m]",
            [("ins_pos_err_m", "INS Drift Error", "#ef4444"), ("ekf_pos_err_m", "EKF Fused Error", "#38bdf8")],
        )),
    ]
    return charts
