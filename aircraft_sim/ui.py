"""
Streamlit Page for the South India Geographical 3D Flight Simulator &
Quantum-Inertial Navigation Research Laboratory.

Two integrated modes sharing the exact same Python RK4 physics, virtual sensor,
INS, and EKF engine:
1. Main Simulation Screen ("🎮 3D Flight Simulator"):
   Large South India 3D DEM + Satellite + GeoJSON state boundary environment,
   live South India geographic map HUD, 3D aircraft at actual (lat, lon, alt_AMSL),
   Chase/Cockpit/Free camera modes, and GUI + Keyboard flight controls.
2. Research & Engineering View ("🔬 Research & Telemetry View"):
   South India geographic trajectory map, live Physics & Equations panel with
   numerical substitutions, 20-parameter Ground-Truth / Sensor / Estimated telemetry
   table, NV-Center quantum magnetometry & ODMR analysis, INS vs EKF GNSS-denied
   comparison & RMSE, 13 time-series charts, and CSV export.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from aircraft_sim.bridge import get_simulation_bridge
from aircraft_sim.charts import (
    build_all_timeseries_charts,
    plot_odmr_live_spectrum,
    plot_south_india_geo_map,
    plot_trajectories_comparison,
)
from aircraft_sim.equations import build_equations_table
from aircraft_sim.flight_scene import build_flight_simulator_html
from aircraft_sim.models import (
    AircraftConfig,
    ControlInputs,
    EnvironmentConfig,
    InitialConditions,
    NavigationSettings,
    SensorNoiseConfig,
    SimulationConfig,
)
from aircraft_sim.nv_lab import (
    NVLabConfig,
    NVLabEngine,
    build_nv_lab_3d_html,
    build_nv_lab_live_panel_html,
    build_nv_lab_plots,
)
from aircraft_sim.simulator import AircraftPhysicsSimulator
from aircraft_sim.south_india_geo import (
    SOUTH_INDIA_CITIES,
    get_terrain_elevation_m,
    haversine_distance_and_bearing,
)


def _init_sim_session_state() -> None:
    bridge = get_simulation_bridge()
    if "ac_sim" not in st.session_state:
        st.session_state.ac_sim = bridge.sim
    elif bridge.sim is not st.session_state.ac_sim:
        bridge.attach_simulator(st.session_state.ac_sim)

    if "ac_preset" not in st.session_state:
        st.session_state.ac_preset = "Tactical UAV (25 kg)"
    if "ac_view_mode" not in st.session_state:
        st.session_state.ac_view_mode = "SPLIT VIEW (FLIGHT + NV LAB)"
    if "ac_research_live" not in st.session_state:
        st.session_state.ac_research_live = True
    st.session_state.ac_nv_lab = bridge.nv_lab
    if "ac_nv_lab_live" not in st.session_state:
        st.session_state.ac_nv_lab_live = False


def _apply_preset(preset_name: str) -> None:
    bridge = get_simulation_bridge()
    orig = SOUTH_INDIA_CITIES["Bengaluru"]
    dest = SOUTH_INDIA_CITIES["Hyderabad"]
    _, brg = haversine_distance_and_bearing(orig.lat_deg, orig.lon_deg, dest.lat_deg, dest.lon_deg)

    if preset_name == "Light Aircraft (1200 kg)":
        cfg = SimulationConfig(
            dt_s=0.05,
            seed=42,
            aircraft=AircraftConfig(
                mass_kg=1200.0,
                wing_area_m2=16.2,
                max_thrust_n=3500.0,
                cd0=0.024,
                cl0=0.26,
                ixx_kg_m2=1200.0,
                iyy_kg_m2=1800.0,
                izz_kg_m2=2800.0,
            ),
            initial=InitialConditions(
                altitude_m=2200.0,
                airspeed_mps=75.0,
                heading_deg=round(brg, 1),
                pitch_deg=0.0,
                roll_deg=0.0,
                origin_city=orig.name,
                origin_lat_deg=orig.lat_deg,
                origin_lon_deg=orig.lon_deg,
                destination_city=dest.name,
                destination_lat_deg=dest.lat_deg,
                destination_lon_deg=dest.lon_deg,
            ),
            controls=ControlInputs(throttle=0.37),
        )
    else:
        cfg = SimulationConfig(
            initial=InitialConditions(
                altitude_m=1500.0,
                airspeed_mps=45.0,
                heading_deg=round(brg, 1),
                origin_city=orig.name,
                origin_lat_deg=orig.lat_deg,
                origin_lon_deg=orig.lon_deg,
                destination_city=dest.name,
                destination_lat_deg=dest.lat_deg,
                destination_lon_deg=dest.lon_deg,
            )
        )

    bridge.running = False
    sim = AircraftPhysicsSimulator(cfg)
    bridge.attach_simulator(sim)
    st.session_state.ac_sim = sim
    for key in list(st.session_state.keys()):
        if key.startswith("ac_w_"):
            del st.session_state[key]


def _build_20_param_telemetry_rows(sim: AircraftPhysicsSimulator) -> list[dict[str, str]]:
    """
    Build the synchronized 20-parameter live telemetry table distinguishing
    Ground-Truth, Sensor-Measured, and Estimated (EKF / INS) values.
    """
    rec = sim.latest_record()
    if not rec:
        return []
    t_str = f"{rec.get('time_s', 0.0):.2f} s"
    with sim._lock:
        cfg = sim.config
        ekf_vel = list(sim.ekf.vel_ned_mps)
        ekf_euler = list(sim.ekf.euler_rad)
    return [
        {"Time": t_str, "Parameter": "1. Aircraft Mass", "Ground Truth": f"{rec['mass_kg']:.2f}", "Sensor Measured": "N/A (Config)", "Estimated (EKF/INS)": "N/A", "Unit": "kg"},
        {"Time": t_str, "Parameter": "2. Wing Area (S)", "Ground Truth": f"{cfg.aircraft.wing_area_m2:.2f}", "Sensor Measured": "N/A (Config)", "Estimated (EKF/INS)": "N/A", "Unit": "m²"},
        {"Time": t_str, "Parameter": "3. Engine Thrust (T)", "Ground Truth": f"{rec['thrust_n']:.2f}", "Sensor Measured": "N/A (Cmd)", "Estimated (EKF/INS)": "N/A", "Unit": "N"},
        {"Time": t_str, "Parameter": "4. Drag Coefficient (Cd)", "Ground Truth": f"{rec.get('cd_eff', cfg.aircraft.cd0):.4f}", "Sensor Measured": "N/A (Aero)", "Estimated (EKF/INS)": "N/A", "Unit": "-"},
        {"Time": t_str, "Parameter": "5. Lift Coefficient (Cl)", "Ground Truth": f"{rec.get('cl_eff', cfg.aircraft.cl0):.3f}", "Sensor Measured": "N/A (Aero)", "Estimated (EKF/INS)": "N/A", "Unit": "-"},
        {"Time": t_str, "Parameter": "6. Air Density (ρ)", "Ground Truth": f"{rec['air_density_kg_m3']:.4f}", "Sensor Measured": "N/A (ISA)", "Estimated (EKF/INS)": "N/A", "Unit": "kg/m³"},
        {"Time": t_str, "Parameter": "7. Air Temperature", "Ground Truth": f"{rec['temperature_c']:.2f}", "Sensor Measured": "N/A (ISA)", "Estimated (EKF/INS)": "N/A", "Unit": "°C"},
        {"Time": t_str, "Parameter": "8. Atmospheric Pressure", "Ground Truth": f"{rec['pressure_pa']:.1f}", "Sensor Measured": f"{rec['meas_baro_pressure_pa']:.1f} (Baro)", "Estimated (EKF/INS)": "N/A", "Unit": "Pa"},
        {"Time": t_str, "Parameter": "9. Wind Speed", "Ground Truth": f"{rec['wind_speed_mps']:.2f}", "Sensor Measured": "N/A (Env)", "Estimated (EKF/INS)": "N/A", "Unit": "m/s"},
        {"Time": t_str, "Parameter": "10. Wind Direction (FROM)", "Ground Truth": f"{rec['wind_direction_deg']:.1f}", "Sensor Measured": "N/A (Env)", "Estimated (EKF/INS)": "N/A", "Unit": "deg"},
        {"Time": t_str, "Parameter": "11. Turbulence Intensity", "Ground Truth": f"{rec['turbulence_mps']:.3f}", "Sensor Measured": "N/A (Env)", "Estimated (EKF/INS)": "N/A", "Unit": "m/s"},
        {"Time": t_str, "Parameter": "12. Airspeed (Va)", "Ground Truth": f"{rec['airspeed_mps']:.2f}", "Sensor Measured": f"{rec['meas_airspeed_mps']:.2f} (Pitot)", "Estimated (EKF/INS)": "N/A", "Unit": "m/s"},
        {"Time": t_str, "Parameter": "13. Ground Speed (Vg)", "Ground Truth": f"{rec['ground_speed_mps']:.2f}", "Sensor Measured": "N/A (GNSS Off)" if not rec["gnss_enabled"] else f"{rec['ground_speed_mps']:.2f} (GNSS)", "Estimated (EKF/INS)": f"{(sum(x*x for x in ekf_vel)**0.5):.2f} (EKF)", "Unit": "m/s"},
        {"Time": t_str, "Parameter": "14. Altitude (AMSL)", "Ground Truth": f"{rec['altitude_m']:.2f}", "Sensor Measured": f"{rec['meas_baro_altitude_m']:.2f} (Baro)", "Estimated (EKF/INS)": f"EKF {rec['ekf_altitude_m']:.2f} / INS {rec['ins_altitude_m']:.2f}", "Unit": "m"},
        {"Time": t_str, "Parameter": "15. Heading", "Ground Truth": f"{rec['heading_deg']:.2f}", "Sensor Measured": "Derived (NV/Gyro)", "Estimated (EKF/INS)": f"{rec['ekf_heading_deg']:.2f} (EKF)", "Unit": "deg"},
        {"Time": t_str, "Parameter": "16. Pitch", "Ground Truth": f"{rec['pitch_deg']:+.2f}", "Sensor Measured": "N/A (IMU Rate)", "Estimated (EKF/INS)": f"{ekf_euler[1]*57.2958:+.2f} (EKF)", "Unit": "deg"},
        {"Time": t_str, "Parameter": "17. Roll", "Ground Truth": f"{rec['roll_deg']:+.2f}", "Sensor Measured": "N/A (IMU Rate)", "Estimated (EKF/INS)": f"{ekf_euler[0]*57.2958:+.2f} (EKF)", "Unit": "deg"},
        {"Time": t_str, "Parameter": "18. Acceleration |a| (NED)", "Ground Truth": f"{rec['accel_mag_mps2']:.3f}", "Sensor Measured": f"{(rec['meas_accel_x_mps2']**2+rec['meas_accel_y_mps2']**2+rec['meas_accel_z_mps2']**2)**0.5:.3f} (IMU spec. f)", "Estimated (EKF/INS)": "Used in INS/EKF", "Unit": "m/s²"},
        {"Time": t_str, "Parameter": "19. Magnetic Field |B|", "Ground Truth": f"{rec['mag_mag_ut']:.3f}", "Sensor Measured": f"{rec.get('meas_nv_mag_ut', 0.0):.3f} (NV-Mag)", "Estimated (EKF/INS)": f"{rec.get('map_ekf_mag_ut', 0.0):.3f} (Map@EKF)", "Unit": "µT"},
        {"Time": t_str, "Parameter": "20. Sensor Noise (Acc/Gyr/Baro/NV)", "Ground Truth": "0.0 (Ideal)", "Sensor Measured": f"{cfg.sensors.accel_noise_std_mps2:.2f} / {cfg.sensors.gyro_noise_std_deg_s:.2f} / {cfg.sensors.baro_noise_std_pa:.1f} / {rec.get('meas_nv_noise_nt', 0.0):.2f}", "Estimated (EKF/INS)": "Modeled in R, Q", "Unit": "m/s²,°/s,Pa,nT"},
    ]


def _render_scientific_tabs(sim: AircraftPhysicsSimulator, key_prefix: str = "sci") -> None:
    """Render Physics Equations, 20-param Telemetry, Quantum Navigation, and Research Tabs."""
    rec = sim.latest_record()
    df = sim.history_dataframe()
    readings = sim.last_readings
    metrics = sim.navigation_metrics()

    tabs = st.tabs([
        "1. Physics & Equations",
        "2. Live Telemetry (20 Params)",
        "3. Aircraft & Geography",
        "4. Atmosphere, Wind & Aero",
        "5. IMU & Virtual Sensors",
        "6. NV-Center Quantum Mag",
        "7. GNSS-Denied INS vs EKF",
        "8. Time-Series Graphs",
    ])

    # Tab 1: Dedicated Physics & Equations Panel with Live Numerical Substitutions
    with tabs[0]:
        st.caption(
            f"All equations evaluated from the exact synchronized state at **t = {rec.get('time_s', 0.0):.2f} s** "
            f"over **{rec.get('current_region', 'South India')}** "
            f"({rec.get('lat_deg', 0.0):.4f}° N, {rec.get('lon_deg', 0.0):.4f}° E)."
        )
        eq_rows = build_equations_table(rec, sim.config)
        st.dataframe(pd.DataFrame(eq_rows), hide_index=True, use_container_width=True, height=560)

    # Tab 2: All 20 Parameters Live Telemetry Table (Truth vs Sensor vs Estimated)
    with tabs[1]:
        st.caption(
            f"Synchronized 20-Parameter Telemetry at **t = {rec.get('time_s', 0.0):.2f} s** — "
            "Ground-Truth, Sensor-Measured, and Estimated values remain strictly separated."
        )
        rows_20 = _build_20_param_telemetry_rows(sim)
        st.dataframe(pd.DataFrame(rows_20), hide_index=True, use_container_width=True, height=620)

    # Tab 3: South India Geographic & Aircraft State
    with tabs[2]:
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Latitude / Longitude", f"{rec.get('lat_deg', 0.0):.4f}°N, {rec.get('lon_deg', 0.0):.4f}°E")
        g2.metric("Region / State", str(rec.get("current_region", "South India")))
        g3.metric("Alt AMSL / Terrain / AGL", f"{rec.get('altitude_m', 0.0):.0f} / {rec.get('terrain_elev_m', 0.0):.0f} / {rec.get('altitude_agl_m', 0.0):.0f} m")
        g4.metric(f"Dist to {rec.get('destination_city', 'Dest')}", f"{rec.get('distance_to_dest_m', 0.0)/1000.0:.2f} km (Brg {rec.get('bearing_to_dest_deg', 0.0):.1f}°)")

        df_geo = df.iloc[::max(1, len(df) // 500)] if len(df) > 500 else df
        st.plotly_chart(
            plot_south_india_geo_map(
                df_geo,
                origin_city=str(rec.get("origin_city", sim.config.initial.origin_city)),
                dest_city=str(rec.get("destination_city", sim.config.initial.destination_city)),
            ),
            use_container_width=True,
            key=f"{key_prefix}_geo_map",
        )

    # Tab 4: Atmosphere, Wind & Aerodynamics
    with tabs[3]:
        c_a, c_b = st.columns(2)
        with c_a:
            st.markdown("**Atmosphere & Wind**")
            rows_aw = [
                ("Simulation Time", f"{rec.get('time_s', 0.0):.2f}", "s"),
                ("Air Density (ρ)", f"{rec.get('air_density_kg_m3', 0.0):.4f}", "kg/m³"),
                ("Air Temperature", f"{rec.get('temperature_c', 0.0):.2f}", "°C"),
                ("Atmospheric Pressure", f"{rec.get('pressure_pa', 0.0):.1f}", "Pa"),
                ("Wind Speed / Dir (FROM)", f"{rec.get('wind_speed_mps', 0.0):.2f} m/s @ {rec.get('wind_direction_deg', 0.0):.1f}°", "m/s, deg"),
                ("Turbulence (Instant)", f"{rec.get('turbulence_mps', 0.0):.3f}", "m/s"),
                ("Headwind / Tailwind / Crosswind", f"{rec.get('headwind_mps', 0.0):.2f} / {rec.get('tailwind_mps', 0.0):.2f} / {rec.get('crosswind_mps', 0.0):+.2f}", "m/s"),
            ]
            st.dataframe(pd.DataFrame(rows_aw, columns=["Parameter", "Value", "Unit"]), hide_index=True, use_container_width=True)
        with c_b:
            st.markdown("**Aerodynamics & Forces**")
            rows_aero = [
                ("Dynamic Pressure (q)", f"{rec.get('dynamic_pressure_pa', 0.0):.2f}", "Pa"),
                ("Lift Force (L)", f"{rec.get('lift_n', 0.0):.2f}", "N"),
                ("Drag Force (D)", f"{rec.get('drag_n', 0.0):.2f}", "N"),
                ("Engine Thrust (T)", f"{rec.get('thrust_n', 0.0):.2f}", "N"),
                ("Weight (W)", f"{rec.get('weight_n', 0.0):.2f}", "N"),
                ("Angle of Attack (α) / Sideslip (β)", f"{rec.get('alpha_deg', 0.0):+.2f}° / {rec.get('beta_deg', 0.0):+.2f}°", "deg"),
                ("Ground Track / Heading", f"{rec.get('ground_track_deg', 0.0):.2f}° / {rec.get('heading_deg', 0.0):.2f}°", "deg"),
            ]
            st.dataframe(pd.DataFrame(rows_aero, columns=["Parameter", "Value", "Unit"]), hide_index=True, use_container_width=True)

    # Tab 5: IMU & Supporting Virtual Sensors
    with tabs[4]:
        rows_imu = [
            ("Timestamp", f"{rec.get('time_s', 0.0):.2f}", "s"),
            ("IMU Accelerometer (Body FRD X/Y/Z)", f"{rec.get('meas_accel_x_mps2', 0.0):+.3f}, {rec.get('meas_accel_y_mps2', 0.0):+.3f}, {rec.get('meas_accel_z_mps2', 0.0):+.3f}", "m/s²"),
            ("IMU Gyroscope (Body FRD X/Y/Z)", f"{rec.get('meas_gyro_x_deg_s', 0.0):+.3f}, {rec.get('meas_gyro_y_deg_s', 0.0):+.3f}, {rec.get('meas_gyro_z_deg_s', 0.0):+.3f}", "deg/s"),
            ("Barometer Static Pressure", f"{rec.get('meas_baro_pressure_pa', 0.0):.1f}", "Pa"),
            ("Barometer Altitude (AMSL)", f"{rec.get('meas_baro_altitude_m', 0.0):.2f}", "m"),
            ("Pitot Airspeed Sensor", f"{rec.get('meas_airspeed_mps', 0.0):.2f}", "m/s"),
            ("GNSS Receiver", "Active (Noisy Pos/Vel)" if rec.get("gnss_enabled") else "DISABLED (GNSS-Denied Mode)", "-"),
        ]
        st.dataframe(pd.DataFrame(rows_imu, columns=["Virtual Sensor Channel", "Measured Output", "Unit"]), hide_index=True, use_container_width=True)

    # Tab 6: Quantum Navigation Research (NV-Center Magnetometer)
    with tabs[5]:
        st.info(
            "**Scientific Note:** A single NV-center quantum magnetometer measurement provides local 3D vector "
            "magnetic field projections in the sensor frame; it **never** directly outputs geographic position. "
            "Geographic localization in GNSS-denied flight requires INS propagation + EKF fusion against a "
            "pre-surveyed geomagnetic reference map and a valid initial position assumption."
        )
        c1, c2 = st.columns([1.15, 1.35])
        with c1:
            rows_nv = [
                ("Simulation Time", f"{rec.get('time_s', 0.0):.2f}", "s"),
                ("True Geomagnetic NED (Bx, By, Bz)", f"{rec.get('mag_x_ut', 0.0):.2f}, {rec.get('mag_y_ut', 0.0):.2f}, {rec.get('mag_z_ut', 0.0):.2f}", "µT"),
                ("True Magnetic Field Magnitude |B|", f"{rec.get('mag_mag_ut', 0.0):.3f}", "µT"),
                ("NV-Measured Body B (Bx, By, Bz)", f"{rec.get('meas_nv_bx_ut', 0.0):.2f}, {rec.get('meas_nv_by_ut', 0.0):.2f}, {rec.get('meas_nv_bz_ut', 0.0):.2f}", "µT"),
                ("Magnetic Map @ EKF Est (Bx, By, Bz)", f"{rec.get('map_ekf_bx_ut', 0.0):.2f}, {rec.get('map_ekf_by_ut', 0.0):.2f}, {rec.get('map_ekf_bz_ut', 0.0):.2f}", "µT"),
                ("Zero-Field Splitting D(T)", f"{rec.get('meas_nv_zfs_ghz', 0.0):.6f}", "GHz"),
                ("Effective Measurement Noise (1σ)", f"{rec.get('meas_nv_noise_nt', 0.0):.3f}", "nT"),
                ("Shot-Noise Sensitivity", f"{readings.nv_shot_sensitivity_nt_rthz:.2f}" if readings else "-", "nT/√Hz"),
            ]
            if readings is not None:
                if readings.nv_axis_projections_ut is not None:
                    proj_str = ", ".join(f"{v:+.2f}" for v in readings.nv_axis_projections_ut)
                    rows_nv.append(("4-Axis <111> Projections", proj_str, "µT"))
                shifts_str = ", ".join(f"{s:.2f}" for s in readings.nv_zeeman_shifts_mhz)
                rows_nv.append(("4-Axis Zeeman Splittings", shifts_str, "MHz"))
                odmr_str = "; ".join(f"({f[0]:.4f}, {f[1]:.4f})" for f in readings.nv_odmr_freqs_ghz)
                rows_nv.append(("8 ODMR Resonance Freqs (f-, f+)", odmr_str, "GHz"))

            st.dataframe(pd.DataFrame(rows_nv, columns=["Quantum Magnetometer Metric", "Value", "Unit"]), hide_index=True, use_container_width=True)
        with c2:
            if readings is not None:
                st.plotly_chart(
                    plot_odmr_live_spectrum(readings.nv_odmr_freqs_ghz),
                    use_container_width=True,
                    key=f"{key_prefix}_odmr",
                )

    # Tab 7: GNSS-Denied Navigation (Ground Truth vs INS vs EKF)
    with tabs[6]:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("INS Current Error", f"{metrics['ins_final_err_m']:.2f} m")
        m2.metric("INS RMSE", f"{metrics['ins_rmse_m']:.2f} m")
        m3.metric("EKF Current Error", f"{metrics['ekf_final_err_m']:.2f} m")
        m4.metric("EKF RMSE", f"{metrics['ekf_rmse_m']:.2f} m")

        comp_rows = [
            ("Ground Truth", f"{rec.get('lat_deg', 0.0):.5f}° N, {rec.get('lon_deg', 0.0):.5f}° E", f"{rec.get('altitude_m', 0.0):.2f} m", "0.00 m"),
            ("INS (Dead Reckoning)", f"{rec.get('ins_lat_deg', 0.0):.5f}° N, {rec.get('ins_lon_deg', 0.0):.5f}° E", f"{rec.get('ins_altitude_m', 0.0):.2f} m", f"{rec.get('ins_pos_err_m', 0.0):.2f} m"),
            ("EKF (Fused Estimate)", f"{rec.get('ekf_lat_deg', 0.0):.5f}° N, {rec.get('ekf_lon_deg', 0.0):.5f}° E", f"{rec.get('ekf_altitude_m', 0.0):.2f} m", f"{rec.get('ekf_pos_err_m', 0.0):.2f} m"),
        ]
        st.dataframe(pd.DataFrame(comp_rows, columns=["Source", "Estimated Lat/Lon", "Altitude (AMSL)", "3D Error vs Truth"]), hide_index=True, use_container_width=True)

        df_disp = df.iloc[::max(1, len(df) // 600)] if len(df) > 600 else df
        fig_3d, fig_2d = plot_trajectories_comparison(df_disp)
        c_t1, c_t2 = st.columns(2)
        with c_t1:
            st.plotly_chart(fig_3d, use_container_width=True, key=f"{key_prefix}_traj3d")
        with c_t2:
            st.plotly_chart(fig_2d, use_container_width=True, key=f"{key_prefix}_traj2d")

    # Tab 8: Time-Series Graphs
    with tabs[7]:
        df_chart = sim.history_timeseries_dataframe(max_points=500)
        if df_chart.empty or len(df_chart) <= 1:
            st.info("Waiting for simulation data. Start the aircraft simulation to generate readings.")
        else:
            st.caption(
                f"Live Time-Series Telemetry: **{len(sim.history)}** recorded samples "
                f"(0.00 s → {float(df_chart['time_s'].iloc[-1]):.2f} s)."
            )
        charts = build_all_timeseries_charts(df_chart)
        for idx in range(0, len(charts), 3):
            row_cols = st.columns(3, gap="small")
            for offset, col in enumerate(row_cols):
                if idx + offset < len(charts):
                    _, fig = charts[idx + offset]
                    with col:
                        st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_ts_{idx+offset}")


def _render_parameters_panel(sim: AircraftPhysicsSimulator) -> None:
    """Render South India mission route + all 20 configurable parameters."""
    cfg = sim.config
    rec = sim.latest_record()
    city_names = list(SOUTH_INDIA_CITIES.keys())

    # South India Origin & Destination Selection
    r_c1, r_c2, r_c3 = st.columns([1.4, 1.4, 2.2])
    with r_c1:
        orig_idx = city_names.index(cfg.initial.origin_city) if cfg.initial.origin_city in city_names else 0
        origin_city = st.selectbox("Origin City (South India)", city_names, index=orig_idx, key="ac_w_origin_city")
    with r_c2:
        dest_idx = city_names.index(cfg.initial.destination_city) if cfg.initial.destination_city in city_names else 1
        dest_city = st.selectbox("Destination City (South India)", city_names, index=dest_idx, key="ac_w_dest_city")
    with r_c3:
        orig_obj = SOUTH_INDIA_CITIES[origin_city]
        dest_obj = SOUTH_INDIA_CITIES[dest_city]
        dist_m, brg_deg = haversine_distance_and_bearing(orig_obj.lat_deg, orig_obj.lon_deg, dest_obj.lat_deg, dest_obj.lon_deg)
        orig_elev = get_terrain_elevation_m(orig_obj.lat_deg, orig_obj.lon_deg)
        st.info(
            f"**Route:** {origin_city} ({orig_obj.state}, Elev {orig_elev:.0f}m) → "
            f"{dest_city} ({dest_obj.state}) | **{dist_m/1000.0:.1f} km** @ **{brg_deg:.1f}°**"
        )

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.markdown("**Aircraft Parameters**")
        mass_kg = st.number_input("1. Aircraft Mass [kg]", 1.0, 50000.0, float(cfg.aircraft.mass_kg), 1.0, key="ac_w_mass")
        wing_area_m2 = st.number_input("2. Wing Area S [m²]", 0.1, 200.0, float(cfg.aircraft.wing_area_m2), 0.1, key="ac_w_wing")
        max_thrust_n = st.number_input("3. Max Engine Thrust [N]", 5.0, 200000.0, float(cfg.aircraft.max_thrust_n), 5.0, key="ac_w_thrust")
        cd0 = st.number_input("4. Drag Coeff (Cd) [-]", 0.005, 1.0, float(cfg.aircraft.cd0), 0.005, format="%.3f", key="ac_w_cd")
        cl0 = st.number_input("5. Lift Coeff (Cl) [-]", 0.05, 2.5, float(cfg.aircraft.cl0), 0.05, format="%.2f", key="ac_w_cl")

    with c2:
        st.markdown("**Environment & Wind**")
        sea_temp_c = st.slider("7. Sea-Level Air Temp [°C]", -30.0, 50.0, float(cfg.environment.sea_level_temp_c), 1.0, key="ac_w_temp")
        sea_press_pa = st.number_input("8. Sea-Level Pressure [Pa]", 80000.0, 110000.0, float(cfg.environment.sea_level_pressure_pa), 100.0, key="ac_w_press")
        wind_speed_mps = st.slider("9. Wind Speed [m/s]", 0.0, 35.0, float(cfg.environment.wind_speed_mps), 0.5, key="ac_w_wind_spd")
        wind_dir_deg = st.slider("10. Wind Direction (FROM) [deg]", 0.0, 355.0, float(cfg.environment.wind_direction_deg), 5.0, key="ac_w_wind_dir")
        turb_mps = st.slider("11. Turbulence Intensity [m/s]", 0.0, 6.0, float(cfg.environment.turbulence_intensity_mps), 0.1, key="ac_w_turb")
        gust_enabled = st.checkbox("Enable Discrete Gust Pulse", value=cfg.environment.gust_enabled, key="ac_w_gust")
        mag_strength_ut = st.slider("19. Magnetic Field Strength [µT]", 20.0, 75.0, float(cfg.environment.mag_field_strength_ut), 1.0, key="ac_w_mag_str")
        mag_grad_nt_m = st.slider("Magnetic Gradient [nT/m]", 0.0, 60.0, float(cfg.environment.mag_gradient_nt_per_m), 1.0, key="ac_w_mag_grad")

    with c3:
        st.markdown("**Initial Conditions (Apply on Reset)**")
        init_airspeed = st.number_input("12. Initial Airspeed [m/s]", 5.0, 200.0, float(cfg.initial.airspeed_mps), 1.0, key="ac_w_init_va")
        init_alt = st.number_input("14. Initial Altitude AMSL [m]", 10.0, 12000.0, float(cfg.initial.altitude_m), 50.0, key="ac_w_init_alt")
        init_hdg = st.slider("15. Initial Heading [deg]", 0.0, 359.0, float(cfg.initial.heading_deg), 1.0, key="ac_w_init_hdg")
        init_pitch = st.slider("16. Initial Pitch [deg]", -20.0, 20.0, float(cfg.initial.pitch_deg), 1.0, key="ac_w_init_pitch")
        init_roll = st.slider("17. Initial Roll [deg]", -30.0, 30.0, float(cfg.initial.roll_deg), 1.0, key="ac_w_init_roll")
        dt_s = st.select_slider("Integration Step dt [s]", options=[0.02, 0.05, 0.10], value=float(cfg.dt_s), key="ac_w_dt")
        st.caption(
            f"Live: 6. ρ=`{rec.get('air_density_kg_m3', 0.0):.4f}` kg/m³ · "
            f"13. GS=`{rec.get('ground_speed_mps', 0.0):.2f}` m/s · "
            f"18. |a|=`{rec.get('accel_mag_mps2', 0.0):.2f}` m/s²"
        )

    with c4:
        st.markdown("**20. Sensor Noise, GNSS & Seed**")
        synced_gnss = st.session_state.get("_ac_gnss_synced", cfg.navigation.gnss_enabled)
        if "ac_w_gnss" in st.session_state and st.session_state.ac_w_gnss != synced_gnss:
            cfg.navigation.gnss_enabled = bool(st.session_state.ac_w_gnss)
            st.session_state._ac_gnss_synced = bool(st.session_state.ac_w_gnss)
        else:
            st.session_state.ac_w_gnss = bool(cfg.navigation.gnss_enabled)
            st.session_state._ac_gnss_synced = bool(cfg.navigation.gnss_enabled)

        gnss_enabled = st.toggle("GNSS ON / OFF", key="ac_w_gnss")
        st.session_state._ac_gnss_synced = bool(gnss_enabled)

        mag_map_avail = st.checkbox("Surveyed Magnetic Map Available", value=cfg.navigation.magnetic_map_available, key="ac_w_mag_map")
        init_pos_known = st.checkbox("Initial Position Known", value=cfg.navigation.initial_position_known, key="ac_w_init_pos_known")
        airspeed_aiding = st.checkbox("EKF Airspeed Aiding", value=cfg.navigation.enable_airspeed_aiding, key="ac_w_va_aid")
        seed = int(st.number_input("Random Seed", 1, 99999, int(cfg.seed), 1, key="ac_w_seed"))
        accel_noise = st.slider("Accel Noise [m/s²]", 0.0, 0.5, float(cfg.sensors.accel_noise_std_mps2), 0.01, key="ac_w_acc_n")
        gyro_noise = st.slider("Gyro Noise [deg/s]", 0.0, 1.0, float(cfg.sensors.gyro_noise_std_deg_s), 0.02, key="ac_w_gyr_n")
        baro_noise = st.slider("Barometer Noise [Pa]", 0.0, 25.0, float(cfg.sensors.baro_noise_std_pa), 0.5, key="ac_w_baro_n")
        va_noise = st.slider("Airspeed Sensor Noise [m/s]", 0.0, 2.5, float(cfg.sensors.airspeed_noise_std_mps), 0.05, key="ac_w_va_n")
        nv_noise = st.slider("NV-Center Noise [nT]", 0.1, 20.0, float(cfg.sensors.nv_noise_std_nt), 0.1, key="ac_w_nv_n")
        nv_sens = st.slider("NV Sensitivity [nT/√Hz]", 0.1, 5.0, float(cfg.sensors.nv_sensitivity_nt_rthz), 0.1, key="ac_w_nv_sens")

    sim.update_live_settings(
        environment=EnvironmentConfig(
            sea_level_temp_c=float(sea_temp_c),
            sea_level_pressure_pa=float(sea_press_pa),
            wind_speed_mps=float(wind_speed_mps),
            wind_direction_deg=float(wind_dir_deg),
            turbulence_intensity_mps=float(turb_mps),
            gust_enabled=bool(gust_enabled),
            mag_field_strength_ut=float(mag_strength_ut),
            mag_gradient_nt_per_m=float(mag_grad_nt_m),
        ),
        sensors=SensorNoiseConfig(
            accel_noise_std_mps2=float(accel_noise),
            gyro_noise_std_deg_s=float(gyro_noise),
            baro_noise_std_pa=float(baro_noise),
            airspeed_noise_std_mps=float(va_noise),
            nv_noise_std_nt=float(nv_noise),
            nv_sensitivity_nt_rthz=float(nv_sens),
        ),
        navigation=NavigationSettings(
            gnss_enabled=bool(gnss_enabled),
            magnetic_map_available=bool(mag_map_avail),
            initial_position_known=bool(init_pos_known),
            enable_airspeed_aiding=bool(airspeed_aiding),
        ),
        aircraft=AircraftConfig(
            mass_kg=float(mass_kg),
            wing_area_m2=float(wing_area_m2),
            max_thrust_n=float(max_thrust_n),
            cd0=float(cd0),
            cl0=float(cl0),
            cl_alpha=cfg.aircraft.cl_alpha,
            induced_drag_k=cfg.aircraft.induced_drag_k,
            cy_beta=cfg.aircraft.cy_beta,
            ixx_kg_m2=cfg.aircraft.ixx_kg_m2,
            iyy_kg_m2=cfg.aircraft.iyy_kg_m2,
            izz_kg_m2=cfg.aircraft.izz_kg_m2,
        ),
    )
    # Preserve live origin coordinates while flying so selecting a new Origin City
    # does not teleport the active aircraft mid-flight; apply origin & initial conditions on Reset.
    sim.config.initial = InitialConditions(
        altitude_m=float(init_alt),
        airspeed_mps=float(init_airspeed),
        heading_deg=float(init_hdg),
        pitch_deg=float(init_pitch),
        roll_deg=float(init_roll),
        origin_city=cfg.initial.origin_city,
        origin_lat_deg=cfg.initial.origin_lat_deg,
        origin_lon_deg=cfg.initial.origin_lon_deg,
        destination_city=dest_city,
        destination_lat_deg=dest_obj.lat_deg,
        destination_lon_deg=dest_obj.lon_deg,
    )
    sim.config.dt_s = float(dt_s)
    sim.config.seed = int(seed)

    if origin_city != cfg.initial.origin_city:
        st.caption(f"Pending origin change: **{origin_city}** (click Reset below to relocate simulation origin).")

    b1, b2 = st.columns(2)
    with b1:
        if st.button("🧭 Point Heading to Destination & Reset", use_container_width=True, key="ac_point_dest_reset"):
            get_simulation_bridge().running = False
            sim.config.initial.origin_city = origin_city
            sim.config.initial.origin_lat_deg = orig_obj.lat_deg
            sim.config.initial.origin_lon_deg = orig_obj.lon_deg
            sim.config.initial.heading_deg = round(brg_deg, 1)
            sim.config.initial.altitude_m = max(float(init_alt), orig_elev + 500.0)
            sim.reset(sim.config, clear_stick=True)
            get_simulation_bridge().broadcast_payload()
            if "ac_w_init_hdg" in st.session_state:
                del st.session_state["ac_w_init_hdg"]
            if "ac_w_init_alt" in st.session_state:
                del st.session_state["ac_w_init_alt"]
            st.rerun()
    with b2:
        if st.button("🔄 Apply Initial Conditions & Reset Simulation", use_container_width=True, key="ac_apply_reset_left"):
            get_simulation_bridge().running = False
            sim.config.initial.origin_city = origin_city
            sim.config.initial.origin_lat_deg = orig_obj.lat_deg
            sim.config.initial.origin_lon_deg = orig_obj.lon_deg
            sim.reset(sim.config, clear_stick=True)
            get_simulation_bridge().broadcast_payload()
            st.rerun()


def _render_nv_lab_view(sim: AircraftPhysicsSimulator, bridge_port: int) -> None:
    """
    Render View 2: Interactive NV-Center Quantum Magnetometry Lab (Parts C, D, E).
    """
    lab: NVLabEngine = st.session_state.ac_nv_lab
    rec = sim.latest_record()

    st.markdown("### 💎 NV-CENTER QUANTUM MAGNETOMETRY LAB")
    st.caption(
        "**Spin-1 Hamiltonian:** `H/h = D·S_z² + E·(S_x² - S_y²) + γ_e · B·S` "
        "(aligned: `f± = D ± γ_e B∥`, `Δf = 2 γ_e B∥`, `D ≈ 2.87 GHz`, `γ_e ≈ 28.025 GHz/T`). "
        "*Simulated quantum-optical bench: models Lorentzian CW-ODMR spectra, photon-shot noise, and "
        "power broadening; not physical laser/diamond hardware.*"
    )

    col_ctrl, col_bench = st.columns([1.05, 2.35], gap="medium")
    with col_ctrl:
        st.markdown("#### 🧪 Experimental Controls")
        coupled = st.toggle(
            "Couple to Live Aircraft Flight B-Field",
            value=lab.cfg.coupled_to_flight,
            key="nv_w_coupled",
            help="When ON, the NV-diamond senses the live body-frame geomagnetic field from the flying aircraft.",
        )
        axis_mode = st.selectbox(
            "NV-Axis Orientation",
            ["Single <111> Axis", "All 4 <111> Axes"],
            index=0 if lab.cfg.axis_mode == "Single <111> Axis" else 1,
            key="nv_w_axis_mode",
        )
        b_strength = st.slider(
            "Applied Magnetic Field |B| [µT]",
            0.0, 400.0, float(lab.cfg.b_strength_ut), step=2.0,
            disabled=coupled, key="nv_w_b_mag",
        )
        b_az = st.slider(
            "Magnetic Field Azimuth [deg]",
            0.0, 355.0, float(lab.cfg.b_azimuth_deg), step=5.0,
            disabled=coupled or axis_mode == "Single <111> Axis", key="nv_w_b_az",
        )
        b_el = st.slider(
            "Magnetic Field Elevation [deg]",
            -85.0, 85.0, float(lab.cfg.b_elevation_deg), step=5.0,
            disabled=coupled or axis_mode == "Single <111> Axis", key="nv_w_b_el",
        )

        st.divider()
        auto_sweep = st.toggle("Auto-Sweep Microwave Frequency", value=lab.cfg.auto_sweep_mw, key="nv_w_autosweep")
        mw_freq = st.slider(
            "Microwave Frequency [GHz]",
            2.8400, 2.9000, float(lab.cfg.mw_freq_ghz), step=0.0005, format="%.4f",
            key="nv_w_mw_freq",
        )
        mw_power = st.slider("Microwave Power [dBm]", -15.0, 15.0, float(lab.cfg.mw_power_dbm), step=1.0, key="nv_w_mw_pwr")
        laser_pct = st.slider("532 nm Laser Excitation [%]", 10.0, 100.0, float(lab.cfg.laser_power_pct), step=5.0, key="nv_w_laser")
        contrast_pct = st.slider("Base ODMR Contrast [%]", 1.0, 15.0, float(lab.cfg.base_contrast_pct), step=0.5, key="nv_w_contrast")
        lw_mhz = st.slider("Base Linewidth FWHM [MHz]", 1.0, 10.0, float(lab.cfg.base_linewidth_mhz), step=0.25, key="nv_w_lw")
        noise_nt = st.slider("Magnetic Noise Floor [nT]", 1.0, 150.0, float(lab.cfg.noise_nt), step=1.0, key="nv_w_noise")
        dur_ms = st.slider("Measurement Duration [ms]", 5.0, 250.0, float(lab.cfg.duration_ms), step=5.0, key="nv_w_dur")

        lab.cfg.coupled_to_flight = bool(coupled)
        lab.cfg.axis_mode = str(axis_mode)
        lab.cfg.b_strength_ut = float(b_strength)
        lab.cfg.b_azimuth_deg = float(b_az)
        lab.cfg.b_elevation_deg = float(b_el)
        lab.cfg.auto_sweep_mw = bool(auto_sweep)
        if not auto_sweep:
            lab.cfg.mw_freq_ghz = float(mw_freq)
        lab.cfg.mw_power_dbm = float(mw_power)
        lab.cfg.laser_power_pct = float(laser_pct)
        lab.cfg.base_contrast_pct = float(contrast_pct)
        lab.cfg.base_linewidth_mhz = float(lw_mhz)
        lab.cfg.noise_nt = float(noise_nt)
        lab.cfg.duration_ms = float(dur_ms)

        bc1, bc2, bc3 = st.columns(3)
        with bc1:
            if st.button("▶ Measure", use_container_width=True, key="nv_btn_step"):
                flight_b = (
                    [rec.get("meas_nv_bx_ut", 0.0), rec.get("meas_nv_by_ut", 0.0), rec.get("meas_nv_bz_ut", 0.0)]
                    if coupled else None
                )
                lab.evaluate_step(dt_s=0.1, flight_b_body_ut=flight_b)
                st.rerun()
        with bc2:
            live_lab = st.toggle("Live", value=st.session_state.ac_nv_lab_live, key="ac_nv_lab_live")
        with bc3:
            if st.button("🔄 Clear", use_container_width=True, key="nv_btn_reset"):
                lab.reset()
                st.rerun()

    run_lab_every = 0.35 if st.session_state.ac_nv_lab_live else None

    @st.fragment(run_every=run_lab_every)
    def _nv_lab_live_panel() -> None:
        flight_b = (
            [rec.get("meas_nv_bx_ut", 0.0), rec.get("meas_nv_by_ut", 0.0), rec.get("meas_nv_bz_ut", 0.0)]
            if lab.cfg.coupled_to_flight else None
        )
        ev = lab.evaluate_step(dt_s=0.1 if st.session_state.ac_nv_lab_live else 0.0, flight_b_body_ut=flight_b)
        plots = build_nv_lab_plots(lab)

        with col_bench:
            components.html(build_nv_lab_3d_html(bridge_port, ev), height=430, scrolling=False)
            st.plotly_chart(plots["spectrum"], use_container_width=True, key="nv_plot_spec")

        # Live Research Data Table (Part E)
        st.markdown("#### 📊 Live Quantum Magnetometry Measurements")
        b_vec = ev["b_applied_vec_ut"]
        projs = ev["b_projections_ut"]
        splits = ev["zeeman_splittings_mhz"]
        lab_rows = [
            ("Applied Magnetic Field (Bx, By, Bz)", f"{b_vec[0]:.2f}, {b_vec[1]:.2f}, {b_vec[2]:.2f} (|B|={ev['b_applied_mag_ut']:.2f})", "µT"),
            ("NV-Axis <111> Projections (u1..u4)", ", ".join(f"{p:+.2f}" for p in projs), "µT"),
            ("Zero-Field Splitting D(T)", f"{ev['zfs_ghz']:.6f}", "GHz"),
            ("Resonance Frequencies (f-, f+)", f"{ev['f_minus_ghz']:.5f}, {ev['f_plus_ghz']:.5f}", "GHz"),
            ("Zeeman Splitting Δf (4 axes)", ", ".join(f"{s:.2f}" for s in splits), "MHz"),
            ("Effective ODMR Contrast / Linewidth", f"{ev['eff_contrast_pct']:.2f}% / {ev['eff_linewidth_mhz']:.2f} MHz", "%, MHz"),
            ("Fluorescence Intensity @ MW Freq", f"{ev['fluor_at_mw']:.4f} (at {ev['mw_freq_ghz']:.4f} GHz)", "a.u."),
            ("ODMR Estimated Magnetic Field |B̂|", f"{ev['b_est_ut']:.2f} (err: {ev['meas_err_ut']*1000:.1f} nT)", "µT"),
            ("Measurement Uncertainty (1σ)", f"{ev['uncertainty_nt']:.2f}", "nT"),
        ]
        st.dataframe(pd.DataFrame(lab_rows, columns=["NV-Center Metric", "Live Value", "Unit"]), hide_index=True, use_container_width=True)

        p1, p2 = st.columns(2)
        with p1:
            st.plotly_chart(plots["zeeman"], use_container_width=True, key="nv_plot_zeeman")
            st.plotly_chart(plots["magnetic"], use_container_width=True, key="nv_plot_mag")
        with p2:
            st.plotly_chart(plots["fluorescence"], use_container_width=True, key="nv_plot_fluor")
            st.plotly_chart(plots["error"], use_container_width=True, key="nv_plot_err")

    _nv_lab_live_panel()


def render_aircraft_simulation_page() -> None:
    """Render the Split-Screen South India Flight Simulator, Live NV-Center ODMR Lab & Research UI."""
    _init_sim_session_state()
    bridge = get_simulation_bridge()
    bridge_port = bridge.ensure_started()
    sim: AircraftPhysicsSimulator = st.session_state.ac_sim

    h1, h2, h3, h4, h5 = st.columns([0.75, 2.2, 4.1, 1.35, 0.95], gap="small")
    with h1:
        if st.button("← Back", use_container_width=True, key="ac_back_btn"):
            bridge.running = False
            st.session_state.active_page = "main"
            st.rerun()
    with h2:
        st.markdown("#### 🇮🇳 South India Flight & NV Lab")
    with h3:
        view_mode = st.radio(
            "View Mode",
            [
                "SPLIT VIEW (FLIGHT + NV LAB)",
                "EXPAND FLIGHT",
                "EXPAND NV-CENTER LAB",
                "RESEARCH & TELEMETRY",
            ],
            horizontal=True,
            label_visibility="collapsed",
            key="ac_view_mode",
        )
    with h4:
        preset = st.selectbox(
            "Preset",
            ["Tactical UAV (25 kg)", "Light Aircraft (1200 kg)"],
            index=0 if st.session_state.ac_preset == "Tactical UAV (25 kg)" else 1,
            label_visibility="collapsed",
            key="ac_preset_select",
        )
        if preset != st.session_state.ac_preset:
            st.session_state.ac_preset = preset
            _apply_preset(preset)
            st.rerun()
    with h5:
        try:
            csv_bytes = sim.export_csv_bytes()
        except Exception:
            csv_bytes = b""
        st.download_button(
            "⬇ Export CSV",
            data=csv_bytes,
            file_name="south_india_flight_simulation.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=(len(csv_bytes) == 0),
            key="ac_export_csv",
        )

    if getattr(sim, "last_error", None):
        st.error(f"Simulation Solver Notice: {sim.last_error}")

    if view_mode == "SPLIT VIEW (FLIGHT + NV LAB)":
        col_flight, col_nv = st.columns([1.62, 1.0], gap="small")
        with col_flight:
            components.html(
                build_flight_simulator_html(bridge_port),
                height=710,
                scrolling=False,
            )
        with col_nv:
            components.html(
                build_nv_lab_live_panel_html(bridge_port),
                height=710,
                scrolling=False,
            )

        with st.expander("⚙️ South India Route, Aircraft (20 Parameters), Environment & Sensor Configuration", expanded=False):
            _render_parameters_panel(sim)

        with st.expander("📊 Research Panel: Equations, 20-Param Telemetry, IMU, NV-Mag, INS/EKF & Time-Series Graphs", expanded=False):
            c_sync, c_stat = st.columns([1.2, 3.8])
            with c_sync:
                if st.button("🔄 Sync Latest Readings", key="ac_sync_split_tabs", use_container_width=True):
                    st.rerun()
            with c_stat:
                st.caption(
                    f"Active telemetry: t = {sim.time_s:.2f} s · {len(sim.history)} samples "
                    f"({'STREAMING LIVE' if bridge.running else 'PAUSED — history retained'})"
                )

            @st.fragment(run_every=1.5)
            def _split_sci_fragment() -> None:
                _render_scientific_tabs(sim, key_prefix="split_sci")

            _split_sci_fragment()

    elif view_mode == "EXPAND FLIGHT":
        components.html(
            build_flight_simulator_html(bridge_port),
            height=720,
            scrolling=False,
        )

        with st.expander("⚙️ South India Route, Aircraft (20 Parameters), Environment & Sensor Configuration", expanded=False):
            _render_parameters_panel(sim)

        with st.expander("📊 Research Panel: Equations, 20-Param Telemetry, IMU, NV-Mag, INS/EKF & Time-Series Graphs", expanded=False):
            c_sync_f, c_stat_f = st.columns([1.2, 3.8])
            with c_sync_f:
                if st.button("🔄 Sync Latest Readings", key="ac_sync_flight_tabs", use_container_width=True):
                    st.rerun()
            with c_stat_f:
                st.caption(
                    f"Active telemetry: t = {sim.time_s:.2f} s · {len(sim.history)} samples "
                    f"({'STREAMING LIVE' if bridge.running else 'PAUSED — history retained'})"
                )

            @st.fragment(run_every=1.5)
            def _flight_sci_fragment() -> None:
                _render_scientific_tabs(sim, key_prefix="flight_sci")

            _flight_sci_fragment()

    elif view_mode == "EXPAND NV-CENTER LAB":
        _render_nv_lab_view(sim, bridge_port)

    else:
        r1, r2, r3, r4, r5 = st.columns([1.1, 1.1, 1.1, 1.4, 2.5])
        with r1:
            if st.button("⏭ Step (+1s)", use_container_width=True, key="ac_btn_step"):
                n_1s = max(1, int(round(1.0 / max(sim.config.dt_s, 1e-3))))
                sim.step(n_1s)
                bridge._sync_nv_lab(dt_s=1.0)
                st.rerun()
        with r2:
            if st.button("🔄 Reset", use_container_width=True, key="ac_btn_reset"):
                bridge.running = False
                sim.reset(sim.config, clear_stick=True)
                bridge.nv_lab.reset()
                bridge._sync_nv_lab(dt_s=0.0)
                bridge.broadcast_payload()
                st.rerun()
        with r3:
            if st.button("📡 Refresh Data", use_container_width=True, key="ac_btn_refresh"):
                st.rerun()
        with r4:
            live_sync = st.toggle("Live Auto-Sync", value=st.session_state.ac_research_live, key="ac_research_live")
        with r5:
            st.caption(
                "South India Research View — live RK4 physics equations, 20-parameter Truth/Sensor/Estimated "
                "telemetry, NV-center quantum magnetometry, INS vs EKF navigation, and CSV export."
            )

        with st.expander("⚙️ South India Route, Aircraft (20 Parameters), Environment & Sensor Configuration", expanded=False):
            _render_parameters_panel(sim)

        run_every = 0.75 if live_sync else None

        @st.fragment(run_every=run_every)
        def _research_telemetry_fragment() -> None:
            _render_scientific_tabs(sim, key_prefix="res_sci")

        _research_telemetry_fragment()
