"""
Interactive Engineering Dashboard for:
NV-Center Quantum Magnetometry for GNSS-Denied Underwater and Airspace Navigation.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from config import (
    ConventionalMagConfig,
    DEG_TO_RAD,
    IMUConfig,
    MagneticFieldConfig,
    NVCenterConfig,
    RAD_TO_DEG,
    SimulationConfig,
    SupportingSensorsConfig,
    TESLA_TO_NT,
    TESLA_TO_UT,
    UT_TO_TESLA,
    VehicleMotionConfig,
)
from aircraft_sim.ui import render_aircraft_simulation_page

_LEGACY_IMPORT_ERROR: str | None = None
try:
    from evaluation.performance import evaluate_all_configurations, export_results_to_csv
    from magnetic_field.igrf_model import igrf_is_available
    from navigation.sensor_fusion import (
        CONFIG_IMU_CONV_MAG,
        CONFIG_IMU_NV_MAG,
        CONFIG_IMU_NV_UKF,
        CONFIG_IMU_ONLY,
        CONFIG_IMU_SUPPORTING,
        run_all_configurations,
    )
    from nv_center.nv_physics import NV_AXES_111, effective_zero_field_splitting, nv_energy_level_diagram_data
    from nv_center.odmr import (
        estimate_field_from_odmr_spectrum,
        sensitivity_vs_bandwidth_curve,
        simulate_odmr_spectrum,
    )
    from nv_center.zeeman_splitting import zeeman_sweep_curve
    from visualization.magnetic_map import (
        plot_magnetic_field_2d,
        plot_magnetic_field_3d,
        plot_trajectory_magnetic_profile,
    )
    from visualization.plots import (
        plot_error_vs_time,
        plot_nv_energy_level_diagram,
        plot_odmr_spectrum,
        plot_performance_comparison_bars,
        plot_sensitivity_noise,
        plot_sensor_noise_comparison,
        plot_zeeman_splitting_curve,
        save_navigation_report_pngs,
    )
    from visualization.trajectory import plot_trajectory_2d, plot_trajectory_3d
    _LEGACY_MODULES_AVAILABLE = True
except ModuleNotFoundError as exc:
    _LEGACY_MODULES_AVAILABLE = False
    _LEGACY_IMPORT_ERROR = str(exc)
    CONFIG_IMU_ONLY = "IMU Only (Baseline)"
    CONFIG_IMU_SUPPORTING = "IMU + Supporting Sensors"
    CONFIG_IMU_CONV_MAG = "IMU + Conventional Magnetometer"
    CONFIG_IMU_NV_MAG = "IMU + NV-Center Magnetometer (Proposed)"
    CONFIG_IMU_NV_UKF = "IMU + NV-Center Magnetometer (UKF)"
    igrf_is_available = lambda: False  # noqa: E731


RESULTS_DIR = Path(__file__).resolve().parent / "results"

st.set_page_config(
    page_title="NV-Center Quantum Navigation Simulator",
    page_icon="🧭",
    layout="wide",
)


def _init_session_state() -> None:
    if "active_page" not in st.session_state:
        st.session_state.active_page = "main"
    if "sim_status" not in st.session_state:
        st.session_state.sim_status = "Idle"
    if "sim_output" not in st.session_state:
        st.session_state.sim_output = None


def _build_sidebar_config() -> tuple[SimulationConfig, bool, list[str]]:
    st.sidebar.header("Simulation Controls")

    c1, c2 = st.sidebar.columns(2)
    start_clicked = c1.button("▶ Start Simulation", type="primary", use_container_width=True)
    stop_clicked = c2.button("⏹ Stop / Reset", use_container_width=True)

    if stop_clicked:
        st.session_state.sim_status = "Stopped"
        st.session_state.sim_output = None

    st.sidebar.markdown(f"**Status:** `{st.session_state.sim_status}`")
    st.sidebar.divider()

    # 1. Vehicle & Environment
    st.sidebar.subheader("1. Vehicle & Environment")
    env = st.sidebar.selectbox("Environment", ["underwater", "airspace"], index=0)
    if env == "underwater":
        vehicle_type = st.sidebar.selectbox("Vehicle Type", ["AUV", "ROV"], index=0)
        default_speed = 3.5 if vehicle_type == "AUV" else 1.8
        default_z = 50.0
        z_label = "Nominal Depth [m]"
    else:
        vehicle_type = "UAV"
        st.sidebar.text_input("Vehicle Type", value="UAV", disabled=True)
        default_speed = 10.0
        default_z = 90.0
        z_label = "Nominal Altitude [m]"

    pattern = st.sidebar.selectbox(
        "Trajectory Pattern", ["curved_3d", "lawnmower", "turning", "straight"], index=0
    )
    duration_s = st.sidebar.slider("Simulation Duration [s]", 30, 300, 120, step=15)
    speed_mps = st.sidebar.slider("Cruise Speed [m/s]", 1.0, 20.0, float(default_speed), step=0.5)
    z0_m = st.sidebar.slider(z_label, 10.0, 300.0, float(default_z), step=5.0)
    seed = int(st.sidebar.number_input("Random Seed", min_value=1, max_value=9999, value=42))

    # 2. NV-Center Quantum Sensor
    st.sidebar.subheader("2. NV-Center Magnetometer")
    nv_noise_nt = st.sidebar.slider("NV White Noise [nT]", 0.2, 10.0, 1.5, step=0.1)
    nv_linewidth_mhz = st.sidebar.slider("ODMR Linewidth FWHM [MHz]", 1.0, 10.0, 3.5, step=0.5)
    nv_contrast_pct = st.sidebar.slider("ODMR Contrast [%]", 1.0, 15.0, 5.0, step=0.5)
    nv_temp_k = st.sidebar.slider("Diamond Temp [K]", 270.0, 340.0, 298.15, step=1.0)

    # 3. Earth Magnetic Field
    st.sidebar.subheader("3. Geomagnetic Field")
    use_igrf = st.sidebar.checkbox("Use IGRF Model (if available)", value=igrf_is_available())
    lat_deg = st.sidebar.slider("Origin Latitude [deg]", -80.0, 80.0, 15.0, step=1.0)
    lon_deg = st.sidebar.slider("Origin Longitude [deg]", -180.0, 180.0, 73.5, step=1.0)
    grad_nt_m = st.sidebar.slider("Spatial Gradient [nT/m]", 0.0, 50.0, 15.0, step=1.0)
    enable_anomalies = st.sidebar.checkbox("Enable Crustal Anomalies", value=True)
    enable_disturbances = st.sidebar.checkbox("Enable Unmapped Disturbances", value=True)

    # 4. IMU & Supporting Sensors
    st.sidebar.subheader("4. IMU & Supporting Sensors")
    gyro_bias_deg_s = st.sidebar.slider("Gyro Turn-On Bias [deg/s]", 0.0, 0.5, 0.15, step=0.01)
    gyro_noise = st.sidebar.slider("Gyro Noise [deg/s/rtHz]", 0.01, 0.25, 0.07, step=0.01)
    accel_bias = st.sidebar.slider("Accel Turn-On Bias [m/s^2]", 0.0, 0.15, 0.04, step=0.01)
    conv_noise_nt = st.sidebar.slider("Conventional Mag Noise [nT]", 10.0, 150.0, 45.0, step=5.0)
    enable_dropout = st.sidebar.checkbox("Simulate Supporting Sensor Dropout", value=False)
    apply_imu_cal = st.sidebar.checkbox("Apply Pre-Run Static IMU Calibration", value=False)

    # 5. Sensor Fusion Options
    st.sidebar.subheader("5. Sensor Fusion Options")
    include_ukf = st.sidebar.checkbox("Include UKF Comparison (NV-Center)", value=False)
    available_cfgs = [
        CONFIG_IMU_ONLY,
        CONFIG_IMU_SUPPORTING,
        CONFIG_IMU_CONV_MAG,
        CONFIG_IMU_NV_MAG,
    ]
    if include_ukf:
        available_cfgs.append(CONFIG_IMU_NV_UKF)
    selected_cfgs = st.sidebar.multiselect(
        "Configurations to Display", available_cfgs, default=available_cfgs
    )

    cfg = SimulationConfig(
        seed=seed,
        nv_center=NVCenterConfig(
            temperature_k=nv_temp_k,
            linewidth_fwhm_hz=nv_linewidth_mhz * 1e6,
            odmr_contrast=nv_contrast_pct / 100.0,
            white_noise_tesla=nv_noise_nt * 1e-9,
        ),
        conv_mag=ConventionalMagConfig(
            white_noise_tesla=conv_noise_nt * 1e-9,
        ),
        magnetic_field=MagneticFieldConfig(
            use_igrf=use_igrf,
            origin_lat_deg=lat_deg,
            origin_lon_deg=lon_deg,
            spatial_gradient_t_per_m=(grad_nt_m * 1e-9, -0.8 * grad_nt_m * 1e-9, 0.5 * grad_nt_m * 1e-9),
            enable_anomalies=enable_anomalies,
            enable_disturbances=enable_disturbances,
        ),
        imu=IMUConfig(
            accel_bias_init=(accel_bias, -0.75 * accel_bias, 0.6 * accel_bias),
            gyro_noise_density=gyro_noise * DEG_TO_RAD,
            gyro_bias_init=(
                gyro_bias_deg_s * DEG_TO_RAD,
                -0.8 * gyro_bias_deg_s * DEG_TO_RAD,
                1.1 * gyro_bias_deg_s * DEG_TO_RAD,
            ),
        ),
        supporting=SupportingSensorsConfig(enable_dropout=enable_dropout),
        vehicle=VehicleMotionConfig(
            environment=env,
            vehicle_type=vehicle_type,
            trajectory_pattern=pattern,
            duration_s=float(duration_s),
            dt_s=0.02,
            speed_mps=float(speed_mps),
            initial_depth_or_alt_m=float(z0_m),
        ),
        use_ukf=include_ukf,
    )

    if start_clicked or (st.session_state.sim_output is None and st.session_state.sim_status == "Idle"):
        if _LEGACY_MODULES_AVAILABLE:
            st.session_state.sim_status = "Running..."
            with st.spinner("Running coupled quantum-inertial navigation simulation..."):
                suite, results = run_all_configurations(cfg, apply_imu_calibration=apply_imu_cal)
                summary_df, series_map = evaluate_all_configurations(suite.trajectory, results)
                st.session_state.sim_output = {
                    "cfg": cfg,
                    "suite": suite,
                    "results": results,
                    "summary_df": summary_df,
                    "series_map": series_map,
                }
                st.session_state.sim_status = "Completed"
        else:
            st.session_state.sim_status = "Legacy modules not present"

    return cfg, include_ukf, selected_cfgs


def main() -> None:
    _init_session_state()
    if st.session_state.active_page == "aircraft_simulation":
        render_aircraft_simulation_page()
        return

    cfg, _, selected_cfgs = _build_sidebar_config()

    hdr_left, hdr_right = st.columns([5, 1.3])
    with hdr_left:
        st.title("NV-Center Quantum Magnetometry for GNSS-Denied Navigation")
        st.caption(
            "Integrated Underwater & Airspace Simulation | Simulation-Based Research Tool "
            "(All outputs are mathematically simulated; not hardware measurements)"
        )
    with hdr_right:
        st.write("")
        if st.button("Run Simulation", type="primary", use_container_width=True, key="open_aircraft_sim_btn"):
            st.session_state.active_page = "aircraft_simulation"
            st.rerun()

    tabs = st.tabs([
        "1. Project Overview",
        "2. NV-Center & ODMR",
        "3. Magnetic Field Maps",
        "4. IMU & Sensors",
        "5. Vehicle Trajectories",
        "6. Fusion & Performance",
        "7. Results & Export",
    ])

    sim_out = st.session_state.sim_output

    # ------------------------------------------------------------------
    # TAB 1: Project Overview
    # ------------------------------------------------------------------
    with tabs[0]:
        st.subheader("System Objective & Integrated Data Flow")
        st.markdown("""
        This application investigates whether **diamond Nitrogen-Vacancy (NV⁻) vector magnetometry**
        integrated with **IMU and supporting sensors (DVL / Depth / Barometer / LiDAR-Sonar)** reduces
        accumulated inertial drift in **GNSS-denied underwater and airspace** environments.

        **Integrated Architecture Pipeline:**
        1. **Vehicle Motion (`environments/`)**: Generates 6-DOF ground-truth position, velocity, attitude, and consistent body IMU kinematics in the **NED (North-East-Down)** frame.
        2. **Geomagnetic Environment (`magnetic_field/`)**: Evaluates Earth's field (`IGRF` via `ppigrf` or `SYNTHETIC` dipole fallback) + spatial gradients + surveyed anomalies + unmapped disturbances.
        3. **NV-Center Quantum Physics (`nv_center/`)**: Solves the 3x3 Spin-1 ground-state Hamiltonian across the 4 tetrahedral `⟨111⟩` diamond axes, models ODMR spectra & photon shot noise, and reconstructs 3D body-frame magnetic vectors.
        4. **Sensor Fusion (`navigation/`)**: Compares 4 configurations:
           - `IMU Only (Baseline)`
           - `IMU + Supporting Sensors`
           - `IMU + Conventional Magnetometer`
           - `IMU + NV-Center Magnetometer (Proposed)` (plus optional `UKF`).
        """)
        if sim_out is not None:
            suite = sim_out["suite"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Environment", f"{suite.trajectory.environment.title()} ({suite.trajectory.vehicle_type})")
            c2.metric("Path Length", f"{suite.trajectory.total_distance_m:.1f} m")
            c3.metric("Magnetic Source", suite.mag_model.data_source)
            c4.metric("NV Noise Floor (50 Hz)", f"{suite.nv_noise_std_tesla * TESLA_TO_NT:.2f} nT")

    # ------------------------------------------------------------------
    # TAB 2: NV-Center Physics & ODMR
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Module 1: NV-Center Spin-1 Physics & ODMR Simulation")
        if not _LEGACY_MODULES_AVAILABLE:
            st.info(
                f"Existing workspace module not found ({_LEGACY_IMPORT_ERROR}). "
                "Use **Run Simulation** at the top-right to open the real-time Aircraft Physics & NV-Center Simulation."
            )
        else:
            col_a, col_b = st.columns([1, 2])
            with col_a:
                b_demo_ut = st.slider("Test External Axial Field [uT]", 0.0, 500.0, 50.0, step=5.0)
                single_axis_odmr = st.checkbox("Single-Axis Clean Dip Mode (for peak fitting)", value=True)
                d_eff = effective_zero_field_splitting(cfg.nv_center.temperature_k)
                st.metric("Effective ZFS D(T)", f"{d_eff / 1e9:.6f} GHz")

                diag = nv_energy_level_diagram_data(
                    b_axial_tesla=b_demo_ut * UT_TO_TESLA,
                    d_hz=d_eff,
                    e_strain_hz=cfg.nv_center.strain_splitting_hz,
                )
                b_vec_demo = (
                    b_demo_ut * UT_TO_TESLA * NV_AXES_111[0]
                    if single_axis_odmr
                    else np.array([0.6, 0.5, 0.62]) * b_demo_ut * UT_TO_TESLA + np.asarray(cfg.nv_center.bias_field_tesla)
                )
                odmr = simulate_odmr_spectrum(
                    b_sensor_tesla=b_vec_demo,
                    d_hz=d_eff,
                    e_strain_hz=cfg.nv_center.strain_splitting_hz,
                    linewidth_fwhm_hz=cfg.nv_center.linewidth_fwhm_hz,
                    contrast=cfg.nv_center.odmr_contrast,
                    photon_rate_hz=cfg.nv_center.photon_rate_hz,
                    single_axis=single_axis_odmr,
                    rng=np.random.default_rng(cfg.seed),
                )
                if single_axis_odmr:
                    est_odmr = estimate_field_from_odmr_spectrum(
                        odmr["freq_hz"], odmr["fluorescence_noisy"],
                        d_hz=d_eff, e_strain_hz=cfg.nv_center.strain_splitting_hz,
                    )
                    st.metric(
                        "Estimated |B_parallel| from ODMR",
                        f"{est_odmr['b_parallel_est_tesla'] * TESLA_TO_UT:.2f} uT",
                        delta=f"{(est_odmr['b_parallel_est_tesla'] * TESLA_TO_UT - b_demo_ut):.2f} uT err",
                    )
                st.metric("Shot-Noise Sensitivity", f"{odmr['eta_shot_t_per_rthz'] * TESLA_TO_NT:.4f} nT/rtHz")

            with col_b:
                st.plotly_chart(plot_odmr_spectrum(odmr), use_container_width=True)

            c_left, c_right = st.columns(2)
            with c_left:
                st.plotly_chart(plot_nv_energy_level_diagram(diag), use_container_width=True)
            with c_right:
                zeeman = zeeman_sweep_curve(d_hz=d_eff, e_strain_hz=cfg.nv_center.strain_splitting_hz)
                st.plotly_chart(plot_zeeman_splitting_curve(zeeman), use_container_width=True)

            sens_curve = sensitivity_vs_bandwidth_curve(
                cfg.nv_center.linewidth_fwhm_hz,
                cfg.nv_center.odmr_contrast,
                cfg.nv_center.photon_rate_hz,
            )
            st.plotly_chart(plot_sensitivity_noise(sens_curve), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: Magnetic Field Maps
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Module 2: Earth's Magnetic Field, Anomalies & Disturbances")
        if sim_out is None:
            st.info("Press **Start Simulation** in the sidebar to generate magnetic maps.")
        else:
            suite = sim_out["suite"]
            traj = suite.trajectory
            st.info(
                f"Active Geomagnetic Model Source: **{suite.mag_model.data_source}** "
                f"(Origin: {cfg.magnetic_field.origin_lat_deg:.2f} deg, "
                f"{cfg.magnetic_field.origin_lon_deg:.2f} deg | "
                f"Background |B| = {np.linalg.norm(suite.mag_model.origin_background_ned) * TESLA_TO_UT:.2f} uT)"
            )
            n_min, n_max = float(np.min(traj.pos_ned_m[:, 0]) - 60), float(np.max(traj.pos_ned_m[:, 0]) + 60)
            e_min, e_max = float(np.min(traj.pos_ned_m[:, 1]) - 60), float(np.max(traj.pos_ned_m[:, 1]) + 60)
            d_mid = float(np.mean(traj.pos_ned_m[:, 2]))

            map_2d = suite.mag_model.generate_2d_map((n_min, n_max), (e_min, e_max), fixed_down_m=d_mid, grid_n=30)
            map_3d = suite.mag_model.generate_3d_map(
                (n_min, n_max), (e_min, e_max),
                (float(np.min(traj.pos_ned_m[:, 2]) - 15), float(np.max(traj.pos_ned_m[:, 2]) + 15)),
                grid_n=7,
            )
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(plot_magnetic_field_2d(map_2d, traj), use_container_width=True)
            with col2:
                st.plotly_chart(plot_magnetic_field_3d(map_3d, traj), use_container_width=True)
            st.plotly_chart(plot_trajectory_magnetic_profile(suite), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: IMU & Sensor Simulation
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Module 3: IMU, Magnetometers & Supporting Sensor Diagnostics")
        if sim_out is None:
            st.info("Press **Start Simulation** to inspect sensor noise streams.")
        else:
            suite = sim_out["suite"]
            st.plotly_chart(plot_sensor_noise_comparison(suite), use_container_width=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("NV-Center Effective Noise", f"{suite.nv_noise_std_tesla * TESLA_TO_NT:.2f} nT")
            c2.metric("Conventional Mag Noise", f"{suite.conv_noise_std_tesla * TESLA_TO_NT:.1f} nT")
            c3.metric("Supporting Dropout Active", "Yes" if cfg.supporting.enable_dropout else "No")

    # ------------------------------------------------------------------
    # TAB 5: Vehicle Trajectories
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Module 4 & 5: Ground-Truth vs. Estimated Vehicle Trajectories")
        if sim_out is None:
            st.info("Press **Start Simulation** to view trajectories.")
        else:
            suite = sim_out["suite"]
            filtered_results = {k: v for k, v in sim_out["results"].items() if k in selected_cfgs}
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.plotly_chart(plot_trajectory_2d(suite.trajectory, filtered_results), use_container_width=True)
            with col_t2:
                st.plotly_chart(plot_trajectory_3d(suite.trajectory, filtered_results), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 6: Sensor Fusion & Performance Comparison
    # ------------------------------------------------------------------
    with tabs[5]:
        st.subheader("Module 6: Quantitative Navigation Performance Evaluation")
        if sim_out is None:
            st.info("Press **Start Simulation** to evaluate navigation performance.")
        else:
            suite = sim_out["suite"]
            filtered_results = {k: v for k, v in sim_out["results"].items() if k in selected_cfgs}
            summary_df = sim_out["summary_df"]
            filtered_df = summary_df[summary_df["Configuration"].isin(selected_cfgs)]

            st.dataframe(
                filtered_df.style.format({
                    col: "{:.3f}"
                    for col in filtered_df.select_dtypes(include="number").columns
                    if col not in ("Mag Accepted", "Mag Rejected")
                }),
                use_container_width=True,
            )
            st.plotly_chart(plot_performance_comparison_bars(filtered_df), use_container_width=True)
            st.plotly_chart(
                plot_error_vs_time(
                    suite.trajectory, filtered_results,
                    "pos_err_3d_m", "3D Position Error vs. Time", "Position Error [m]",
                ),
                use_container_width=True,
            )
            c_e1, c_e2 = st.columns(2)
            with c_e1:
                st.plotly_chart(
                    plot_error_vs_time(
                        suite.trajectory, filtered_results,
                        "vel_err_3d_mps", "3D Velocity Error vs. Time", "Velocity Error [m/s]",
                    ),
                    use_container_width=True,
                )
            with c_e2:
                st.plotly_chart(
                    plot_error_vs_time(
                        suite.trajectory, filtered_results,
                        "abs_heading_err_deg", "Absolute Heading Error vs. Time", "|Heading Error| [deg]",
                    ),
                    use_container_width=True,
                )

    # ------------------------------------------------------------------
    # TAB 7: Results & Data Export
    # ------------------------------------------------------------------
    with tabs[6]:
        st.subheader("Export Simulation Results (CSV & PNG)")
        if sim_out is None:
            st.info("Run a simulation first to export results.")
        else:
            summary_df = sim_out["summary_df"]
            suite = sim_out["suite"]
            results = sim_out["results"]

            st.download_button(
                "⬇ Download Comparison Summary (CSV)",
                data=summary_df.to_csv(index=False).encode("utf-8"),
                file_name="navigation_comparison_summary.csv",
                mime="text/csv",
            )

            if st.button("💾 Save All CSVs & PNG Graphs to results/"):
                csv_paths = export_results_to_csv(suite.trajectory, results, summary_df, RESULTS_DIR)
                d_eff = effective_zero_field_splitting(cfg.nv_center.temperature_k)
                odmr_save = simulate_odmr_spectrum(
                    b_sensor_tesla=np.array([0.0, 0.0, 50e-6]),
                    d_hz=d_eff,
                    e_strain_hz=cfg.nv_center.strain_splitting_hz,
                    linewidth_fwhm_hz=cfg.nv_center.linewidth_fwhm_hz,
                    contrast=cfg.nv_center.odmr_contrast,
                    photon_rate_hz=cfg.nv_center.photon_rate_hz,
                    single_axis=True,
                    rng=np.random.default_rng(cfg.seed),
                )
                png_paths = save_navigation_report_pngs(
                    suite.trajectory, results, summary_df, odmr_save, RESULTS_DIR
                )
                st.success(f"Saved {len(csv_paths)} CSV files and {len(png_paths)} PNG charts to `{RESULTS_DIR}`.")
                for p in list(csv_paths.values()) + png_paths:
                    st.write(f"- `{p.name}`")


if __name__ == "__main__":
    main()
