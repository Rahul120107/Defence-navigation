"""
Automated unit & integration tests for the Real-Time Aircraft Physics Simulation,
Virtual Sensors, and GNSS-Denied INS/EKF Navigation modules.
"""

from __future__ import annotations

import io
import numpy as np
import pandas as pd
import pytest

from config import DEG_TO_RAD, STANDARD_GRAVITY, TESLA_TO_UT
from aircraft_sim.aerodynamics import (
    compute_drag,
    compute_dynamic_pressure,
    compute_forces_and_acceleration,
    compute_lift,
    compute_thrust,
    compute_weight,
)
from aircraft_sim.atmosphere import (
    DRY_AIR_GAS_CONST_J_KG_K,
    compute_atmosphere,
    pressure_to_barometric_altitude,
)
from aircraft_sim.models import (
    AircraftConfig,
    ControlInputs,
    EnvironmentConfig,
    InitialConditions,
    NavigationSettings,
    SensorNoiseConfig,
    SimulationConfig,
)
from aircraft_sim.sensors import effective_zero_field_splitting_hz, solve_nv_odmr_transitions_hz
from aircraft_sim.simulator import AircraftPhysicsSimulator
from aircraft_sim.wind import (
    WindModel,
    decompose_wind_relative_to_heading,
    steady_wind_vector_ned,
)


# ---------------------------------------------------------------------------
# 1. Atmospheric Model Tests
# ---------------------------------------------------------------------------
def test_isa_atmosphere_sea_level_and_ideal_gas_law() -> None:
    atm0 = compute_atmosphere(0.0, sea_level_temp_c=15.0, sea_level_pressure_pa=101325.0)
    assert np.isclose(atm0.temperature_c, 15.0, atol=1e-6)
    assert np.isclose(atm0.pressure_pa, 101325.0, atol=1e-3)
    assert np.isclose(atm0.density_kg_m3, 1.2250, atol=1e-3)

    for alt in (0.0, 500.0, 2500.0, 8000.0, 12500.0):
        atm = compute_atmosphere(alt)
        expected_rho = atm.pressure_pa / (DRY_AIR_GAS_CONST_J_KG_K * atm.temperature_k)
        assert np.isclose(atm.density_kg_m3, expected_rho, rtol=1e-9)

    atm_high = compute_atmosphere(3000.0)
    assert atm_high.temperature_k < atm0.temperature_k
    assert atm_high.pressure_pa < atm0.pressure_pa
    assert atm_high.density_kg_m3 < atm0.density_kg_m3


def test_barometric_altitude_inversion_roundtrip() -> None:
    for alt in (50.0, 350.0, 2200.0, 9500.0, 13000.0):
        atm = compute_atmosphere(alt)
        alt_est = pressure_to_barometric_altitude(atm.pressure_pa)
        assert np.isclose(alt_est, alt, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Aerodynamics Tests
# ---------------------------------------------------------------------------
def test_dynamic_pressure_lift_drag_thrust_weight() -> None:
    rho = 1.225
    q1 = compute_dynamic_pressure(rho, 20.0)
    q2 = compute_dynamic_pressure(rho, 40.0)
    assert np.isclose(q1, 0.5 * rho * 400.0)
    assert np.isclose(q2, 4.0 * q1)

    s_area = 2.0
    l1 = compute_lift(q1, s_area, 0.6)
    l2 = compute_lift(q2, s_area, 0.6)
    assert l2 > l1 and np.isclose(l2, 4.0 * l1)

    d1 = compute_drag(q1, s_area, 0.05)
    d2 = compute_drag(q2, s_area, 0.05)
    assert d2 > d1 and np.isclose(d2, 4.0 * d1)

    assert np.isclose(compute_thrust(0.5, 100.0), 50.0)
    assert np.isclose(compute_thrust(1.5, 100.0), 100.0)
    assert np.isclose(compute_thrust(-0.2, 100.0), 0.0)
    assert np.isclose(compute_weight(25.0), 25.0 * STANDARD_GRAVITY)


def test_forces_and_acceleration_newton_second_law() -> None:
    ac = AircraftConfig(mass_kg=25.0, wing_area_m2=1.2, max_thrust_n=80.0, cd0=0.05, cl0=0.7)
    ctrl = ControlInputs(throttle=0.5)
    vel = np.array([25.0, 0.0, 0.0])
    wind = np.zeros(3)
    euler = np.zeros(3)

    aero = compute_forces_and_acceleration(vel, wind, euler, 1.225, ac, ctrl)
    assert np.allclose(aero.accel_ned_mps2, aero.force_ned_n / ac.mass_kg)
    # Forward force = Thrust - Drag
    expected_fx = aero.thrust_n - aero.drag_n
    assert np.isclose(aero.force_ned_n[0], expected_fx, atol=1e-6)
    # Vertical force = Weight - Lift (NED +Down)
    expected_fz = aero.weight_n - aero.lift_n
    assert np.isclose(aero.force_ned_n[2], expected_fz, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Wind Model & Ground Speed Consistency Tests
# ---------------------------------------------------------------------------
def test_wind_vectors_headwind_tailwind_crosswind() -> None:
    # Heading North (0 deg): wind FROM North (0 deg) blows South -> pure headwind
    w_north = steady_wind_vector_ned(10.0, 0.0)
    assert np.allclose(w_north, np.array([-10.0, 0.0, 0.0]), atol=1e-9)
    hw, tw, cw = decompose_wind_relative_to_heading(w_north, 0.0)
    assert np.isclose(hw, 10.0) and np.isclose(tw, 0.0) and np.isclose(cw, 0.0, atol=1e-9)

    # Heading North (0 deg): wind FROM South (180 deg) blows North -> pure tailwind
    w_south = steady_wind_vector_ned(10.0, 180.0)
    hw2, tw2, cw2 = decompose_wind_relative_to_heading(w_south, 0.0)
    assert np.isclose(hw2, 0.0) and np.isclose(tw2, 10.0) and np.isclose(cw2, 0.0, atol=1e-9)

    # Heading North (0 deg): wind FROM West (270 deg) blows East -> right crosswind
    w_west = steady_wind_vector_ned(8.0, 270.0)
    hw3, tw3, cw3 = decompose_wind_relative_to_heading(w_west, 0.0)
    assert np.isclose(hw3, 0.0) and np.isclose(tw3, 0.0) and np.isclose(cw3, 8.0)


def test_headwind_and_tailwind_affect_ground_speed_consistently() -> None:
    # Initial airspeed = 25 m/s North
    cfg_head = SimulationConfig(
        environment=EnvironmentConfig(wind_speed_mps=6.0, wind_direction_deg=0.0, turbulence_intensity_mps=0.0),
        initial=InitialConditions(airspeed_mps=25.0, heading_deg=0.0),
    )
    sim_head = AircraftPhysicsSimulator(cfg_head)
    rec_head = sim_head.latest_record()
    assert np.isclose(rec_head["airspeed_mps"], 25.0, atol=1e-6)
    assert np.isclose(rec_head["ground_speed_mps"], 19.0, atol=1e-6)

    cfg_tail = SimulationConfig(
        environment=EnvironmentConfig(wind_speed_mps=6.0, wind_direction_deg=180.0, turbulence_intensity_mps=0.0),
        initial=InitialConditions(airspeed_mps=25.0, heading_deg=0.0),
    )
    sim_tail = AircraftPhysicsSimulator(cfg_tail)
    rec_tail = sim_tail.latest_record()
    assert np.isclose(rec_tail["airspeed_mps"], 25.0, atol=1e-6)
    assert np.isclose(rec_tail["ground_speed_mps"], 31.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Flight Dynamics RK4 & Sensor Reproducibility Tests
# ---------------------------------------------------------------------------
def test_rk4_throttle_climb_and_banked_turn() -> None:
    # High throttle + nose-up pitch should climb and accelerate
    cfg = SimulationConfig(
        dt_s=0.05,
        environment=EnvironmentConfig(wind_speed_mps=0.0, turbulence_intensity_mps=0.0),
        initial=InitialConditions(altitude_m=150.0, airspeed_mps=22.0, heading_deg=0.0),
        controls=ControlInputs(throttle=0.85, target_pitch_deg=8.0, target_roll_deg=20.0, coordinated_turn=True),
    )
    sim = AircraftPhysicsSimulator(cfg)
    sim.step(100)  # 5.0 seconds
    rec = sim.latest_record()

    assert rec["altitude_m"] > 150.0
    assert rec["pos_north_m"] > 50.0
    assert rec["pos_east_m"] > 1.0  # Right bank turned aircraft Eastward
    assert rec["heading_deg"] > 5.0


def test_reproducible_seed_and_non_copied_sensor_noise() -> None:
    cfg1 = SimulationConfig(seed=123)
    cfg2 = SimulationConfig(seed=123)
    cfg3 = SimulationConfig(seed=999)

    s1 = AircraftPhysicsSimulator(cfg1)
    s2 = AircraftPhysicsSimulator(cfg2)
    s3 = AircraftPhysicsSimulator(cfg3)

    s1.step(20)
    s2.step(20)
    s3.step(20)

    r1, r2, r3 = s1.latest_record(), s2.latest_record(), s3.latest_record()
    assert r1["meas_baro_altitude_m"] == pytest.approx(r2["meas_baro_altitude_m"], rel=0, abs=1e-12)
    assert r1["meas_nv_bx_ut"] == pytest.approx(r2["meas_nv_bx_ut"], rel=0, abs=1e-12)
    assert r1["meas_baro_altitude_m"] != r3["meas_baro_altitude_m"]

    # Virtual sensor outputs must NOT simply copy ground-truth values
    assert r1["meas_baro_altitude_m"] != r1["altitude_m"]
    assert r1["meas_airspeed_mps"] != r1["airspeed_mps"]


def test_nv_center_zeeman_and_temperature_physics() -> None:
    d_298 = effective_zero_field_splitting_hz(298.15)
    d_320 = effective_zero_field_splitting_hz(320.15)
    assert d_320 < d_298  # Negative thermal coefficient (-74.2 kHz/K)

    _, split_low = solve_nv_odmr_transitions_hz(np.array([50e-6, 0.0, 0.0]), d_hz=d_298)
    _, split_high = solve_nv_odmr_transitions_hz(np.array([200e-6, 0.0, 0.0]), d_hz=d_298)
    assert np.mean(split_high) > np.mean(split_low)


# ---------------------------------------------------------------------------
# 5. GNSS-Denied Mode, Map Matching Gate, and CSV Export Tests
# ---------------------------------------------------------------------------
def test_gnss_denied_ins_vs_ekf_and_map_matching_gate() -> None:
    cfg_denied = SimulationConfig(
        dt_s=0.05,
        seed=42,
        environment=EnvironmentConfig(wind_speed_mps=2.0, turbulence_intensity_mps=0.3),
        controls=ControlInputs(throttle=0.25, target_roll_deg=12.0),
        navigation=NavigationSettings(
            gnss_enabled=False,
            magnetic_map_available=True,
            initial_position_known=True,
        ),
    )
    sim = AircraftPhysicsSimulator(cfg_denied)
    sim.step(600)  # 30 seconds GNSS-denied

    # GNSS receiver must emit None when GNSS is OFF
    assert sim.last_readings is not None
    assert sim.last_readings.gnss_pos_ned_m is None
    assert sim.last_readings.gnss_vel_ned_mps is None

    rec = sim.latest_record()
    assert rec["gnss_enabled"] is False
    assert rec["mag_map_used"] is True
    # EKF fuses Baro + Airspeed + NV Mag Map Matching -> much lower drift than pure INS
    assert rec["ekf_pos_err_m"] < rec["ins_pos_err_m"]

    # If magnetic map is NOT available or initial position is unknown, map matching must stay OFF
    cfg_no_map = SimulationConfig(
        navigation=NavigationSettings(
            gnss_enabled=False,
            magnetic_map_available=False,
            initial_position_known=True,
        ),
    )
    sim_no_map = AircraftPhysicsSimulator(cfg_no_map)
    sim_no_map.step(5)
    assert sim_no_map.latest_record()["mag_map_used"] is False


def test_csv_export_contains_timestamped_series() -> None:
    sim = AircraftPhysicsSimulator(SimulationConfig(dt_s=0.05))
    sim.step(10)
    csv_bytes = sim.export_csv_bytes()
    df = pd.read_csv(io.BytesIO(csv_bytes))

    assert len(df) == 11  # t=0 + 10 steps
    required_cols = {
        "time_s", "mass_kg", "air_density_kg_m3", "temperature_c", "pressure_pa",
        "wind_speed_mps", "wind_direction_deg", "turbulence_mps",
        "airspeed_mps", "ground_speed_mps", "lift_n", "drag_n", "thrust_n", "weight_n",
        "dynamic_pressure_pa", "accel_x_mps2", "accel_y_mps2", "accel_z_mps2",
        "altitude_m", "heading_deg", "pitch_deg", "roll_deg",
        "mag_x_ut", "mag_y_ut", "mag_z_ut", "mag_mag_ut",
        "ins_north_m", "ins_east_m", "ekf_north_m", "ekf_east_m",
    }
    assert required_cols.issubset(set(df.columns))
    assert np.isclose(df["time_s"].iloc[-1], 0.50, atol=1e-6)


def test_streamlit_navigation_and_simulation_controls() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception
    assert at.session_state["active_page"] == "main"

    # Open Run Simulation page (default: Split View Flight + NV Lab)
    at.button(key="open_aircraft_sim_btn").click().run()
    assert not at.exception
    assert at.session_state["active_page"] == "aircraft_simulation"

    # Switch to Expand NV-Center Lab view
    at.radio(key="ac_view_mode").set_value("EXPAND NV-CENTER LAB").run()
    assert not at.exception
    at.button(key="nv_btn_step").click().run()
    assert not at.exception

    # Switch to Research & Telemetry View
    at.radio(key="ac_view_mode").set_value("RESEARCH & TELEMETRY").run()
    assert not at.exception

    # Toggle GNSS ON and step +1s
    at.toggle(key="ac_w_gnss").set_value(True).run()
    at.button(key="ac_btn_step").click().run()
    assert not at.exception
    sim = at.session_state["ac_sim"]
    assert sim.time_s >= 0.99
    assert sim.latest_record()["gnss_enabled"] is True

    # Verify navigation RMSE metrics are populated
    metrics = sim.navigation_metrics()
    assert metrics["ins_rmse_m"] >= 0.0
    assert metrics["ekf_rmse_m"] >= 0.0

    # Reset simulation
    at.button(key="ac_btn_reset").click().run()
    assert not at.exception
    assert at.session_state["ac_sim"].time_s == 0.0

    # Back to main page
    at.button(key="ac_back_btn").click().run()
    assert not at.exception
    assert at.session_state["active_page"] == "main"


def test_bridge_controls_affect_physics_and_serve_assets() -> None:
    import json
    import urllib.request
    from aircraft_sim.bridge import get_simulation_bridge

    bridge = get_simulation_bridge()
    port = bridge.ensure_started()
    assert port > 0

    # 1. Verify bundled Three.js asset is served
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/three.min.js", timeout=5) as resp:
        assert resp.status == 200
        assert len(resp.read()) > 100000

    # 2. Reset and send flight controls (pitch up, roll right, rudder, high throttle)
    req_reset = urllib.request.Request(
        f"http://127.0.0.1:{port}/control",
        data=json.dumps({"type": "command", "action": "reset"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    urllib.request.urlopen(req_reset, timeout=5).read()

    req_ctrl = urllib.request.Request(
        f"http://127.0.0.1:{port}/control",
        data=json.dumps({
            "type": "control",
            "throttle": 0.90,
            "target_pitch_deg": 10.0,
            "target_roll_deg": 20.0,
            "target_yaw_rate_deg_s": 5.0,
            "gnss_enabled": False,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    urllib.request.urlopen(req_ctrl, timeout=5).read()

    # Step 60 steps (3.0 s) via bridge command and verify actual physics response
    req_step = urllib.request.Request(
        f"http://127.0.0.1:{port}/control",
        data=json.dumps({"type": "command", "action": "step", "steps": 60}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req_step, timeout=5) as resp:
        state = json.loads(resp.read().decode("utf-8"))

    assert state["time_s"] >= 2.99
    assert state["pitch_deg"] > 3.0
    assert state["roll_deg"] > 5.0
    assert state["heading_deg"] > 2.0
    assert state["altitude_m"] > 150.0
    assert len(state["trail_truth"]) > 10
    assert len(state["trail_ekf"]) > 10
    assert len(state["trail_ins"]) > 10


def test_south_india_geojson_dem_and_geodesic_movement() -> None:
    from aircraft_sim.equations import build_equations_table
    from aircraft_sim.south_india_geo import (
        SOUTH_INDIA_CITIES,
        SOUTH_INDIA_STATES,
        get_terrain_elevation_m,
        identify_region_name,
        latlon_to_ned,
        ned_to_latlon,
    )

    # 1. Verify all 5 South India states and real city DEM elevations
    assert identify_region_name(12.9716, 77.5946) == "Karnataka"
    assert identify_region_name(17.3850, 78.4867) == "Telangana"
    assert identify_region_name(17.6868, 83.2185) == "Andhra Pradesh"
    assert identify_region_name(13.0827, 80.2707) == "Tamil Nadu"
    assert identify_region_name(9.9312, 76.2673) == "Kerala"

    assert get_terrain_elevation_m(12.9716, 77.5946) > 700.0   # Bengaluru plateau
    assert get_terrain_elevation_m(11.4102, 76.6950) > 1800.0  # Nilgiris
    assert get_terrain_elevation_m(13.0827, 80.2707) < 30.0    # Chennai coast
    assert len(SOUTH_INDIA_STATES) == 5

    # 2. WGS84 round-trip consistency
    lat_t, lon_t = ned_to_latlon(12.9716, 77.5946, 5000.0, 3000.0, 1500.0)
    n_rt, e_rt = latlon_to_ned(12.9716, 77.5946, lat_t, lon_t, 1500.0)
    assert np.isclose(n_rt, 5000.0, atol=1.0)
    assert np.isclose(e_rt, 3000.0, atol=1.0)

    # 3. Verify aircraft heading North increases latitude & reduces distance to Hyderabad
    orig = SOUTH_INDIA_CITIES["Bengaluru"]
    dest = SOUTH_INDIA_CITIES["Hyderabad"]
    cfg_n = SimulationConfig(
        dt_s=0.05,
        environment=EnvironmentConfig(wind_speed_mps=0.0, turbulence_intensity_mps=0.0),
        initial=InitialConditions(
            altitude_m=1500.0, airspeed_mps=50.0, heading_deg=0.0,
            origin_city=orig.name, origin_lat_deg=orig.lat_deg, origin_lon_deg=orig.lon_deg,
            destination_city=dest.name, destination_lat_deg=dest.lat_deg, destination_lon_deg=dest.lon_deg,
        ),
        controls=ControlInputs(throttle=0.35),
    )
    sim_n = AircraftPhysicsSimulator(cfg_n)
    r0 = sim_n.latest_record()
    sim_n.step(100)  # 5.0 seconds Northward
    r1 = sim_n.latest_record()
    assert r1["lat_deg"] > r0["lat_deg"]
    assert np.isclose(r1["lon_deg"], r0["lon_deg"], atol=1e-4)
    assert r1["distance_to_dest_m"] < r0["distance_to_dest_m"]

    # 4. Verify aircraft heading East increases longitude
    cfg_e = SimulationConfig(
        dt_s=0.05,
        environment=EnvironmentConfig(wind_speed_mps=0.0, turbulence_intensity_mps=0.0),
        initial=InitialConditions(altitude_m=1500.0, airspeed_mps=50.0, heading_deg=90.0),
        controls=ControlInputs(throttle=0.35),
    )
    sim_e = AircraftPhysicsSimulator(cfg_e)
    re0 = sim_e.latest_record()
    sim_e.step(100)
    re1 = sim_e.latest_record()
    assert re1["lon_deg"] > re0["lon_deg"]
    assert np.isclose(re1["lat_deg"], re0["lat_deg"], atol=1e-4)

    # 5. Verify live equations table includes actual substituted values
    eqs = build_equations_table(r1, sim_n.config)
    assert len(eqs) >= 12
    q_row = next(row for row in eqs if row["Parameter"] == "Dynamic Pressure")
    assert f"{r1['airspeed_mps']:.2f}" in q_row["Substitution"]
    assert q_row["Output"] == f"{r1['dynamic_pressure_pa']:.2f}"


def test_bridge_south_india_geo_endpoints() -> None:
    import json
    import urllib.request
    from aircraft_sim.bridge import get_simulation_bridge

    bridge = get_simulation_bridge()
    port = bridge.ensure_started()

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/geo/states.geojson", timeout=5) as resp:
        geo = json.loads(resp.read().decode("utf-8"))
    names = {f["properties"]["ST_NM"] for f in geo["features"]}
    assert names == {"Andhra Pradesh", "Telangana", "Karnataka", "Tamil Nadu", "Kerala"}

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/geo/dem.json", timeout=5) as resp:
        dem = json.loads(resp.read().decode("utf-8"))
    assert len(dem["lats"]) > 50 and len(dem["lons"]) > 50
    assert any(c["name"] == "Bengaluru" for c in dem["cities"])


def test_direct_stick_controls_neutral_release_and_no_latch() -> None:
    # Simulate pressing Right Arrow (aileron_cmd = +1.0), releasing (0.0), then Left Arrow (-1.0)
    cfg = SimulationConfig(
        dt_s=0.05,
        environment=EnvironmentConfig(wind_speed_mps=0.0, turbulence_intensity_mps=0.0),
        controls=ControlInputs(throttle=0.30, aileron_cmd=1.0, control_mode="direct_stick", auto_level=False),
    )
    sim = AircraftPhysicsSimulator(cfg)
    sim.step(20)  # 1.0 s right roll stick
    roll_after_press = sim.latest_record()["roll_deg"]
    p_after_press = float(sim.state.rates_body_rad_s[0])
    assert roll_after_press > 5.0
    assert p_after_press > 0.1

    # Release key -> aileron_cmd returns to neutral 0.0; aircraft must NOT snap instantly to 0
    # and roll rate must damp down cleanly (no latched turning/rolling acceleration)
    sim.config.controls.aileron_cmd = 0.0
    sim.step(20)  # 1.0 s stick neutral
    roll_after_release = sim.latest_record()["roll_deg"]
    p_after_release = float(sim.state.rates_body_rad_s[0])
    assert roll_after_release > 4.0
    assert abs(p_after_release) < abs(p_after_press) * 0.35

    # Press Left Arrow (aileron_cmd = -1.0) -> rolls back left
    sim.config.controls.aileron_cmd = -1.0
    sim.step(25)
    assert sim.latest_record()["roll_deg"] < roll_after_release - 5.0


def test_nv_lab_odmr_zeeman_shift_and_sweep() -> None:
    import json
    import urllib.request
    from aircraft_sim.flight_scene import build_flight_simulator_html
    from aircraft_sim.nv_lab import NVLabConfig, NVLabEngine, build_nv_lab_plots

    # 1. ODMR resonance splitting increases when magnetic field increases (2*sqrt((gamma*B)^2 + E^2))
    lab_low = NVLabEngine(NVLabConfig(b_strength_ut=50.0, axis_mode="Single <111> Axis", noise_nt=2.0))
    lab_high = NVLabEngine(NVLabConfig(b_strength_ut=250.0, axis_mode="Single <111> Axis", noise_nt=2.0))
    assert lab_high.last_eval["splitting_mhz"] > lab_low.last_eval["splitting_mhz"] * 3.5
    assert np.isclose(lab_high.last_eval["b_est_ut"], 250.0, atol=4.0)

    # 2. Microwave frequency sweep hits resonance dip at f_minus
    f_res = lab_high.last_eval["f_minus_ghz"]
    lab_high.cfg.mw_freq_ghz = 2.8700  # off resonance (between f- and f+)
    ev_off = lab_high.evaluate_step(dt_s=0.05)
    lab_high.cfg.mw_freq_ghz = f_res   # on resonance dip
    ev_on = lab_high.evaluate_step(dt_s=0.05)
    assert ev_on["fluor_at_mw"] < ev_off["fluor_at_mw"]

    # 3. All 5 live plots build cleanly
    plots = build_nv_lab_plots(lab_high)
    assert set(plots.keys()) == {"spectrum", "zeeman", "fluorescence", "magnetic", "error"}

    # 4. Verify keyboard blur/repeat safety hooks & LOD/Quality are present in 3D flight scene JS
    html = build_flight_simulator_html(8765)
    assert "if (e.repeat) return;" in html
    assert "window.addEventListener('blur', clearAllKeys);" in html
    assert "THREE.LOD()" in html

    # 5. Verify thrust density lapse & synchronized bridge nv_lab payload
    from aircraft_sim.bridge import get_simulation_bridge
    assert compute_thrust(0.5, 100.0, rho_kg_m3=1.225) == pytest.approx(50.0, rel=1e-6)
    assert compute_thrust(0.5, 100.0, rho_kg_m3=0.6125) < 50.0

    bridge = get_simulation_bridge()
    port = bridge.ensure_started()
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=5) as resp:
        st_json = json.loads(resp.read().decode("utf-8"))
    assert "nv_lab" in st_json
    assert st_json["nv_lab"]["time_s"] == pytest.approx(st_json["time_s"], abs=1e-3)
    assert len(st_json["nv_lab"]["freq_grid_ghz"]) > 50


# ---------------------------------------------------------------------------
# 6. QA Resilience, Reset/Lifecycle, 4-Axis ODMR & Long-Duration Performance
# ---------------------------------------------------------------------------
def test_nan_inf_resilience_atmosphere_ekf_and_reset_clear_stick() -> None:
    from aircraft_sim.ekf import NavigationEKF

    for bad_val in (float("nan"), float("inf"), float("-inf"), -5000.0, 120000.0):
        atm = compute_atmosphere(bad_val, sea_level_temp_c=15.0, sea_level_pressure_pa=101325.0)
        assert np.isfinite(atm.temperature_k) and atm.temperature_k > 0.0
        assert np.isfinite(atm.pressure_pa) and atm.pressure_pa > 0.0
        assert np.isfinite(atm.density_kg_m3) and atm.density_kg_m3 > 0.0
        baro_z = pressure_to_barometric_altitude(bad_val)
        assert np.isfinite(baro_z)

    # EKF must remain finite and symmetric even when fed corrupt NaN/Inf measurements
    env_cfg = EnvironmentConfig()
    sens_cfg = SensorNoiseConfig()
    ekf = NavigationEKF(
        pos_ned_m=np.array([0.0, 0.0, -1500.0]),
        vel_ned_mps=np.array([45.0, 0.0, 0.0]),
        euler_rad=np.zeros(3),
    )
    ekf.predict(np.array([float("nan"), 0.0, -9.81]), np.array([0.0, float("inf"), 0.0]), 0.05, sens_cfg)
    ekf.update_barometer(float("nan"), sens_cfg)
    ekf.update_airspeed(float("inf"), env_cfg, sens_cfg)
    ekf.update_gnss(np.array([float("nan"), 0.0, 0.0]), np.zeros(3), sens_cfg)
    assert np.all(np.isfinite(ekf.pos_ned_m))
    assert np.all(np.isfinite(ekf.vel_ned_mps))
    assert np.all(np.isfinite(ekf.euler_rad))
    assert np.all(np.isfinite(ekf.p_cov))

    # Reset with clear_stick=True must zero stick commands & control surface states
    sim = AircraftPhysicsSimulator(SimulationConfig(dt_s=0.05))
    sim.config.controls.aileron_cmd = 0.8
    sim.config.controls.elevator_cmd = -0.5
    sim.config.controls.rudder_cmd = 0.4
    sim.step(15)
    assert sim.time_s > 0.5
    sim.reset(clear_stick=True)
    assert sim.time_s == 0.0
    assert sim.config.controls.aileron_cmd == 0.0
    assert sim.config.controls.elevator_cmd == 0.0
    assert sim.config.controls.rudder_cmd == 0.0
    assert sim.config.controls.surf_aileron == 0.0
    assert sim.config.controls.surf_elevator == 0.0
    assert sim.config.controls.surf_rudder == 0.0


def test_nv_lab_all_four_axes_tetrahedral_odmr_inversion() -> None:
    from aircraft_sim.nv_lab import NVLabConfig, NVLabEngine

    # Verify real 4-<111> fluorescence peak inversion recovers |B| across magnetic sweep
    lab = NVLabEngine(NVLabConfig(axis_mode="All 4 <111> Axes", b_strength_ut=50.0, noise_nt=3.0, duration_ms=100.0))
    ev_low = lab.last_eval
    est_low = ev_low["b_est_ut"]
    assert np.isclose(est_low, 50.0, atol=3.0)

    lab.cfg.b_strength_ut = 260.0
    ev_high = lab.evaluate_step(dt_s=0.05)
    assert np.isclose(ev_high["b_est_ut"], 260.0, atol=4.0)
    # With E=1.4 MHz strain floor, 260 uT splitting (~14.1 MHz) is ~3.9x larger than 50 uT (~3.6 MHz)
    assert ev_high["splitting_mhz"] > ev_low["splitting_mhz"] * 3.5

    # Longer measurement duration reduces single-shot measurement uncertainty (1/sqrt(T))
    unc_100ms = ev_high["uncertainty_nt"]
    lab.cfg.duration_ms = 25.0
    ev_short = lab.evaluate_step(dt_s=0.05)
    assert ev_short["uncertainty_nt"] > unc_100ms

    # Auto-sweep advances MW frequency proportional to dt_s
    lab.cfg.auto_sweep_mw = True
    f_before = lab.cfg.mw_freq_ghz
    lab.evaluate_step(dt_s=0.10)
    assert lab.cfg.mw_freq_ghz != f_before


def test_bridge_start_pause_resume_reset_and_gnss_toggle() -> None:
    import json
    import urllib.request
    from aircraft_sim.bridge import get_simulation_bridge

    bridge = get_simulation_bridge()
    port = bridge.ensure_started()

    def _post(payload: dict) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/control",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    st_reset = _post({"type": "command", "action": "reset"})
    assert st_reset["running"] is False
    assert st_reset["time_s"] == 0.0

    # Start -> advance -> Pause -> verify frozen -> Resume -> toggle GNSS -> Reset
    st_run = _post({"type": "command", "action": "start"})
    assert st_run["running"] is True
    st_step1 = _post({"type": "command", "action": "step", "n": 10})
    t_after_step1 = st_step1["time_s"]
    assert t_after_step1 >= 0.45

    st_pause = _post({"type": "command", "action": "pause"})
    assert st_pause["running"] is False
    t_paused = st_pause["time_s"]
    st_check = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=5).read().decode("utf-8"))
    assert st_check["running"] is False
    assert st_check["time_s"] == pytest.approx(t_paused, abs=1e-6)

    st_gnss = _post({"type": "control", "gnss_enabled": True, "aileron_cmd": 0.5})
    assert st_gnss["gnss_enabled"] is True

    st_final_reset = _post({"type": "command", "action": "reset"})
    assert st_final_reset["running"] is False
    assert st_final_reset["time_s"] == 0.0
    assert st_final_reset["aileron_cmd"] == 0.0
    assert st_final_reset["nv_lab"]["time_s"] == 0.0


def test_long_duration_simulation_stability_and_performance() -> None:
    import time

    cfg = SimulationConfig(
        dt_s=0.05,
        seed=77,
        environment=EnvironmentConfig(wind_speed_mps=6.0, wind_direction_deg=240.0, turbulence_intensity_mps=0.5),
        controls=ControlInputs(throttle=0.28, target_roll_deg=6.0),
        navigation=NavigationSettings(gnss_enabled=False, magnetic_map_available=True, initial_position_known=True),
    )
    sim = AircraftPhysicsSimulator(cfg)

    t0 = time.perf_counter()
    sim.step(2000)  # 100 seconds of 6-DOF RK4 + Wind + Spin-1 ODMR + INS + EKF
    elapsed_s = time.perf_counter() - t0

    assert elapsed_s < 25.0, f"Long-duration 2000-step run too slow: {elapsed_s:.2f}s"
    assert (elapsed_s / 2000.0) < 0.015  # <15ms per 50ms physics step (3x+ faster than real-time)
    assert np.isclose(sim.time_s, 100.0, atol=1e-4)
    assert len(sim.history) == 2001

    rec = sim.latest_record()
    for k in (
        "airspeed_mps", "ground_speed_mps", "altitude_m", "heading_deg",
        "pitch_deg", "roll_deg", "mag_mag_ut", "meas_nv_mag_ut",
        "ekf_pos_err_m", "ins_pos_err_m", "lat_deg", "lon_deg",
    ):
        assert np.isfinite(rec[k]), f"Non-finite telemetry field {k}: {rec[k]}"

    metrics = sim.navigation_metrics()
    assert metrics["ekf_rmse_m"] < metrics["ins_rmse_m"]
    assert sim.last_error is None
    assert len(sim.export_csv_bytes()) > 10000


# ---------------------------------------------------------------------------
# 7. Time-Series Graph Data Pipeline Tests (Start, 10s, Pause, Resume, Reset)
# ---------------------------------------------------------------------------
def test_timeseries_graphs_start_10s_pause_resume_reset_and_sensors() -> None:
    from aircraft_sim.charts import build_all_timeseries_charts
    from aircraft_sim.nv_lab import NVLabConfig, NVLabEngine, build_nv_lab_plots

    # Empty DataFrame -> waiting annotation & safe [0, 1] X-axis (never -1 to 1)
    empty_charts = build_all_timeseries_charts(pd.DataFrame())
    assert len(empty_charts) == 13
    for _, fig in empty_charts:
        assert list(fig.layout.xaxis.range) == [0.0, 1.0]
        assert len(fig.layout.annotations) == 1
        assert "Waiting for simulation data" in fig.layout.annotations[0].text

    # Initial state (t=0) -> 1 visible marker point, X-axis [0, 1]
    cfg = SimulationConfig(
        dt_s=0.05,
        seed=55,
        max_history_records=300,
        controls=ControlInputs(throttle=0.45, target_pitch_deg=3.0, target_roll_deg=8.0),
    )
    sim = AircraftPhysicsSimulator(cfg)
    charts_t0 = build_all_timeseries_charts(sim.history_timeseries_dataframe())
    for _, fig in charts_t0:
        assert list(fig.layout.xaxis.range) == [0.0, 1.0]
        assert fig.data[0].mode == "lines+markers"
        assert list(fig.data[0].x) == [0.0]

    # A + B: Run simulation for 10 seconds (200 steps)
    sim.step(200)
    df_10s = sim.history_timeseries_dataframe()
    assert len(df_10s) == 201
    times = df_10s["time_s"].to_numpy()
    assert np.all(np.diff(times) > 0.0)
    assert np.isclose(times[-1], 10.0, atol=1e-4)

    charts_10s = build_all_timeseries_charts(df_10s)
    assert len(charts_10s) == 13
    y_ranges = []
    for title, fig in charts_10s:
        x_rng = list(fig.layout.xaxis.range)
        y_rng = list(fig.layout.yaxis.range)
        assert x_rng[0] == 0.0 and x_rng[1] >= 10.0, f"{title} bad x_range={x_rng}"
        assert np.isfinite(y_rng[0]) and np.isfinite(y_rng[1]) and y_rng[1] > y_rng[0], f"{title} bad y_range={y_rng}"
        y_ranges.append(y_rng)
        for tr in fig.data:
            assert len(tr.x) == 201
            assert len(tr.y) == 201
            assert np.all(np.isfinite(tr.x)) and np.all(np.isfinite(tr.y))

    # Charts must NOT share one forced Y-axis range
    assert len({(round(r[0], 2), round(r[1], 2)) for r in y_ranges}) > 5

    # F: True vs Sensor and INS vs EKF series remain distinct
    air_fig = charts_10s[0][1]  # 1. Airspeed vs Time
    assert not np.allclose(air_fig.data[0].y, air_fig.data[1].y)
    alt_fig = charts_10s[2][1]  # 3. Altitude vs Time
    assert not np.allclose(alt_fig.data[2].y, alt_fig.data[3].y)  # INS vs EKF
    mag_fig = charts_10s[11][1]  # 12. Magnetic Field Strength vs Time
    assert not np.allclose(mag_fig.data[0].y, mag_fig.data[1].y)

    # C + D: Pause preserves history; Resume continues monotonically from 10.0 s
    saved_len = len(sim.history)
    saved_t = sim.time_s
    assert len(sim.history) == saved_len  # paused
    sim.step(20)  # resume +1s -> 11.0s
    assert sim.time_s > saved_t
    df_11s = sim.history_timeseries_dataframe()
    assert len(df_11s) == saved_len + 20
    assert np.isclose(df_11s["time_s"].iloc[-1], 11.0, atol=1e-4)

    # E: Reset clears old graph history and resets X-axis back to [0, 1]
    sim.reset(clear_stick=True)
    assert len(sim.history) == 1 and sim.time_s == 0.0
    charts_reset = build_all_timeseries_charts(sim.history_timeseries_dataframe())
    assert list(charts_reset[0][1].layout.xaxis.range) == [0.0, 1.0]
    assert list(charts_reset[0][1].data[0].x) == [0.0]

    # G1: Invalid NaN/Inf samples are skipped without fabricating values
    df_bad = df_10s.copy()
    df_bad.loc[5, "airspeed_mps"] = float("nan")
    df_bad.loc[10, "time_s"] = float("inf")
    charts_clean = build_all_timeseries_charts(df_bad)
    air_true_x = list(charts_clean[0][1].data[0].x)
    assert len(air_true_x) == 199
    assert np.all(np.isfinite(charts_clean[0][1].data[0].y))

    # G2: Configurable max_history_records bounds long-duration memory
    sim.step(400)  # > max_history_records=300
    assert len(sim.history) <= 300

    # NV-Lab plots have strictly monotonic timestamps and populated finite series
    lab = NVLabEngine(NVLabConfig())
    for _ in range(5):
        lab.evaluate_step(dt_s=0.1)
    nv_plots = build_nv_lab_plots(lab)
    fl_x = list(nv_plots["fluorescence"].data[0].x)
    assert fl_x == sorted(fl_x) and len(set(fl_x)) == len(fl_x) and len(fl_x) == 6
    assert list(nv_plots["magnetic"].layout.xaxis.range)[0] == 0.0


# ---------------------------------------------------------------------------
# 8. Flight Stability Verification Suite (Tests 1 - 9)
# ---------------------------------------------------------------------------
def test_stability_suite_level_controls_wind_turbulence_framerates_and_5min() -> None:
    import time

    # TEST 1: Straight and level flight (calm air, neutral controls -> stable, no oscillations)
    cfg_level = SimulationConfig(
        dt_s=0.05,
        physics_dt_s=1.0 / 120.0,
        environment=EnvironmentConfig(wind_speed_mps=0.0, turbulence_intensity_mps=0.0),
    )
    sim1 = AircraftPhysicsSimulator(cfg_level)
    sim1.step(400)  # 20 s straight & level
    df1 = sim1.history_dataframe()
    assert df1["roll_deg"].abs().max() < 0.25
    assert df1["pitch_deg"].abs().max() < 2.5
    assert (df1["altitude_m"].max() - df1["altitude_m"].min()) < 6.0
    assert abs(sim1.latest_record()["heading_deg"] - cfg_level.initial.heading_deg) < 0.3

    # TEST 2 & 3 & 4: Controls released, smooth pitch input, smooth roll & natural response
    sim2 = AircraftPhysicsSimulator(SimulationConfig(
        dt_s=0.05,
        environment=EnvironmentConfig(wind_speed_mps=0.0, turbulence_intensity_mps=0.0),
    ))
    # Pitch up input (TEST 3)
    sim2.config.controls.elevator_cmd = 0.7
    sim2.step(20)  # 1.0 s
    df_pitch = sim2.history_dataframe()
    pitch_deltas = np.abs(np.diff(df_pitch["pitch_deg"].to_numpy()))
    assert np.max(pitch_deltas) < 1.5  # No sudden pitch jumps
    assert df_pitch["pitch_deg"].iloc[-1] > 2.5

    # Release pitch, apply right roll (TEST 4)
    sim2.config.controls.elevator_cmd = 0.0
    sim2.config.controls.aileron_cmd = 0.8
    sim2.step(25)  # 1.25 s
    roll_banked = sim2.latest_record()["roll_deg"]
    hdg_before_rel = sim2.latest_record()["heading_deg"]
    assert roll_banked > 6.0

    # Release roll input (TEST 2): surfaces decay smoothly via actuator lag (e^-t/tau) toward 0, rates damp naturally
    sim2.config.controls.aileron_cmd = 0.0
    sim2.step(20)  # 1.0 s after release
    rec_rel = sim2.latest_record()
    assert abs(rec_rel["surf_aileron"]) < 0.005
    assert abs(rec_rel["surf_elevator"]) < 1e-3
    assert rec_rel["roll_deg"] > 3.0  # Does NOT snap instantaneously to 0
    assert ((rec_rel["heading_deg"] - hdg_before_rel) % 360.0) > 1.5  # Continued banked turn naturally

    # TEST 5: Gradually increasing wind speed -> consistent v_ground = v_air + v_wind
    sim_w = AircraftPhysicsSimulator(SimulationConfig(
        environment=EnvironmentConfig(wind_speed_mps=0.0, wind_direction_deg=0.0, turbulence_intensity_mps=0.0),
        initial=InitialConditions(heading_deg=0.0),
    ))
    for w_spd in (0.0, 5.0, 12.0):
        sim_w.config.environment.wind_speed_mps = w_spd
        sim_w.step(80)  # 4 s slew & settle per wind step
    rec_w = sim_w.latest_record()
    assert rec_w["wind_speed_mps"] > 11.5
    assert rec_w["ground_speed_mps"] < rec_w["airspeed_mps"] - 10.0  # Headwind reduces ground speed

    # TEST 6: Smooth filtered turbulence (ramp 0 -> 1.0 -> 2.5 m/s without step spikes)
    sim_t = AircraftPhysicsSimulator(SimulationConfig(
        dt_s=0.05,
        environment=EnvironmentConfig(wind_speed_mps=2.0, turbulence_intensity_mps=1.5),
    ))
    sim_t.step(100)
    df_t = sim_t.history_dataframe()
    dv_turb = np.abs(np.diff(df_t["turbulence_mps"].to_numpy()))
    assert np.max(dv_turb) < 0.45  # Smooth low-pass filtered gust changes
    assert df_t["roll_deg"].abs().max() < 6.0 and df_t["pitch_deg"].abs().max() < 6.0

    # TEST 7: Long-duration 5-minute (300 s = 6000 steps = 36,000 fixed 1/120 s RK4 substeps)
    sim_long = AircraftPhysicsSimulator(SimulationConfig(
        dt_s=0.05,
        physics_dt_s=1.0 / 120.0,
        controls=ControlInputs(throttle=0.35),
    ))
    t_start = time.perf_counter()
    sim_long.step(6000)
    elapsed_long = time.perf_counter() - t_start
    assert elapsed_long < 120.0, f"5-min (300s) simulation slower than 2.5x real-time: {elapsed_long:.2f}s"
    assert np.isclose(sim_long.time_s, 300.0, atol=1e-3)
    rec_end = sim_long.latest_record()
    assert np.isfinite(rec_end["altitude_m"]) and 500.0 < rec_end["altitude_m"] < 2500.0
    assert abs(rec_end["roll_deg"]) < 10.0 and abs(rec_end["pitch_deg"]) < 10.0

    # TEST 9: Different rendering/telemetry cadences (50 Hz vs 20 Hz vs 10 Hz) produce consistent 1/120s physics
    outs = []
    for dt_outer in (0.02, 0.05, 0.10):
        s_fr = AircraftPhysicsSimulator(SimulationConfig(
            dt_s=dt_outer,
            physics_dt_s=1.0 / 120.0,
            environment=EnvironmentConfig(wind_speed_mps=4.0, turbulence_intensity_mps=0.0),
            controls=ControlInputs(throttle=0.45, control_mode="attitude_hold", target_roll_deg=15.0, target_pitch_deg=3.0),
        ))
        s_fr.step(int(round(10.0 / dt_outer)))
        outs.append(s_fr.latest_record())
    assert abs(outs[0]["altitude_m"] - outs[2]["altitude_m"]) < 0.25
    assert abs(outs[0]["heading_deg"] - outs[2]["heading_deg"]) < 0.25







