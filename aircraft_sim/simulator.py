"""
Real-Time Aircraft Physics Simulation Orchestrator.

Maintains the live simulation state, steps RK4 physics + virtual sensors +
standalone INS + EKF at every dt_s, records timestamped time-series telemetry,
and exports CSV logs.
"""

from __future__ import annotations

from dataclasses import asdict
import logging
import math
import threading
from typing import Any
import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)

from config import RAD_TO_DEG, TESLA_TO_UT
from aircraft_sim.aerodynamics import AeroForces, compute_forces_and_acceleration
from aircraft_sim.atmosphere import AtmosphereState, compute_atmosphere
from aircraft_sim.dynamics import (
    _compute_body_torques,
    build_initial_state,
    euler_to_quat_nb,
    rk4_step,
    step_control_surfaces,
)
from aircraft_sim.ekf import NavigationEKF
from aircraft_sim.ins import StrapdownINS
from aircraft_sim.magnetic_env import GeomagneticEnvironment
from aircraft_sim.models import (
    AircraftState,
    NavEstimate,
    SensorReadings,
    SimulationConfig,
)
from aircraft_sim.sensors import VirtualSensorSuite
from aircraft_sim.south_india_geo import (
    get_terrain_elevation_m,
    haversine_distance_and_bearing,
    identify_region_name,
    ned_to_latlon,
)
from aircraft_sim.wind import WindComponents, WindModel


class AircraftPhysicsSimulator:
    """
    Stateful, step-by-step aircraft physics & navigation simulator.
    Every step produces a single consistent, timestamped record across physics,
    virtual sensors, INS, and EKF.
    """

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config: SimulationConfig = config if config is not None else SimulationConfig()
        self.mag_env = GeomagneticEnvironment()
        self.wind_model = WindModel(seed=self.config.seed)
        self.sensors = VirtualSensorSuite(seed=self.config.seed, sensor_cfg=self.config.sensors)

        self.time_s: float = 0.0
        self.step_count: int = 0
        self.state: AircraftState = build_initial_state(
            self.config.initial, np.zeros(3, dtype=float)
        )
        self.ins = StrapdownINS(
            self.state.pos_ned_m, self.state.vel_ned_mps, self.state.euler_rad
        )
        self.ekf = NavigationEKF(
            self.state.pos_ned_m,
            self.state.vel_ned_mps,
            self.state.euler_rad,
            initial_position_known=self.config.navigation.initial_position_known,
        )

        self.last_atm: AtmosphereState | None = None
        self.last_wind: WindComponents | None = None
        self.last_aero: AeroForces | None = None
        self.last_b_ned_tesla: np.ndarray = np.zeros(3, dtype=float)
        self.last_readings: SensorReadings | None = None
        self.last_ins_est: NavEstimate | None = None
        self.last_ekf_est: NavEstimate | None = None
        self.last_angular_accel_rad_s2: np.ndarray = np.zeros(3, dtype=float)
        self.last_error: str | None = None

        self._lock = threading.RLock()
        self._metric_count: int = 0
        self._ins_err2_sum: float = 0.0
        self._ekf_err2_sum: float = 0.0
        self._ins_max_err: float = 0.0
        self._ekf_max_err: float = 0.0
        self._ins_last_err: float = 0.0
        self._ekf_last_err: float = 0.0
        self.history: list[dict[str, Any]] = []
        self.reset(self.config, clear_stick=False)

    def reset(self, config: SimulationConfig | None = None, clear_stick: bool = False) -> None:
        """Reset physics, wind, sensors, INS, EKF, and telemetry history."""
        with self._lock:
            if config is not None:
                self.config = config
            if clear_stick:
                self.config.controls.aileron_cmd = 0.0
                self.config.controls.elevator_cmd = 0.0
                self.config.controls.rudder_cmd = 0.0
            self.config.controls.surf_aileron = 0.0
            self.config.controls.surf_elevator = 0.0
            self.config.controls.surf_rudder = 0.0

            self.time_s = 0.0
            self.step_count = 0
            self.last_error = None
            self._metric_count = 0
            self._ins_err2_sum = 0.0
            self._ekf_err2_sum = 0.0
            self._ins_max_err = 0.0
            self._ekf_max_err = 0.0
            self._ins_last_err = 0.0
            self._ekf_last_err = 0.0
            self.wind_model.reset(self.config.seed)
            self.sensors.reset(self.config.seed, self.config.sensors)

            wind_0 = self.wind_model.current_wind_ned(0.0, self.config.environment)
            self.state = build_initial_state(self.config.initial, wind_0)

            # If initial position is assumed unknown, initialize INS/EKF with an offset assumption
            init_pos = self.state.pos_ned_m.copy()
            if not self.config.navigation.initial_position_known:
                init_pos = init_pos + np.array([120.0, -90.0, 0.0], dtype=float)

            self.ins.reset(init_pos, self.state.vel_ned_mps, self.state.euler_rad)
            self.ekf.reset(
                init_pos,
                self.state.vel_ned_mps,
                self.state.euler_rad,
                initial_position_known=self.config.navigation.initial_position_known,
            )

            self.history.clear()
            self._evaluate_and_record_initial()

    def _evaluate_and_record_initial(self) -> None:
        """Evaluate t = 0 state, virtual sensors, and record initial sample."""
        alt_m = max(-float(self.state.pos_ned_m[2]), 0.0)
        atm = compute_atmosphere(
            altitude_m=alt_m,
            sea_level_temp_c=self.config.environment.sea_level_temp_c,
            sea_level_pressure_pa=self.config.environment.sea_level_pressure_pa,
        )
        wind = self.wind_model.evaluate(
            self.time_s, self.config.environment, float(self.state.euler_rad[2])
        )
        aero = compute_forces_and_acceleration(
            vel_ned_mps=self.state.vel_ned_mps,
            wind_ned_mps=wind.wind_ned_mps,
            euler_rad=self.state.euler_rad,
            rho_kg_m3=atm.density_kg_m3,
            aircraft=self.config.aircraft,
            controls=self.config.controls,
        )
        b_ned = self.mag_env.field_truth_ned(self.state.pos_ned_m, self.config.environment)
        readings = self.sensors.sample(
            time_s=self.time_s,
            dt_s=self.config.dt_s,
            state=self.state,
            accel_true_ned_mps2=aero.accel_ned_mps2,
            airspeed_true_mps=aero.airspeed_mps,
            b_true_ned_tesla=b_ned,
            env_cfg=self.config.environment,
            sensor_cfg=self.config.sensors,
            gnss_enabled=self.config.navigation.gnss_enabled,
        )
        ins_est = self.ins.snapshot(self.state.pos_ned_m)
        ekf_est = self.ekf.snapshot(self.state.pos_ned_m)

        self.last_atm = atm
        self.last_wind = wind
        self.last_aero = aero
        self.last_b_ned_tesla = b_ned
        self.last_readings = readings
        self.last_ins_est = ins_est
        self.last_ekf_est = ekf_est
        self.last_angular_accel_rad_s2 = np.zeros(3, dtype=float)
        self._append_record()

    def step(self, n_steps: int = 1) -> None:
        """Advance the simulation pipeline by n_steps of dt_s using fixed 1/120 s RK4 physics substeps."""
        with self._lock:
            dt = float(np.clip(float(self.config.dt_s), 0.005, 0.25))
            phys_dt_target = float(np.clip(float(getattr(self.config, "physics_dt_s", 1.0 / 120.0)), 1e-3, 0.05))
            n_sub = max(1, int(round(dt / phys_dt_target)))
            dt_sub = dt / float(n_sub)

            for _ in range(max(int(n_steps), 1)):
                prev_time = self.time_s
                prev_state = self.state.copy()
                try:
                    t_sub = prev_time
                    state_sub = prev_state
                    aero = self.last_aero
                    for _sub_i in range(n_sub):
                        t_sub += dt_sub
                        # 1. Advance smooth filtered wind & rate/lag-limited control surfaces at 120 Hz
                        wind_vec = self.wind_model.step(dt_sub, t_sub, self.config.environment)
                        step_control_surfaces(self.config.controls, dt_sub)

                        # 2. Fixed-timestep quaternion RK4 6-DOF flight dynamics integration
                        state_sub, aero = rk4_step(
                            state=state_sub,
                            dt_s=dt_sub,
                            wind_ned_mps=wind_vec,
                            aircraft=self.config.aircraft,
                            env=self.config.environment,
                            controls=self.config.controls,
                            evaluate_final_aero=(_sub_i == n_sub - 1),
                        )
                    self.time_s = prev_time + dt
                    self.step_count += 1
                    self.state = state_sub

                    inertia_diag = np.maximum(
                        np.array([self.config.aircraft.ixx_kg_m2, self.config.aircraft.iyy_kg_m2, self.config.aircraft.izz_kg_m2], dtype=float),
                        0.05,
                    )
                    tau_b = _compute_body_torques(
                        self.state.euler_rad, self.state.rates_body_rad_s, aero, self.config.aircraft, self.config.controls
                    )
                    coriolis = np.cross(self.state.rates_body_rad_s, inertia_diag * self.state.rates_body_rad_s)
                    self.last_angular_accel_rad_s2 = (tau_b - coriolis) / inertia_diag
                except Exception as exc:
                    self.time_s = prev_time
                    self.state = prev_state
                    self.last_error = f"Physics solver guard triggered: {exc}"
                    break

                # 3. Evaluate consistent atmosphere, wind breakdown, and true magnetic field
                alt_m = max(-float(self.state.pos_ned_m[2]), 0.0)
                atm = compute_atmosphere(
                    altitude_m=alt_m,
                    sea_level_temp_c=self.config.environment.sea_level_temp_c,
                    sea_level_pressure_pa=self.config.environment.sea_level_pressure_pa,
                )
                wind = self.wind_model.evaluate(
                    self.time_s, self.config.environment, float(self.state.euler_rad[2])
                )
                b_ned = self.mag_env.field_truth_ned(self.state.pos_ned_m, self.config.environment)

                # 4. Generate virtual sensor measurements from ground truth
                readings = self.sensors.sample(
                    time_s=self.time_s,
                    dt_s=dt,
                    state=self.state,
                    accel_true_ned_mps2=aero.accel_ned_mps2,
                    airspeed_true_mps=aero.airspeed_mps,
                    b_true_ned_tesla=b_ned,
                    env_cfg=self.config.environment,
                    sensor_cfg=self.config.sensors,
                    gnss_enabled=self.config.navigation.gnss_enabled,
                )

                # 5. Run standalone INS & EKF modules (no ground truth fed when GNSS is OFF)
                self.ins.step(readings.accel_body_mps2, readings.gyro_body_rad_s, dt)
                self.ekf.step(
                    readings=readings,
                    dt_s=dt,
                    mag_env=self.mag_env,
                    env_cfg=self.config.environment,
                    sensor_cfg=self.config.sensors,
                    nav_cfg=self.config.navigation,
                )

                self.last_atm = atm
                self.last_wind = wind
                self.last_aero = aero
                self.last_b_ned_tesla = b_ned
                self.last_readings = readings
                self.last_ins_est = self.ins.snapshot(self.state.pos_ned_m)
                self.last_ekf_est = self.ekf.snapshot(self.state.pos_ned_m)
                self._append_record()

    def _append_record(self) -> None:
        """Append a single consistent, timestamped snapshot to self.history."""
        atm = self.last_atm
        wind = self.last_wind
        aero = self.last_aero
        readings = self.last_readings
        ins_est = self.last_ins_est
        ekf_est = self.last_ekf_est
        b_ut = self.last_b_ned_tesla * TESLA_TO_UT
        nv_b_ut = readings.nv_mag_body_tesla * TESLA_TO_UT
        b_map_ekf_ut = self.mag_env.field_reference_map_ned(ekf_est.pos_ned_m, self.config.environment) * TESLA_TO_UT

        alt_amsl = max(-float(self.state.pos_ned_m[2]), 0.0)
        o_lat = float(self.config.initial.origin_lat_deg)
        o_lon = float(self.config.initial.origin_lon_deg)
        d_lat = float(self.config.initial.destination_lat_deg)
        d_lon = float(self.config.initial.destination_lon_deg)

        lat_deg, lon_deg = ned_to_latlon(
            o_lat, o_lon, float(self.state.pos_ned_m[0]), float(self.state.pos_ned_m[1]), alt_amsl
        )
        ins_lat_deg, ins_lon_deg = ned_to_latlon(
            o_lat, o_lon, float(ins_est.pos_ned_m[0]), float(ins_est.pos_ned_m[1]), ins_est.altitude_m
        )
        ekf_lat_deg, ekf_lon_deg = ned_to_latlon(
            o_lat, o_lon, float(ekf_est.pos_ned_m[0]), float(ekf_est.pos_ned_m[1]), ekf_est.altitude_m
        )

        terrain_elev_m = get_terrain_elevation_m(lat_deg, lon_deg)
        altitude_agl_m = max(0.0, alt_amsl - terrain_elev_m)
        current_region = identify_region_name(lat_deg, lon_deg)

        vn = float(self.state.vel_ned_mps[0])
        ve = float(self.state.vel_ned_mps[1])
        hdg_deg = float(self.state.euler_rad[2]) * RAD_TO_DEG
        if (vn * vn + ve * ve) > 0.01:
            ground_track_deg = (float(np.arctan2(ve, vn)) * RAD_TO_DEG + 360.0) % 360.0
        else:
            ground_track_deg = hdg_deg

        dist_dest_m, bearing_dest_deg = haversine_distance_and_bearing(lat_deg, lon_deg, d_lat, d_lon)

        rec = {
            "time_s": round(self.time_s, 6),
            "mass_kg": self.config.aircraft.mass_kg,
            "air_density_kg_m3": atm.density_kg_m3,
            "temperature_c": atm.temperature_c,
            "pressure_pa": atm.pressure_pa,
            "wind_speed_mps": wind.total_speed_mps,
            "wind_direction_deg": self.config.environment.wind_direction_deg,
            "turbulence_mps": wind.turbulence_mag_mps,
            "headwind_mps": wind.headwind_mps,
            "tailwind_mps": wind.tailwind_mps,
            "crosswind_mps": wind.crosswind_mps,
            "airspeed_mps": aero.airspeed_mps,
            "ground_speed_mps": aero.ground_speed_mps,
            "vertical_speed_mps": -float(self.state.vel_ned_mps[2]),
            "vel_north_mps": vn,
            "vel_east_mps": ve,
            "vel_down_mps": float(self.state.vel_ned_mps[2]),
            "alpha_deg": float(aero.alpha_rad) * RAD_TO_DEG,
            "beta_deg": float(aero.beta_rad) * RAD_TO_DEG,
            "cl_eff": float(aero.cl_eff),
            "cd_eff": float(aero.cd_eff),
            "throttle": float(self.config.controls.throttle),
            "aileron_cmd": float(self.config.controls.aileron_cmd),
            "elevator_cmd": float(self.config.controls.elevator_cmd),
            "rudder_cmd": float(self.config.controls.rudder_cmd),
            "surf_aileron": float(self.config.controls.surf_aileron),
            "surf_elevator": float(self.config.controls.surf_elevator),
            "surf_rudder": float(self.config.controls.surf_rudder),
            "roll_trim": float(self.config.controls.roll_trim),
            "pitch_trim": float(self.config.controls.pitch_trim),
            "rudder_trim": float(self.config.controls.rudder_trim),
            "control_sensitivity": float(self.config.controls.control_sensitivity),
            "max_deflection": float(self.config.controls.max_deflection),
            "auto_level": bool(self.config.controls.auto_level),
            "level_wings_assist": bool(self.config.controls.level_wings_assist),
            "target_pitch_deg": float(self.config.controls.target_pitch_deg),
            "target_roll_deg": float(self.config.controls.target_roll_deg),
            "target_yaw_rate_deg_s": float(self.config.controls.target_yaw_rate_deg_s),
            "lift_n": aero.lift_n,
            "drag_n": aero.drag_n,
            "thrust_n": aero.thrust_n,
            "weight_n": aero.weight_n,
            "dynamic_pressure_pa": aero.dynamic_pressure_pa,
            "accel_x_mps2": float(aero.accel_ned_mps2[0]),
            "accel_y_mps2": float(aero.accel_ned_mps2[1]),
            "accel_z_mps2": float(aero.accel_ned_mps2[2]),
            "accel_mag_mps2": float(np.linalg.norm(aero.accel_ned_mps2)),
            "pos_north_m": float(self.state.pos_ned_m[0]),
            "pos_east_m": float(self.state.pos_ned_m[1]),
            "altitude_m": alt_amsl,
            "terrain_elev_m": terrain_elev_m,
            "altitude_agl_m": altitude_agl_m,
            "lat_deg": lat_deg,
            "lon_deg": lon_deg,
            "ground_track_deg": ground_track_deg,
            "current_region": current_region,
            "origin_city": self.config.initial.origin_city,
            "origin_lat_deg": o_lat,
            "origin_lon_deg": o_lon,
            "destination_city": self.config.initial.destination_city,
            "destination_lat_deg": d_lat,
            "destination_lon_deg": d_lon,
            "distance_to_dest_m": dist_dest_m,
            "bearing_to_dest_deg": bearing_dest_deg,
            "heading_deg": hdg_deg,
            "pitch_deg": float(self.state.euler_rad[1]) * RAD_TO_DEG,
            "roll_deg": float(self.state.euler_rad[0]) * RAD_TO_DEG,
            "mag_x_ut": float(b_ut[0]),
            "mag_y_ut": float(b_ut[1]),
            "mag_z_ut": float(b_ut[2]),
            "mag_mag_ut": float(np.linalg.norm(b_ut)),
            "map_ekf_bx_ut": float(b_map_ekf_ut[0]),
            "map_ekf_by_ut": float(b_map_ekf_ut[1]),
            "map_ekf_bz_ut": float(b_map_ekf_ut[2]),
            "map_ekf_mag_ut": float(np.linalg.norm(b_map_ekf_ut)),
            # Sensor measurements
            "meas_accel_x_mps2": float(readings.accel_body_mps2[0]),
            "meas_accel_y_mps2": float(readings.accel_body_mps2[1]),
            "meas_accel_z_mps2": float(readings.accel_body_mps2[2]),
            "meas_gyro_x_deg_s": float(readings.gyro_body_rad_s[0]) * RAD_TO_DEG,
            "meas_gyro_y_deg_s": float(readings.gyro_body_rad_s[1]) * RAD_TO_DEG,
            "meas_gyro_z_deg_s": float(readings.gyro_body_rad_s[2]) * RAD_TO_DEG,
            "meas_baro_pressure_pa": readings.baro_pressure_pa,
            "meas_baro_altitude_m": readings.baro_altitude_m,
            "meas_airspeed_mps": readings.airspeed_meas_mps,
            "meas_nv_bx_ut": float(nv_b_ut[0]),
            "meas_nv_by_ut": float(nv_b_ut[1]),
            "meas_nv_bz_ut": float(nv_b_ut[2]),
            "meas_nv_mag_ut": float(np.linalg.norm(nv_b_ut)),
            "meas_nv_zfs_ghz": readings.nv_zfs_ghz,
            "meas_nv_noise_nt": readings.nv_eff_noise_nt,
            # INS estimates
            "ins_north_m": float(ins_est.pos_ned_m[0]),
            "ins_east_m": float(ins_est.pos_ned_m[1]),
            "ins_altitude_m": ins_est.altitude_m,
            "ins_lat_deg": ins_lat_deg,
            "ins_lon_deg": ins_lon_deg,
            "ins_pos_err_m": ins_est.pos_error_3d_m,
            # EKF estimates
            "ekf_north_m": float(ekf_est.pos_ned_m[0]),
            "ekf_east_m": float(ekf_est.pos_ned_m[1]),
            "ekf_altitude_m": ekf_est.altitude_m,
            "ekf_lat_deg": ekf_lat_deg,
            "ekf_lon_deg": ekf_lon_deg,
            "ekf_heading_deg": float(ekf_est.euler_rad[2]) * RAD_TO_DEG,
            "ekf_pos_err_m": ekf_est.pos_error_3d_m,
            "gnss_enabled": bool(self.config.navigation.gnss_enabled),
            "mag_map_used": bool(ekf_est.mag_map_used),
        }

        # Guard against non-finite telemetry samples or duplicate/non-monotonic timestamps
        core_numeric = (
            rec["time_s"], rec["airspeed_mps"], rec["ground_speed_mps"], rec["altitude_m"],
            rec["wind_speed_mps"], rec["lift_n"], rec["drag_n"], rec["thrust_n"],
            rec["accel_x_mps2"], rec["accel_y_mps2"], rec["accel_z_mps2"],
            rec["heading_deg"], rec["pitch_deg"], rec["roll_deg"], rec["mag_mag_ut"],
        )
        if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in core_numeric):
            _logger.warning("Skipping invalid non-finite telemetry sample at t=%.6f", self.time_s)
            return

        if self.history:
            prev_t = float(self.history[-1]["time_s"])
            if rec["time_s"] <= prev_t:
                # Prevent duplicate samples for the same simulation timestep
                return

        self.history.append(rec)

        # Update O(1) incremental RMSE counters
        ins_e = float(ins_est.pos_error_3d_m)
        ekf_e = float(ekf_est.pos_error_3d_m)
        self._metric_count += 1
        self._ins_err2_sum += ins_e * ins_e
        self._ekf_err2_sum += ekf_e * ekf_e
        self._ins_max_err = max(self._ins_max_err, ins_e)
        self._ekf_max_err = max(self._ekf_max_err, ekf_e)
        self._ins_last_err = ins_e
        self._ekf_last_err = ekf_e

        # Bound memory on multi-hour simulations using configurable history limit
        max_hist = max(int(getattr(self.config, "max_history_records", 50000)), 100)
        if len(self.history) > max_hist:
            half = len(self.history) // 2
            self.history = self.history[:half:2] + self.history[half:]

    def history_dataframe(self, max_rows: int | None = None) -> pd.DataFrame:
        """Return recorded telemetry as a pandas DataFrame."""
        with self._lock:
            if not self.history:
                return pd.DataFrame()
            rows = self.history[-max_rows:] if max_rows is not None else list(self.history)
            return pd.DataFrame(rows)

    def history_timeseries_dataframe(self, max_points: int = 600) -> pd.DataFrame:
        """Return evenly downsampled full-flight telemetry DataFrame preserving t=0 and latest point."""
        with self._lock:
            n = len(self.history)
            if n == 0:
                return pd.DataFrame()
            limit = max(int(max_points), 10)
            if n <= limit:
                return pd.DataFrame(self.history)
            stride = max(1, n // limit)
            rows = self.history[::stride]
            if rows[-1] is not self.history[-1]:
                rows.append(self.history[-1])
            return pd.DataFrame(rows)

    def export_csv_bytes(self) -> bytes:
        """Serialize the full simulation time-series telemetry to UTF-8 CSV bytes."""
        df = self.history_dataframe()
        if df.empty:
            return b""
        return df.to_csv(index=False).encode("utf-8")

    def latest_record(self) -> dict[str, Any]:
        """Return the most recent timestamped simulation record."""
        with self._lock:
            return dict(self.history[-1]) if self.history else {}

    def navigation_metrics(self) -> dict[str, float]:
        """Compute trajectory RMSE and peak error metrics for INS and EKF in O(1)."""
        with self._lock:
            if self._metric_count == 0:
                return {
                    "ins_rmse_m": 0.0,
                    "ekf_rmse_m": 0.0,
                    "ins_max_err_m": 0.0,
                    "ekf_max_err_m": 0.0,
                    "ins_final_err_m": 0.0,
                    "ekf_final_err_m": 0.0,
                }
            return {
                "ins_rmse_m": float(np.sqrt(self._ins_err2_sum / self._metric_count)),
                "ekf_rmse_m": float(np.sqrt(self._ekf_err2_sum / self._metric_count)),
                "ins_max_err_m": float(self._ins_max_err),
                "ekf_max_err_m": float(self._ekf_max_err),
                "ins_final_err_m": float(self._ins_last_err),
                "ekf_final_err_m": float(self._ekf_last_err),
            }

    def get_hud_payload(self, trail_points: int = 160) -> dict[str, Any]:
        """Return a compact JSON-serializable state snapshot for the 3D WebGL renderer & HUD."""
        with self._lock:
            rec = dict(self.history[-1]) if self.history else {}
            if self.history:
                step_stride = max(1, len(self.history) // max(trail_points, 1))
                trail_rows = self.history[::step_stride]
                if trail_rows[-1] is not self.history[-1]:
                    trail_rows.append(self.history[-1])
                trail_truth = [
                    [float(r["pos_east_m"]), float(r["altitude_m"]), -float(r["pos_north_m"])]
                    for r in trail_rows
                ]
                trail_ekf = [
                    [float(r["ekf_east_m"]), float(r["ekf_altitude_m"]), -float(r["ekf_north_m"])]
                    for r in trail_rows
                ]
                trail_ins = [
                    [float(r["ins_east_m"]), float(r["ins_altitude_m"]), -float(r["ins_north_m"])]
                    for r in trail_rows
                ]
                trail_geo_truth = [[float(r["lat_deg"]), float(r["lon_deg"])] for r in trail_rows]
                trail_geo_ekf = [[float(r["ekf_lat_deg"]), float(r["ekf_lon_deg"])] for r in trail_rows]
                trail_geo_ins = [[float(r["ins_lat_deg"]), float(r["ins_lon_deg"])] for r in trail_rows]
            else:
                trail_truth, trail_ekf, trail_ins = [], [], []
                trail_geo_truth, trail_geo_ekf, trail_geo_ins = [], [], []

            rec["trail_truth"] = trail_truth
            rec["trail_ekf"] = trail_ekf
            rec["trail_ins"] = trail_ins
            rec["trail_geo_truth"] = trail_geo_truth
            rec["trail_geo_ekf"] = trail_geo_ekf
            rec["trail_geo_ins"] = trail_geo_ins
            rec["dt_s"] = float(self.config.dt_s)
            phys_dt = float(getattr(self.config, "physics_dt_s", 1.0 / 120.0))
            n_sub = max(1, int(round(rec["dt_s"] / max(phys_dt, 1e-4))))
            rec["physics_dt_s"] = rec["dt_s"] / float(n_sub)
            q_nb = euler_to_quat_nb(
                float(self.state.euler_rad[0]),
                float(self.state.euler_rad[1]),
                float(self.state.euler_rad[2]),
            )
            rec["quat_nb"] = [float(q_nb[0]), float(q_nb[1]), float(q_nb[2]), float(q_nb[3])]
            rec["p_deg_s"] = float(self.state.rates_body_rad_s[0]) * RAD_TO_DEG
            rec["q_deg_s"] = float(self.state.rates_body_rad_s[1]) * RAD_TO_DEG
            rec["r_deg_s"] = float(self.state.rates_body_rad_s[2]) * RAD_TO_DEG
            rec["ang_accel_p_deg_s2"] = float(self.last_angular_accel_rad_s2[0]) * RAD_TO_DEG
            rec["ang_accel_q_deg_s2"] = float(self.last_angular_accel_rad_s2[1]) * RAD_TO_DEG
            rec["ang_accel_r_deg_s2"] = float(self.last_angular_accel_rad_s2[2]) * RAD_TO_DEG
            rec["alpha_deg"] = float(self.last_aero.alpha_rad) * RAD_TO_DEG if self.last_aero else 0.0
            rec["beta_deg"] = float(self.last_aero.beta_rad) * RAD_TO_DEG if self.last_aero else 0.0
            rec["gnss_enabled"] = bool(self.config.navigation.gnss_enabled)
            rec["mag_map_available"] = bool(self.config.navigation.magnetic_map_available)
            rec["throttle"] = float(self.config.controls.throttle)
            rec["aileron_cmd"] = float(self.config.controls.aileron_cmd)
            rec["elevator_cmd"] = float(self.config.controls.elevator_cmd)
            rec["rudder_cmd"] = float(self.config.controls.rudder_cmd)
            rec["pitch_trim"] = float(self.config.controls.pitch_trim)
            rec["control_sensitivity"] = float(self.config.controls.control_sensitivity)
            rec["auto_level"] = bool(self.config.controls.auto_level)
            rec["last_error"] = self.last_error
            return rec

    def update_live_settings(
        self,
        controls=None,
        environment=None,
        sensors=None,
        navigation=None,
        aircraft=None,
    ) -> None:
        """Update live parameters without resetting the active simulation state."""
        with self._lock:
            if controls is not None:
                self.config.controls = controls
            if environment is not None:
                self.config.environment = environment
            if sensors is not None:
                self.config.sensors = sensors
            if navigation is not None:
                self.config.navigation = navigation
            if aircraft is not None:
                self.config.aircraft = aircraft
