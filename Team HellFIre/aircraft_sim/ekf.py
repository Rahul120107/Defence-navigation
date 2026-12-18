"""
15-State Error-State Extended Kalman Filter (ES-EKF) for Aircraft Navigation.

Error State (15x1):
    dx = [dp_ned (3), dv_ned (3), dtheta_body (3), d_ba (3), d_bg (3)]^T

Sensor Fusion Modes:
- GNSS ON:  Fuses IMU propagation + Barometer + NV-Center Magnetometer + GNSS pos/vel.
- GNSS OFF: Never accesses ground truth or GNSS. Fuses IMU propagation + Barometer +
            NV-Center Magnetometer (with magnetic map matching ONLY when a valid
            magnetic map AND initial position assumption are available) + optional
            soft airspeed aiding.
"""

from __future__ import annotations

import numpy as np

from config import (
    DEG_TO_RAD,
    NT_TO_TESLA,
    STANDARD_GRAVITY,
    euler_kinematic_matrix,
    euler_to_dcm_nb,
    wrap_angle_rad,
    wrap_heading_rad,
)
from aircraft_sim.magnetic_env import GeomagneticEnvironment
from aircraft_sim.models import (
    EnvironmentConfig,
    NavEstimate,
    NavigationSettings,
    SensorNoiseConfig,
    SensorReadings,
)


def _skew(v: np.ndarray) -> np.ndarray:
    """3x3 skew-symmetric matrix [v]_x such that _skew(v) @ w == np.cross(v, w)."""
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=float)


def _rodrigues_dcm(dtheta: np.ndarray) -> np.ndarray:
    """Small-angle SO(3) rotation matrix exp([dtheta]_x)."""
    angle = float(np.linalg.norm(dtheta))
    if angle < 1e-12:
        return np.eye(3, dtype=float) + _skew(dtheta)
    k = dtheta / angle
    k_skew = _skew(k)
    return np.eye(3, dtype=float) + np.sin(angle) * k_skew + (1.0 - np.cos(angle)) * (k_skew @ k_skew)


def _dcm_nb_to_euler(r_nb: np.ndarray) -> np.ndarray:
    """Extract ZYX Euler angles [roll, pitch, heading] from Body->NED DCM."""
    pitch = float(np.arcsin(np.clip(-r_nb[2, 0], -0.9995, 0.9995)))
    roll = float(np.arctan2(r_nb[2, 1], r_nb[2, 2]))
    heading = float(wrap_heading_rad(np.arctan2(r_nb[1, 0], r_nb[0, 0])))
    return np.array([float(wrap_angle_rad(roll)), pitch, heading], dtype=float)


class NavigationEKF:
    """Separate 15-state Error-State EKF module."""

    def __init__(
        self,
        pos_ned_m: np.ndarray,
        vel_ned_mps: np.ndarray,
        euler_rad: np.ndarray,
        initial_position_known: bool = True,
    ) -> None:
        self.pos_ned_m = np.zeros(3, dtype=float)
        self.vel_ned_mps = np.zeros(3, dtype=float)
        self.euler_rad = np.zeros(3, dtype=float)
        self.accel_bias_mps2 = np.zeros(3, dtype=float)
        self.gyro_bias_rad_s = np.zeros(3, dtype=float)
        self.p_cov = np.eye(15, dtype=float)
        self._last_mag_map_used = False
        self._last_mag_accepted = False
        self.reset(pos_ned_m, vel_ned_mps, euler_rad, initial_position_known)

    def reset(
        self,
        pos_ned_m: np.ndarray,
        vel_ned_mps: np.ndarray,
        euler_rad: np.ndarray,
        initial_position_known: bool = True,
    ) -> None:
        self.pos_ned_m = np.asarray(pos_ned_m, dtype=float).copy()
        self.vel_ned_mps = np.asarray(vel_ned_mps, dtype=float).copy()
        self.euler_rad = np.asarray(euler_rad, dtype=float).copy()
        self.accel_bias_mps2 = np.zeros(3, dtype=float)
        self.gyro_bias_rad_s = np.zeros(3, dtype=float)

        pos_var = 1.5 ** 2 if initial_position_known else 150.0 ** 2
        att_rp_var = (0.5 * DEG_TO_RAD) ** 2 if initial_position_known else (3.0 * DEG_TO_RAD) ** 2
        att_hdg_var = (1.0 * DEG_TO_RAD) ** 2 if initial_position_known else (5.0 * DEG_TO_RAD) ** 2
        self.p_cov = np.diag([
            pos_var, pos_var, 1.5 ** 2,
            0.3 ** 2, 0.3 ** 2, 0.3 ** 2,
            att_rp_var, att_rp_var, att_hdg_var,
            0.05 ** 2, 0.05 ** 2, 0.05 ** 2,
            (0.15 * DEG_TO_RAD) ** 2, (0.15 * DEG_TO_RAD) ** 2, (0.15 * DEG_TO_RAD) ** 2,
        ])
        self._last_mag_map_used = False
        self._last_mag_accepted = False

    def predict(
        self,
        accel_meas_body_mps2: np.ndarray,
        gyro_meas_body_rad_s: np.ndarray,
        dt_s: float,
        sensor_cfg: SensorNoiseConfig,
    ) -> None:
        """Propagate nominal state and 15x15 error covariance using IMU measurements."""
        dt = float(dt_s)
        acc = np.asarray(accel_meas_body_mps2, dtype=float)
        gyr = np.asarray(gyro_meas_body_rad_s, dtype=float)
        if not (np.all(np.isfinite(acc)) and np.all(np.isfinite(gyr)) and np.isfinite(dt) and dt > 0.0):
            return
        f_corr = acc - self.accel_bias_mps2
        w_corr = gyr - self.gyro_bias_rad_s

        r_nb_prev = euler_to_dcm_nb(
            float(self.euler_rad[0]), float(self.euler_rad[1]), float(self.euler_rad[2])
        )

        # Attitude propagation
        e_kin = euler_kinematic_matrix(float(self.euler_rad[0]), float(self.euler_rad[1]))
        euler_mid = self.euler_rad + 0.5 * dt * (e_kin @ w_corr)
        e_kin_mid = euler_kinematic_matrix(float(euler_mid[0]), float(euler_mid[1]))
        self.euler_rad = self.euler_rad + dt * (e_kin_mid @ w_corr)
        self.euler_rad[0] = float(wrap_angle_rad(self.euler_rad[0]))
        self.euler_rad[1] = float(np.clip(self.euler_rad[1], -1.48, 1.48))
        self.euler_rad[2] = float(wrap_heading_rad(self.euler_rad[2]))

        r_nb_curr = euler_to_dcm_nb(
            float(self.euler_rad[0]), float(self.euler_rad[1]), float(self.euler_rad[2])
        )
        g_ned = np.array([0.0, 0.0, STANDARD_GRAVITY], dtype=float)
        a_avg = 0.5 * (r_nb_prev @ f_corr + r_nb_curr @ f_corr) + g_ned

        self.pos_ned_m = self.pos_ned_m + self.vel_ned_mps * dt + 0.5 * a_avg * (dt ** 2)
        self.vel_ned_mps = self.vel_ned_mps + a_avg * dt

        # Continuous-time linearized error dynamics F_c
        f_c = np.zeros((15, 15), dtype=float)
        f_c[0:3, 3:6] = np.eye(3, dtype=float)
        f_c[3:6, 6:9] = -r_nb_curr @ _skew(f_corr)
        f_c[3:6, 9:12] = -r_nb_curr
        f_c[6:9, 6:9] = -_skew(w_corr)
        f_c[6:9, 12:15] = -np.eye(3, dtype=float)

        phi = np.eye(15, dtype=float) + f_c * dt + 0.5 * (f_c @ f_c) * (dt ** 2)

        acc_var = max(sensor_cfg.accel_noise_std_mps2, 0.02) ** 2
        gyr_var = (max(sensor_cfg.gyro_noise_std_deg_s, 0.02) * DEG_TO_RAD) ** 2
        q_mat = np.zeros((15, 15), dtype=float)
        q_mat[3:6, 3:6] = np.eye(3) * acc_var * dt
        q_mat[6:9, 6:9] = np.eye(3) * gyr_var * dt
        q_mat[9:12, 9:12] = np.eye(3) * (3.0e-4 ** 2) * dt
        q_mat[12:15, 12:15] = np.eye(3) * (3.0e-5 ** 2) * dt

        self.p_cov = phi @ self.p_cov @ phi.T + q_mat
        self.p_cov = 0.5 * (self.p_cov + self.p_cov.T)
        if not np.all(np.isfinite(self.p_cov)):
            self.reset(self.pos_ned_m, self.vel_ned_mps, self.euler_rad, initial_position_known=True)

    def _apply_kalman_update(
        self,
        residual: np.ndarray,
        h_mat: np.ndarray,
        r_mat: np.ndarray,
        chi2_gate: float | None = None,
    ) -> bool:
        """Standard Joseph-form EKF measurement update + error-state injection."""
        if not (np.all(np.isfinite(residual)) and np.all(np.isfinite(h_mat)) and np.all(np.isfinite(r_mat))):
            return False

        s_mat = h_mat @ self.p_cov @ h_mat.T + r_mat
        s_mat = 0.5 * (s_mat + s_mat.T)
        try:
            s_inv = np.linalg.inv(s_mat)
        except np.linalg.LinAlgError:
            return False

        if chi2_gate is not None:
            nis = float(residual.T @ s_inv @ residual)
            if (not np.isfinite(nis)) or nis > chi2_gate:
                return False

        k_gain = self.p_cov @ h_mat.T @ s_inv
        dx = k_gain @ residual
        if not np.all(np.isfinite(dx)):
            return False

        i_kh = np.eye(15, dtype=float) - k_gain @ h_mat
        p_next = i_kh @ self.p_cov @ i_kh.T + k_gain @ r_mat @ k_gain.T
        p_next = 0.5 * (p_next + p_next.T)
        if not np.all(np.isfinite(p_next)):
            return False
        # Enforce positive diagonal covariance floor to prevent numerical collapse
        diag_idx = np.diag_indices(15)
        p_next[diag_idx] = np.clip(p_next[diag_idx], 1e-12, 1e8)
        self.p_cov = p_next

        # Inject error state into nominal state
        self.pos_ned_m += dx[0:3]
        self.vel_ned_mps += dx[3:6]

        r_nb = euler_to_dcm_nb(
            float(self.euler_rad[0]), float(self.euler_rad[1]), float(self.euler_rad[2])
        )
        r_nb_upd = r_nb @ _rodrigues_dcm(dx[6:9])
        self.euler_rad = _dcm_nb_to_euler(r_nb_upd)

        self.accel_bias_mps2 = np.clip(self.accel_bias_mps2 + dx[9:12], -2.0, 2.0)
        self.gyro_bias_rad_s = np.clip(self.gyro_bias_rad_s + dx[12:15], -0.2, 0.2)
        return True

    def update_barometer(self, baro_altitude_m: float, sensor_cfg: SensorNoiseConfig) -> None:
        """Update Down position using barometric altitude (p_D = -altitude)."""
        h_mat = np.zeros((1, 15), dtype=float)
        h_mat[0, 2] = 1.0
        z_down = -float(baro_altitude_m)
        residual = np.array([z_down - float(self.pos_ned_m[2])], dtype=float)
        # Approximate barometric altitude noise (~0.085 m/Pa near sea level)
        alt_std = max(sensor_cfg.baro_noise_std_pa * 0.085, 0.25)
        r_mat = np.array([[alt_std ** 2]], dtype=float)
        self._apply_kalman_update(residual, h_mat, r_mat, chi2_gate=25.0)

    def update_airspeed(
        self,
        airspeed_meas_mps: float,
        env_cfg: EnvironmentConfig,
        sensor_cfg: SensorNoiseConfig,
    ) -> None:
        """
        Soft velocity aiding from Pitot airspeed along estimated body forward axis,
        accounting for unknown/uncompensated wind variance in measurement noise R.
        """
        r_nb = euler_to_dcm_nb(
            float(self.euler_rad[0]), float(self.euler_rad[1]), float(self.euler_rad[2])
        )
        fwd_ned = r_nb[:, 0]
        v_fwd_est = float(np.dot(fwd_ned, self.vel_ned_mps))
        residual = np.array([float(airspeed_meas_mps) - v_fwd_est], dtype=float)

        h_mat = np.zeros((1, 15), dtype=float)
        h_mat[0, 3:6] = fwd_ned

        # Include wind + turbulence allowance so airspeed aiding bounds runaway velocity
        # without introducing steady bias during crosswinds/headwinds.
        wind_unc = max(env_cfg.wind_speed_mps * 1.5, 4.5) + env_cfg.turbulence_intensity_mps
        sigma_va = np.hypot(max(sensor_cfg.airspeed_noise_std_mps, 0.3), wind_unc)
        r_mat = np.array([[sigma_va ** 2]], dtype=float)
        self._apply_kalman_update(residual, h_mat, r_mat, chi2_gate=16.0)

    def update_nv_magnetometer(
        self,
        nv_mag_body_tesla: np.ndarray,
        mag_env: GeomagneticEnvironment,
        env_cfg: EnvironmentConfig,
        sensor_cfg: SensorNoiseConfig,
        nav_cfg: NavigationSettings,
    ) -> None:
        """
        Fuse 3-axis NV-center quantum magnetometer measurement.
        Uses full spatial magnetic map matching ONLY when magnetic_map_available AND
        initial_position_known are True; otherwise uses background field for attitude only.
        """
        r_nb = euler_to_dcm_nb(
            float(self.euler_rad[0]), float(self.euler_rad[1]), float(self.euler_rad[2])
        )
        b_meas_ned_est = r_nb @ np.asarray(nv_mag_body_tesla, dtype=float)

        use_map_matching = bool(nav_cfg.magnetic_map_available and nav_cfg.initial_position_known)
        self._last_mag_map_used = use_map_matching

        h_mat = np.zeros((3, 15), dtype=float)
        h_mat[:, 6:9] = r_nb @ _skew(np.asarray(nv_mag_body_tesla, dtype=float))

        if use_map_matching:
            b_ref_ned = mag_env.field_reference_map_ned(self.pos_ned_m, env_cfg)
            jac_pos = mag_env.map_spatial_jacobian_ned(self.pos_ned_m, env_cfg)
            h_mat[:, 0:3] = jac_pos
            sigma_mag = max(sensor_cfg.nv_noise_std_nt, 1.5) * NT_TO_TESLA
            # Scale slightly to reflect map interpolation tolerance
            r_mat = np.eye(3, dtype=float) * ((sigma_mag * 2.5) ** 2)
        else:
            # No surveyed map or unknown initial location: attitude/heading stabilization only
            b_ref_ned = mag_env.background_field_ned(env_cfg)
            # Inflate measurement noise to absorb unmodeled local anomalies
            r_mat = np.eye(3, dtype=float) * ((2.5e-6) ** 2)

        residual = b_meas_ned_est - b_ref_ned
        accepted = self._apply_kalman_update(residual, h_mat, r_mat, chi2_gate=25.0)
        self._last_mag_accepted = accepted

    def update_gnss(
        self,
        gnss_pos_ned_m: np.ndarray,
        gnss_vel_ned_mps: np.ndarray,
        sensor_cfg: SensorNoiseConfig,
    ) -> None:
        """Update position and velocity using GNSS measurements (ONLY when GNSS is ON)."""
        h_mat = np.zeros((6, 15), dtype=float)
        h_mat[0:3, 0:3] = np.eye(3, dtype=float)
        h_mat[3:6, 3:6] = np.eye(3, dtype=float)

        residual = np.concatenate([
            np.asarray(gnss_pos_ned_m, dtype=float) - self.pos_ned_m,
            np.asarray(gnss_vel_ned_mps, dtype=float) - self.vel_ned_mps,
        ])
        pos_var = max(sensor_cfg.gnss_pos_noise_std_m, 0.2) ** 2
        vel_var = max(sensor_cfg.gnss_vel_noise_std_mps, 0.05) ** 2
        r_mat = np.diag([pos_var, pos_var, pos_var, vel_var, vel_var, vel_var])
        self._apply_kalman_update(residual, h_mat, r_mat, chi2_gate=None)

    def step(
        self,
        readings: SensorReadings,
        dt_s: float,
        mag_env: GeomagneticEnvironment,
        env_cfg: EnvironmentConfig,
        sensor_cfg: SensorNoiseConfig,
        nav_cfg: NavigationSettings,
    ) -> None:
        """Run one complete EKF prediction + available sensor update cycle."""
        self.predict(readings.accel_body_mps2, readings.gyro_body_rad_s, dt_s, sensor_cfg)
        self.update_barometer(readings.baro_altitude_m, sensor_cfg)

        if nav_cfg.enable_airspeed_aiding:
            self.update_airspeed(readings.airspeed_meas_mps, env_cfg, sensor_cfg)

        self.update_nv_magnetometer(
            readings.nv_mag_body_tesla, mag_env, env_cfg, sensor_cfg, nav_cfg
        )

        # GNSS update strictly gated by gnss_enabled and sensor availability
        if (
            nav_cfg.gnss_enabled
            and readings.gnss_pos_ned_m is not None
            and readings.gnss_vel_ned_mps is not None
        ):
            self.update_gnss(readings.gnss_pos_ned_m, readings.gnss_vel_ned_mps, sensor_cfg)

    def snapshot(self, true_pos_ned_m: np.ndarray) -> NavEstimate:
        """Build NavEstimate; true_pos_ned_m is used solely for evaluation display error."""
        err = float(np.linalg.norm(self.pos_ned_m - true_pos_ned_m))
        return NavEstimate(
            pos_ned_m=self.pos_ned_m.copy(),
            vel_ned_mps=self.vel_ned_mps.copy(),
            euler_rad=self.euler_rad.copy(),
            altitude_m=-float(self.pos_ned_m[2]),
            pos_error_3d_m=err,
            mag_map_used=self._last_mag_map_used,
            mag_accepted=self._last_mag_accepted,
        )
