"""
Strapdown Inertial Navigation System (INS) Module.

Pure dead-reckoning mechanization driven solely by noisy/biased IMU accelerometer
and gyroscope measurements. Receives NO barometer, magnetometer, or GNSS updates.
"""

from __future__ import annotations

import numpy as np

from config import (
    STANDARD_GRAVITY,
    euler_kinematic_matrix,
    euler_to_dcm_nb,
    wrap_angle_rad,
    wrap_heading_rad,
)
from aircraft_sim.models import NavEstimate


class StrapdownINS:
    """Standalone 3D Strapdown INS (dead reckoning from IMU measurements only)."""

    def __init__(
        self,
        pos_ned_m: np.ndarray,
        vel_ned_mps: np.ndarray,
        euler_rad: np.ndarray,
    ) -> None:
        self.pos_ned_m = np.asarray(pos_ned_m, dtype=float).copy()
        self.vel_ned_mps = np.asarray(vel_ned_mps, dtype=float).copy()
        self.euler_rad = np.asarray(euler_rad, dtype=float).copy()

    def reset(
        self,
        pos_ned_m: np.ndarray,
        vel_ned_mps: np.ndarray,
        euler_rad: np.ndarray,
    ) -> None:
        self.pos_ned_m = np.asarray(pos_ned_m, dtype=float).copy()
        self.vel_ned_mps = np.asarray(vel_ned_mps, dtype=float).copy()
        self.euler_rad = np.asarray(euler_rad, dtype=float).copy()

    def step(
        self,
        accel_meas_body_mps2: np.ndarray,
        gyro_meas_body_rad_s: np.ndarray,
        dt_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance INS state by dt_s using midpoint attitude and trapezoidal kinematics."""
        dt = float(dt_s)
        r_nb_prev = euler_to_dcm_nb(
            float(self.euler_rad[0]),
            float(self.euler_rad[1]),
            float(self.euler_rad[2]),
        )

        # Integrate attitude via ZYX Euler kinematic matrix
        e_kin = euler_kinematic_matrix(float(self.euler_rad[0]), float(self.euler_rad[1]))
        euler_dot = e_kin @ np.asarray(gyro_meas_body_rad_s, dtype=float)
        euler_mid = self.euler_rad + 0.5 * dt * euler_dot
        e_kin_mid = euler_kinematic_matrix(float(euler_mid[0]), float(euler_mid[1]))
        self.euler_rad = self.euler_rad + dt * (e_kin_mid @ np.asarray(gyro_meas_body_rad_s, dtype=float))

        self.euler_rad[0] = float(wrap_angle_rad(self.euler_rad[0]))
        self.euler_rad[1] = float(np.clip(self.euler_rad[1], -1.48, 1.48))
        self.euler_rad[2] = float(wrap_heading_rad(self.euler_rad[2]))

        r_nb_curr = euler_to_dcm_nb(
            float(self.euler_rad[0]),
            float(self.euler_rad[1]),
            float(self.euler_rad[2]),
        )

        g_ned = np.array([0.0, 0.0, STANDARD_GRAVITY], dtype=float)
        a_prev = r_nb_prev @ accel_meas_body_mps2 + g_ned
        a_curr = r_nb_curr @ accel_meas_body_mps2 + g_ned
        a_avg = 0.5 * (a_prev + a_curr)

        self.pos_ned_m = self.pos_ned_m + self.vel_ned_mps * dt + 0.5 * a_avg * (dt ** 2)
        self.vel_ned_mps = self.vel_ned_mps + a_avg * dt

        return self.pos_ned_m.copy(), self.vel_ned_mps.copy(), self.euler_rad.copy()

    def snapshot(self, true_pos_ned_m: np.ndarray) -> NavEstimate:
        """Build NavEstimate; true_pos_ned_m is used solely to compute display evaluation error."""
        err = float(np.linalg.norm(self.pos_ned_m - true_pos_ned_m))
        return NavEstimate(
            pos_ned_m=self.pos_ned_m.copy(),
            vel_ned_mps=self.vel_ned_mps.copy(),
            euler_rad=self.euler_rad.copy(),
            altitude_m=-float(self.pos_ned_m[2]),
            pos_error_3d_m=err,
            mag_map_used=False,
            mag_accepted=False,
        )
