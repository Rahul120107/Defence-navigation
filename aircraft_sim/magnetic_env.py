"""
3D Geomagnetic Field Environment and Surveyed Reference Map Model (NED Frame).

Provides:
- Configurable geomagnetic background vector (magnitude, inclination, declination)
- Spatial geological gradient (nT/m)
- Deterministic 3D dipole crustal magnetic anomalies (for magnetic map matching)
- Separate reference map query & numerical spatial Jacobian for EKF map matching
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from config import DEG_TO_RAD, NT_TO_TESLA, UT_TO_TESLA
from aircraft_sim.models import EnvironmentConfig


@dataclass(frozen=True)
class MagneticDipoleAnomaly:
    """Subsurface crustal magnetic dipole source in NED coordinates."""
    position_ned_m: np.ndarray
    moment_scale_t_m3: np.ndarray   # (mu0 / 4pi) * magnetic moment vector [T * m^3]


def _default_crustal_anomalies() -> list[MagneticDipoleAnomaly]:
    """Deterministic surveyed crustal anomaly sources around the flight corridor."""
    return [
        MagneticDipoleAnomaly(
            position_ned_m=np.array([180.0, 90.0, 220.0], dtype=float),
            moment_scale_t_m3=np.array([18.0, -10.0, 25.0], dtype=float),
        ),
        MagneticDipoleAnomaly(
            position_ned_m=np.array([420.0, -140.0, 260.0], dtype=float),
            moment_scale_t_m3=np.array([-22.0, 14.0, 30.0], dtype=float),
        ),
        MagneticDipoleAnomaly(
            position_ned_m=np.array([-120.0, 210.0, 240.0], dtype=float),
            moment_scale_t_m3=np.array([14.0, 16.0, -18.0], dtype=float),
        ),
        MagneticDipoleAnomaly(
            position_ned_m=np.array([650.0, 180.0, 280.0], dtype=float),
            moment_scale_t_m3=np.array([26.0, -18.0, 22.0], dtype=float),
        ),
    ]


class GeomagneticEnvironment:
    """
    3D Geomagnetic field model in NED coordinates (SI units: Tesla).
    Separates ground-truth evaluation from the pre-surveyed reference map.
    """

    def __init__(self) -> None:
        self._anomalies = _default_crustal_anomalies()

    @staticmethod
    def background_field_ned(env: EnvironmentConfig) -> np.ndarray:
        """Compute background geomagnetic field vector [B_N, B_E, B_D] in Tesla."""
        b_mag_t = float(max(env.mag_field_strength_ut, 0.0)) * UT_TO_TESLA
        inc = float(env.mag_inclination_deg) * DEG_TO_RAD
        dec = float(env.mag_declination_deg) * DEG_TO_RAD

        b_horiz = b_mag_t * np.cos(inc)
        return np.array([
            b_horiz * np.cos(dec),
            b_horiz * np.sin(dec),
            b_mag_t * np.sin(inc),
        ], dtype=float)

    def _dipole_sum(self, pos_ned_m: np.ndarray, env: EnvironmentConfig) -> np.ndarray:
        if not env.enable_mag_anomalies:
            return np.zeros(3, dtype=float)
        total = np.zeros(3, dtype=float)
        for src in self._anomalies:
            r = pos_ned_m - src.position_ned_m
            r_norm = float(np.linalg.norm(r))
            r_eff = max(r_norm, 25.0)
            r_hat = r / r_eff if r_norm > 1e-6 else np.array([0.0, 0.0, -1.0])
            m = src.moment_scale_t_m3
            # Dipole field: (3 (m.r_hat) r_hat - m) / r^3
            total += (3.0 * float(np.dot(m, r_hat)) * r_hat - m) / (r_eff ** 3)
        return total

    def _spatial_gradient_term(self, pos_ned_m: np.ndarray, env: EnvironmentConfig) -> np.ndarray:
        """
        Smooth regional South India geomagnetic latitude/longitude variation PLUS
        surveyed linear geological gradient in NED around origin [T].
        """
        # Regional geomagnetic dipole variation across South India (~0.4 uT/deg lat, ~1.8 deg inc/deg lat)
        lat_shift_deg = float(pos_ned_m[0]) / 111000.0
        lon_shift_deg = float(pos_ned_m[1]) / 108000.0
        b_regional = np.array([
            -0.25e-6 * lat_shift_deg + 0.08e-6 * lon_shift_deg,
            0.12e-6 * lat_shift_deg - 0.15e-6 * lon_shift_deg,
            1.45e-6 * lat_shift_deg + 0.05e-6 * lon_shift_deg,
        ], dtype=float)

        grad_mag_t_m = float(env.mag_gradient_nt_per_m) * NT_TO_TESLA
        # Directionally distinct spatial gradient matrix so 2D/3D positions carry unique signatures
        grad_matrix = grad_mag_t_m * np.array([
            [0.80, -0.45, 0.25],
            [-0.40, 0.75, -0.20],
            [0.30, 0.35, 0.65],
        ], dtype=float)
        return b_regional + grad_matrix @ pos_ned_m

    def field_reference_map_ned(self, pos_ned_m: np.ndarray, env: EnvironmentConfig) -> np.ndarray:
        """
        Query the pre-surveyed magnetic reference map B_map(p) [Tesla] at position pos_ned_m.
        Used by EKF magnetic map matching (using estimated position, NOT ground truth).
        """
        pos = np.asarray(pos_ned_m, dtype=float)
        return (
            self.background_field_ned(env)
            + self._spatial_gradient_term(pos, env)
            + self._dipole_sum(pos, env)
        )

    def field_truth_ned(self, pos_ned_m: np.ndarray, env: EnvironmentConfig) -> np.ndarray:
        """
        Evaluate true physical magnetic field [Tesla] at true aircraft position.
        Includes background field, geological gradient, and crustal anomalies.
        """
        return self.field_reference_map_ned(pos_ned_m, env)

    def map_spatial_jacobian_ned(
        self,
        pos_ned_m: np.ndarray,
        env: EnvironmentConfig,
        eps_m: float = 1.0,
    ) -> np.ndarray:
        """
        Central-difference Jacobian dB_map/dpos (3x3) [Tesla/m] for EKF measurement updates.
        """
        jac = np.zeros((3, 3), dtype=float)
        for axis in range(3):
            delta = np.zeros(3, dtype=float)
            delta[axis] = eps_m
            b_plus = self.field_reference_map_ned(pos_ned_m + delta, env)
            b_minus = self.field_reference_map_ned(pos_ned_m - delta, env)
            jac[:, axis] = (b_plus - b_minus) / (2.0 * eps_m)
        return jac
