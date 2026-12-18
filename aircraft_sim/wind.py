"""
3D Wind, Turbulence, and Gust Model in the NED Navigation Frame.

Conventions:
- wind_direction_deg is the meteorological direction the wind blows FROM,
  clockwise from True North:
    * 0 deg   -> Wind from North, blowing South  (v_wind_N = -speed, v_wind_E = 0)
    * 90 deg  -> Wind from East,  blowing West   (v_wind_N = 0, v_wind_E = -speed)
    * 180 deg -> Wind from South, blowing North  (v_wind_N = +speed, v_wind_E = 0)
    * 270 deg -> Wind from West,  blowing East   (v_wind_N = 0, v_wind_E = +speed)
- Ground velocity relationship:
    v_ground_ned = v_air_ned + v_wind_ned
  Therefore:
    v_air_ned = v_ground_ned - v_wind_ned
- Headwind / Tailwind / Crosswind decomposition (relative to aircraft heading psi):
    * Forward horizontal unit vector: h_fwd = [cos(psi), sin(psi), 0]
    * Right horizontal unit vector:   h_right = [-sin(psi), cos(psi), 0]
    * Along-track wind = dot(v_wind_ned, h_fwd)
        - Positive -> Tailwind (increases ground speed)
        - Negative -> Headwind (decreases ground speed)
    * Crosswind = dot(v_wind_ned, h_right) (positive blowing toward aircraft's right)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from config import DEG_TO_RAD
from aircraft_sim.models import EnvironmentConfig


@dataclass(frozen=True)
class WindComponents:
    """Instantaneous wind vector and aircraft-relative decomposition."""
    wind_ned_mps: np.ndarray        # Total wind vector [wN, wE, wD] [m/s]
    steady_ned_mps: np.ndarray      # Mean steady wind vector [m/s]
    turbulence_ned_mps: np.ndarray  # Turbulent + gust component [m/s]
    total_speed_mps: float          # ||wind_ned_mps|| [m/s]
    turbulence_mag_mps: float       # ||turbulence_ned_mps|| [m/s]
    headwind_mps: float             # >= 0 when opposing aircraft heading
    tailwind_mps: float             # >= 0 when assisting aircraft heading
    crosswind_mps: float            # Signed crosswind (+ pushing toward right wing)


def steady_wind_vector_ned(wind_speed_mps: float, wind_direction_deg: float) -> np.ndarray:
    """
    Convert meteorological wind speed & FROM-direction [deg] into a NED wind velocity vector [m/s].
    """
    speed = float(max(wind_speed_mps, 0.0))
    # Blowing TO direction is (FROM + 180 deg)
    to_rad = (float(wind_direction_deg) + 180.0) * DEG_TO_RAD
    return np.array([
        speed * np.cos(to_rad),
        speed * np.sin(to_rad),
        0.0,
    ], dtype=float)


def decompose_wind_relative_to_heading(
    wind_ned_mps: np.ndarray,
    heading_rad: float,
) -> tuple[float, float, float]:
    """
    Compute (headwind_mps, tailwind_mps, crosswind_mps) for an aircraft at heading_rad.
    """
    ch, sh = float(np.cos(heading_rad)), float(np.sin(heading_rad))
    w_n, w_e = float(wind_ned_mps[0]), float(wind_ned_mps[1])

    along = w_n * ch + w_e * sh
    cross = -w_n * sh + w_e * ch

    headwind = max(0.0, -along)
    tailwind = max(0.0, along)
    return headwind, tailwind, cross


class WindModel:
    """
    2nd-order smooth Gauss-Markov (filtered OU) turbulence + discrete gust + steady wind generator.
    Avoids frame-to-frame white-noise spikes by low-pass filtering the stochastic OU velocity.
    """

    def __init__(self, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)
        self._turb_raw = np.zeros(3, dtype=float)
        self._turb_ned = np.zeros(3, dtype=float)
        self._steady_curr: np.ndarray | None = None

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._turb_raw = np.zeros(3, dtype=float)
        self._turb_ned = np.zeros(3, dtype=float)
        self._steady_curr = None

    def step(self, dt_s: float, time_s: float, env: EnvironmentConfig) -> np.ndarray:
        """Advance smooth temporally correlated turbulence & steady-wind slew by dt_s."""
        dt = float(max(dt_s, 1e-4))
        steady_target = steady_wind_vector_ned(env.wind_speed_mps, env.wind_direction_deg)
        if self._steady_curr is None:
            self._steady_curr = steady_target.copy()
        else:
            slew_alpha = float(1.0 - np.exp(-dt / 0.6))
            self._steady_curr = self._steady_curr + (steady_target - self._steady_curr) * slew_alpha

        sigma = float(max(env.turbulence_intensity_mps, 0.0))
        tau = float(max(env.turbulence_tau_s, 0.3))

        if sigma == 0.0:
            fade = float(np.exp(-dt / 0.35))
            self._turb_raw *= fade
            self._turb_ned *= fade
        else:
            alpha = float(np.exp(-dt / tau))
            # Vertical turbulence typically ~0.4x horizontal intensity
            sigma_vec = np.array([sigma, sigma, 0.4 * sigma], dtype=float)
            innovation_std = sigma_vec * np.sqrt(max(1.0 - alpha * alpha, 0.0))
            self._turb_raw = alpha * self._turb_raw + self._rng.normal(0.0, 1.0, size=3) * innovation_std
            # 2nd-order low-pass airframe gust filter (tau_lag = 0.45 s) eliminates instantaneous jerk spikes
            lag_alpha = float(1.0 - np.exp(-dt / 0.45))
            self._turb_ned = self._turb_ned + (self._turb_raw - self._turb_ned) * lag_alpha
            max_turb = 3.0 * sigma
            self._turb_ned = np.clip(self._turb_ned, -max_turb, max_turb)

        return self.current_wind_ned(time_s, env)

    def current_wind_ned(self, time_s: float, env: EnvironmentConfig) -> np.ndarray:
        """Evaluate total wind vector [m/s] at current time without advancing stochastic state."""
        steady = (
            self._steady_curr.copy()
            if self._steady_curr is not None
            else steady_wind_vector_ned(env.wind_speed_mps, env.wind_direction_deg)
        )
        gust = np.zeros(3, dtype=float)
        if env.gust_enabled and env.gust_duration_s > 0.0:
            t0 = env.gust_start_s
            t1 = t0 + env.gust_duration_s
            if t0 <= time_s <= t1:
                # Smooth 1 - cos(2*pi*u) gust envelope along steady wind direction (or North if calm)
                u = (time_s - t0) / env.gust_duration_s
                amp = 0.5 * env.gust_peak_mps * (1.0 - np.cos(2.0 * np.pi * u))
                to_rad = (float(env.wind_direction_deg) + 180.0) * DEG_TO_RAD
                gust = np.array([amp * np.cos(to_rad), amp * np.sin(to_rad), 0.0], dtype=float)
        return steady + self._turb_ned + gust

    def evaluate(self, time_s: float, env: EnvironmentConfig, heading_rad: float) -> WindComponents:
        """Return full wind vector and heading-relative breakdown."""
        steady = (
            self._steady_curr.copy()
            if self._steady_curr is not None
            else steady_wind_vector_ned(env.wind_speed_mps, env.wind_direction_deg)
        )
        total = self.current_wind_ned(time_s, env)
        turb_plus_gust = total - steady
        head, tail, cross = decompose_wind_relative_to_heading(total, heading_rad)
        return WindComponents(
            wind_ned_mps=total,
            steady_ned_mps=steady,
            turbulence_ned_mps=turb_plus_gust,
            total_speed_mps=float(np.linalg.norm(total)),
            turbulence_mag_mps=float(np.linalg.norm(turb_plus_gust)),
            headwind_mps=head,
            tailwind_mps=tail,
            crosswind_mps=cross,
        )
