"""
Central configuration, physical constants, and shared math utilities for the
NV-Center Quantum Magnetometry GNSS-Denied Navigation Simulation.

Coordinate System Convention (Strictly Enforced Across All Modules):
- Navigation frame (n): NED (North-East-Down)
    - X = North [m]
    - Y = East  [m]
    - Z = Down  [m]  (Underwater depth = +Z; Airspace altitude = -Z)
- Body frame (b): FRD (Forward-Right-Down)
- Euler angles (ZYX / 3-2-1 intrinsic):
    - roll (phi)     [rad] around Forward axis
    - pitch (theta)  [rad] around Right axis (nose up > 0)
    - heading (psi)  [rad] around Down axis (0 = North, +pi/2 = East)
- Units: Pure SI throughout (m, s, rad, kg, T, Hz, K) unless explicitly labeled.

DISCLAIMER: This is a simulation-based research software package.
All sensor outputs, magnetic maps, and trajectories are mathematically simulated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Fundamental Physical & Unit Conversion Constants (SI)
# ---------------------------------------------------------------------------
PLANCK_H = 6.62607015e-34               # J * s
BOHR_MAGNETON = 9.2740100783e-24        # J / T
NV_G_FACTOR = 2.0028                    # Electron g-factor in diamond NV-
# Electron gyromagnetic ratio: gamma_e = g_e * mu_B / h ~= 28.024951 GHz/T
NV_GAMMA_E_HZ_PER_T = (NV_G_FACTOR * BOHR_MAGNETON) / PLANCK_H  # ~2.8025e10 Hz/T
NV_ZERO_FIELD_D_HZ = 2.87e9             # 2.87 GHz at room temperature (~298 K)
NV_TEMP_COEFF_HZ_PER_K = -74.2e3        # dD/dT ~= -74.2 kHz/K around 298 K
MU_0 = 4.0e-7 * np.pi                   # Vacuum permeability [T*m/A]
STANDARD_GRAVITY = 9.80665              # m/s^2 (Downward along +Z in NED)
SEAWATER_DENSITY = 1025.0               # kg/m^3
ATM_PRESSURE_PA = 101325.0              # Pa (sea level standard)

TESLA_TO_UT = 1.0e6
TESLA_TO_NT = 1.0e9
UT_TO_TESLA = 1.0e-6
NT_TO_TESLA = 1.0e-9
DEG_TO_RAD = np.pi / 180.0
RAD_TO_DEG = 180.0 / np.pi


# ---------------------------------------------------------------------------
# Shared Attitude & Angle Utilities (Single Source of Truth)
# ---------------------------------------------------------------------------
def wrap_angle_rad(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians to (-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def wrap_heading_rad(heading: float | np.ndarray) -> float | np.ndarray:
    """Wrap heading angle(s) in radians to [0, 2*pi)."""
    return np.mod(heading, 2.0 * np.pi)


def euler_to_dcm_nb(roll: float, pitch: float, heading: float) -> np.ndarray:
    """
    Compute Direction Cosine Matrix R_nb (Body -> NED) using ZYX (heading, pitch, roll)
    aerospace convention.

    A vector v_body transforms to NED via: v_ned = R_nb @ v_body.
    """
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(heading), np.sin(heading)

    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ], dtype=float)


def euler_to_dcm_bn(roll: float, pitch: float, heading: float) -> np.ndarray:
    """Compute Direction Cosine Matrix R_bn (NED -> Body) = R_nb^T."""
    return euler_to_dcm_nb(roll, pitch, heading).T


def euler_kinematic_matrix(roll: float, pitch: float) -> np.ndarray:
    """
    Transformation matrix E(roll, pitch) mapping body angular rates [p, q, r]^T
    to Euler angle derivatives [roll_dot, pitch_dot, heading_dot]^T.
    Clamps cos(pitch) away from 0 to avoid gimbal lock singularity.
    """
    sr, cr = np.sin(roll), np.cos(roll)
    cp = np.cos(pitch)
    if abs(cp) < 1e-4:
        cp = 1e-4 if cp >= 0 else -1e-4
    tp = np.tan(pitch)

    return np.array([
        [1.0, sr * tp,  cr * tp],
        [0.0, cr,      -sr],
        [0.0, sr / cp,  cr / cp],
    ], dtype=float)


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class NVCenterConfig:
    """Configurable parameters for the Diamond NV-Center Quantum Magnetometer."""
    zero_field_splitting_hz: float = NV_ZERO_FIELD_D_HZ
    strain_splitting_hz: float = 1.2e6            # Local crystal strain E [Hz]
    temperature_k: float = 298.15                 # Diamond temperature [K]
    linewidth_fwhm_hz: float = 3.5e6              # ODMR Lorentzian FWHM [Hz]
    odmr_contrast: float = 0.05                   # Fractional fluorescence dip (5%)
    photon_rate_hz: float = 2.0e13                # Collected fluorescence photons/s
    bias_field_tesla: Tuple[float, float, float] = (1.2e-4, 0.8e-4, 0.5e-4)  # ~153 uT bias
    sample_rate_hz: float = 50.0                  # Vector magnetometer output rate [Hz]
    white_noise_tesla: float = 1.5e-9             # Effective 1-sigma vector noise @ 50 Hz (1.5 nT)
    bias_stability_tesla: float = 2.0e-10         # Ultra-low quantum bias drift (0.2 nT)
    scale_factor_error: float = 1.0e-4            # 0.01% calibration residual


@dataclass
class ConventionalMagConfig:
    """Configurable parameters for a classical fluxgate/MEMS magnetometer baseline."""
    sample_rate_hz: float = 50.0
    white_noise_tesla: float = 4.5e-8             # 45 nT 1-sigma noise
    initial_bias_tesla: Tuple[float, float, float] = (3.5e-7, -2.8e-7, 4.0e-7)  # ~350 nT hard-iron
    bias_random_walk_tesla_sqrt_s: float = 8.0e-9 # Thermal/hysteresis drift
    scale_factor_error: float = 0.015             # 1.5% soft-iron/scale error


@dataclass
class MagneticFieldConfig:
    """Configurable Earth magnetic field, anomaly, and disturbance parameters."""
    use_igrf: bool = True                         # Try ppigrf; fallback to synthetic if disabled/unavailable
    origin_lat_deg: float = 15.0                  # Geodetic origin latitude [deg]
    origin_lon_deg: float = 73.5                  # Geodetic origin longitude [deg] (e.g., Arabian Sea/coast)
    origin_alt_m: float = 0.0                     # Reference altitude [m]
    decimal_year: float = 2026.5                  # Epoch year for IGRF
    spatial_gradient_t_per_m: Tuple[float, float, float] = (1.5e-8, -1.2e-8, 0.8e-8)  # 15 nT/m geological gradient
    enable_anomalies: bool = True
    enable_disturbances: bool = True
    disturbance_peak_tesla: float = 2.5e-6        # Transient local interference (2.5 uT)


@dataclass
class IMUConfig:
    """Tactical/industrial MEMS IMU error parameters (SI units)."""
    sample_rate_hz: float = 50.0
    accel_noise_density: float = 0.015            # m/s^2 / sqrt(Hz)
    accel_bias_init: Tuple[float, float, float] = (0.04, -0.03, 0.025)  # m/s^2
    accel_bias_instability: float = 1.5e-4        # m/s^2 / sqrt(s) random walk
    gyro_noise_density: float = 0.0012            # rad/s / sqrt(Hz) (~0.07 deg/s/rtHz)
    gyro_bias_init: Tuple[float, float, float] = (0.0025, -0.0020, 0.0030)  # rad/s (~0.17 deg/s)
    gyro_bias_instability: float = 2.0e-5         # rad/s / sqrt(s)


@dataclass
class SupportingSensorsConfig:
    """Configurable parameters for DVL, Depth/Pressure, Barometer, LiDAR/Camera/Sonar."""
    dvl_rate_hz: float = 5.0
    dvl_noise_mps: float = 0.025
    dvl_bias_mps: Tuple[float, float, float] = (0.01, -0.008, 0.005)
    depth_rate_hz: float = 10.0
    depth_noise_m: float = 0.12
    baro_rate_hz: float = 10.0
    baro_noise_m: float = 0.35
    ranging_rate_hz: float = 5.0                  # Camera/LiDAR/Sonar optical/acoustic velocity or Z aiding
    ranging_vel_noise_mps: float = 0.04
    enable_dropout: bool = False                  # Simulate temporary sensor blackout
    dropout_start_s: float = 40.0
    dropout_duration_s: float = 15.0


@dataclass
class VehicleMotionConfig:
    """Vehicle trajectory and environment setup."""
    environment: str = "underwater"               # "underwater" or "airspace"
    vehicle_type: str = "AUV"                     # "AUV", "ROV", or "UAV"
    trajectory_pattern: str = "curved_3d"         # "straight", "turning", "curved_3d", "lawnmower"
    duration_s: float = 120.0
    dt_s: float = 0.02                            # 50 Hz core simulation step
    speed_mps: float = 3.5                        # Nominal forward speed
    initial_depth_or_alt_m: float = 50.0          # Depth (>0) in underwater, Altitude (>0) in airspace


@dataclass
class SimulationConfig:
    """Top-level configuration combining all simulation modules."""
    seed: int = 42
    nv_center: NVCenterConfig = field(default_factory=NVCenterConfig)
    conv_mag: ConventionalMagConfig = field(default_factory=ConventionalMagConfig)
    magnetic_field: MagneticFieldConfig = field(default_factory=MagneticFieldConfig)
    imu: IMUConfig = field(default_factory=IMUConfig)
    supporting: SupportingSensorsConfig = field(default_factory=SupportingSensorsConfig)
    vehicle: VehicleMotionConfig = field(default_factory=VehicleMotionConfig)
    use_ukf: bool = False                         # Optional UKF comparison alongside EKF
    mag_gating_threshold: float = 16.27           # 3-DOF chi-squared 99.9% outlier gate
