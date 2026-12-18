"""
Virtual Sensor Suite: IMU, Barometer, Airspeed Sensor, NV-Center Quantum Magnetometer, and GNSS.

NV-Center Quantum Magnetometer Pipeline (Part F):
  Aircraft position & attitude
  -> Environmental magnetic field model (B_ned_true)
  -> Sensor-frame rotation & bias magnet (B_total_diamond = R_bn @ B_ned + B_bias)
  -> Projection along 4 <111> NV axes & Spin-1 Hamiltonian eigenvalues
  -> Virtual CW-ODMR fluorescence spectrum generation (Lorentzian dips + shot noise)
  -> Resonance frequency extraction & 3D magnetic vector estimation (B_nv_meas_body)
  -> Navigation EKF fusion

Key Physical Principles:
- Sensors NEVER copy ground-truth position or truth states directly; each sensor models
  physical transduction, bias, scale/thermal effects, and reproducible Gaussian noise.
- GNSS receiver outputs None when GNSS is OFF.
"""

from __future__ import annotations

import numpy as np

from config import (
    DEG_TO_RAD,
    NT_TO_TESLA,
    NV_GAMMA_E_HZ_PER_T,
    NV_TEMP_COEFF_HZ_PER_K,
    NV_ZERO_FIELD_D_HZ,
    STANDARD_GRAVITY,
    TESLA_TO_NT,
    TESLA_TO_UT,
    euler_to_dcm_bn,
)
from aircraft_sim.atmosphere import compute_atmosphere, pressure_to_barometric_altitude
from aircraft_sim.models import (
    AircraftState,
    EnvironmentConfig,
    SensorNoiseConfig,
    SensorReadings,
)

# Four tetrahedral <111> crystallographic NV-center axes (unit vectors in sensor/body frame)
NV_AXES_111 = np.array([
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
], dtype=float) / np.sqrt(3.0)

_NV_PINV = np.linalg.pinv(NV_AXES_111)

# Spin-1 matrices (dimensionless, hbar = 1 in frequency units)
_SX = (1.0 / np.sqrt(2.0)) * np.array([
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
], dtype=complex)
_SZ = np.diag([1.0, 0.0, -1.0]).astype(complex)
_SZ2_MINUS_2_3 = _SZ @ _SZ - (2.0 / 3.0) * np.eye(3, dtype=complex)
_SX2_MINUS_SY2 = np.array([
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
], dtype=complex)


def effective_zero_field_splitting_hz(temperature_k: float) -> float:
    """D(T) = D_0 + (dD/dT) * (T - 298.15 K) [Hz]."""
    return NV_ZERO_FIELD_D_HZ + NV_TEMP_COEFF_HZ_PER_K * (float(temperature_k) - 298.15)


def solve_nv_odmr_transitions_hz(
    b_sensor_tesla: np.ndarray,
    d_hz: float,
    e_strain_hz: float = 1.2e6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve the 3x3 Spin-1 Hamiltonian across all 4 <111> NV axes:
        H_k / h = D*(S_z^2 - 2/3 I) + E*(S_x^2 - S_y^2) + gamma_e*(B_par*S_z + B_perp*S_x)
    Returns:
        freqs_hz: shape (4, 2) array of [f_minus, f_plus] transitions per axis [Hz]
        splittings_hz: shape (4,) array of (f_plus - f_minus) Zeeman splittings [Hz]
    """
    freqs = np.zeros((4, 2), dtype=float)
    base_h = d_hz * _SZ2_MINUS_2_3 + e_strain_hz * _SX2_MINUS_SY2

    for k in range(4):
        axis = NV_AXES_111[k]
        b_par = float(np.dot(b_sensor_tesla, axis))
        b_perp = float(np.linalg.norm(b_sensor_tesla - b_par * axis))

        h_k = base_h + NV_GAMMA_E_HZ_PER_T * (b_par * _SZ + b_perp * _SX)
        eigvals = np.linalg.eigvalsh(h_k)  # Sorted e0 <= e1 <= e2
        freqs[k, 0] = eigvals[1] - eigvals[0]
        freqs[k, 1] = eigvals[2] - eigvals[0]

    splittings = freqs[:, 1] - freqs[:, 0]
    return freqs, splittings


def simulate_odmr_spectrum_curve(
    odmr_freqs_ghz: np.ndarray,
    linewidth_fwhm_mhz: float = 3.5,
    contrast: float = 0.05,
    span_mhz: float = 18.0,
    n_points: int = 240,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate normalized CW-ODMR fluorescence spectrum around transition peaks [GHz].
    Supports configurable Lorentzian FWHM, contrast, and photon-shot fluorescence noise.
    """
    f_min = float(np.min(odmr_freqs_ghz)) - span_mhz * 1e-3
    f_max = float(np.max(odmr_freqs_ghz)) + span_mhz * 1e-3
    freq_grid_ghz = np.linspace(f_min, f_max, n_points)
    half_gamma_ghz = max(0.5 * (linewidth_fwhm_mhz * 1e-3), 1e-4)

    flat_peaks = np.asarray(odmr_freqs_ghz, dtype=float).ravel()
    weight = contrast / max(len(flat_peaks) / 2.0, 1.0)
    dip = np.zeros_like(freq_grid_ghz)
    for f_res in flat_peaks:
        dip += weight * (half_gamma_ghz ** 2) / ((freq_grid_ghz - f_res) ** 2 + half_gamma_ghz ** 2)

    fluorescence = np.clip(1.0 - dip, 0.55, 1.05)
    if noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng(0)
        fluorescence = fluorescence + gen.normal(0.0, noise_std, size=n_points)
    return freq_grid_ghz, fluorescence


def _extract_peak_from_local_fluorescence(
    f_center_hz: float,
    linewidth_hz: float,
    contrast: float,
    freq_sigma_hz: float,
    rng: np.random.Generator,
) -> float:
    """
    Simulate a local CW-ODMR fluorescence scan around f_center_hz, add photon-shot
    fluorescence noise calibrated to freq_sigma_hz, and estimate resonance dip center
    via parabolic interpolation around the fluorescence minimum.
    """
    half_w = 0.5 * linewidth_hz
    offsets = np.linspace(-half_w, half_w, 13)
    lor = (half_w ** 2) / (offsets ** 2 + half_w ** 2)
    fluor_clean = 1.0 - contrast * lor
    # Calibrate fluorescence noise to yield ~freq_sigma_hz dip centroid precision
    fluor_noise_std = max(contrast * (freq_sigma_hz / max(half_w, 1.0)) * 0.85, 1e-6)
    fluor_noisy = fluor_clean + rng.normal(0.0, fluor_noise_std, size=len(offsets))

    idx_min = int(np.argmin(fluor_noisy))
    if 0 < idx_min < len(offsets) - 1:
        y0, y1, y2 = fluor_noisy[idx_min - 1], fluor_noisy[idx_min], fluor_noisy[idx_min + 1]
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            delta_idx = float(np.clip((y0 - y2) / denom, -0.5, 0.5))
            step = offsets[1] - offsets[0]
            return f_center_hz + offsets[idx_min] + delta_idx * step
    return f_center_hz + offsets[idx_min]


class VirtualSensorSuite:
    """
    Reproducible virtual sensor suite producing noisy, biased physical measurements
    from the simulation's true state at every step.
    """

    def __init__(self, seed: int = 42, sensor_cfg: SensorNoiseConfig | None = None) -> None:
        self._rng = np.random.default_rng(seed + 1009)
        self._accel_bias = np.zeros(3, dtype=float)
        self._gyro_bias = np.zeros(3, dtype=float)
        self._nv_bias_t = np.zeros(3, dtype=float)
        # Permanent bias magnet on diamond head so all 4 <111> projections remain >115 uT
        self._nv_bias_field_t = np.array([400e-6, 150e-6, 50e-6], dtype=float)
        self._nv_bias_proj_t = NV_AXES_111 @ self._nv_bias_field_t
        if sensor_cfg is not None:
            self.reset(seed, sensor_cfg)

    def reset(self, seed: int, sensor_cfg: SensorNoiseConfig) -> None:
        self._rng = np.random.default_rng(seed + 1009)
        accel_dir = np.array([1.0, -0.75, 0.60], dtype=float)
        gyro_dir = np.array([1.0, -0.80, 1.10], dtype=float)
        self._accel_bias = sensor_cfg.accel_bias_mps2 * accel_dir
        self._gyro_bias = (sensor_cfg.gyro_bias_deg_s * DEG_TO_RAD) * gyro_dir
        self._nv_bias_t = self._rng.normal(0.0, 0.2e-9, size=3)

    def _estimate_3d_field_from_splittings(
        self,
        splittings_meas_hz: np.ndarray,
        d_eff_hz: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Invert measured Zeeman splittings from the 4 NV axes into 3D body-frame
        external magnetic field (subtracting bias magnet) via Gauss-Newton refinement
        on the Spin-1 Hamiltonian so transverse Zeeman shifts are accurately modeled.
        """
        signs = np.sign(self._nv_bias_proj_t)
        b_par_total_init = signs * (splittings_meas_hz / (2.0 * NV_GAMMA_E_HZ_PER_T))
        b_ext_est = _NV_PINV @ (b_par_total_init - self._nv_bias_proj_t)

        # 2 Gauss-Newton iterations refine out the transverse B_perp shift
        eps_t = 1e-6
        for _ in range(2):
            _, split_pred = solve_nv_odmr_transitions_hz(self._nv_bias_field_t + b_ext_est, d_hz=d_eff_hz)
            res = splittings_meas_hz - split_pred
            jac = np.zeros((4, 3), dtype=float)
            for j in range(3):
                step = np.zeros(3, dtype=float)
                step[j] = eps_t
                _, sp_p = solve_nv_odmr_transitions_hz(self._nv_bias_field_t + b_ext_est + step, d_hz=d_eff_hz)
                jac[:, j] = (sp_p - split_pred) / eps_t
            delta, *_ = np.linalg.lstsq(jac, res, rcond=None)
            b_ext_est = b_ext_est + delta

        b_proj_meas_ext = NV_AXES_111 @ b_ext_est
        return b_ext_est, b_proj_meas_ext

    def sample(
        self,
        time_s: float,
        dt_s: float,
        state: AircraftState,
        accel_true_ned_mps2: np.ndarray,
        airspeed_true_mps: float,
        b_true_ned_tesla: np.ndarray,
        env_cfg: EnvironmentConfig,
        sensor_cfg: SensorNoiseConfig,
        gnss_enabled: bool,
    ) -> SensorReadings:
        """Sample all virtual sensors from ground truth using physical measurement models."""
        roll, pitch, heading = float(state.euler_rad[0]), float(state.euler_rad[1]), float(state.euler_rad[2])
        r_bn = euler_to_dcm_bn(roll, pitch, heading)

        # 1. IMU: Specific force = R_bn @ (a_ned - g_ned), plus bias random walk + noise
        g_ned = np.array([0.0, 0.0, STANDARD_GRAVITY], dtype=float)
        f_true_body = r_bn @ (accel_true_ned_mps2 - g_ned)
        self._accel_bias += self._rng.normal(0.0, 2.0e-4 * np.sqrt(dt_s), size=3)
        self._gyro_bias += self._rng.normal(0.0, 2.0e-5 * np.sqrt(dt_s), size=3)

        accel_meas = (
            f_true_body
            + self._accel_bias
            + self._rng.normal(0.0, max(sensor_cfg.accel_noise_std_mps2, 0.0), size=3)
        )
        gyro_noise_rad_s = max(sensor_cfg.gyro_noise_std_deg_s, 0.0) * DEG_TO_RAD
        gyro_meas = (
            state.rates_body_rad_s
            + self._gyro_bias
            + self._rng.normal(0.0, gyro_noise_rad_s, size=3)
        )

        # 2. Barometer
        true_alt_m = max(-float(state.pos_ned_m[2]), 0.0)
        atm_true = compute_atmosphere(
            altitude_m=true_alt_m,
            sea_level_temp_c=env_cfg.sea_level_temp_c,
            sea_level_pressure_pa=env_cfg.sea_level_pressure_pa,
        )
        baro_pressure_pa = max(
            100.0,
            atm_true.pressure_pa + float(self._rng.normal(0.0, max(sensor_cfg.baro_noise_std_pa, 0.0))),
        )
        baro_altitude_m = pressure_to_barometric_altitude(
            pressure_pa=baro_pressure_pa,
            sea_level_temp_c=env_cfg.sea_level_temp_c,
            sea_level_pressure_pa=env_cfg.sea_level_pressure_pa,
        )

        # 3. Airspeed sensor (Pitot)
        airspeed_meas = max(
            0.0,
            float(airspeed_true_mps)
            + float(sensor_cfg.airspeed_bias_mps)
            + float(self._rng.normal(0.0, max(sensor_cfg.airspeed_noise_std_mps, 0.0))),
        )

        # 4. NV-Center Quantum Magnetometer Pipeline (Part F):
        #    B_ned_true -> R_bn -> + B_bias -> Spin-1 Hamiltonian -> Virtual Fluorescence -> Dip Fit -> B_nv_meas_body
        b_true_body = r_bn @ b_true_ned_tesla
        b_total_diamond = b_true_body + self._nv_bias_field_t
        d_eff_hz = effective_zero_field_splitting_hz(sensor_cfg.nv_temperature_k)
        odmr_freqs_hz, _ = solve_nv_odmr_transitions_hz(b_total_diamond, d_hz=d_eff_hz)

        bw_hz = 1.0 / max(dt_s, 1e-3)
        shot_sens_t_rthz = max(sensor_cfg.nv_sensitivity_nt_rthz, 0.0) * NT_TO_TESLA
        eff_nv_sigma_t = float(np.hypot(
            max(sensor_cfg.nv_noise_std_nt, 0.0) * NT_TO_TESLA,
            shot_sens_t_rthz * np.sqrt(0.5 * bw_hz),
        ))

        freq_sigma_hz = NV_GAMMA_E_HZ_PER_T * eff_nv_sigma_t
        odmr_freqs_meas_hz = np.zeros_like(odmr_freqs_hz)
        for k in range(4):
            for branch in range(2):
                odmr_freqs_meas_hz[k, branch] = _extract_peak_from_local_fluorescence(
                    f_center_hz=odmr_freqs_hz[k, branch],
                    linewidth_hz=3.5e6,
                    contrast=0.05,
                    freq_sigma_hz=freq_sigma_hz,
                    rng=self._rng,
                )

        splittings_meas_hz = odmr_freqs_meas_hz[:, 1] - odmr_freqs_meas_hz[:, 0]
        b_nv_est_body, b_proj_meas_ext = self._estimate_3d_field_from_splittings(splittings_meas_hz, d_eff_hz)
        b_nv_meas_body = b_nv_est_body + self._nv_bias_t

        # 5. GNSS (Strictly None when GNSS is OFF)
        gnss_pos = None
        gnss_vel = None
        if gnss_enabled:
            gnss_pos = state.pos_ned_m + self._rng.normal(
                0.0, max(sensor_cfg.gnss_pos_noise_std_m, 0.0), size=3
            )
            gnss_vel = state.vel_ned_mps + self._rng.normal(
                0.0, max(sensor_cfg.gnss_vel_noise_std_mps, 0.0), size=3
            )

        return SensorReadings(
            time_s=float(time_s),
            accel_body_mps2=accel_meas,
            gyro_body_rad_s=gyro_meas,
            baro_pressure_pa=float(baro_pressure_pa),
            baro_altitude_m=float(baro_altitude_m),
            airspeed_meas_mps=float(airspeed_meas),
            nv_mag_body_tesla=b_nv_meas_body,
            nv_odmr_freqs_ghz=odmr_freqs_meas_hz / 1.0e9,
            nv_zfs_ghz=d_eff_hz / 1.0e9,
            nv_zeeman_shifts_mhz=splittings_meas_hz / 1.0e6,
            nv_shot_sensitivity_nt_rthz=float(shot_sens_t_rthz * TESLA_TO_NT),
            nv_axis_projections_ut=b_proj_meas_ext * TESLA_TO_UT,
            nv_eff_noise_nt=float(eff_nv_sigma_t * TESLA_TO_NT),
            gnss_pos_ned_m=gnss_pos,
            gnss_vel_ned_mps=gnss_vel,
        )
