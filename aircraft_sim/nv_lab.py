"""
Interactive NV-Center Quantum Magnetometry Laboratory (Parts C, D, E).

Provides:
- NVLabConfig & NVLabEngine: Exact Spin-1 Hamiltonian & CW-ODMR Lorentzian
  fluorescence physics, MW power broadening, laser pump scaling, integration-time
  noise scaling, spectrum-based B-field inversion, and 5 live research plots.
- build_nv_lab_3d_html(): Interactive Three.js 3D optical bench visualization with
  532 nm green laser, NV-diamond crystal & atomic carbon/N-V lattice, copper MW
  antenna, Helmholtz coils, 637 nm optical filter, photodetector, and live
  resonance-coupled fluorescence emission.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import (
    DEG_TO_RAD,
    NT_TO_TESLA,
    NV_GAMMA_E_HZ_PER_T,
    TESLA_TO_NT,
    TESLA_TO_UT,
    UT_TO_TESLA,
)
from aircraft_sim.sensors import (
    NV_AXES_111,
    _extract_peak_from_local_fluorescence,
    effective_zero_field_splitting_hz,
    simulate_odmr_spectrum_curve,
    solve_nv_odmr_transitions_hz,
)


@dataclass
class NVLabConfig:
    """Configurable laboratory apparatus parameters."""
    coupled_to_flight: bool = False        # Use live aircraft magnetic field vs manual B
    b_strength_ut: float = 120.0           # Applied magnetic field magnitude [uT]
    b_azimuth_deg: float = 35.0            # Applied field azimuth [deg]
    b_elevation_deg: float = 20.0          # Applied field elevation [deg]
    mw_freq_ghz: float = 2.8700            # Adjustable microwave frequency [GHz]
    auto_sweep_mw: bool = False            # Auto-sweep microwave frequency across spectrum
    mw_power_dbm: float = 0.0              # Microwave power [-20 .. +15 dBm] (broadening & contrast)
    laser_power_pct: float = 80.0          # 532 nm laser excitation power [10 .. 100 %]
    axis_mode: str = "Single <111> Axis"   # "Single <111> Axis" or "All 4 <111> Axes"
    base_linewidth_mhz: float = 3.5        # Intrinsic ODMR FWHM [MHz]
    base_contrast_pct: float = 6.0         # Intrinsic ODMR contrast [%]
    noise_nt: float = 15.0                 # Sensor magnetic noise floor [nT]
    duration_ms: float = 50.0              # Measurement integration duration [ms]
    temperature_k: float = 298.15          # Diamond temperature [K]
    seed: int = 42


def applied_field_vector_ut(cfg: NVLabConfig) -> np.ndarray:
    """Convert lab (magnitude, azimuth, elevation) into 3D field vector [uT]."""
    az = float(cfg.b_azimuth_deg) * DEG_TO_RAD
    el = float(cfg.b_elevation_deg) * DEG_TO_RAD
    b_mag = float(max(cfg.b_strength_ut, 0.0))
    return np.array([
        b_mag * np.cos(el) * np.cos(az),
        b_mag * np.cos(el) * np.sin(az),
        b_mag * np.sin(el),
    ], dtype=float)


class NVLabEngine:
    """Stateful NV-Center ODMR physics engine and time-series history recorder."""

    def __init__(self, cfg: NVLabConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else NVLabConfig()
        self._rng = np.random.default_rng(self.cfg.seed)
        self.time_s: float = 0.0
        self.history: list[dict[str, Any]] = []
        self.last_eval: dict[str, Any] = {}
        self.evaluate_step(dt_s=0.0, flight_b_body_ut=None)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.cfg.seed)
        self.time_s = 0.0
        self.history.clear()
        self.evaluate_step(dt_s=0.0, flight_b_body_ut=None)

    def evaluate_step(
        self,
        dt_s: float = 0.1,
        flight_b_body_ut: np.ndarray | None = None,
        sync_time_s: float | None = None,
        n_points: int = 180,
    ) -> dict[str, Any]:
        """
        Evaluate exact Spin-1 ODMR resonances, Lorentzian spectrum, instantaneous
        fluorescence at mw_freq_ghz, and estimate |B| + uncertainty from the noisy spectrum.
        """
        if sync_time_s is not None:
            s_t = float(sync_time_s)
            if s_t == 0.0 and self.history and float(self.history[-1]["time_s"]) > 0.0:
                self.time_s = 0.0
                self.history.clear()
            elif dt_s > 0.0 or not self.history:
                self.time_s = s_t
            else:
                self.time_s = max(self.time_s, s_t)
        elif dt_s > 0:
            self.time_s += dt_s

        if dt_s > 0 and self.cfg.auto_sweep_mw:
            span_min, span_max = 2.845, 2.895
            sweep_step = 0.025 * min(max(float(dt_s), 0.02), 0.25)
            nxt = self.cfg.mw_freq_ghz + sweep_step
            self.cfg.mw_freq_ghz = span_min if nxt > span_max else round(nxt, 5)

        if self.cfg.coupled_to_flight and flight_b_body_ut is not None:
            b_vec_ut = np.asarray(flight_b_body_ut, dtype=float)
        elif self.cfg.axis_mode == "Single <111> Axis":
            b_vec_ut = float(self.cfg.b_strength_ut) * NV_AXES_111[0]
        else:
            b_vec_ut = applied_field_vector_ut(self.cfg)

        b_vec_t = b_vec_ut * UT_TO_TESLA
        b_mag_ut = float(np.linalg.norm(b_vec_ut))
        b_proj_ut = NV_AXES_111 @ b_vec_ut

        d_hz = effective_zero_field_splitting_hz(self.cfg.temperature_k)
        d_ghz = d_hz / 1.0e9
        odmr_freqs_hz, splittings_hz = solve_nv_odmr_transitions_hz(b_vec_t, d_hz=d_hz)
        odmr_freqs_ghz = odmr_freqs_hz / 1.0e9

        # MW power & laser pump effects on effective linewidth and contrast
        mw_lin = 10.0 ** (float(self.cfg.mw_power_dbm) / 10.0)
        eff_linewidth_mhz = float(self.cfg.base_linewidth_mhz) * np.sqrt(1.0 + 0.45 * mw_lin)
        laser_scale = float(np.clip(self.cfg.laser_power_pct / 100.0, 0.1, 1.0))
        eff_contrast = float(self.cfg.base_contrast_pct / 100.0) * (mw_lin / (0.6 + mw_lin)) * (0.5 + 0.5 * laser_scale)

        # Integration duration reduces noise as 1 / sqrt(duration_ms / 50)
        tau_factor = np.sqrt(50.0 / max(float(self.cfg.duration_ms), 1.0))
        eff_noise_nt = float(max(self.cfg.noise_nt, 0.2)) * tau_factor / np.sqrt(laser_scale)
        # Convert magnetic uncertainty to equivalent fluorescence noise
        freq_sigma_hz = NV_GAMMA_E_HZ_PER_T * (eff_noise_nt * NT_TO_TESLA)
        half_w_hz = 0.5 * eff_linewidth_mhz * 1.0e6
        fluor_noise_std = max(eff_contrast * (freq_sigma_hz / max(half_w_hz, 1.0)) * 0.9, 1e-4)

        active_peaks_ghz = odmr_freqs_ghz[0:1] if self.cfg.axis_mode == "Single <111> Axis" else odmr_freqs_ghz
        span_mhz = max(20.0, float(np.max(active_peaks_ghz) - np.min(active_peaks_ghz)) * 500.0 + 16.0)
        freq_grid_ghz, fluor_noisy = simulate_odmr_spectrum_curve(
            active_peaks_ghz,
            linewidth_fwhm_mhz=eff_linewidth_mhz,
            contrast=eff_contrast,
            span_mhz=span_mhz,
            n_points=n_points,
            noise_std=fluor_noise_std,
            rng=self._rng,
        )
        _, fluor_clean = simulate_odmr_spectrum_curve(
            active_peaks_ghz,
            linewidth_fwhm_mhz=eff_linewidth_mhz,
            contrast=eff_contrast,
            span_mhz=span_mhz,
            n_points=n_points,
            noise_std=0.0,
        )

        # Evaluate instantaneous fluorescence at current adjustable MW frequency cursor
        half_g_ghz = 0.5 * eff_linewidth_mhz * 1e-3
        mw_f = float(self.cfg.mw_freq_ghz)
        flat_peaks = active_peaks_ghz.ravel()
        weight = eff_contrast / max(len(flat_peaks) / 2.0, 1.0)
        dip_at_mw = sum(
            weight * (half_g_ghz ** 2) / ((mw_f - f_p) ** 2 + half_g_ghz ** 2)
            for f_p in flat_peaks
        )
        fluor_at_mw = float(np.clip(1.0 - dip_at_mw + self._rng.normal(0.0, fluor_noise_std), 0.5, 1.05)) * laser_scale

        # Estimate B_parallel / |B| from noisy spectrum dips
        mid_idx = len(freq_grid_ghz) // 2
        idx_l = int(np.argmin(fluor_noisy[:mid_idx]))
        idx_r = mid_idx + int(np.argmin(fluor_noisy[mid_idx:]))
        f_minus_est_ghz = float(freq_grid_ghz[idx_l])
        f_plus_est_ghz = float(freq_grid_ghz[idx_r])
        splitting_est_hz = max(0.0, (f_plus_est_ghz - f_minus_est_ghz) * 1.0e9)

        e_strain_hz = 1.2e6
        if self.cfg.axis_mode == "Single <111> Axis":
            # Invert Spin-1 splitting sqrt((Delta f / 2)^2 - E^2) / gamma_e
            zeeman_half_hz = np.sqrt(max((0.5 * splitting_est_hz) ** 2 - e_strain_hz ** 2, 0.0))
            b_est_ut = float((zeeman_half_hz / NV_GAMMA_E_HZ_PER_T) * TESLA_TO_UT)
            b_ref_ut = abs(float(b_proj_ut[0]))
        else:
            # Extract all 4 axial splittings from virtual CW-ODMR fluorescence dips and combine
            # via the exact tetrahedral <111> identity: |B| = sqrt((3/4) * sum_k B_par_k^2)
            lw_hz = eff_linewidth_mhz * 1.0e6
            per_axis_contrast = max(eff_contrast / 4.0, 1e-4)
            b_par_sq_sum = 0.0
            for k in range(4):
                f_m_k = _extract_peak_from_local_fluorescence(
                    float(odmr_freqs_hz[k, 0]), lw_hz, per_axis_contrast, freq_sigma_hz, self._rng
                )
                f_p_k = _extract_peak_from_local_fluorescence(
                    float(odmr_freqs_hz[k, 1]), lw_hz, per_axis_contrast, freq_sigma_hz, self._rng
                )
                split_k = max(0.0, f_p_k - f_m_k)
                z_half_k = np.sqrt(max((0.5 * split_k) ** 2 - e_strain_hz ** 2, 0.0))
                b_par_k_ut = (z_half_k / NV_GAMMA_E_HZ_PER_T) * TESLA_TO_UT
                b_par_sq_sum += b_par_k_ut * b_par_k_ut
            b_est_ut = float(np.sqrt(0.75 * b_par_sq_sum))
            b_ref_ut = b_mag_ut

        meas_err_ut = abs(b_est_ut - b_ref_ut)

        near_res = any(
            min(abs(mw_f - float(pair[0])), abs(mw_f - float(pair[1]))) < (eff_linewidth_mhz * 0.0012)
            for pair in active_peaks_ghz
        )

        res = {
            "time_s": round(self.time_s, 3),
            "coupled_to_flight": bool(self.cfg.coupled_to_flight),
            "b_applied_vec_ut": b_vec_ut.tolist(),
            "b_applied_mag_ut": b_mag_ut,
            "b_ref_scalar_ut": b_ref_ut,
            "b_est_ut": float(b_est_ut),
            "meas_err_ut": float(meas_err_ut),
            "uncertainty_nt": eff_noise_nt,
            "b_projections_ut": b_proj_ut.tolist(),
            "zfs_ghz": d_ghz,
            "odmr_freqs_ghz": active_peaks_ghz.tolist(),
            "zeeman_splittings_mhz": (splittings_hz / 1.0e6).tolist(),
            "f_minus_ghz": float(active_peaks_ghz[0][0]),
            "f_plus_ghz": float(active_peaks_ghz[0][1]),
            "splitting_mhz": float((active_peaks_ghz[0][1] - active_peaks_ghz[0][0]) * 1e3),
            "eff_contrast_pct": eff_contrast * 100.0,
            "eff_linewidth_mhz": eff_linewidth_mhz,
            "mw_freq_ghz": mw_f,
            "auto_sweep_mw": bool(self.cfg.auto_sweep_mw),
            "near_resonance": bool(near_res),
            "fluor_at_mw": fluor_at_mw,
            "freq_grid_ghz": [round(float(x), 5) for x in freq_grid_ghz],
            "fluor_noisy": [round(float(y), 5) for y in fluor_noisy],
            "fluor_clean": [round(float(y), 5) for y in fluor_clean],
            "laser_power_pct": self.cfg.laser_power_pct,
            "mw_power_dbm": self.cfg.mw_power_dbm,
            "axis_mode": self.cfg.axis_mode,
            "b_strength_ut": self.cfg.b_strength_ut,
            "b_azimuth_deg": self.cfg.b_azimuth_deg,
            "b_elevation_deg": self.cfg.b_elevation_deg,
            "noise_nt": self.cfg.noise_nt,
            "duration_ms": self.cfg.duration_ms,
        }
        self.last_eval = res
        entry = {
            "time_s": res["time_s"],
            "mw_freq_ghz": res["mw_freq_ghz"],
            "fluor_at_mw": res["fluor_at_mw"],
            "b_ref_ut": res["b_ref_scalar_ut"],
            "b_est_ut": res["b_est_ut"],
            "meas_err_ut": res["meas_err_ut"],
            "uncertainty_nt": res["uncertainty_nt"],
        }
        if self.history:
            prev_t = float(self.history[-1]["time_s"])
            if res["time_s"] < prev_t:
                self.history.clear()
                self.history.append(entry)
            elif res["time_s"] == prev_t:
                self.history[-1] = entry
            else:
                self.history.append(entry)
        else:
            self.history.append(entry)
        if len(self.history) > 400:
            self.history = self.history[-400:]
        return res


def _clean_nv_series(df: pd.DataFrame, col: str, scale: float = 1.0) -> tuple[list[float], list[float]]:
    if df is None or df.empty or "time_s" not in df.columns or col not in df.columns:
        return [], []
    xs: list[float] = []
    ys: list[float] = []
    prev_t = -1e18
    for rt, ry in zip(df["time_s"].tolist(), df[col].tolist()):
        try:
            tv = float(rt)
            yv = float(ry) * scale
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(tv) and np.isfinite(yv)) or tv < 0.0 or tv <= prev_t:
            continue
        xs.append(tv)
        ys.append(yv)
        prev_t = tv
    return xs, ys


def _nv_y_range(ys: list[float]) -> list[float]:
    if not ys:
        return [0.0, 1.0]
    lo, hi = min(ys), max(ys)
    if (hi - lo) <= 1e-9:
        pad = max(abs(lo) * 0.08, 0.02)
        return [lo - pad, hi + pad]
    pad = (hi - lo) * 0.1
    return [lo - pad, hi + pad]


def build_nv_lab_plots(lab: NVLabEngine) -> dict[str, go.Figure]:
    """Build all 5 live research plots required in Part E."""
    ev = lab.last_eval
    df = pd.DataFrame(lab.history) if lab.history else pd.DataFrame()
    layout_base = dict(
        template="plotly_dark",
        margin=dict(l=46, r=16, t=38, b=36),
        height=275,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=10)),
        font=dict(size=11),
    )

    # 1. ODMR Spectrum (Microwave frequency GHz vs Fluorescence intensity)
    fig_spec = go.Figure()
    fg = [float(v) for v in ev.get("freq_grid_ghz", [])]
    fn = [float(v) for v in ev.get("fluor_noisy", [])]
    fc = [float(v) for v in ev.get("fluor_clean", [])]
    fig_spec.add_trace(go.Scatter(x=fg, y=fn, mode="lines", name="Simulated ODMR", line=dict(color="#f43f5e", width=1.6)))
    fig_spec.add_trace(go.Scatter(x=fg, y=fc, mode="lines", name="Lorentzian Model", line=dict(color="#38bdf8", width=1.5, dash="dot")))
    mw_f = ev.get("mw_freq_ghz", 2.87)
    fig_spec.add_vline(x=mw_f, line_color="#22c55e", line_dash="dash", annotation_text=f"MW {mw_f:.4f} GHz", annotation_position="top right")
    fig_spec.update_layout(
        **layout_base,
        title=dict(
            text=f"1. CW-ODMR Spectrum | f-={ev.get('f_minus_ghz', 2.87):.4f} GHz, f+={ev.get('f_plus_ghz', 2.87):.4f} GHz, Δf={ev.get('splitting_mhz', 0.0):.2f} MHz, Est={ev.get('b_est_ut', 0.0):.2f} µT",
            font=dict(size=12),
        ),
        xaxis=dict(title="Microwave Frequency [GHz]", range=[min(fg), max(fg)] if fg else [2.84, 2.90]),
        yaxis=dict(title="Normalized Fluorescence", range=_nv_y_range(fn + fc)),
    )

    # 2. Resonance Frequency vs Magnetic Field (Zeeman curve)
    b_sweep_ut = np.linspace(0.0, 400.0, 60)
    d_ghz = ev.get("zfs_ghz", 2.87)
    gamma_ghz_ut = (NV_GAMMA_E_HZ_PER_T * 1e-6) / 1e9  # ~2.8025e-5 GHz/uT
    fig_zeeman = go.Figure()
    bx = [float(v) for v in b_sweep_ut]
    yp = [float(v) for v in (d_ghz + gamma_ghz_ut * b_sweep_ut)]
    ym = [float(v) for v in (d_ghz - gamma_ghz_ut * b_sweep_ut)]
    fig_zeeman.add_trace(go.Scatter(x=bx, y=yp, mode="lines", name="f+ = D + γe·B∥", line=dict(color="#38bdf8", width=2)))
    fig_zeeman.add_trace(go.Scatter(x=bx, y=ym, mode="lines", name="f- = D - γe·B∥", line=dict(color="#c084fc", width=2)))
    b_op = abs(float(ev.get("b_projections_ut", [0.0])[0]))
    fig_zeeman.add_trace(go.Scatter(x=[b_op, b_op], y=[float(ev.get("f_minus_ghz", d_ghz)), float(ev.get("f_plus_ghz", d_ghz))], mode="markers", name="Operating Point", marker=dict(size=9, color="#facc15")))
    fig_zeeman.update_layout(**layout_base, title=dict(text="2. Resonance Frequency vs Axial Magnetic Field", font=dict(size=12)), xaxis=dict(title="B∥ [µT]", range=[0.0, 400.0]), yaxis=dict(title="Frequency [GHz]", range=_nv_y_range(yp + ym)))

    # 3. Fluorescence Intensity vs Time
    fig_fl = go.Figure()
    t_fl, y_fl = _clean_nv_series(df, "fluor_at_mw")
    fig_fl.add_trace(go.Scatter(x=t_fl, y=y_fl, mode="lines+markers", name="APD Fluorescence", line=dict(color="#f43f5e", width=2), marker=dict(size=5)))
    t_fl_max = max(t_fl) if t_fl else 0.0
    fig_fl.update_layout(**layout_base, title=dict(text="3. Photodetector Fluorescence Intensity vs Time", font=dict(size=12)), xaxis=dict(title="Time [s]", range=[0.0, max(t_fl_max * 1.05, 1.0)], rangemode="nonnegative"), yaxis=dict(title="Intensity [a.u.]", range=_nv_y_range(y_fl)))

    # 4. Magnetic Field vs Time (Applied vs Estimated)
    fig_b = go.Figure()
    t_br, y_br = _clean_nv_series(df, "b_ref_ut")
    t_be, y_be = _clean_nv_series(df, "b_est_ut")
    fig_b.add_trace(go.Scatter(x=t_br, y=y_br, mode="lines+markers" if len(t_br) == 1 else "lines", name="Applied / True B", line=dict(color="#22c55e", width=2.5)))
    fig_b.add_trace(go.Scatter(x=t_be, y=y_be, mode="lines+markers", name="ODMR Estimated B", line=dict(color="#38bdf8", width=1.8, dash="dot"), marker=dict(size=5)))
    t_b_max = max(t_br + t_be) if (t_br or t_be) else 0.0
    fig_b.update_layout(**layout_base, title=dict(text="4. Magnetic Field (True vs NV-ODMR Estimated) vs Time", font=dict(size=12)), xaxis=dict(title="Time [s]", range=[0.0, max(t_b_max * 1.05, 1.0)], rangemode="nonnegative"), yaxis=dict(title="|B| [µT]", range=_nv_y_range(y_br + y_be)))

    # 5. Measurement Error vs Time
    fig_err = go.Figure()
    t_er, y_er = _clean_nv_series(df, "meas_err_ut", scale=1000.0)
    t_un, y_un = _clean_nv_series(df, "uncertainty_nt")
    fig_err.add_trace(go.Scatter(x=t_er, y=y_er, mode="lines+markers", name="|Est - True| [nT]", line=dict(color="#facc15", width=2), marker=dict(size=5)))
    fig_err.add_trace(go.Scatter(x=t_un, y=y_un, mode="lines+markers" if len(t_un) == 1 else "lines", name="1σ Uncertainty [nT]", line=dict(color="#94a3b8", width=1.5, dash="dash")))
    t_e_max = max(t_er + t_un) if (t_er or t_un) else 0.0
    fig_err.update_layout(**layout_base, title=dict(text="5. NV Measurement Error & Uncertainty vs Time", font=dict(size=12)), xaxis=dict(title="Time [s]", range=[0.0, max(t_e_max * 1.05, 1.0)], rangemode="nonnegative"), yaxis=dict(title="Error / 1σ [nT]", range=_nv_y_range(y_er + y_un)))

    return {
        "spectrum": fig_spec,
        "zeeman": fig_zeeman,
        "fluorescence": fig_fl,
        "magnetic": fig_b,
        "error": fig_err,
    }


def build_nv_lab_3d_html(
    bridge_port: int,
    eval_data: dict[str, Any],
) -> str:
    """
    Build the interactive Three.js 3D NV-Center Quantum Magnetometry Optical Bench HTML.
    Visualizes all 10 required optical/quantum bench components with live laser excitation,
    RF microwave interaction, magnetic field vector, optical filter, and resonance-dependent
    red fluorescence emission to the photodetector.
    """
    b_vec = eval_data.get("b_applied_vec_ut", [80.0, 40.0, 30.0])
    b_mag = eval_data.get("b_applied_mag_ut", 95.0)
    b_est = eval_data.get("b_est_ut", 95.0)
    mw_ghz = eval_data.get("mw_freq_ghz", 2.870)
    f_minus = eval_data.get("f_minus_ghz", 2.867)
    f_plus = eval_data.get("f_plus_ghz", 2.873)
    split_mhz = eval_data.get("splitting_mhz", 6.0)
    laser_pct = eval_data.get("laser_power_pct", 80.0)
    fluor = eval_data.get("fluor_at_mw", 0.8)
    contrast_pct = eval_data.get("eff_contrast_pct", 5.0)
    lw_mhz = eval_data.get("eff_linewidth_mhz", 3.5)

    # Check if MW frequency is near resonance dip for visual resonance pulsing!
    near_res = min(abs(mw_ghz - f_minus), abs(mw_ghz - f_plus)) < (lw_mhz * 0.0012)
    from aircraft_sim.bridge import get_bridge_client_urls

    three_js_src, _ = get_bridge_client_urls(bridge_port)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; user-select: none; }}
  html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #060b14; font-family: 'Segoe UI', sans-serif; color: #e2e8f0; }}
  #lab-root {{ position: relative; width: 100%; height: 100vh; }}
  #lab-canvas {{ display: block; width: 100%; height: 100%; }}
  .lab-hud {{
    position: absolute; top: 10px; left: 10px; right: 10px;
    display: flex; justify-content: space-between; pointer-events: none; gap: 10px;
  }}
  .lab-card {{
    background: rgba(8, 15, 28, 0.78); backdrop-filter: blur(8px);
    border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 10px;
    padding: 8px 13px; font-size: 12px; line-height: 1.5;
  }}
  .lab-legend {{
    position: absolute; bottom: 10px; left: 10px; right: 10px;
    display: flex; justify-content: space-between; align-items: center; pointer-events: none;
  }}
  .res-badge {{
    padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 11px;
    background: {"rgba(244,63,94,0.28)" if near_res else "rgba(34,197,94,0.22)"};
    color: {"#fda4af" if near_res else "#86efac"};
    border: 1px solid {"rgba(244,63,94,0.6)" if near_res else "rgba(74,222,128,0.45)"};
  }}
</style>
</head>
<body>
<div id="lab-root">
  <canvas id="lab-canvas"></canvas>
  <div class="lab-hud">
    <div class="lab-card">
      <div style="font-weight:800;color:#4ade80;margin-bottom:2px;">NV-CENTER OPTICAL BENCH (3D APPARATUS)</div>
      <div>532 nm Pump: <b>{laser_pct:.0f}%</b> · MW Source: <b>{mw_ghz:.4f} GHz</b> · Contrast: <b>{contrast_pct:.2f}%</b></div>
      <div>Resonances: <b>f-={f_minus:.4f} GHz</b> | <b>f+={f_plus:.4f} GHz</b> (Δf = <b>{split_mhz:.2f} MHz</b>)</div>
    </div>
    <div class="lab-card" style="text-align:right;">
      <span class="res-badge">{"⚡ ON ODMR RESONANCE (FLUORESCENCE DIP)" if near_res else "● OFF RESONANCE (HIGH FLUORESCENCE)"}</span>
      <div style="margin-top:4px;">Applied |B|: <b>{b_mag:.2f} µT</b> · Est |B|: <b>{b_est:.2f} µT</b></div>
      <div>APD Signal: <b>{fluor:.4f}</b> a.u.</div>
    </div>
  </div>
  <div class="lab-legend">
    <div class="lab-card" style="font-size:11px;color:#cbd5e1;">
      🟢 532 nm Laser → 🔷 Dichroic → 💎 Diamond NV Lattice (with 🧲 Helmholtz B-Field & 🟠 MW Antenna) → 🔴 637+ nm Filter → 📟 APD Photodetector
    </div>
    <div class="lab-card" style="font-size:11px;color:#94a3b8;">Drag to orbit · Scroll to zoom</div>
  </div>
</div>

<script src="{three_js_src}"></script>
<script>
(() => {{
  const canvas = document.getElementById('lab-canvas');
  const renderer = new THREE.WebGLRenderer({{ canvas, antialias: true }});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x070c16);

  const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.1, 100);
  let yaw = 0.58, pitch = 0.44, dist = 13.5, dragging = false, px = 0, py = 0;

  scene.add(new THREE.AmbientLight(0xcbd5e1, 0.75));
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
  keyLight.position.set(8, 12, 6);
  scene.add(keyLight);
  const rimLight = new THREE.PointLight(0x38bdf8, 0.9, 30);
  rimLight.position.set(-6, 5, -5);
  scene.add(rimLight);

  // Optical Breadboard Table
  const bench = new THREE.Mesh(
    new THREE.BoxGeometry(12.5, 0.45, 7.2),
    new THREE.MeshStandardMaterial({{ color: 0x161f2e, metalness: 0.72, roughness: 0.35 }})
  );
  bench.position.set(0, -0.25, 0);
  scene.add(bench);
  const holeGrid = new THREE.GridHelper(12, 24, 0x334155, 0x1e293b);
  holeGrid.position.y = -0.01;
  scene.add(holeGrid);

  // 1. 532 nm Green Laser Source (Left)
  const laserBody = new THREE.Mesh(
    new THREE.BoxGeometry(2.1, 0.75, 0.85),
    new THREE.MeshStandardMaterial({{ color: 0x0f172a, metalness: 0.65, roughness: 0.3 }})
  );
  laserBody.position.set(-4.3, 0.75, 0);
  scene.add(laserBody);
  const laserAperture = new THREE.Mesh(
    new THREE.CylinderGeometry(0.14, 0.14, 0.25, 16),
    new THREE.MeshBasicMaterial({{ color: 0x22c55e }})
  );
  laserAperture.rotation.z = Math.PI / 2;
  laserAperture.position.set(-3.18, 0.75, 0);
  scene.add(laserAperture);

  // Dichroic Beamsplitter at (-1.8, 0.75, 0)
  const dichroic = new THREE.Mesh(
    new THREE.BoxGeometry(0.06, 0.95, 0.95),
    new THREE.MeshPhysicalMaterial({{ color: 0x38bdf8, transparent: true, opacity: 0.45, metalness: 0.2, roughness: 0.1 }})
  );
  dichroic.position.set(-1.8, 0.75, 0);
  dichroic.rotation.y = Math.PI / 4;
  scene.add(dichroic);

  // 532 nm Collimated Green Laser Beam (Laser -> Diamond)
  const laserOpacity = Math.max(0.2, {laser_pct:.1f} / 100.0);
  const greenBeam = new THREE.Mesh(
    new THREE.CylinderGeometry(0.055, 0.055, 3.3, 12),
    new THREE.MeshBasicMaterial({{ color: 0x22c55e, transparent: true, opacity: 0.85 * laserOpacity }})
  );
  greenBeam.rotation.z = Math.PI / 2;
  greenBeam.position.set(-1.55, 0.75, 0);
  scene.add(greenBeam);

  // 2. NV-Diamond Crystal + Atomic Lattice (Center at x=0.1, y=0.75, z=0)
  const diamondGroup = new THREE.Group();
  diamondGroup.position.set(0.2, 0.78, 0);
  const diamondShell = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.62, 0),
    new THREE.MeshPhysicalMaterial({{ color: 0xbfefff, transparent: true, opacity: 0.34, roughness: 0.06, metalness: 0.05 }})
  );
  diamondGroup.add(diamondShell);

  // Visible Carbon Tetrahedral Atomic Lattice + NV Defect (Nitrogen + Vacancy + Spin Vector)
  const carbonMat = new THREE.MeshStandardMaterial({{ color: 0x94a3b8, metalness: 0.5, roughness: 0.3 }});
  const nMat = new THREE.MeshStandardMaterial({{ color: 0x3b82f6, emissive: 0x1d4ed8, emissiveIntensity: 0.7 }});
  const vMat = new THREE.MeshStandardMaterial({{ color: 0xf43f5e, emissive: 0xe11d48, emissiveIntensity: 0.9 }});
  const bondMat = new THREE.MeshBasicMaterial({{ color: 0x64748b }});

  const latticePts = [
    [0,0,0], [0.18,0.18,0.18], [-0.18,-0.18,0.18], [0.18,-0.18,-0.18], [-0.18,0.18,-0.18]
  ];
  latticePts.forEach((pt, idx) => {{
    const mat = idx === 0 ? vMat : (idx === 1 ? nMat : carbonMat);
    const r = idx <= 1 ? 0.075 : 0.052;
    const atom = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 12), mat);
    atom.position.set(pt[0], pt[1], pt[2]);
    diamondGroup.add(atom);
    if (idx > 0) {{
      const v = new THREE.Vector3(pt[0], pt[1], pt[2]);
      const bond = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, v.length(), 8), bondMat);
      bond.position.copy(v.clone().multiplyScalar(0.5));
      bond.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), v.clone().normalize());
      diamondGroup.add(bond);
    }}
  }});

  // NV Spin Vector Arrow
  const spinArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 1, 1).normalize(), new THREE.Vector3(0, 0, 0), 0.52, 0xfacc15, 0.14, 0.09);
  diamondGroup.add(spinArrow);
  scene.add(diamondGroup);

  // 3. Copper Microwave Antenna Ring + Pulsing RF Wave Rings
  const mwCoil = new THREE.Mesh(
    new THREE.TorusGeometry(0.78, 0.045, 12, 32),
    new THREE.MeshStandardMaterial({{ color: 0xf97316, metalness: 0.85, roughness: 0.25 }})
  );
  mwCoil.position.set(0.2, 0.78, 0);
  mwCoil.rotation.x = Math.PI / 2;
  scene.add(mwCoil);

  const rfRing = new THREE.Mesh(
    new THREE.RingGeometry(0.35, 0.44, 32),
    new THREE.MeshBasicMaterial({{ color: 0xfb923c, side: THREE.DoubleSide, transparent: true, opacity: 0.65 }})
  );
  rfRing.position.set(0.2, 0.78, 0);
  rfRing.rotation.x = Math.PI / 2;
  scene.add(rfRing);

  // MW Frequency Synthesizer Module on Bench
  const mwBox = new THREE.Mesh(
    new THREE.BoxGeometry(1.7, 0.65, 1.1),
    new THREE.MeshStandardMaterial({{ color: 0x1e293b, metalness: 0.6, roughness: 0.35 }})
  );
  mwBox.position.set(0.2, 0.33, 2.3);
  scene.add(mwBox);

  // 4. Helmholtz Magnetic Field Coils + Applied B-Field Vector Arrow
  const helmMat = new THREE.MeshStandardMaterial({{ color: 0x38bdf8, metalness: 0.7, roughness: 0.3 }});
  const coil1 = new THREE.Mesh(new THREE.TorusGeometry(1.45, 0.075, 12, 36), helmMat);
  coil1.position.set(0.2, 0.78, -1.25);
  scene.add(coil1);
  const coil2 = coil1.clone();
  coil2.position.set(0.2, 0.78, 1.25);
  scene.add(coil2);

  const bVecRaw = new THREE.Vector3({b_vec[0]:.3f}, {b_vec[2]:.3f}, {b_vec[1]:.3f});
  const bDir = bVecRaw.length() > 1e-4 ? bVecRaw.clone().normalize() : new THREE.Vector3(1, 0.3, 0.2).normalize();
  const bArrow = new THREE.ArrowHelper(bDir, new THREE.Vector3(0.2, 0.78, 0).sub(bDir.clone().multiplyScalar(1.1)), 2.2, 0x38bdf8, 0.26, 0.14);
  scene.add(bArrow);

  // 5. Red Fluorescence Emission -> Dichroic -> 637nm Optical Filter -> Photodetector (APD)
  const fluorIntensity = {"0.45" if near_res else "0.92"};
  const redBeam1 = new THREE.Mesh(
    new THREE.CylinderGeometry(0.06, 0.08, 2.0, 12),
    new THREE.MeshBasicMaterial({{ color: 0xf43f5e, transparent: true, opacity: fluorIntensity }})
  );
  redBeam1.rotation.z = Math.PI / 2;
  redBeam1.position.set(-0.8, 0.75, 0);
  scene.add(redBeam1);

  const redBeam2 = new THREE.Mesh(
    new THREE.CylinderGeometry(0.065, 0.065, 2.4, 12),
    new THREE.MeshBasicMaterial({{ color: 0xf43f5e, transparent: true, opacity: fluorIntensity }})
  );
  redBeam2.rotation.x = Math.PI / 2;
  redBeam2.position.set(-1.8, 0.75, -1.2);
  scene.add(redBeam2);

  // Optical 637+ nm Long-Pass Filter
  const optFilter = new THREE.Mesh(
    new THREE.CylinderGeometry(0.45, 0.45, 0.12, 20),
    new THREE.MeshPhysicalMaterial({{ color: 0xe11d48, transparent: true, opacity: 0.65, roughness: 0.1 }})
  );
  optFilter.rotation.x = Math.PI / 2;
  optFilter.position.set(-1.8, 0.75, -1.75);
  scene.add(optFilter);

  // Photodetector (APD)
  const apd = new THREE.Mesh(
    new THREE.BoxGeometry(1.1, 0.9, 1.1),
    new THREE.MeshStandardMaterial({{ color: 0x0f172a, metalness: 0.7, roughness: 0.3 }})
  );
  apd.position.set(-1.8, 0.75, -2.7);
  scene.add(apd);

  // Animated photon particles along laser & fluorescence path
  const photons = [];
  const pGeo = new THREE.SphereGeometry(0.05, 8, 8);
  const gMat = new THREE.MeshBasicMaterial({{ color: 0x4ade80 }});
  const rMat = new THREE.MeshBasicMaterial({{ color: 0xfb7185 }});
  for (let i = 0; i < 14; i++) {{
    const isGreen = i < 7;
    const sp = new THREE.Mesh(pGeo, isGreen ? gMat : rMat);
    scene.add(sp);
    photons.push({{ mesh: sp, isGreen, phase: (i % 7) / 7.0 }});
  }}

  // Mouse orbit
  canvas.addEventListener('mousedown', (e) => {{ dragging = true; px = e.clientX; py = e.clientY; }});
  window.addEventListener('mouseup', () => {{ dragging = false; }});
  window.addEventListener('mousemove', (e) => {{
    if (!dragging) return;
    yaw -= (e.clientX - px) * 0.008;
    pitch = Math.max(0.1, Math.min(1.4, pitch + (e.clientY - py) * 0.008));
    px = e.clientX; py = e.clientY;
  }});
  canvas.addEventListener('wheel', (e) => {{
    e.preventDefault();
    dist = Math.max(5.5, Math.min(24.0, dist + e.deltaY * 0.015));
  }}, {{ passive: false }});
  window.addEventListener('resize', () => {{
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  }});

  let t0 = performance.now();
  function animate() {{
    requestAnimationFrame(animate);
    const t = (performance.now() - t0) / 1000.0;

    // Spin precession & RF microwave pulse animation
    spinArrow.rotation.y = t * 3.5;
    const pulse = 0.6 + 0.4 * Math.sin(t * 8.0);
    rfRing.scale.setScalar(0.85 + 0.55 * ((t * 1.4) % 1.0));
    rfRing.material.opacity = (1.0 - ((t * 1.4) % 1.0)) * 0.75;
    redBeam1.material.opacity = fluorIntensity * (0.8 + 0.2 * pulse);
    redBeam2.material.opacity = fluorIntensity * (0.8 + 0.2 * pulse);

    for (const p of photons) {{
      const u = (p.phase + t * 0.85) % 1.0;
      if (p.isGreen) {{
        p.mesh.position.set(-3.2 + u * 3.4, 0.75, 0);
      }} else {{
        if (u < 0.45) {{
          p.mesh.position.set(0.2 - (u / 0.45) * 2.0, 0.75, 0);
        }} else {{
          p.mesh.position.set(-1.8, 0.75, -((u - 0.45) / 0.55) * 2.3);
        }}
        p.mesh.visible = ({"0.35" if near_res else "1.0"} > 0.5) || ((Math.floor(t * 10) % 2) === 0);
      }}
    }}

    camera.position.set(
      dist * Math.cos(pitch) * Math.sin(yaw),
      dist * Math.sin(pitch) + 0.5,
      dist * Math.cos(pitch) * Math.cos(yaw)
    );
    camera.lookAt(-0.6, 0.7, -0.3);
    renderer.render(scene, camera);
  }}
  animate();
}})();
</script>
</body>
</html>
"""


def build_nv_lab_live_panel_html(bridge_port: int) -> str:
    """
    Build the live WebSocket-synchronized 3D NV-Center Diamond Lab + Live ODMR Spectrum +
    Interactive Apparatus Controls component designed to sit beside the Flight Simulator.
    Parameterized ONLY by bridge_port so Streamlit never reloads the iframe.
    """
    from aircraft_sim.bridge import get_bridge_client_urls

    three_js_src, bridge_endpoints_js = get_bridge_client_urls(bridge_port)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; user-select: none; }}
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%;
    overflow: hidden; background: #070d18;
    font-family: 'Segoe UI', system-ui, sans-serif; color: #e2e8f0;
  }}
  #nv-wrap {{
    display: flex; flex-direction: column; width: 100%; height: 100vh;
    padding: 8px; gap: 7px;
  }}
  #bench-box {{
    position: relative; flex: 1.35; min-height: 230px;
    border: 1px solid rgba(56, 189, 248, 0.30); border-radius: 10px;
    overflow: hidden; background: #050a13;
  }}
  #nv-gl {{ display: block; width: 100%; height: 100%; }}
  .bench-hud {{
    position: absolute; top: 8px; left: 8px; right: 8px;
    display: flex; justify-content: space-between; gap: 6px; pointer-events: none;
    font-size: 11px;
  }}
  .bench-pill {{
    background: rgba(8, 16, 30, 0.80); border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 8px; padding: 5px 9px; line-height: 1.35;
  }}
  .res-tag {{
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-weight: 700; font-size: 10px;
  }}
  .res-on {{ background: rgba(244,63,94,0.28); color: #fda4af; border: 1px solid rgba(244,63,94,0.6); }}
  .res-off {{ background: rgba(34,197,94,0.20); color: #86efac; border: 1px solid rgba(74,222,128,0.45); }}

  #spec-box {{
    position: relative; flex: 0.95; min-height: 155px;
    border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 10px;
    background: #08101d; padding: 4px 6px;
  }}
  #spec-canvas {{ display: block; width: 100%; height: 100%; }}

  #ctrl-box {{
    background: rgba(12, 21, 37, 0.92);
    border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 10px;
    padding: 8px 10px; font-size: 11px;
    display: flex; flex-direction: column; gap: 5px;
  }}
  .top-toggles {{
    display: flex; gap: 6px; flex-wrap: wrap; align-items: center; justify-content: space-between;
  }}
  .nv-btn {{
    background: rgba(30, 41, 59, 0.9); color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-radius: 6px; padding: 4px 8px; font-size: 10.5px; font-weight: 600; cursor: pointer;
  }}
  .nv-btn.active {{ background: rgba(56, 189, 248, 0.32); border-color: #38bdf8; color: #fff; }}
  .sliders-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 4px 10px;
  }}
  .s-row {{
    display: grid; grid-template-columns: 62px 1fr 54px; align-items: center; gap: 5px;
  }}
  .s-row input[type=range] {{ width: 100%; accent-color: #38bdf8; height: 4px; cursor: pointer; }}
  .s-val {{ text-align: right; font-variant-numeric: tabular-nums; font-weight: 700; color: #7dd3fc; }}
  .readout-bar {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px;
    font-size: 10.5px; color: #cbd5e1; border-top: 1px solid rgba(148,163,184,0.18); padding-top: 5px;
  }}
  .ws-tag {{
    display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 9px; font-weight: 700; margin-left: 5px;
  }}
  .ws-live {{ background: rgba(16,185,129,0.2); color: #6ee7b7; border: 1px solid rgba(52,211,153,0.45); }}
  .ws-err {{ background: rgba(239,68,68,0.25); color: #fca5a5; border: 1px solid rgba(248,113,113,0.55); }}
  #nv-banner {{
    position: absolute; bottom: 8px; left: 50%; transform: translateX(-50%);
    background: rgba(127, 29, 29, 0.9); color: #fee2e2;
    border: 1px solid rgba(248, 113, 113, 0.7); border-radius: 7px;
    padding: 5px 10px; font-size: 11px; font-weight: 600; z-index: 30; text-align: center;
  }}
</style>
</head>
<body>
<div id="nv-wrap">
  <!-- 3D Optical Bench -->
  <div id="bench-box">
    <canvas id="nv-gl"></canvas>
    <div id="nv-banner" style="display:none;"></div>
    <div class="bench-hud">
      <div class="bench-pill">
        <div style="font-weight:800;color:#4ade80;">NV-CENTER 3D QUANTUM LAB <span id="nv-ws-tag" class="ws-tag ws-live">LINK: WAIT</span></div>
        <div>t = <b id="nv-time">0.00 s</b> · D(T) = <b id="nv-zfs">2.8700 GHz</b></div>
        <div>Proj: <b id="nv-proj">0.0, 0.0, 0.0, 0.0 µT</b></div>
      </div>
      <div class="bench-pill" style="text-align:right;">
        <span id="nv-res-tag" class="res-tag res-off">● OFF RESONANCE</span>
        <div style="margin-top:2px;">|B| True/App: <b id="nv-bmag">40.8 µT</b> · Est: <b id="nv-best">40.8 µT</b></div>
        <div>Δf = <b id="nv-df">2.40 MHz</b> · APD = <b id="nv-fl">1.00</b></div>
      </div>
    </div>
  </div>

  <!-- Live CW-ODMR Spectrum Canvas -->
  <div id="spec-box">
    <canvas id="spec-canvas"></canvas>
  </div>

  <!-- Interactive Apparatus Controls & Telemetry -->
  <div id="ctrl-box">
    <div class="top-toggles">
      <div style="display:flex;gap:5px;flex-wrap:wrap;">
        <button id="btn-couple" class="nv-btn active" title="Use live aircraft magnetometer field">Flight Coupled: ON</button>
        <button id="btn-axes" class="nv-btn active">Axes: All 4 &lt;111&gt;</button>
        <button id="btn-sweep" class="nv-btn">MW Auto-Sweep: OFF</button>
      </div>
      <span style="font-size:10px;color:#94a3b8;">532nm Laser → Diamond NV → 637nm Filter → APD</span>
    </div>

    <div class="sliders-grid">
      <div class="s-row">
        <span>MW Freq</span>
        <input id="sl-mw" type="range" min="2.845" max="2.895" step="0.0005" value="2.870" />
        <span class="s-val" id="v-mw">2.8700G</span>
      </div>
      <div class="s-row">
        <span>Manual |B|</span>
        <input id="sl-bmag" type="range" min="0" max="350" step="2" value="120" />
        <span class="s-val" id="v-bmag">120 µT</span>
      </div>
      <div class="s-row">
        <span>B Azimuth</span>
        <input id="sl-baz" type="range" min="0" max="355" step="5" value="35" />
        <span class="s-val" id="v-baz">35°</span>
      </div>
      <div class="s-row">
        <span>MW Power</span>
        <input id="sl-mwp" type="range" min="-15" max="15" step="1" value="0" />
        <span class="s-val" id="v-mwp">0 dBm</span>
      </div>
      <div class="s-row">
        <span>532nm Laser</span>
        <input id="sl-las" type="range" min="10" max="100" step="5" value="80" />
        <span class="s-val" id="v-las">80%</span>
      </div>
      <div class="s-row">
        <span>Noise</span>
        <input id="sl-noise" type="range" min="1" max="100" step="1" value="15" />
        <span class="s-val" id="v-noise">15 nT</span>
      </div>
      <div class="s-row">
        <span>Duration</span>
        <input id="sl-dur" type="range" min="5" max="250" step="5" value="50" />
        <span class="s-val" id="v-dur">50 ms</span>
      </div>
    </div>

    <div class="readout-bar">
      <div>f- / f+: <b id="r-freqs">2.868 / 2.872 GHz</b></div>
      <div>Contrast / FWHM: <b id="r-cw">3.7% / 4.2 MHz</b></div>
      <div>1σ Unc / Err: <b id="r-unc">15.0 nT</b></div>
    </div>
  </div>
</div>

<script src="{three_js_src}"></script>
<script>
(() => {{
  const nvBanner = document.getElementById('nv-banner');
  function showNvBanner(msg) {{
    if (!nvBanner) return;
    if (!msg) {{ nvBanner.style.display = 'none'; nvBanner.textContent = ''; return; }}
    nvBanner.textContent = msg;
    nvBanner.style.display = 'block';
  }}
  if (typeof THREE === 'undefined') {{
    showNvBanner('Failed to load Three.js 3D optical bench engine. Check local simulation bridge.');
    return;
  }}
{bridge_endpoints_js}

  let labState = {{
    time_s: 0, coupled_to_flight: true, b_applied_vec_ut: [35, 15, 12],
    b_applied_mag_ut: 40.8, b_est_ut: 40.8, meas_err_ut: 0.01, uncertainty_nt: 15,
    b_projections_ut: [20, 10, -15, -25], zfs_ghz: 2.87, f_minus_ghz: 2.868, f_plus_ghz: 2.872,
    splitting_mhz: 3.5, eff_contrast_pct: 4.5, eff_linewidth_mhz: 4.2,
    mw_freq_ghz: 2.87, auto_sweep_mw: false, near_resonance: false, fluor_at_mw: 0.98,
    freq_grid_ghz: [], fluor_noisy: [], fluor_clean: [],
    laser_power_pct: 80, mw_power_dbm: 0, axis_mode: 'All 4 <111> Axes',
    b_strength_ut: 120, b_azimuth_deg: 35, noise_nt: 15
  }};

  // -----------------------------------------------------------------------
  // Three.js 3D Optical Bench
  // -----------------------------------------------------------------------
  const benchBox = document.getElementById('bench-box');
  const glCanvas = document.getElementById('nv-gl');
  const renderer = new THREE.WebGLRenderer({{ canvas: glCanvas, antialias: true }});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(benchBox.clientWidth, benchBox.clientHeight);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x060b14);
  const camera = new THREE.PerspectiveCamera(45, benchBox.clientWidth / Math.max(benchBox.clientHeight, 1), 0.1, 100);
  let yaw = 0.56, pitch = 0.48, dist = 12.6, dragging = false, px = 0, py = 0;

  scene.add(new THREE.AmbientLight(0xcbd5e1, 0.8));
  const kl = new THREE.DirectionalLight(0xffffff, 1.15); kl.position.set(7, 11, 6); scene.add(kl);
  const rl = new THREE.PointLight(0x38bdf8, 0.9, 25); rl.position.set(-5, 4, -4); scene.add(rl);

  const bench = new THREE.Mesh(new THREE.BoxGeometry(11.6, 0.42, 6.8), new THREE.MeshStandardMaterial({{ color: 0x161f2e, metalness: 0.72, roughness: 0.35 }}));
  bench.position.y = -0.22; scene.add(bench);
  const grid = new THREE.GridHelper(11, 22, 0x334155, 0x1e293b); scene.add(grid);

  // 1. 532nm Green Laser Source
  const laser = new THREE.Mesh(new THREE.BoxGeometry(2.0, 0.72, 0.8), new THREE.MeshStandardMaterial({{ color: 0x0f172a, metalness: 0.65, roughness: 0.3 }}));
  laser.position.set(-4.1, 0.75, 0); scene.add(laser);
  const greenBeamMat = new THREE.MeshBasicMaterial({{ color: 0x22c55e, transparent: true, opacity: 0.85 }});
  const greenBeam = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 3.2, 10), greenBeamMat);
  greenBeam.rotation.z = Math.PI / 2; greenBeam.position.set(-1.5, 0.75, 0); scene.add(greenBeam);

  // Dichroic Beamsplitter
  const dichroic = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.92, 0.92), new THREE.MeshPhysicalMaterial({{ color: 0x38bdf8, transparent: true, opacity: 0.46 }}));
  dichroic.position.set(-1.7, 0.75, 0); dichroic.rotation.y = Math.PI / 4; scene.add(dichroic);

  // 2. Diamond Crystal + Atomic Lattice + NV Defect + Precessing Spin
  const dGroup = new THREE.Group(); dGroup.position.set(0.2, 0.78, 0);
  dGroup.add(new THREE.Mesh(new THREE.OctahedronGeometry(0.60, 0), new THREE.MeshPhysicalMaterial({{ color: 0xbfefff, transparent: true, opacity: 0.34, roughness: 0.06 }})));
  const cMat = new THREE.MeshStandardMaterial({{ color: 0x94a3b8 }});
  const nMat = new THREE.MeshStandardMaterial({{ color: 0x3b82f6, emissive: 0x1d4ed8, emissiveIntensity: 0.7 }});
  const vMat = new THREE.MeshStandardMaterial({{ color: 0xf43f5e, emissive: 0xe11d48, emissiveIntensity: 0.9 }});
  const pts = [[0,0,0],[0.17,0.17,0.17],[-0.17,-0.17,0.17],[0.17,-0.17,-0.17],[-0.17,0.17,-0.17]];
  pts.forEach((pt, i) => {{
    const atom = new THREE.Mesh(new THREE.SphereGeometry(i <= 1 ? 0.072 : 0.05, 10, 10), i === 0 ? vMat : (i === 1 ? nMat : cMat));
    atom.position.set(pt[0], pt[1], pt[2]); dGroup.add(atom);
  }});
  const spinArrow = new THREE.ArrowHelper(new THREE.Vector3(1,1,1).normalize(), new THREE.Vector3(0,0,0), 0.50, 0xfacc15, 0.14, 0.09);
  dGroup.add(spinArrow);
  scene.add(dGroup);

  // 3. MW Antenna + Pulsing RF Ring + Synthesizer
  const mwCoil = new THREE.Mesh(new THREE.TorusGeometry(0.75, 0.042, 10, 28), new THREE.MeshStandardMaterial({{ color: 0xf97316, metalness: 0.85, roughness: 0.25 }}));
  mwCoil.position.set(0.2, 0.78, 0); mwCoil.rotation.x = Math.PI / 2; scene.add(mwCoil);
  const rfMat = new THREE.MeshBasicMaterial({{ color: 0xfb923c, side: THREE.DoubleSide, transparent: true, opacity: 0.65 }});
  const rfRing = new THREE.Mesh(new THREE.RingGeometry(0.32, 0.42, 28), rfMat);
  rfRing.position.set(0.2, 0.78, 0); rfRing.rotation.x = Math.PI / 2; scene.add(rfRing);
  const mwBox = new THREE.Mesh(new THREE.BoxGeometry(1.6, 0.6, 1.0), new THREE.MeshStandardMaterial({{ color: 0x1e293b, metalness: 0.6 }}));
  mwBox.position.set(0.2, 0.30, 2.2); scene.add(mwBox);

  // 4. Helmholtz Magnetic Coils + Dynamic Live B-Field Vector Arrow
  const helmMat = new THREE.MeshStandardMaterial({{ color: 0x38bdf8, metalness: 0.7, roughness: 0.3 }});
  const c1 = new THREE.Mesh(new THREE.TorusGeometry(1.4, 0.07, 10, 32), helmMat); c1.position.set(0.2, 0.78, -1.2); scene.add(c1);
  const c2 = c1.clone(); c2.position.set(0.2, 0.78, 1.2); scene.add(c2);
  const bArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(-0.8, 0.78, 0), 2.1, 0x38bdf8, 0.24, 0.13);
  scene.add(bArrow);

  // 5. Red Fluorescence -> Filter -> APD Photodetector
  const redMat = new THREE.MeshBasicMaterial({{ color: 0xf43f5e, transparent: true, opacity: 0.9 }});
  const red1 = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.075, 1.9, 10), redMat);
  red1.rotation.z = Math.PI / 2; red1.position.set(-0.75, 0.75, 0); scene.add(red1);
  const red2 = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 2.3, 10), redMat);
  red2.rotation.x = Math.PI / 2; red2.position.set(-1.7, 0.75, -1.15); scene.add(red2);
  const optFilter = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.42, 0.11, 18), new THREE.MeshPhysicalMaterial({{ color: 0xe11d48, transparent: true, opacity: 0.65 }}));
  optFilter.rotation.x = Math.PI / 2; optFilter.position.set(-1.7, 0.75, -1.7); scene.add(optFilter);
  const apd = new THREE.Mesh(new THREE.BoxGeometry(1.0, 0.85, 1.0), new THREE.MeshStandardMaterial({{ color: 0x0f172a, metalness: 0.7 }}));
  apd.position.set(-1.7, 0.75, -2.6); scene.add(apd);

  const photons = [];
  const pGeo = new THREE.SphereGeometry(0.045, 8, 8);
  const gMat = new THREE.MeshBasicMaterial({{ color: 0x4ade80 }});
  const rMat = new THREE.MeshBasicMaterial({{ color: 0xfb7185 }});
  for (let i = 0; i < 12; i++) {{
    const sp = new THREE.Mesh(pGeo, i < 6 ? gMat : rMat);
    scene.add(sp); photons.push({{ mesh: sp, isGreen: i < 6, phase: (i % 6) / 6.0 }});
  }}

  glCanvas.addEventListener('mousedown', (e) => {{ dragging = true; px = e.clientX; py = e.clientY; }});
  window.addEventListener('mouseup', () => {{ dragging = false; }});
  window.addEventListener('mousemove', (e) => {{
    if (!dragging) return;
    yaw -= (e.clientX - px) * 0.008;
    pitch = Math.max(0.1, Math.min(1.4, pitch + (e.clientY - py) * 0.008));
    px = e.clientX; py = e.clientY;
  }});
  glCanvas.addEventListener('wheel', (e) => {{
    e.preventDefault();
    dist = Math.max(5.5, Math.min(22, dist + e.deltaY * 0.015));
  }}, {{ passive: false }});

  // -----------------------------------------------------------------------
  // Live 2D ODMR Spectrum Canvas
  // -----------------------------------------------------------------------
  const specCanvas = document.getElementById('spec-canvas');
  const specCtx = specCanvas.getContext('2d');

  function drawSpectrum(nv) {{
    const w = specCanvas.width = specCanvas.clientWidth;
    const h = specCanvas.height = specCanvas.clientHeight;
    if (w < 20 || h < 20) return;
    specCtx.clearRect(0, 0, w, h);
    specCtx.fillStyle = '#08101d';
    specCtx.fillRect(0, 0, w, h);

    const fg = nv.freq_grid_ghz || [];
    const fn = nv.fluor_noisy || [];
    const fc = nv.fluor_clean || [];
    if (fg.length < 2) return;

    const padL = 42, padR = 14, padT = 22, padB = 24;
    const pw = w - padL - padR, ph = h - padT - padB;
    const fMin = fg[0], fMax = fg[fg.length - 1];
    let yMin = 0.82, yMax = 1.03;
    for (const v of fn) {{ if (v < yMin) yMin = v - 0.01; if (v > yMax) yMax = v + 0.01; }}

    const fx = (f) => padL + ((f - fMin) / Math.max(fMax - fMin, 1e-6)) * pw;
    const fy = (y) => padT + (1.0 - (y - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;

    // Grid
    specCtx.strokeStyle = 'rgba(148,163,184,0.14)'; specCtx.lineWidth = 1;
    specCtx.beginPath();
    specCtx.moveTo(padL, padT); specCtx.lineTo(padL, h - padB); specCtx.lineTo(w - padR, h - padB);
    specCtx.stroke();

    // Title
    specCtx.fillStyle = '#cbd5e1'; specCtx.font = 'bold 11px Segoe UI';
    specCtx.fillText(`CW-ODMR Fluorescence vs MW Freq [GHz] (f-=${{(nv.f_minus_ghz||2.87).toFixed(4)}}, f+=${{(nv.f_plus_ghz||2.87).toFixed(4)}})`, padL, 14);

    // Clean Lorentzian
    specCtx.strokeStyle = '#38bdf8'; specCtx.lineWidth = 1.5; specCtx.setLineDash([4, 3]);
    specCtx.beginPath();
    for (let i = 0; i < fg.length; i++) {{
      const x = fx(fg[i]), y = fy(fc[i]);
      if (i === 0) specCtx.moveTo(x, y); else specCtx.lineTo(x, y);
    }}
    specCtx.stroke(); specCtx.setLineDash([]);

    // Noisy Fluorescence
    specCtx.strokeStyle = '#f43f5e'; specCtx.lineWidth = 1.7;
    specCtx.beginPath();
    for (let i = 0; i < fg.length; i++) {{
      const x = fx(fg[i]), y = fy(fn[i]);
      if (i === 0) specCtx.moveTo(x, y); else specCtx.lineTo(x, y);
    }}
    specCtx.stroke();

    // MW Cursor
    const mx = fx(nv.mw_freq_ghz || 2.87);
    specCtx.strokeStyle = '#22c55e'; specCtx.lineWidth = 1.8;
    specCtx.beginPath(); specCtx.moveTo(mx, padT); specCtx.lineTo(mx, h - padB); specCtx.stroke();

    // X labels
    specCtx.fillStyle = '#94a3b8'; specCtx.font = '10px Segoe UI';
    specCtx.fillText(fMin.toFixed(4), padL, h - 7);
    specCtx.fillText(((fMin + fMax) * 0.5).toFixed(4), padL + pw * 0.45, h - 7);
    specCtx.fillText(fMax.toFixed(4) + ' GHz', w - padR - 58, h - 7);
    specCtx.fillText(yMin.toFixed(2), 6, h - padB);
    specCtx.fillText(yMax.toFixed(2), 6, padT + 8);
  }}

  // -----------------------------------------------------------------------
  // WebSocket Sync + Controls
  // -----------------------------------------------------------------------
  let ws = null;
  function sendLab(obj) {{
    obj.type = 'nv_lab';
    if (ws && ws.readyState === WebSocket.OPEN) {{
      ws.send(JSON.stringify(obj));
    }} else {{
      fetch(`${{BRIDGE_HTTP}}/control`, {{
        method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(obj),
      }}).catch(() => {{}});
    }}
  }}

  function updateLabUI(nv) {{
    if (!nv) return;
    labState = nv;
    document.getElementById('nv-time').textContent = `${{(nv.time_s ?? 0).toFixed(2)}} s`;
    document.getElementById('nv-zfs').textContent = `${{(nv.zfs_ghz ?? 2.87).toFixed(5)}} GHz`;
    const pr = nv.b_projections_ut || [0,0,0,0];
    document.getElementById('nv-proj').textContent = pr.map(v => Number(v).toFixed(1)).join(', ') + ' µT';
    document.getElementById('nv-bmag').textContent = `${{(nv.b_applied_mag_ut ?? 0).toFixed(2)}} µT`;
    document.getElementById('nv-best').textContent = `${{(nv.b_est_ut ?? 0).toFixed(2)}} µT`;
    document.getElementById('nv-df').textContent = `${{(nv.splitting_mhz ?? 0).toFixed(2)}} MHz`;
    document.getElementById('nv-fl').textContent = `${{(nv.fluor_at_mw ?? 1).toFixed(4)}}`;

    const resTag = document.getElementById('nv-res-tag');
    resTag.textContent = nv.near_resonance ? '⚡ ON ODMR RESONANCE' : '● OFF RESONANCE';
    resTag.className = nv.near_resonance ? 'res-tag res-on' : 'res-tag res-off';

    document.getElementById('r-freqs').textContent = `${{(nv.f_minus_ghz ?? 2.87).toFixed(4)}} / ${{(nv.f_plus_ghz ?? 2.87).toFixed(4)}} GHz`;
    document.getElementById('r-cw').textContent = `${{(nv.eff_contrast_pct ?? 4).toFixed(1)}}% / ${{(nv.eff_linewidth_mhz ?? 3.5).toFixed(2)}} MHz`;
    document.getElementById('r-unc').textContent = `${{(nv.uncertainty_nt ?? 15).toFixed(1)}} nT / ${{( (nv.meas_err_ut||0)*1000 ).toFixed(1)}} nT`;

    const bVec = nv.b_applied_vec_ut || [40, 10, 10];
    const vB = new THREE.Vector3(bVec[0], bVec[2], bVec[1]);
    if (vB.length() > 1e-4) {{
      const dir = vB.clone().normalize();
      bArrow.setDirection(dir);
      bArrow.position.copy(new THREE.Vector3(0.2, 0.78, 0).sub(dir.clone().multiplyScalar(1.05)));
    }}
    greenBeamMat.opacity = 0.25 + 0.7 * ((nv.laser_power_pct ?? 80) / 100);

    // Sync toggle buttons & non-focused sliders
    const btnC = document.getElementById('btn-couple');
    btnC.textContent = nv.coupled_to_flight ? 'Flight Coupled: ON' : 'Flight Coupled: OFF';
    btnC.classList.toggle('active', !!nv.coupled_to_flight);
    document.getElementById('btn-axes').textContent = nv.axis_mode === 'Single <111> Axis' ? 'Axes: Single <111>' : 'Axes: All 4 <111>';
    const btnS = document.getElementById('btn-sweep');
    btnS.textContent = nv.auto_sweep_mw ? 'MW Auto-Sweep: ON' : 'MW Auto-Sweep: OFF';
    btnS.classList.toggle('active', !!nv.auto_sweep_mw);

    const slMw = document.getElementById('sl-mw');
    if (document.activeElement !== slMw) {{
      slMw.value = nv.mw_freq_ghz ?? 2.87;
      document.getElementById('v-mw').textContent = `${{Number(slMw.value).toFixed(4)}}G`;
    }}
    const syncSlider = (id, lblId, val, fmt) => {{
      const el = document.getElementById(id);
      if (el && document.activeElement !== el && val !== undefined) {{
        el.value = val;
        document.getElementById(lblId).textContent = fmt(val);
      }}
    }};
    syncSlider('sl-bmag', 'v-bmag', nv.b_strength_ut, v => `${{Math.round(v)}} µT`);
    syncSlider('sl-baz', 'v-baz', nv.b_azimuth_deg, v => `${{Math.round(v)}}°`);
    syncSlider('sl-mwp', 'v-mwp', nv.mw_power_dbm, v => `${{Math.round(v)}} dBm`);
    syncSlider('sl-las', 'v-las', nv.laser_power_pct, v => `${{Math.round(v)}}%`);
    syncSlider('sl-noise', 'v-noise', nv.noise_nt, v => `${{Math.round(v)}} nT`);
    syncSlider('sl-dur', 'v-dur', nv.duration_ms, v => `${{Math.round(v)}} ms`);
    drawSpectrum(nv);
  }}

  const nvWsTag = document.getElementById('nv-ws-tag');
  function connectWS() {{
    ws = new WebSocket(BRIDGE_WS);
    ws.onopen = () => {{
      if (nvWsTag) {{ nvWsTag.textContent = 'LINK: LIVE'; nvWsTag.className = 'ws-tag ws-live'; }}
      showNvBanner('');
    }};
    ws.onmessage = (evt) => {{
      try {{
        const payload = JSON.parse(evt.data);
        if (payload.nv_lab) updateLabUI(payload.nv_lab);
      }} catch (_e) {{}}
    }};
    ws.onerror = () => {{
      if (nvWsTag) {{ nvWsTag.textContent = 'LINK: RETRY'; nvWsTag.className = 'ws-tag ws-err'; }}
    }};
    ws.onclose = () => {{
      if (nvWsTag) {{ nvWsTag.textContent = 'LINK: RECONNECT'; nvWsTag.className = 'ws-tag ws-err'; }}
      setTimeout(connectWS, 800);
    }};
  }}
  connectWS();

  setInterval(() => {{
    if (!ws || ws.readyState !== WebSocket.OPEN) {{
      fetch(`${{BRIDGE_HTTP}}/state`).then(r => r.json()).then(payload => {{
        if (payload.nv_lab) updateLabUI(payload.nv_lab);
      }}).catch(() => {{}});
    }}
  }}, 500);

  document.getElementById('btn-couple').addEventListener('click', () => sendLab({{ coupled_to_flight: !labState.coupled_to_flight }}));
  document.getElementById('btn-axes').addEventListener('click', () => {{
    const next = labState.axis_mode === 'Single <111> Axis' ? 'All 4 <111> Axes' : 'Single <111> Axis';
    sendLab({{ axis_mode: next }});
  }});
  document.getElementById('btn-sweep').addEventListener('click', () => sendLab({{ auto_sweep_mw: !labState.auto_sweep_mw }}));

  document.getElementById('sl-mw').addEventListener('input', (e) => {{
    document.getElementById('v-mw').textContent = `${{Number(e.target.value).toFixed(4)}}G`;
    sendLab({{ mw_freq_ghz: Number(e.target.value), auto_sweep_mw: false }});
  }});
  document.getElementById('sl-bmag').addEventListener('input', (e) => {{
    document.getElementById('v-bmag').textContent = `${{e.target.value}} µT`;
    sendLab({{ coupled_to_flight: false, b_strength_ut: Number(e.target.value) }});
  }});
  document.getElementById('sl-baz').addEventListener('input', (e) => {{
    document.getElementById('v-baz').textContent = `${{e.target.value}}°`;
    sendLab({{ coupled_to_flight: false, b_azimuth_deg: Number(e.target.value) }});
  }});
  document.getElementById('sl-mwp').addEventListener('input', (e) => {{
    document.getElementById('v-mwp').textContent = `${{e.target.value}} dBm`;
    sendLab({{ mw_power_dbm: Number(e.target.value) }});
  }});
  document.getElementById('sl-las').addEventListener('input', (e) => {{
    document.getElementById('v-las').textContent = `${{e.target.value}}%`;
    sendLab({{ laser_power_pct: Number(e.target.value) }});
  }});
  document.getElementById('sl-noise').addEventListener('input', (e) => {{
    document.getElementById('v-noise').textContent = `${{e.target.value}} nT`;
    sendLab({{ noise_nt: Number(e.target.value) }});
  }});
  document.getElementById('sl-dur').addEventListener('input', (e) => {{
    document.getElementById('v-dur').textContent = `${{e.target.value}} ms`;
    sendLab({{ duration_ms: Number(e.target.value) }});
  }});

  window.addEventListener('resize', () => {{
    renderer.setSize(benchBox.clientWidth, benchBox.clientHeight);
    camera.aspect = benchBox.clientWidth / Math.max(benchBox.clientHeight, 1);
    camera.updateProjectionMatrix();
    drawSpectrum(labState);
  }});

  let t0 = performance.now();
  function animate() {{
    requestAnimationFrame(animate);
    const t = (performance.now() - t0) / 1000.0;
    spinArrow.rotation.y = t * 3.5;
    rfRing.scale.setScalar(0.8 + 0.6 * ((t * 1.4) % 1.0));
    rfMat.opacity = (1.0 - ((t * 1.4) % 1.0)) * 0.75;
    const fOp = labState.near_resonance ? 0.42 : 0.92;
    redMat.opacity = fOp * (0.85 + 0.15 * Math.sin(t * 7.0));

    for (const p of photons) {{
      const u = (p.phase + t * 0.85) % 1.0;
      if (p.isGreen) {{
        p.mesh.position.set(-3.1 + u * 3.3, 0.75, 0);
      }} else {{
        if (u < 0.45) p.mesh.position.set(0.2 - (u / 0.45) * 1.9, 0.75, 0);
        else p.mesh.position.set(-1.7, 0.75, -((u - 0.45) / 0.55) * 2.2);
      }}
    }}

    camera.position.set(dist * Math.cos(pitch) * Math.sin(yaw), dist * Math.sin(pitch) + 0.5, dist * Math.cos(pitch) * Math.cos(yaw));
    camera.lookAt(-0.6, 0.7, -0.3);
    renderer.render(scene, camera);
  }}
  animate();
}})();
</script>
</body>
</html>
"""

