"""
International Standard Atmosphere (ISA) model and Ideal Gas Law density calculation.

Equations (Troposphere h <= 11,000 m, with isothermal lower stratosphere above):
- Temperature: T(h) = T_sl - L * h   (K), clamped above 150 K
- Pressure:    P(h) = P_sl * (T(h) / T_sl) ** (g / (R * L))   (Pa)
- Air density: rho(h) = P(h) / (R * T(h))   (kg/m^3)  [Ideal Gas Law]

Inverse barometric altitude from measured pressure P:
- h_baro = (T_sl / L) * (1 - (P / P_sl) ** (R * L / g))
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from config import ATM_PRESSURE_PA, STANDARD_GRAVITY

ISA_SEA_LEVEL_TEMP_K = 288.15              # 15.0 degC
ISA_LAPSE_RATE_K_PER_M = 0.0065            # Standard tropospheric lapse rate [K/m]
DRY_AIR_GAS_CONST_J_KG_K = 287.05287       # Specific gas constant for dry air R [J/(kg*K)]
TROPOPAUSE_ALT_M = 11000.0                 # Troposphere ceiling [m]
KELVIN_OFFSET = 273.15


@dataclass(frozen=True)
class AtmosphereState:
    """Instantaneous atmospheric state at aircraft altitude."""
    altitude_m: float
    temperature_k: float
    temperature_c: float
    pressure_pa: float
    density_kg_m3: float


def compute_atmosphere(
    altitude_m: float,
    sea_level_temp_c: float = 15.0,
    sea_level_pressure_pa: float = ATM_PRESSURE_PA,
) -> AtmosphereState:
    """
    Compute ISA temperature, barometric pressure, and ideal-gas air density at altitude_m.
    Supports configurable surface temperature [degC] and surface pressure [Pa].
    """
    alt_clean = float(altitude_m) if np.isfinite(altitude_m) else 0.0
    temp_c_clean = float(sea_level_temp_c) if np.isfinite(sea_level_temp_c) else 15.0
    press_clean = float(sea_level_pressure_pa) if np.isfinite(sea_level_pressure_pa) else ATM_PRESSURE_PA

    h = float(np.clip(alt_clean, -500.0, 50000.0))
    t_sl_k = float(np.clip(temp_c_clean + KELVIN_OFFSET, 160.0, 350.0))
    p_sl = float(np.clip(press_clean, 1000.0, 200000.0))

    g = STANDARD_GRAVITY
    r_air = DRY_AIR_GAS_CONST_J_KG_K
    lapse = ISA_LAPSE_RATE_K_PER_M

    if h <= TROPOPAUSE_ALT_M:
        temp_k = max(t_sl_k - lapse * h, 150.0)
        pressure_pa = p_sl * (temp_k / t_sl_k) ** (g / (r_air * lapse))
    else:
        temp_trop_k = max(t_sl_k - lapse * TROPOPAUSE_ALT_M, 150.0)
        p_trop = p_sl * (temp_trop_k / t_sl_k) ** (g / (r_air * lapse))
        temp_k = temp_trop_k
        pressure_pa = p_trop * float(np.exp(-g * (h - TROPOPAUSE_ALT_M) / (r_air * temp_trop_k)))

    density_kg_m3 = pressure_pa / (r_air * temp_k)

    return AtmosphereState(
        altitude_m=h,
        temperature_k=temp_k,
        temperature_c=temp_k - KELVIN_OFFSET,
        pressure_pa=pressure_pa,
        density_kg_m3=density_kg_m3,
    )


def pressure_to_barometric_altitude(
    pressure_pa: float,
    sea_level_temp_c: float = 15.0,
    sea_level_pressure_pa: float = ATM_PRESSURE_PA,
) -> float:
    """Invert the ISA barometric equation to estimate altitude [m] from measured static pressure [Pa]."""
    p_clean = float(pressure_pa) if np.isfinite(pressure_pa) else ATM_PRESSURE_PA
    temp_c_clean = float(sea_level_temp_c) if np.isfinite(sea_level_temp_c) else 15.0
    press_clean = float(sea_level_pressure_pa) if np.isfinite(sea_level_pressure_pa) else ATM_PRESSURE_PA

    p = float(max(p_clean, 100.0))
    t_sl_k = float(np.clip(temp_c_clean + KELVIN_OFFSET, 160.0, 350.0))
    p_sl = float(np.clip(press_clean, 1000.0, 200000.0))
    g = STANDARD_GRAVITY
    r_air = DRY_AIR_GAS_CONST_J_KG_K
    lapse = ISA_LAPSE_RATE_K_PER_M

    exponent = (r_air * lapse) / g
    temp_trop_k = max(t_sl_k - lapse * TROPOPAUSE_ALT_M, 150.0)
    p_trop = p_sl * (temp_trop_k / t_sl_k) ** (g / (r_air * lapse))

    if p >= p_trop:
        return (t_sl_k / lapse) * (1.0 - (p / p_sl) ** exponent)
    return TROPOPAUSE_ALT_M - (r_air * temp_trop_k / g) * float(np.log(p / p_trop))
