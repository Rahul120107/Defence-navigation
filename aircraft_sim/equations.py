"""
Live Physics & Equations Substitution Builder.

Generates the structured Physics & Equations breakdown directly from a single
synchronized simulation record (ground truth state + configuration), displaying:
- Parameter name
- Mathematical equation
- Current input values
- Explicit numerical substitution of current values
- Calculated output
- SI unit
"""

from __future__ import annotations

from typing import Any

from config import STANDARD_GRAVITY
from aircraft_sim.atmosphere import DRY_AIR_GAS_CONST_J_KG_K, ISA_LAPSE_RATE_K_PER_M, KELVIN_OFFSET
from aircraft_sim.models import SimulationConfig
from aircraft_sim.south_india_geo import EARTH_MEAN_RADIUS_M, wgs84_radii


def build_equations_table(rec: dict[str, Any], cfg: SimulationConfig) -> list[dict[str, str]]:
    """
    Build live equation rows with numerical substitutions from a single simulation state record.
    """
    if not rec:
        return []

    alt = float(rec.get("altitude_m", 0.0))
    t_sl_k = float(cfg.environment.sea_level_temp_c) + KELVIN_OFFSET
    p_sl = float(cfg.environment.sea_level_pressure_pa)
    temp_c = float(rec.get("temperature_c", 15.0))
    temp_k = temp_c + KELVIN_OFFSET
    press_pa = float(rec.get("pressure_pa", 101325.0))
    rho = float(rec.get("air_density_kg_m3", 1.225))

    va = float(rec.get("airspeed_mps", 0.0))
    vg = float(rec.get("ground_speed_mps", 0.0))
    q_dyn = float(rec.get("dynamic_pressure_pa", 0.0))
    s_area = float(cfg.aircraft.wing_area_m2)
    cl_eff = float(rec.get("cl_eff", cfg.aircraft.cl0))
    cd_eff = float(rec.get("cd_eff", cfg.aircraft.cd0))
    lift = float(rec.get("lift_n", 0.0))
    drag = float(rec.get("drag_n", 0.0))
    mass = float(rec.get("mass_kg", cfg.aircraft.mass_kg))
    weight = float(rec.get("weight_n", mass * STANDARD_GRAVITY))
    thr_frac = float(rec.get("throttle", cfg.controls.throttle))
    t_max = float(cfg.aircraft.max_thrust_n)
    thrust = float(rec.get("thrust_n", 0.0))
    a_mag = float(rec.get("accel_mag_mps2", 0.0))
    f_net_mag = a_mag * mass

    vn = float(rec.get("vel_north_mps", 0.0))
    ve = float(rec.get("vel_east_mps", 0.0))
    lat = float(rec.get("lat_deg", cfg.initial.origin_lat_deg))
    lon = float(rec.get("lon_deg", cfg.initial.origin_lon_deg))
    r_m, r_n = wgs84_radii(lat)
    dlat_deg_s = (vn / (r_m + alt)) * (180.0 / 3.141592653589793)
    dlon_deg_s = (ve / ((r_n + alt) * max(0.01, abs(__import__("math").cos(lat * 3.141592653589793 / 180.0))))) * (180.0 / 3.141592653589793)

    wind_spd = float(rec.get("wind_speed_mps", 0.0))
    wind_dir = float(rec.get("wind_direction_deg", 0.0))
    hdg = float(rec.get("heading_deg", 0.0))
    track = float(rec.get("ground_track_deg", hdg))
    dist_km = float(rec.get("distance_to_dest_m", 0.0)) / 1000.0
    terrain_m = float(rec.get("terrain_elev_m", 0.0))
    alt_agl = float(rec.get("altitude_agl_m", alt - terrain_m))

    b_mag = float(rec.get("mag_mag_ut", 0.0))
    nv_zfs = float(rec.get("meas_nv_zfs_ghz", 2.87))
    t_nv = float(cfg.sensors.nv_temperature_k)

    return [
        {
            "Parameter": "ISA Air Temperature",
            "Equation": "T = T_sl - L * h",
            "Inputs": f"T_sl={t_sl_k:.2f} K, L={ISA_LAPSE_RATE_K_PER_M} K/m, h={alt:.1f} m",
            "Substitution": f"{t_sl_k:.2f} - {ISA_LAPSE_RATE_K_PER_M} * {alt:.1f}",
            "Output": f"{temp_k:.2f} K ({temp_c:.2f} °C)",
            "SI Unit": "K",
        },
        {
            "Parameter": "ISA Atmospheric Pressure",
            "Equation": "P = P_sl * (T / T_sl)^(g / (R * L))",
            "Inputs": f"P_sl={p_sl:.0f} Pa, T={temp_k:.2f} K, T_sl={t_sl_k:.2f} K",
            "Substitution": f"{p_sl:.0f} * ({temp_k:.2f} / {t_sl_k:.2f})^5.2559",
            "Output": f"{press_pa:.1f}",
            "SI Unit": "Pa",
        },
        {
            "Parameter": "Air Density (Ideal Gas Law)",
            "Equation": "rho = P / (R * T)",
            "Inputs": f"P={press_pa:.1f} Pa, R={DRY_AIR_GAS_CONST_J_KG_K:.2f} J/(kg·K), T={temp_k:.2f} K",
            "Substitution": f"{press_pa:.1f} / ({DRY_AIR_GAS_CONST_J_KG_K:.2f} * {temp_k:.2f})",
            "Output": f"{rho:.4f}",
            "SI Unit": "kg/m³",
        },
        {
            "Parameter": "Dynamic Pressure",
            "Equation": "q = 0.5 * rho * Va^2",
            "Inputs": f"rho={rho:.4f} kg/m³, Va={va:.2f} m/s",
            "Substitution": f"0.5 * {rho:.4f} * ({va:.2f})^2",
            "Output": f"{q_dyn:.2f}",
            "SI Unit": "Pa",
        },
        {
            "Parameter": "Lift Force",
            "Equation": "L = q * S * CL",
            "Inputs": f"q={q_dyn:.2f} Pa, S={s_area:.2f} m², CL={cl_eff:.3f}",
            "Substitution": f"{q_dyn:.2f} * {s_area:.2f} * {cl_eff:.3f}",
            "Output": f"{lift:.2f}",
            "SI Unit": "N",
        },
        {
            "Parameter": "Drag Force",
            "Equation": "D = q * S * CD",
            "Inputs": f"q={q_dyn:.2f} Pa, S={s_area:.2f} m², CD={cd_eff:.4f}",
            "Substitution": f"{q_dyn:.2f} * {s_area:.2f} * {cd_eff:.4f}",
            "Output": f"{drag:.2f}",
            "SI Unit": "N",
        },
        {
            "Parameter": "Engine Thrust",
            "Equation": "T_eng = throttle * T_max * (rho / 1.225)^0.7",
            "Inputs": f"throttle={thr_frac:.2f}, T_max={t_max:.1f} N, rho={rho:.4f} kg/m³",
            "Substitution": f"{thr_frac:.2f} * {t_max:.1f} * ({rho:.4f} / 1.225)^0.7",
            "Output": f"{thrust:.2f}",
            "SI Unit": "N",
        },
        {
            "Parameter": "Aircraft Weight",
            "Equation": "W = m * g",
            "Inputs": f"m={mass:.2f} kg, g={STANDARD_GRAVITY:.5f} m/s²",
            "Substitution": f"{mass:.2f} * {STANDARD_GRAVITY:.5f}",
            "Output": f"{weight:.2f}",
            "SI Unit": "N",
        },
        {
            "Parameter": "Net Acceleration",
            "Equation": "a = F_net / m",
            "Inputs": f"|F_net|={f_net_mag:.2f} N, m={mass:.2f} kg",
            "Substitution": f"{f_net_mag:.2f} / {mass:.2f}",
            "Output": f"{a_mag:.3f}",
            "SI Unit": "m/s²",
        },
        {
            "Parameter": "Ground Velocity & Speed",
            "Equation": "V_g = ||V_air + V_wind||",
            "Inputs": f"Va={va:.2f} m/s @ {hdg:.1f}°, Wind={wind_spd:.2f} m/s FROM {wind_dir:.0f}°",
            "Substitution": f"||(vN_air + wN, vE_air + wE, vD)|| = ||({vn:.2f}, {ve:.2f}, {rec.get('vel_down_mps', 0.0):.2f})||",
            "Output": f"{vg:.2f}",
            "SI Unit": "m/s",
        },
        {
            "Parameter": "Ground Track Angle",
            "Equation": "chi = atan2(v_E, v_N) mod 360°",
            "Inputs": f"v_E={ve:.2f} m/s, v_N={vn:.2f} m/s",
            "Substitution": f"atan2({ve:.2f}, {vn:.2f})",
            "Output": f"{track:.2f}",
            "SI Unit": "deg",
        },
        {
            "Parameter": "Geographic Latitude Rate",
            "Equation": "d(lat)/dt = v_N / (R_M + h)",
            "Inputs": f"v_N={vn:.2f} m/s, R_M={r_m:.0f} m, h={alt:.1f} m",
            "Substitution": f"{vn:.2f} / ({r_m:.0f} + {alt:.1f})",
            "Output": f"{dlat_deg_s:+.6f} deg/s (lat={lat:.5f}°N)",
            "SI Unit": "deg/s",
        },
        {
            "Parameter": "Geographic Longitude Rate",
            "Equation": "d(lon)/dt = v_E / ((R_N + h) * cos(lat))",
            "Inputs": f"v_E={ve:.2f} m/s, R_N={r_n:.0f} m, lat={lat:.4f}°",
            "Substitution": f"{ve:.2f} / (({r_n:.0f} + {alt:.1f}) * cos({lat:.4f}°))",
            "Output": f"{dlon_deg_s:+.6f} deg/s (lon={lon:.5f}°E)",
            "SI Unit": "deg/s",
        },
        {
            "Parameter": "Altitude Above Ground (AGL)",
            "Equation": "h_AGL = h_AMSL - h_terrain(lat, lon)",
            "Inputs": f"h_AMSL={alt:.1f} m, h_terrain={terrain_m:.1f} m",
            "Substitution": f"{alt:.1f} - {terrain_m:.1f}",
            "Output": f"{alt_agl:.1f}",
            "SI Unit": "m",
        },
        {
            "Parameter": "Geodesic Distance to Dest",
            "Equation": "d = 2 * R_E * asin(sqrt(hav(dlat) + cos(lat1)cos(lat2)hav(dlon)))",
            "Inputs": f"R_E={EARTH_MEAN_RADIUS_M:.0f} m, ({lat:.4f}°N,{lon:.4f}°E) -> {cfg.initial.destination_city}",
            "Substitution": f"Haversine({lat:.4f}°, {lon:.4f}° -> {cfg.initial.destination_lat_deg:.4f}°, {cfg.initial.destination_lon_deg:.4f}°)",
            "Output": f"{dist_km:.3f} km ({dist_km * 1000.0:.1f} m)",
            "SI Unit": "m",
        },
        {
            "Parameter": "NV Zero-Field Splitting D(T)",
            "Equation": "D(T) = D_0 + (-74.2 kHz/K) * (T_NV - 298.15)",
            "Inputs": f"D_0=2.870000 GHz, T_NV={t_nv:.2f} K, |B|={b_mag:.2f} µT",
            "Substitution": f"2.87e9 + (-74200) * ({t_nv:.2f} - 298.15)",
            "Output": f"{nv_zfs:.6f}",
            "SI Unit": "GHz",
        },
    ]
