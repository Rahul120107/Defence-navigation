"""
Aerodynamic, Propulsion, and Gravitational Force Model.

All calculations use pure SI units and follow the Body FRD / Navigation NED convention:
- Dynamic pressure:  q = 0.5 * rho * Va^2                       [Pa]
- Lift force:        L = q * S * Cl_eff                         [N]
- Drag force:        D = q * S * Cd_eff                         [N]
- Side force:        Y = -q * S * Cy_beta * beta                [N]
- Weight:            W = m * g  (acting along +Z_ned Down)      [N]
- Thrust:            T = clip(throttle, 0, 1) * T_max (+x_body) [N]

Wind-to-Body Force Transformation:
In the wind/stability frame aligned with airspeed vector v_air_b = [u_a, v_a, w_a]:
  alpha = atan2(w_a, u_a)              (angle of attack)
  beta  = asin(v_a / Va)               (sideslip angle)
  F_aero_body_x = -D * cos(alpha) * cos(beta) + L * sin(alpha)
  F_aero_body_y =  Y - D * sin(beta)
  F_aero_body_z = -D * sin(alpha) * cos(beta) - L * cos(alpha)
When alpha = 0, beta = 0:
  F_aero_body = [-D, 0, -L]  (Drag backward, Lift upward along -z_body).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from config import STANDARD_GRAVITY, euler_to_dcm_bn, euler_to_dcm_nb
from aircraft_sim.models import AircraftConfig, ControlInputs


@dataclass(frozen=True)
class AeroForces:
    """Instantaneous aerodynamic, thrust, and net force breakdown."""
    airspeed_mps: float
    ground_speed_mps: float
    dynamic_pressure_pa: float
    alpha_rad: float
    beta_rad: float
    cl_eff: float
    cd_eff: float
    lift_n: float
    drag_n: float
    side_force_n: float
    thrust_n: float
    weight_n: float
    force_body_n: np.ndarray        # Total non-gravitational force in Body FRD [N]
    force_ned_n: np.ndarray         # Net total force (incl. gravity) in NED [N]
    accel_ned_mps2: np.ndarray      # Net inertial acceleration in NED [m/s^2]


def compute_dynamic_pressure(rho_kg_m3: float, airspeed_mps: float) -> float:
    """q = 0.5 * rho * Va^2 [Pa]."""
    va = float(max(airspeed_mps, 0.0))
    return 0.5 * float(max(rho_kg_m3, 0.0)) * va * va


def compute_lift(dynamic_pressure_pa: float, wing_area_m2: float, cl: float) -> float:
    """L = q * S * Cl [N]."""
    return float(dynamic_pressure_pa) * float(wing_area_m2) * float(cl)


def compute_drag(dynamic_pressure_pa: float, wing_area_m2: float, cd: float) -> float:
    """D = q * S * Cd [N]."""
    return float(dynamic_pressure_pa) * float(wing_area_m2) * float(cd)


def compute_thrust(
    throttle: float,
    max_thrust_n: float,
    rho_kg_m3: float | None = None,
) -> float:
    """
    Throttle- and air-density-dependent engine thrust:
    T = clip(throttle, 0, 1) * T_max * (rho / 1.225)^0.7  [N].
    When rho_kg_m3 is omitted, evaluates sea-level static thrust T = throttle * T_max.
    """
    thr = float(np.clip(throttle, 0.0, 1.0))
    t_sl = thr * float(max(max_thrust_n, 0.0))
    if rho_kg_m3 is None:
        return t_sl
    density_ratio = float(np.clip(rho_kg_m3 / 1.225, 0.05, 1.5))
    return t_sl * (density_ratio ** 0.7)


def compute_weight(mass_kg: float) -> float:
    """W = m * g [N]."""
    return float(max(mass_kg, 0.1)) * STANDARD_GRAVITY


def compute_forces_and_acceleration(
    vel_ned_mps: np.ndarray,
    wind_ned_mps: np.ndarray,
    euler_rad: np.ndarray,
    rho_kg_m3: float,
    aircraft: AircraftConfig,
    controls: ControlInputs,
) -> AeroForces:
    """
    Compute all aerodynamic forces, thrust, weight, and resulting 3D NED acceleration
    from the current aircraft state and atmospheric density.
    """
    roll, pitch, heading = float(euler_rad[0]), float(euler_rad[1]), float(euler_rad[2])
    r_nb = euler_to_dcm_nb(roll, pitch, heading)
    r_bn = euler_to_dcm_bn(roll, pitch, heading)

    v_air_ned = vel_ned_mps - wind_ned_mps
    airspeed = float(np.linalg.norm(v_air_ned))
    ground_speed = float(np.linalg.norm(vel_ned_mps))

    v_air_body = r_bn @ v_air_ned
    u_a, v_a, w_a = float(v_air_body[0]), float(v_air_body[1]), float(v_air_body[2])

    if airspeed > 0.2:
        # Smooth low-airspeed atan2 regularization prevents AoA spikes near zero airspeed
        u_eff = max(u_a, 0.75) if u_a >= 0.0 else min(u_a, -0.75)
        alpha = float(np.arctan2(w_a, u_eff if abs(u_a) < 0.75 else u_a))
        beta = float(np.arcsin(np.clip(v_a / max(airspeed, 0.75), -0.99, 0.99)))
    else:
        alpha = 0.0
        beta = 0.0

    q_dyn = compute_dynamic_pressure(rho_kg_m3, airspeed)

    # C^1 continuous stall-blended aerodynamic coefficients (exact linear polar for |alpha| <= 0.28 rad)
    alpha_stall = 0.28
    alpha_post = 0.48
    abs_a = abs(alpha)
    if abs_a <= alpha_stall:
        stall_blend = 0.0
    elif abs_a >= alpha_post:
        stall_blend = 1.0
    else:
        u_s = (abs_a - alpha_stall) / (alpha_post - alpha_stall)
        stall_blend = 3.0 * u_s * u_s - 2.0 * u_s * u_s * u_s

    cl_linear = aircraft.cl0 + aircraft.cl_alpha * alpha
    cl_post_stall = 1.15 * float(np.sin(2.0 * alpha))
    cl_eff = (1.0 - stall_blend) * cl_linear + stall_blend * cl_post_stall
    cd_eff = max(
        0.001,
        aircraft.cd0
        + aircraft.induced_drag_k * (cl_linear - aircraft.cl0) ** 2
        + 1.10 * stall_blend * (float(np.sin(alpha)) ** 2),
    )

    lift_n = compute_lift(q_dyn, aircraft.wing_area_m2, cl_eff)
    drag_n = compute_drag(q_dyn, aircraft.wing_area_m2, cd_eff)
    side_force_n = -q_dyn * aircraft.wing_area_m2 * aircraft.cy_beta * beta
    thrust_n = compute_thrust(controls.throttle, aircraft.max_thrust_n, rho_kg_m3=rho_kg_m3)
    weight_n = compute_weight(aircraft.mass_kg)

    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)

    f_aero_body = np.array([
        -drag_n * ca * cb + lift_n * sa,
        side_force_n - drag_n * sb,
        -drag_n * sa * cb - lift_n * ca,
    ], dtype=float)

    f_thrust_body = np.array([thrust_n, 0.0, 0.0], dtype=float)
    f_non_grav_body = f_aero_body + f_thrust_body

    f_grav_ned = np.array([0.0, 0.0, weight_n], dtype=float)
    f_net_ned = r_nb @ f_non_grav_body + f_grav_ned
    accel_ned = f_net_ned / max(aircraft.mass_kg, 0.1)

    return AeroForces(
        airspeed_mps=airspeed,
        ground_speed_mps=ground_speed,
        dynamic_pressure_pa=q_dyn,
        alpha_rad=alpha,
        beta_rad=beta,
        cl_eff=cl_eff,
        cd_eff=cd_eff,
        lift_n=lift_n,
        drag_n=drag_n,
        side_force_n=side_force_n,
        thrust_n=thrust_n,
        weight_n=weight_n,
        force_body_n=f_non_grav_body,
        force_ned_n=f_net_ned,
        accel_ned_mps2=accel_ned,
    )
