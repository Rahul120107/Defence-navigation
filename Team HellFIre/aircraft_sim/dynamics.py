"""
6-DOF Aircraft Rigid-Body Flight Dynamics & RK4 Numerical Integrator.

Integrates the 12-element continuous state vector:
    x = [N, E, D, vN, vE, vD, roll, pitch, heading, p, q, r]^T
using 4th-order Runge-Kutta (RK4) at every simulation time step dt_s.

Physical Consistency:
- Translational dynamics: dp/dt = v_ned, dv/dt = F_net_ned / m
- Rotational kinematics:  d(euler)/dt = E(roll, pitch) @ omega_body
- Rotational dynamics:    I * d(omega)/dt = tau_body - omega_body x (I * omega_body)
"""

from __future__ import annotations

import numpy as np

from config import (
    DEG_TO_RAD,
    STANDARD_GRAVITY,
    euler_kinematic_matrix,
    euler_to_dcm_nb,
    wrap_angle_rad,
    wrap_heading_rad,
)
from aircraft_sim.aerodynamics import AeroForces, compute_forces_and_acceleration
from aircraft_sim.atmosphere import compute_atmosphere
from aircraft_sim.models import (
    AircraftConfig,
    AircraftState,
    ControlInputs,
    EnvironmentConfig,
    InitialConditions,
)

MAX_PITCH_RAD = 85.0 * DEG_TO_RAD


def build_initial_state(
    initial: InitialConditions,
    wind_ned_mps: np.ndarray,
) -> AircraftState:
    """
    Construct the initial 12-state 6-DOF aircraft state from user initial conditions.
    Initial ground velocity satisfies v_ground = v_air + v_wind, where v_air is aligned
    with initial heading and pitch at magnitude initial.airspeed_mps.
    """
    roll = float(initial.roll_deg) * DEG_TO_RAD
    pitch = float(np.clip(initial.pitch_deg * DEG_TO_RAD, -MAX_PITCH_RAD, MAX_PITCH_RAD))
    heading = float(wrap_heading_rad(initial.heading_deg * DEG_TO_RAD))

    r_nb = euler_to_dcm_nb(roll, pitch, heading)
    v_air_body = np.array([float(max(initial.airspeed_mps, 0.0)), 0.0, 0.0], dtype=float)
    v_air_ned = r_nb @ v_air_body
    v_ground_ned = v_air_ned + wind_ned_mps

    pos_ned = np.array([
        float(initial.north_m),
        float(initial.east_m),
        -float(max(initial.altitude_m, 0.0)),
    ], dtype=float)

    return AircraftState(
        pos_ned_m=pos_ned,
        vel_ned_mps=v_ground_ned,
        euler_rad=np.array([roll, pitch, heading], dtype=float),
        rates_body_rad_s=np.zeros(3, dtype=float),
    )


def step_control_surfaces(controls: ControlInputs, dt_s: float, max_rate: float = 3.6) -> None:
    """
    Apply realistic actuator rate limiting to physical control surfaces
    (aileron, elevator, rudder) toward pilot stick commands.
    """
    max_delta = float(max_rate) * float(max(dt_s, 1e-4))
    for cmd_attr, surf_attr in (
        ("aileron_cmd", "surf_aileron"),
        ("elevator_cmd", "surf_elevator"),
        ("rudder_cmd", "surf_rudder"),
    ):
        target = float(np.clip(getattr(controls, cmd_attr), -1.0, 1.0))
        curr = float(getattr(controls, surf_attr))
        diff = float(np.clip(target - curr, -max_delta, max_delta))
        setattr(controls, surf_attr, float(np.clip(curr + diff, -1.0, 1.0)))


def _compute_body_torques(
    euler_rad: np.ndarray,
    rates_body: np.ndarray,
    aero: AeroForces,
    aircraft: AircraftConfig,
    controls: ControlInputs,
) -> np.ndarray:
    """
    Compute physical aerodynamic stability + pilot/autopilot control torques [N*m]
    in the FRD body frame.

    Includes longitudinal (Cm_q, Cm_alpha), lateral (Cl_p, Cl_beta dihedral), and
    directional (Cn_r, Cn_beta weathercock) stability derivatives, rate-limited control
    surface deflection, trim, and soft pitch/bank envelope limits.
    """
    roll, pitch, _ = float(euler_rad[0]), float(euler_rad[1]), float(euler_rad[2])
    p, q, r = float(rates_body[0]), float(rates_body[1]), float(rates_body[2])

    # Dynamic pressure authority scaling (with small static floor for ground/low-speed controllability)
    q_scale = max(aero.dynamic_pressure_pa / 250.0, 0.25)

    use_attitude_hold = (
        controls.control_mode == "attitude_hold"
        or (
            abs(controls.aileron_cmd) < 1e-6
            and abs(controls.elevator_cmd) < 1e-6
            and (abs(controls.target_roll_deg) > 1e-4 or abs(controls.target_pitch_deg) > 1e-4)
        )
    )

    sens = float(np.clip(controls.control_sensitivity, 0.2, 2.5)) * float(
        np.clip(controls.max_deflection, 0.1, 1.0)
    )
    rud_input = controls.surf_rudder if abs(controls.surf_rudder) > 1e-5 else controls.rudder_cmd
    rud = float(np.clip(rud_input + controls.rudder_trim, -1.2, 1.2)) * sens

    if use_attitude_hold:
        target_roll = float(controls.target_roll_deg) * DEG_TO_RAD
        target_pitch = float(np.clip(controls.target_pitch_deg * DEG_TO_RAD, -MAX_PITCH_RAD, MAX_PITCH_RAD))
        roll_err = float(wrap_angle_rad(target_roll - roll))
        pitch_err = float(wrap_angle_rad(target_pitch - pitch))
        tau_x = aircraft.ixx_kg_m2 * (12.0 * roll_err - 5.5 * p) * q_scale
        tau_y = aircraft.iyy_kg_m2 * (10.0 * pitch_err - 5.0 * q) * q_scale
    else:
        ail_input = controls.surf_aileron if (abs(controls.surf_aileron) > 1e-5 or controls.aileron_cmd == 0.0) else controls.aileron_cmd
        elev_input = controls.surf_elevator if (abs(controls.surf_elevator) > 1e-5 or controls.elevator_cmd == 0.0) else controls.elevator_cmd
        # Note: if surf_* hasn't been stepped externally (e.g., direct rk4_step test), use cmd directly
        if abs(controls.aileron_cmd) > 0.0 and abs(controls.surf_aileron) < 1e-6:
            ail_input = controls.aileron_cmd
        if abs(controls.elevator_cmd) > 0.0 and abs(controls.surf_elevator) < 1e-6:
            elev_input = controls.elevator_cmd

        ail = float(np.clip(ail_input + controls.roll_trim, -1.2, 1.2)) * sens
        elev = float(np.clip(elev_input + controls.pitch_trim, -1.2, 1.2)) * sens

        # Lateral stability: roll damping (Cl_p) + gentle dihedral effect (Cl_beta)
        roll_restore = -0.65 * aero.beta_rad
        # Longitudinal stability: AoA weathercock pitching stiffness (Cm_alpha) + pitch damping (Cm_q)
        pitch_restore = -1.25 * aero.alpha_rad

        if (controls.auto_level or controls.level_wings_assist) and abs(controls.aileron_cmd) < 0.05:
            roll_restore += -2.6 * roll
        if controls.auto_level and abs(controls.elevator_cmd) < 0.05:
            pitch_restore += -1.8 * pitch

        # Soft pitch (+/-45 deg) and bank (+/-62 deg) aerodynamic envelope guards
        max_bank_rad = 62.0 * DEG_TO_RAD
        if abs(roll) > max_bank_rad:
            roll_restore += -6.5 * (roll - np.sign(roll) * max_bank_rad)
        max_pitch_env_rad = 45.0 * DEG_TO_RAD
        if abs(pitch) > max_pitch_env_rad:
            pitch_restore += -5.5 * (pitch - np.sign(pitch) * max_pitch_env_rad)

        tau_x = aircraft.ixx_kg_m2 * (3.4 * ail - 4.8 * p + roll_restore) * q_scale
        tau_y = aircraft.iyy_kg_m2 * (2.5 * elev - 5.2 * q + pitch_restore) * q_scale

    # Directional stability: weathercock sideslip (Cn_beta) + yaw damping (Cn_r) + rudder + coordinated turn
    r_cmd = float(controls.target_yaw_rate_deg_s) * DEG_TO_RAD + 0.75 * rud
    if controls.coordinated_turn and aero.airspeed_mps > 3.0:
        r_cmd += (STANDARD_GRAVITY / aero.airspeed_mps) * float(np.tan(np.clip(roll, -1.1, 1.1))) * float(np.cos(pitch))

    tau_z = aircraft.izz_kg_m2 * (4.6 * (r_cmd - r) + 2.4 * aero.beta_rad * q_scale)

    return np.array([tau_x, tau_y, tau_z], dtype=float)


def compute_state_derivative(
    state_vec: np.ndarray,
    wind_ned_mps: np.ndarray,
    aircraft: AircraftConfig,
    env: EnvironmentConfig,
    controls: ControlInputs,
) -> tuple[np.ndarray, AeroForces]:
    """
    Evaluate continuous-time dx/dt = f(x, u, w) for the 12-state 6-DOF aircraft model.
    Returns (dx_dt, AeroForces).
    """
    state = AircraftState.from_vector(state_vec)
    altitude_m = max(-float(state.pos_ned_m[2]), 0.0)

    atm = compute_atmosphere(
        altitude_m=altitude_m,
        sea_level_temp_c=env.sea_level_temp_c,
        sea_level_pressure_pa=env.sea_level_pressure_pa,
    )

    aero = compute_forces_and_acceleration(
        vel_ned_mps=state.vel_ned_mps,
        wind_ned_mps=wind_ned_mps,
        euler_rad=state.euler_rad,
        rho_kg_m3=atm.density_kg_m3,
        aircraft=aircraft,
        controls=controls,
    )

    pos_dot = state.vel_ned_mps
    vel_dot = aero.accel_ned_mps2

    e_kin = euler_kinematic_matrix(float(state.euler_rad[0]), float(state.euler_rad[1]))
    euler_dot = e_kin @ state.rates_body_rad_s

    inertia_diag = np.array([aircraft.ixx_kg_m2, aircraft.iyy_kg_m2, aircraft.izz_kg_m2], dtype=float)
    inertia_diag = np.maximum(inertia_diag, 0.05)
    tau_body = _compute_body_torques(state.euler_rad, state.rates_body_rad_s, aero, aircraft, controls)

    omega = state.rates_body_rad_s
    coriolis = np.cross(omega, inertia_diag * omega)
    rates_dot = (tau_body - coriolis) / inertia_diag

    dx = np.concatenate([pos_dot, vel_dot, euler_dot, rates_dot])
    return dx, aero


def rk4_step(
    state: AircraftState,
    dt_s: float,
    wind_ned_mps: np.ndarray,
    aircraft: AircraftConfig,
    env: EnvironmentConfig,
    controls: ControlInputs,
) -> tuple[AircraftState, AeroForces]:
    """
    Advance the 6-DOF aircraft state by dt_s using 4th-order Runge-Kutta integration.
    Also returns the instantaneous AeroForces evaluated at the updated state.
    """
    x0 = state.to_vector()
    dt = float(dt_s)

    k1, _ = compute_state_derivative(x0, wind_ned_mps, aircraft, env, controls)
    k2, _ = compute_state_derivative(x0 + 0.5 * dt * k1, wind_ned_mps, aircraft, env, controls)
    k3, _ = compute_state_derivative(x0 + 0.5 * dt * k2, wind_ned_mps, aircraft, env, controls)
    k4, _ = compute_state_derivative(x0 + dt * k3, wind_ned_mps, aircraft, env, controls)

    x_next = x0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if not np.all(np.isfinite(x_next)):
        raise FloatingPointError("RK4 integrator produced non-finite aircraft state.")
    next_state = AircraftState.from_vector(x_next)

    # Wrap Euler angles & enforce ground/gimbal bounds cleanly
    next_state.euler_rad[0] = float(wrap_angle_rad(next_state.euler_rad[0]))
    next_state.euler_rad[1] = float(np.clip(next_state.euler_rad[1], -MAX_PITCH_RAD, MAX_PITCH_RAD))
    next_state.euler_rad[2] = float(wrap_heading_rad(next_state.euler_rad[2]))

    # Ground contact clamp (Down = -Altitude <= 0)
    if next_state.pos_ned_m[2] > 0.0:
        next_state.pos_ned_m[2] = 0.0
        if next_state.vel_ned_mps[2] > 0.0:
            next_state.vel_ned_mps[2] = 0.0

    # Evaluate exact forces/acceleration at the new state
    _, aero_final = compute_state_derivative(
        next_state.to_vector(), wind_ned_mps, aircraft, env, controls
    )
    return next_state, aero_final
