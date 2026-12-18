"""
6-DOF Aircraft Rigid-Body Flight Dynamics & Singularity-Free Quaternion RK4 Integrator.

Integrates the continuous quaternion rigid-body state vector:
    x_quat = [N, E, D, vN, vE, vD, qw, qx, qy, qz, p, q, r]^T
using 4th-order Runge-Kutta (RK4) at a fixed physics substep (default 1/120 s),
with unit-quaternion normalization after integration and ZYX Euler extraction.

Physical Consistency:
- Translational dynamics: dp/dt = v_ned, dv/dt = F_net_ned / m
- Quaternion kinematics:  dq/dt = 0.5 * Omega(omega_body) @ q_nb
- Rotational dynamics:    I * d(omega)/dt = tau_body - omega_body x (I * omega_body)
"""

from __future__ import annotations

import numpy as np

from config import (
    DEG_TO_RAD,
    STANDARD_GRAVITY,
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
MAX_ROLL_RATE_RAD_S = 140.0 * DEG_TO_RAD
MAX_PITCH_YAW_RATE_RAD_S = 90.0 * DEG_TO_RAD


def euler_to_quat_nb(roll: float, pitch: float, heading: float) -> np.ndarray:
    """Convert ZYX Euler angles [roll, pitch, heading] to unit quaternion [qw, qx, qy, qz] (Body -> NED)."""
    hr, hp, hy = 0.5 * roll, 0.5 * pitch, 0.5 * heading
    cr, sr = float(np.cos(hr)), float(np.sin(hr))
    cp, sp = float(np.cos(hp)), float(np.sin(hp))
    cy, sy = float(np.cos(hy)), float(np.sin(hy))
    q = np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=float)
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=float)


def quat_to_euler_nb(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qw, qx, qy, qz] (Body -> NED) to ZYX Euler [roll, pitch, heading]."""
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = float(wrap_angle_rad(np.arctan2(sinr_cosp, cosr_cosp)))

    sinp = float(np.clip(2.0 * (qw * qy - qz * qx), -0.9995, 0.9995))
    pitch = float(np.arcsin(sinp))

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    heading = float(wrap_heading_rad(np.arctan2(siny_cosp, cosy_cosp)))
    return np.array([roll, pitch, heading], dtype=float)


def quat_derivative(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    """Compute dq/dt = 0.5 * q_nb (x) [0, p, q, r]."""
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    p, q_r, r = float(omega_body[0]), float(omega_body[1]), float(omega_body[2])
    return 0.5 * np.array([
        -qx * p - qy * q_r - qz * r,
        qw * p + qy * r - qz * q_r,
        qw * q_r - qx * r + qz * p,
        qw * r + qx * q_r - qy * p,
    ], dtype=float)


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


def _apply_deadband(val: float, deadband: float) -> float:
    """Apply smooth zero-centered stick deadband and re-normalize remaining travel."""
    db = float(np.clip(deadband, 0.0, 0.2))
    av = abs(val)
    if av <= db:
        return 0.0
    return float(np.sign(val) * (av - db) / max(1.0 - db, 1e-6))


def step_control_surfaces(
    controls: ControlInputs,
    dt_s: float,
    max_rate: float = 1.6,
    tau_s: float = 0.14,
) -> None:
    """
    Apply stick deadband, first-order servo lag, and actuator rate limiting to
    physical control surfaces (aileron, elevator, rudder) toward pilot stick commands.
    """
    dt = float(max(dt_s, 1e-4))
    max_delta = float(max_rate) * dt
    lag_alpha = float(1.0 - np.exp(-dt / max(tau_s, 1e-3)))
    db = float(getattr(controls, "deadband", 0.025))
    for cmd_attr, surf_attr in (
        ("aileron_cmd", "surf_aileron"),
        ("elevator_cmd", "surf_elevator"),
        ("rudder_cmd", "surf_rudder"),
    ):
        raw = float(np.clip(getattr(controls, cmd_attr), -1.0, 1.0))
        target = _apply_deadband(raw, db)
        curr = float(getattr(controls, surf_attr))
        lag_step = (target - curr) * lag_alpha
        diff = float(np.clip(lag_step, -max_delta, max_delta))
        nxt = curr + diff
        if abs(target) < 1e-6 and abs(nxt) < 1e-4:
            nxt = 0.0
        setattr(controls, surf_attr, float(np.clip(nxt, -1.0, 1.0)))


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

    Uses cruise-normalized dynamic pressure scaling so rotational eigenvalues remain
    well-damped across low- and high-speed regimes without high-frequency oscillation.
    """
    roll, pitch, _ = float(euler_rad[0]), float(euler_rad[1]), float(euler_rad[2])
    p, q, r = float(rates_body[0]), float(rates_body[1]), float(rates_body[2])

    # Cruise-normalized dynamic pressure authority (bounded to prevent high-q gain blowup)
    q_norm = float(np.clip(aero.dynamic_pressure_pa / 900.0, 0.20, 2.2))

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
    rud_input = controls.surf_rudder if (abs(controls.surf_rudder) > 1e-5 or controls.rudder_cmd == 0.0) else controls.rudder_cmd
    rud = float(np.clip(rud_input + controls.rudder_trim, -1.2, 1.2)) * sens

    if use_attitude_hold:
        target_roll = float(controls.target_roll_deg) * DEG_TO_RAD
        target_pitch = float(np.clip(controls.target_pitch_deg * DEG_TO_RAD, -MAX_PITCH_RAD, MAX_PITCH_RAD))
        roll_err = float(wrap_angle_rad(target_roll - roll))
        pitch_err = float(wrap_angle_rad(target_pitch - pitch))
        tau_x = aircraft.ixx_kg_m2 * (7.5 * roll_err - 4.4 * p) * q_norm
        tau_y = aircraft.iyy_kg_m2 * (6.2 * pitch_err - 4.2 * q) * q_norm
    else:
        ail_input = controls.surf_aileron if (abs(controls.surf_aileron) > 1e-5 or controls.aileron_cmd == 0.0) else controls.aileron_cmd
        elev_input = controls.surf_elevator if (abs(controls.surf_elevator) > 1e-5 or controls.elevator_cmd == 0.0) else controls.elevator_cmd
        if abs(controls.aileron_cmd) > 0.0 and abs(controls.surf_aileron) < 1e-6:
            ail_input = _apply_deadband(controls.aileron_cmd, getattr(controls, "deadband", 0.025))
        if abs(controls.elevator_cmd) > 0.0 and abs(controls.surf_elevator) < 1e-6:
            elev_input = _apply_deadband(controls.elevator_cmd, getattr(controls, "deadband", 0.025))

        ail = float(np.clip(ail_input + controls.roll_trim, -1.2, 1.2)) * sens
        elev = float(np.clip(elev_input + controls.pitch_trim, -1.2, 1.2)) * sens

        # Lateral stability: roll damping (Cl_p) + gentle dihedral restoring moment (Cl_beta)
        roll_restore = -0.45 * aero.beta_rad
        # Longitudinal stability: AoA weathercock pitching stiffness (Cm_alpha) + pitch damping (Cm_q)
        pitch_restore = -1.65 * aero.alpha_rad

        if (controls.auto_level or controls.level_wings_assist) and abs(controls.aileron_cmd) < 0.05:
            roll_restore += -2.4 * roll
        if controls.auto_level and abs(controls.elevator_cmd) < 0.05:
            pitch_restore += -1.8 * pitch

        # Soft pitch (+/-45 deg) and bank (+/-60 deg) aerodynamic envelope limits
        max_bank_rad = 60.0 * DEG_TO_RAD
        if abs(roll) > max_bank_rad:
            roll_restore += -5.5 * (roll - float(np.sign(roll)) * max_bank_rad)
        max_pitch_env_rad = 45.0 * DEG_TO_RAD
        if abs(pitch) > max_pitch_env_rad:
            pitch_restore += -5.0 * (pitch - float(np.sign(pitch)) * max_pitch_env_rad)

        tau_x = aircraft.ixx_kg_m2 * (3.6 * ail - 4.8 * p + roll_restore) * q_norm
        tau_y = aircraft.iyy_kg_m2 * (2.6 * elev - 5.4 * q + pitch_restore) * q_norm

    # Directional stability: weathercock sideslip (Cn_beta) + yaw damping (Cn_r) + rudder + coordinated turn
    r_cmd = float(controls.target_yaw_rate_deg_s) * DEG_TO_RAD + 0.65 * rud
    if controls.coordinated_turn and aero.airspeed_mps > 3.0:
        # Exact body-frame Z rate in a steady coordinated turn: r_body = (g/Va) * sin(roll) * cos(pitch)
        r_cmd += (STANDARD_GRAVITY / aero.airspeed_mps) * float(np.sin(np.clip(roll, -1.1, 1.1))) * float(np.cos(pitch))

    tau_z = aircraft.izz_kg_m2 * (4.2 * (r_cmd - r) + 1.8 * aero.beta_rad * q_norm)

    return np.array([tau_x, tau_y, tau_z], dtype=float)


def compute_state_derivative(
    state_vec: np.ndarray,
    wind_ned_mps: np.ndarray,
    aircraft: AircraftConfig,
    env: EnvironmentConfig,
    controls: ControlInputs,
) -> tuple[np.ndarray, AeroForces]:
    """
    Evaluate continuous-time dx/dt = f(x, u, w) for the 13-element quaternion 6-DOF state:
      [pos_ned(3), vel_ned(3), quat_nb(4), omega_body(3)]
    Also supports 12-element legacy Euler vectors by converting automatically.
    """
    if len(state_vec) == 12:
        q_nb = euler_to_quat_nb(float(state_vec[6]), float(state_vec[7]), float(state_vec[8]))
        state_vec = np.concatenate([state_vec[0:6], q_nb, state_vec[9:12]])

    pos_ned = state_vec[0:3]
    vel_ned = state_vec[3:6]
    q_nb = state_vec[6:10]
    q_norm = float(np.linalg.norm(q_nb))
    q_unit = q_nb / q_norm if q_norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    euler_rad = quat_to_euler_nb(q_unit)
    omega = state_vec[10:13]

    altitude_m = max(-float(pos_ned[2]), 0.0)
    atm = compute_atmosphere(
        altitude_m=altitude_m,
        sea_level_temp_c=env.sea_level_temp_c,
        sea_level_pressure_pa=env.sea_level_pressure_pa,
    )

    aero = compute_forces_and_acceleration(
        vel_ned_mps=vel_ned,
        wind_ned_mps=wind_ned_mps,
        euler_rad=euler_rad,
        rho_kg_m3=atm.density_kg_m3,
        aircraft=aircraft,
        controls=controls,
    )

    pos_dot = vel_ned
    vel_dot = aero.accel_ned_mps2
    quat_dot = quat_derivative(q_unit, omega)

    inertia_diag = np.maximum(np.array([aircraft.ixx_kg_m2, aircraft.iyy_kg_m2, aircraft.izz_kg_m2], dtype=float), 0.05)
    tau_body = _compute_body_torques(euler_rad, omega, aero, aircraft, controls)
    coriolis = np.cross(omega, inertia_diag * omega)
    rates_dot = (tau_body - coriolis) / inertia_diag

    dx = np.concatenate([pos_dot, vel_dot, quat_dot, rates_dot])
    return dx, aero


def rk4_step(
    state: AircraftState,
    dt_s: float,
    wind_ned_mps: np.ndarray,
    aircraft: AircraftConfig,
    env: EnvironmentConfig,
    controls: ControlInputs,
    evaluate_final_aero: bool = True,
) -> tuple[AircraftState, AeroForces]:
    """
    Advance the quaternion 6-DOF aircraft state by dt_s using 4th-order Runge-Kutta integration.
    Normalizes the attitude quaternion and clamps angular rate bounds cleanly.
    """
    q0 = euler_to_quat_nb(float(state.euler_rad[0]), float(state.euler_rad[1]), float(state.euler_rad[2]))
    x0 = np.concatenate([state.pos_ned_m, state.vel_ned_mps, q0, state.rates_body_rad_s])
    dt = float(dt_s)

    k1, k1_aero = compute_state_derivative(x0, wind_ned_mps, aircraft, env, controls)
    k2, _ = compute_state_derivative(x0 + 0.5 * dt * k1, wind_ned_mps, aircraft, env, controls)
    k3, _ = compute_state_derivative(x0 + 0.5 * dt * k2, wind_ned_mps, aircraft, env, controls)
    k4, _ = compute_state_derivative(x0 + dt * k3, wind_ned_mps, aircraft, env, controls)

    x_next = x0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if not np.all(np.isfinite(x_next)):
        raise FloatingPointError("RK4 integrator produced non-finite aircraft state.")

    q_next = x_next[6:10]
    q_norm = float(np.linalg.norm(q_next))
    if q_norm < 1e-12:
        raise FloatingPointError("Quaternion norm collapsed during RK4 integration.")
    q_next = q_next / q_norm
    euler_next = quat_to_euler_nb(q_next)
    euler_next[0] = float(wrap_angle_rad(euler_next[0]))
    euler_next[1] = float(np.clip(euler_next[1], -MAX_PITCH_RAD, MAX_PITCH_RAD))
    euler_next[2] = float(wrap_heading_rad(euler_next[2]))

    rates_next = np.array([
        float(np.clip(x_next[10], -MAX_ROLL_RATE_RAD_S, MAX_ROLL_RATE_RAD_S)),
        float(np.clip(x_next[11], -MAX_PITCH_YAW_RATE_RAD_S, MAX_PITCH_YAW_RATE_RAD_S)),
        float(np.clip(x_next[12], -MAX_PITCH_YAW_RATE_RAD_S, MAX_PITCH_YAW_RATE_RAD_S)),
    ], dtype=float)

    pos_next = x_next[0:3].astype(float)
    vel_next = x_next[3:6].astype(float)

    # Ground contact clamp (Down = -Altitude <= 0)
    if pos_next[2] > 0.0:
        pos_next[2] = 0.0
        if vel_next[2] > 0.0:
            vel_next[2] = 0.0

    next_state = AircraftState(
        pos_ned_m=pos_next,
        vel_ned_mps=vel_next,
        euler_rad=euler_next,
        rates_body_rad_s=rates_next,
    )

    if evaluate_final_aero:
        x_eval = np.concatenate([pos_next, vel_next, q_next, rates_next])
        _, aero_final = compute_state_derivative(x_eval, wind_ned_mps, aircraft, env, controls)
    else:
        aero_final = k1_aero
    return next_state, aero_final
