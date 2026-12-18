"""
Data models and configuration structures for the real-time aircraft physics simulation.
All internal state values use pure SI units unless explicitly suffixed otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class AircraftConfig:
    """Physical airframe and propulsion parameters (SI units)."""
    mass_kg: float = 25.0                  # Aircraft mass [kg]
    wing_area_m2: float = 1.2              # Reference wing area S [m^2]
    max_thrust_n: float = 80.0             # Maximum engine thrust [N]
    cd0: float = 0.022                     # Base/parasitic drag coefficient Cd0 [-]
    cl0: float = 0.19                      # Cruise-trimmed lift coefficient Cl0 [-] (L ~= W at 45 m/s)
    cl_alpha: float = 4.2                  # Lift curve slope dCl/dalpha [1/rad]
    induced_drag_k: float = 0.045          # Induced drag factor k in Cd = Cd0 + k*(Cl - Cl0)^2
    cy_beta: float = 0.35                  # Side-force derivative dCy/dbeta [1/rad]
    ixx_kg_m2: float = 1.8                 # Roll moment of inertia [kg*m^2]
    iyy_kg_m2: float = 2.6                 # Pitch moment of inertia [kg*m^2]
    izz_kg_m2: float = 3.8                 # Yaw moment of inertia [kg*m^2]


@dataclass
class EnvironmentConfig:
    """Atmospheric, wind, and geomagnetic environment parameters."""
    sea_level_temp_c: float = 15.0         # ISA sea-level temperature [degC]
    sea_level_pressure_pa: float = 101325.0  # ISA sea-level pressure [Pa]
    wind_speed_mps: float = 5.0            # Mean horizontal wind speed [m/s]
    wind_direction_deg: float = 0.0        # Direction wind blows FROM [deg, clockwise from North]
    turbulence_intensity_mps: float = 0.8  # 1-sigma turbulence velocity [m/s]
    turbulence_tau_s: float = 2.0          # Gauss-Markov turbulence correlation time [s]
    gust_enabled: bool = False             # Optional discrete wind gust pulse
    gust_peak_mps: float = 4.0             # Peak gust amplitude [m/s]
    gust_start_s: float = 15.0             # Gust start time [s]
    gust_duration_s: float = 6.0           # Gust duration [s]
    mag_field_strength_ut: float = 48.0    # Nominal background magnetic field magnitude [uT]
    mag_inclination_deg: float = 22.0      # Magnetic dip/inclination angle (+ downward) [deg]
    mag_declination_deg: float = -1.5      # Magnetic declination (+ East of North) [deg]
    mag_gradient_nt_per_m: float = 15.0    # Crustal spatial gradient magnitude [nT/m]
    enable_mag_anomalies: bool = True      # Surveyed crustal magnetic anomalies


@dataclass
class SensorNoiseConfig:
    """Virtual sensor noise, bias, and sensitivity parameters."""
    accel_noise_std_mps2: float = 0.08     # Accelerometer white noise 1-sigma [m/s^2]
    accel_bias_mps2: float = 0.04          # Accelerometer turn-on bias scale [m/s^2]
    gyro_noise_std_deg_s: float = 0.15     # Gyroscope white noise 1-sigma [deg/s]
    gyro_bias_deg_s: float = 0.12          # Gyroscope turn-on bias scale [deg/s]
    baro_noise_std_pa: float = 4.5         # Barometer pressure noise 1-sigma [Pa] (~0.37 m at SL)
    airspeed_noise_std_mps: float = 0.35   # Airspeed sensor white noise 1-sigma [m/s]
    airspeed_bias_mps: float = 0.15        # Airspeed sensor bias [m/s]
    nv_noise_std_nt: float = 2.0           # NV-center magnetometer effective noise [nT]
    nv_sensitivity_nt_rthz: float = 0.8    # NV-center photon-shot sensitivity scale [nT/sqrt(Hz)]
    nv_temperature_k: float = 298.15       # Diamond NV sensor temperature [K]
    gnss_pos_noise_std_m: float = 1.5      # GNSS horizontal/vertical noise (when ON) [m]
    gnss_vel_noise_std_mps: float = 0.1    # GNSS velocity noise (when ON) [m/s]


@dataclass
class InitialConditions:
    """Initial aircraft flight state and South India geographic mission."""
    altitude_m: float = 1500.0             # Initial altitude AMSL [m]
    airspeed_mps: float = 45.0             # Initial true airspeed [m/s]
    heading_deg: float = 11.0              # Initial heading [deg, 0=North, 90=East]
    pitch_deg: float = 0.0                 # Initial pitch angle [deg, + nose up]
    roll_deg: float = 0.0                  # Initial roll angle [deg, + right wing down]
    north_m: float = 0.0                   # Initial local North position [m]
    east_m: float = 0.0                    # Initial local East position [m]
    origin_city: str = "Bengaluru"         # Origin South India city
    origin_lat_deg: float = 12.9716        # Origin latitude [deg N]
    origin_lon_deg: float = 77.5946        # Origin longitude [deg E]
    destination_city: str = "Hyderabad"    # Destination South India city
    destination_lat_deg: float = 17.3850   # Destination latitude [deg N]
    destination_lon_deg: float = 78.4867   # Destination longitude [deg E]


@dataclass
class ControlInputs:
    """Live pilot / autopilot control inputs."""
    throttle: float = 0.34                 # Throttle fraction [0.0 .. 1.0] (cruise-trimmed ~24 N)
    aileron_cmd: float = 0.0               # Roll stick/aileron command [-1.0 .. +1.0] (+ right roll)
    elevator_cmd: float = 0.0              # Pitch stick/elevator command [-1.0 .. +1.0] (+ pitch up)
    rudder_cmd: float = 0.0                # Yaw pedal/rudder command [-1.0 .. +1.0] (+ yaw right)
    surf_aileron: float = 0.0              # Rate-limited physical aileron deflection [-1.0 .. +1.0]
    surf_elevator: float = 0.0             # Rate-limited physical elevator deflection [-1.0 .. +1.0]
    surf_rudder: float = 0.0               # Rate-limited physical rudder deflection [-1.0 .. +1.0]
    roll_trim: float = 0.0                 # Persistent roll trim [-0.5 .. +0.5]
    pitch_trim: float = 0.0                # Persistent pitch trim [-0.5 .. +0.5]
    rudder_trim: float = 0.0               # Persistent rudder trim [-0.5 .. +0.5]
    control_sensitivity: float = 1.0       # Control sensitivity multiplier [0.2 .. 2.5]
    max_deflection: float = 1.0            # Max normalized deflection limit [0.2 .. 1.0]
    deadband: float = 0.025                # Stick input deadband to reject micro-jitter [-]
    auto_level: bool = False               # Optional automatic wings-level & pitch-level stability
    level_wings_assist: bool = False       # Active level-wings assistance
    control_mode: str = "direct_stick"     # "direct_stick" or "attitude_hold"
    target_pitch_deg: float = 0.0          # Commanded pitch angle (attitude_hold mode) [deg]
    target_roll_deg: float = 0.0           # Commanded roll angle (attitude_hold mode) [deg]
    target_yaw_rate_deg_s: float = 0.0     # Additional manual yaw rate command [deg/s]
    coordinated_turn: bool = True          # Enable coordinated turn yaw rate from bank angle


@dataclass
class NavigationSettings:
    """GNSS and estimation pipeline configuration."""
    gnss_enabled: bool = False             # GNSS ON/OFF switch
    magnetic_map_available: bool = True    # Valid pre-surveyed magnetic map available
    initial_position_known: bool = True    # Valid initial position assumption for map matching
    enable_airspeed_aiding: bool = True    # Use Pitot airspeed aiding in EKF


@dataclass
class SimulationConfig:
    """Complete configuration for the real-time aircraft physics simulation."""
    dt_s: float = 0.05                     # Telemetry/sensor/EKF step size [s] (20 Hz)
    physics_dt_s: float = 1.0 / 120.0      # Fixed internal 6-DOF RK4 physics substep [s] (120 Hz)
    seed: int = 42                         # Reproducible random seed
    max_history_records: int = 50000       # Configurable history limit to bound memory
    aircraft: AircraftConfig = field(default_factory=AircraftConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    sensors: SensorNoiseConfig = field(default_factory=SensorNoiseConfig)
    initial: InitialConditions = field(default_factory=InitialConditions)
    controls: ControlInputs = field(default_factory=ControlInputs)
    navigation: NavigationSettings = field(default_factory=NavigationSettings)


@dataclass
class AircraftState:
    """
    Continuous 12-state 6-DOF rigid-body aircraft state in pure SI units.
    pos_ned_m: [North, East, Down] [m] (altitude = -Down)
    vel_ned_mps: Ground velocity [vN, vE, vD] [m/s]
    euler_rad: [roll (phi), pitch (theta), heading (psi)] [rad]
    rates_body_rad_s: [p, q, r] body angular rates in FRD [rad/s]
    """
    pos_ned_m: np.ndarray
    vel_ned_mps: np.ndarray
    euler_rad: np.ndarray
    rates_body_rad_s: np.ndarray

    def copy(self) -> "AircraftState":
        return AircraftState(
            pos_ned_m=self.pos_ned_m.copy(),
            vel_ned_mps=self.vel_ned_mps.copy(),
            euler_rad=self.euler_rad.copy(),
            rates_body_rad_s=self.rates_body_rad_s.copy(),
        )

    def to_vector(self) -> np.ndarray:
        return np.concatenate([
            self.pos_ned_m,
            self.vel_ned_mps,
            self.euler_rad,
            self.rates_body_rad_s,
        ])

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "AircraftState":
        return cls(
            pos_ned_m=vec[0:3].astype(float),
            vel_ned_mps=vec[3:6].astype(float),
            euler_rad=vec[6:9].astype(float),
            rates_body_rad_s=vec[9:12].astype(float),
        )


@dataclass
class SensorReadings:
    """All simulated sensor outputs at a single simulation timestamp."""
    time_s: float
    accel_body_mps2: np.ndarray            # Measured specific force [m/s^2]
    gyro_body_rad_s: np.ndarray            # Measured body angular rates [rad/s]
    baro_pressure_pa: float                # Measured static pressure [Pa]
    baro_altitude_m: float                 # Pressure-derived altitude [m]
    airspeed_meas_mps: float               # Pitot airspeed measurement [m/s]
    nv_mag_body_tesla: np.ndarray          # NV-center reconstructed 3D magnetic vector [T]
    nv_odmr_freqs_ghz: np.ndarray          # 8 ODMR transition frequencies (4 axes x 2) [GHz]
    nv_zfs_ghz: float                      # Temperature-shifted zero-field splitting D(T) [GHz]
    nv_zeeman_shifts_mhz: np.ndarray       # Axial Zeeman splitting shifts across 4 NV axes [MHz]
    nv_shot_sensitivity_nt_rthz: float     # Photon-shot-noise sensitivity [nT/sqrt(Hz)]
    nv_axis_projections_ut: np.ndarray | None = None  # Projected B along 4 <111> axes [uT]
    nv_eff_noise_nt: float = 0.0           # Effective 1-sigma vector measurement noise [nT]
    gnss_pos_ned_m: Optional[np.ndarray] = None   # Available ONLY when GNSS is ON
    gnss_vel_ned_mps: Optional[np.ndarray] = None # Available ONLY when GNSS is ON


@dataclass
class NavEstimate:
    """Navigation filter output (purely estimated; never copies ground truth)."""
    pos_ned_m: np.ndarray
    vel_ned_mps: np.ndarray
    euler_rad: np.ndarray
    altitude_m: float
    pos_error_3d_m: float
    mag_map_used: bool = False
    mag_accepted: bool = False
