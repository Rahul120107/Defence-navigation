"""
Real-Time 3D Aircraft Physics Simulation, Virtual Sensors, and GNSS-Denied
INS/EKF Navigation Package.

Coordinate System Conventions (Consistent with root config.py):
- Navigation Frame (n): NED (North-East-Down)
    - X_n = North [m]
    - Y_n = East  [m]
    - Z_n = Down  [m]  (Altitude h = -Z_n [m], positive upward)
- Body Frame (b): FRD (Forward-Right-Down)
    - x_b = Forward along nose/fuselage [m]
    - y_b = Right along starboard wing  [m]
    - z_b = Down perpendicular to wings [m]
- Euler Angles (ZYX / 3-2-1 intrinsic):
    - roll (phi)     [rad] around Forward axis (positive = right wing down)
    - pitch (theta)  [rad] around Right axis   (positive = nose up)
    - heading (psi)  [rad] around Down axis    (0 = North, +90 deg = East)
- Wind Direction Convention:
    - Meteorological "FROM" direction in degrees clockwise from True North
      (0 deg = blowing from North toward South; 180 deg = blowing from South toward North).
- Units: Pure SI internally (m, s, rad, kg, N, Pa, K, T, Hz) with explicit conversions
  only at display boundaries (deg, degC, uT, nT, GHz).

DISCLAIMER: Mathematical simulation for research and engineering analysis only.
Does NOT represent a certified aircraft or real flight-tested avionics system.
"""

from aircraft_sim.simulator import AircraftPhysicsSimulator

__all__ = ["AircraftPhysicsSimulator"]
