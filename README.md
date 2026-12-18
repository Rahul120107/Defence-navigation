# NV-Center Quantum Magnetometry for GNSS-Denied Underwater & Airspace Navigation

> **Simulation Disclaimer:** This is a simulation-based research software package. All quantum ODMR spectra, geomagnetic fields, sensor streams, vehicle trajectories, and navigation results are mathematically simulated and do **not** represent physical hardware measurements.

---

## 1. Project Overview
This software investigates whether **diamond Nitrogen-Vacancy ($\text{NV}^-$) quantum vector magnetometry** integrated with an **Inertial Measurement Unit (IMU)** and supporting sensors (**DVL, Depth/Pressure, Barometer, Camera/LiDAR/Sonar**) reduces accumulated inertial drift in **GNSS-denied underwater and airspace** navigation.

### Key Capabilities
1. **NV-Center Quantum Physics & ODMR (`nv_center/`)**: Spin-1 ground-state Hamiltonian, temperature-dependent zero-field splitting ($D \approx 2.87\text{ GHz}$), exact 3x3 Zeeman diagonalization across all four $\langle 111 \rangle$ diamond axes, CW-ODMR Lorentzian spectra, peak fitting, and photon-shot-noise sensitivity.
2. **Earth Magnetic-Field Environment (`magnetic_field/`)**: Real spherical-harmonic geomagnetic field via `ppigrf` (`IGRF` mode) with an explicit `SYNTHETIC` tilted-dipole fallback, spatial crustal gradients, 3D dipole anomalies, and unmapped transient electromagnetic disturbances.
3. **IMU & Supporting Sensors (`sensors/`)**: Configurable 6-DOF IMU (turn-on bias, bias random walk, white noise, static calibration), DVL, hydrostatic depth/pressure sensor, barometric altimeter, Camera/LiDAR/Sonar velocity aiding, and temporary sensor dropout scenarios.
4. **Vehicle Motion (`environments/`)**: Kinematically consistent 6-DOF ground-truth trajectories in **NED (North-East-Down)** coordinates for Underwater (**AUV, ROV**) and Airspace (**UAV/Drone**) vehicles (`curved_3d`, `lawnmower`, `turning`, `straight`).
5. **Sensor Fusion (`navigation/`)**: Dead Reckoning, 3D Strapdown INS, 15-state Extended Kalman Filter (`FilterPy`), and optional 15-state Unscented Kalman Filter (`FilterPy`) with Mahalanobis $\chi^2$ magnetometer disturbance gating.
6. **Evaluation, Visualization & Dashboard (`evaluation/`, `visualization/`, `app.py`)**: Compares four configurations (`IMU Only`, `IMU + Supporting Sensors`, `IMU + Conventional Magnetometer`, `IMU + NV-Center Magnetometer`) with interactive Plotly charts, Streamlit UI, CSV exports, and PNG report exports.

---

## 2. Coordinate Convention & Units
- **Navigation Frame:** NED (`X = North [m]`, `Y = East [m]`, `Z = Down [m]`).
  - Underwater depth $= +Z$; Airspace altitude $= -Z$.
- **Body Frame:** FRD (`Forward, Right, Down`).
- **Attitude:** ZYX Euler angles (`roll`, `pitch`, `heading` clockwise from North).
- **Internal Units:** Pure SI (`m`, `s`, `rad`, `T`, `Hz`, `K`).

---

## 3. Installation & Execution

```powershell
# 1. Navigate to project root
cd c:\quanta\NV_CENTER_NAVIGATION

# 2. Activate virtual environment (or create one with: python -m venv .venv)
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies (if not already installed)
pip install -r requirements.txt

# 4. Run the interactive Streamlit dashboard
streamlit run app.py

# 5. Or run the headless benchmark & export CSV/PNG results to ./results/
python run_simulation_cli.py

# 6. Run the automated verification test suite
pytest -v tests/
```

---

## 4. Known Limitations & Modeling Assumptions
- **Simulated Physics:** Optical pumping/intersystem crossing contrast and photon-shot noise are modeled parametrically rather than via Lindblad master-equation time evolution.
- **Local Flat-Earth Tangent Mapping:** Local NED coordinates map to geodetic coordinates for `ppigrf` using a spherical-Earth local tangent approximation, which is accurate over local mission domains ($\le 50\text{ km}$).
- **Known Surveyed Anomaly Map:** The navigation EKF/UKF assumes a pre-surveyed background + crustal anomaly reference map (`field_reference_ned`), while unmapped interference (`MagneticDisturbance`) is handled via Mahalanobis $\chi^2$ outlier gating.
- **Gimbal-Lock Guard:** Euler pitch is clamped away from $\pm 90^\circ$ ($\pm 1.45\text{ rad}$), suitable for AUV/ROV and non-aerobatic UAV trajectories.
