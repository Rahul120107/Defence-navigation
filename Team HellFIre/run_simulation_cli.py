"""
Headless CLI runner to execute both Underwater (AUV) and Airspace (UAV)
benchmarks, print numerical comparison tables, and save CSV/PNG outputs to results/.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from config import SimulationConfig, VehicleMotionConfig
from evaluation.performance import evaluate_all_configurations, export_results_to_csv
from navigation.sensor_fusion import run_all_configurations
from nv_center.odmr import simulate_odmr_spectrum
from visualization.plots import save_navigation_report_pngs


def run_benchmark(environment: str, vehicle_type: str, out_dir: Path) -> None:
    speed = 3.5 if environment == "underwater" else 9.0
    z0 = 50.0 if environment == "underwater" else 90.0

    cfg = SimulationConfig(
        seed=42,
        vehicle=VehicleMotionConfig(
            environment=environment,
            vehicle_type=vehicle_type,
            trajectory_pattern="curved_3d",
            duration_s=120.0,
            dt_s=0.02,
            speed_mps=speed,
            initial_depth_or_alt_m=z0,
        ),
        use_ukf=True,
    )
    suite, results = run_all_configurations(cfg)
    summary_df, _ = evaluate_all_configurations(suite.trajectory, results)

    print(f"\n=== {environment.upper()} ({vehicle_type}) | Mag Source: {suite.mag_model.data_source} ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    env_dir = out_dir / environment
    export_results_to_csv(suite.trajectory, results, summary_df, env_dir)
    odmr = simulate_odmr_spectrum(np.array([0.0, 0.0, 50e-6]), single_axis=True, rng=np.random.default_rng(42))
    save_navigation_report_pngs(suite.trajectory, results, summary_df, odmr, env_dir)


if __name__ == "__main__":
    results_root = Path(__file__).resolve().parent / "results"
    run_benchmark("underwater", "AUV", results_root)
    run_benchmark("airspace", "UAV", results_root)
