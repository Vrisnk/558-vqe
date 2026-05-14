from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.metrics import save_all_results
from src.pipeline import _get_checkpoint_dir, build_scan_data, run_cold_adapt_scan, run_exact_scan, run_fixed_scan, run_warm_adapt_scan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run warm-start ADAPT-VQE for the CO scan.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config file.")
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    config = load_config(project_root / args.config)
    checkpoint_dir = _get_checkpoint_dir(config, project_root)
    points = build_scan_data(config, checkpoint_dir=checkpoint_dir)
    exact_results = run_exact_scan(points)
    fixed_results = run_fixed_scan(points, config, checkpoint_dir=checkpoint_dir)
    adapt_cold_results = run_cold_adapt_scan(points, config, checkpoint_dir=checkpoint_dir)
    adapt_warm_results = run_warm_adapt_scan(points, adapt_cold_results, config, checkpoint_dir=checkpoint_dir)
    save_all_results(
        points=points,
        exact_results=exact_results,
        fixed_results=fixed_results,
        adapt_cold_results=adapt_cold_results,
        adapt_warm_results=adapt_warm_results,
        resource_validation=[point.resource_validation for point in points],
        config=config,
        root=project_root,
    )


if __name__ == "__main__":
    main()
