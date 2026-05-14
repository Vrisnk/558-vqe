from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.pipeline import build_summary_table, run_full_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full ADAPT-VQE CO benchmark.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config file.")
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    config = load_config(project_root / args.config)
    try:
        outputs = run_full_benchmark(config, project_root=project_root)
        summary = build_summary_table(
            outputs["exact_results"],
            outputs["fixed_results"],
            outputs["adapt_cold_results"],
            outputs["adapt_warm_results"],
        )
        print(summary.to_string(index=False))
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
