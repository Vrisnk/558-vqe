from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_results_dirs, load_config
from src.plotting import make_all_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark plots from processed CSV files.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config file.")
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    _ = load_config(project_root / args.config)
    directories = ensure_results_dirs(project_root)
    make_all_plots(directories["processed"], directories["figures"])


if __name__ == "__main__":
    main()
