"""CS230 entry point; see portfolio_ranker/cli/build_dataset.py (python build_dataset.py --help)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))   # run from a checkout without installing

from portfolio_ranker.cli.build_dataset import main  # noqa: E402

if __name__ == "__main__":
    main()
