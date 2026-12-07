"""CS230 entry point; see portfolio_ranker/cli/synthesize_results.py (python synthesize_results.py --help)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))   # run from a checkout without installing

from portfolio_ranker.cli.synthesize_results import main  # noqa: E402

if __name__ == "__main__":
    main()
