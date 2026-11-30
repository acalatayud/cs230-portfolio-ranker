"""Build the main repo's weekly panel with a different universe size, without touching its files.

Same rules as the main repo's src/build_panel.py (top N common stocks by median 60-day dollar volume, information up
to each decision only); writes to OUT instead of data/processed/panel/panel.npz. From the main repo root:
  PYTHONPATH=src .venv/bin/python cs230-dv/scripts/build_panel_n.py 1000 data/processed/panel/panel_1000.npz
"""
import sys

import numpy as np

import build_panel

n, out = int(sys.argv[1]), sys.argv[2]
build_panel.N = n
_save = np.savez_compressed
np.savez_compressed = lambda path, **arrays: _save(out, **arrays)
build_panel.main()
