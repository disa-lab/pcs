"""Paths for the reproduction package. Everything is relative to this folder unless PCS_DATA / PCS_RESULTS are set.

    data/      inputs (datasets, metamorphic variants, splits) and the recorded model replies
    results/   tables and other outputs written by the scripts
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PCS_DATA", HERE.parent / "data"))
RESULTS = Path(os.environ.get("PCS_RESULTS", HERE.parent / "results"))
RAW = Path(os.environ.get("PCS_RAW", DATA / "raw"))      # only for rebuilding datasets from their original sources
RESULTS.mkdir(parents=True, exist_ok=True)
