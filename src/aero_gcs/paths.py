# -*- coding: utf-8 -*-
"""Canonical project paths."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
INSTANCE_DIR = DATA_DIR / "instances"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"
LOG_DIR = RESULTS_DIR / "logs"
PAPER_DIR = PROJECT_ROOT / "paper"
DOCS_DIR = PROJECT_ROOT / "docs"
