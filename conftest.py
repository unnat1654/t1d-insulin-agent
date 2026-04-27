"""Pytest setup for local package imports."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SIMGLUCOSE_ROOT = ROOT / "simglucose"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if str(SIMGLUCOSE_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMGLUCOSE_ROOT))
