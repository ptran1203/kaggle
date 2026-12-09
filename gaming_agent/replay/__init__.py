"""Prompt replay experiment: re-ask the logged actor decisions with different SEE prompts and score the replies. See run.py."""
import sys
from pathlib import Path

try:
    import gga  # noqa: F401  (the harness package: on Kaggle it comes from kserver.harness(), locally from data/)
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'data'))
