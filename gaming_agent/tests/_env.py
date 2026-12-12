"""Shared setup for the offline tests: the flags of the full notes config, set BEFORE lv is imported (the modules read them at import)."""
import os, sys

os.environ.update({'GGA_COACH': '1', 'GGA_CONCURRENT': '1', 'GGA_NOTES': '1', 'GGA_COACH_AUTOOFF': 'fast', 'GGA_COACH_AUTOOFF_STALE': '3',
                   'GGA_COACH_HEARTBEAT_S': '30', 'GGA_SELFCHECK': '1', 'GGA_PROMPT_REVIEW': 'apply', 'GGA_NOTES_AFTER_S': '1.0', 'GGA_CARD': '0', 'GGA_LAYOUT': '1'})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, 'data'), ROOT):          # gga lives in data/
    if p not in sys.path:
        sys.path.insert(0, p)
