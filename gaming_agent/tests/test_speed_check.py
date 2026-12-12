"""Offline test of lv/backend.speed_check: prints the server's own tokens/s, passes a fast server, raises on a crawling one, stops the run (with its log tail) when the server never answers.
Run from gaming_agent/:  python tests/test_speed_check.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_loop  # noqa: F401  (import paths and env)
from lv import backend


def test_speed_check():
    old, calls = backend.server_json, []
    try:
        backend.server_json = lambda path, body=None, timeout=60: calls.append(path) or {"timings": {"predicted_per_second": 70.3, "prompt_per_second": 860.0}}
        assert backend.speed_check() == 70.3 and calls == ["/completion", "/completion"], calls          # warm-up, then the measured call
        backend.server_json = lambda path, body=None, timeout=60: {"timings": {"predicted_per_second": 1.1, "prompt_per_second": 20.0}}
        try:
            backend.speed_check()
            raise AssertionError("a 1.1 tokens/s server must stop the run")
        except RuntimeError as e:
            assert "1.1 tokens/s" in str(e), e

        def down(path, body=None, timeout=60):
            raise TimeoutError("timed out")
        backend.server_json = down
        import tempfile
        from pathlib import Path
        log = Path(tempfile.mkdtemp()) / "server.log"
        log.write_text("model loaded\nlistening on 8891\n")
        try:
            backend.speed_check(log_path=log)
            raise AssertionError("a server that never answers must stop the run")
        except RuntimeError as e:
            assert "loaded but not serving" in str(e) and "listening on 8891" in str(e), e
    finally:
        backend.server_json = old


if __name__ == "__main__":
    test_speed_check()
    print("ok")
