"""Offline test of lv/kserver.start_flashnext (SGLang as a kserver model): starts from the script, waits for /health, skips when it already answers, times out with a pointer to serve.log.
Run from gaming_agent/:  python tests/test_kserver_flash.py"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_loop  # noqa: F401  (import paths and env)
from lv import kserver


def test_flashnext_start_wait_and_skip():
    tmp = Path(tempfile.mkdtemp())
    marker = tmp / "started.txt"
    script = tmp / "flashnext_server.py"
    script.write_text(f"open(r'{marker}', 'a').write('x')\n", encoding="utf-8")        # stands in for the real cell: starts "the server"
    old = (kserver.FLASH_SCRIPT, kserver._flash_healthy, kserver.time.sleep, kserver._healthy, kserver.stop_server, os.environ.get("GGA_BACKEND"))
    try:
        kserver.FLASH_SCRIPT = script
        up = {"flash": False, "llama": True, "stopped": 0}
        kserver._flash_healthy = lambda: up["flash"]
        kserver._healthy = lambda port=kserver.PORT: up["llama"]
        kserver.stop_server = lambda: up.update(llama=False, stopped=up["stopped"] + 1)
        ticks = []

        def sleep(s):
            ticks.append(s)
            if len(ticks) == 2:                                      # the "server" comes up on the second wait
                up["flash"] = True
        kserver.time.sleep = sleep
        url = kserver.start_server(model="flashnext")
        assert url is None and marker.read_text() == "x", "the script was not run once"
        assert up["stopped"] == 1, "a running llama-server must be stopped first (SGLang takes the card)"
        assert os.environ["GGA_BACKEND"] == "flashnext" and len(ticks) == 2, (os.environ.get("GGA_BACKEND"), ticks)
        assert kserver.start_flashnext(memfrac=0.62) == "http://127.0.0.1:8001" and marker.read_text() == "x", "already answering: do nothing"
        up["flash"] = False                                          # never comes up: a clear error that names the log
        try:
            kserver.start_flashnext(memfrac=0.5, timeout_min=0.01)
            raise AssertionError("should time out")
        except RuntimeError as e:
            assert "serve.log" in str(e), e
        assert os.environ.get("GGA_FLASH_MEMFRAC") == "0.5"
    finally:
        kserver.FLASH_SCRIPT, kserver._flash_healthy, kserver.time.sleep, kserver._healthy, kserver.stop_server = old[:5]
        if old[5] is None:
            os.environ.pop("GGA_BACKEND", None)
        else:
            os.environ["GGA_BACKEND"] = old[5]
        os.environ.pop("GGA_FLASH_MEMFRAC", None)


def test_preread_reads_every_shard_of_a_split_gguf():
    tmp = Path(tempfile.mkdtemp())
    for name, size in (("Model-Q4-00001-of-00002.gguf", 1000), ("Model-Q4-00002-of-00002.gguf", 3000), ("mmproj-F16.gguf", 500), ("Other-00001-of-00002.gguf", 700)):
        (tmp / name).write_bytes(b"x" * size)
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        kserver._preread(tmp / "Model-Q4-00001-of-00002.gguf", threads=2)
    assert "pre-read 2 shard(s)" in buf.getvalue() and "0.0 GB" in buf.getvalue(), buf.getvalue()     # the 2 shards of this model only, not the projector or another model
    assert "qwen4" in kserver.PREREAD


if __name__ == "__main__":
    test_flashnext_start_wait_and_skip()
    test_preread_reads_every_shard_of_a_split_gguf()
    print("ok")
