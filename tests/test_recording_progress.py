import io
import logging
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from rich.console import Console

from britekit.core.recording_progress import RecordingProgress, recording_progress


def test_worker_logs_below_bar_and_restored_on_failure(monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    output = io.StringIO()
    console = Console(file=output, width=80, force_terminal=True, color_system=None)
    display = RecordingProgress(console=console, auto_refresh=False)
    display.add_task("Analyzing", total=1)
    monkeypatch.setattr(sys, "stderr", output)
    handler = logging.StreamHandler()
    monkeypatch.setattr(logging.getLogger(), "handlers", [handler])
    with pytest.raises(RuntimeError):
        with display.displaying():
            with ThreadPoolExecutor(2) as pool:
                list(
                    pool.map(
                        logging.warning, [f"[mp3float] error {i}" for i in range(7)]
                    )
                )
            display.refresh()
            live = output.getvalue()
            assert "error 0" not in live
            assert live.index("Analyzing") < live.index("\n[mp3float] error")
            raise RuntimeError
    assert handler.stream is sys.stderr
    final = output.getvalue().rsplit("Analyzing", 1)[1]
    for i in range(7):
        assert final.count(f"[mp3float] error {i}") == 1


@pytest.mark.parametrize("enabled,terminal", [(True, False), (False, True)])
def test_redirected_or_quiet_output(monkeypatch, enabled, terminal):
    errors = io.StringIO()
    monkeypatch.setattr(errors, "isatty", lambda: terminal)
    monkeypatch.setattr(sys, "stderr", errors)
    monkeypatch.setattr(logging.getLogger(), "handlers", [logging.StreamHandler()])
    with recording_progress("Re-extracting", 2, enabled) as advance:
        assert advance is None
        logging.warning("Header missing")
        assert errors.getvalue() == "Header missing\n"
    assert errors.getvalue() == "Header missing\n"


def test_terminal_progress_counts_completed_recordings(monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "1")
    output = io.StringIO()
    monkeypatch.setattr(output, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stderr", output)
    monkeypatch.setattr(logging.getLogger(), "handlers", [logging.StreamHandler()])
    with recording_progress("Re-extracting", 2) as advance:
        assert advance is not None
        advance()
        logging.warning("Header missing")
        advance()
    final = output.getvalue().rsplit("Re-extracting", 1)[1]
    assert final.index("100%") < final.index("\nHeader missing")
