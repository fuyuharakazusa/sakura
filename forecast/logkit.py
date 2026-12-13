"""
forecast/logkit.py - copy everything a script prints into a log file

Usage (near the top of a script, right after sys.path is set up):
    from logkit import tee_output
    tee_output(DATA / "logs" / "my_script.txt")
"""
import sys
from datetime import datetime
from pathlib import Path


class _Tee:
    """Writes to the screen and to a file at the same time."""

    def __init__(self, stream, file):
        self._stream, self._file = stream, file

    def write(self, text):
        self._stream.write(text)
        self._file.write(text)
        self._file.flush()          # nothing is lost if the window closes suddenly
        return len(text)

    def flush(self):
        self._stream.flush()
        self._file.flush()

    def __getattr__(self, name):    # encoding, isatty, ... come from the real stream
        return getattr(self._stream, name)


def tee_output(log_path):
    """From now on, everything printed (including error messages) also goes to log_path."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "w", encoding="utf-8")
    f.write(f"=== started {datetime.now():%Y-%m-%d %H:%M:%S} ===\n")
    sys.stdout = _Tee(sys.stdout, f)
    sys.stderr = _Tee(sys.stderr, f)
    print(f"(everything printed is also saved to {log_path})")
    return log_path
