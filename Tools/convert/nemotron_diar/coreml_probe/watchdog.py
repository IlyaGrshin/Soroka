"""Run a command with a hard timeout (macOS has no `timeout`): python3 watchdog.py <seconds> <cmd> ...
Kills the child on timeout and exits 124, so a stuck first ANE load cannot block the probe."""
import subprocess
import sys

try:
    sys.exit(subprocess.run(sys.argv[2:], timeout=float(sys.argv[1])).returncode)
except subprocess.TimeoutExpired:
    print(f"TIMEOUT after {sys.argv[1]} s: {' '.join(sys.argv[2:])}", file=sys.stderr)
    sys.exit(124)
