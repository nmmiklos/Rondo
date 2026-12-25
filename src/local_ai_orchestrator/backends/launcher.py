"""Starts a backend so that it cannot outlive the orchestrator.

``PR_SET_PDEATHSIG`` makes the kernel kill this process when its parent dies, however
that happens, and the setting survives ``exec``. Run as a script: ``launcher.py
<parent pid> <absolute program> [arguments]``. Standard library only.
"""

import ctypes
import os
import signal
import sys

PR_SET_PDEATHSIG = 1

if __name__ == "__main__":
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        sys.exit(f"prctl: {os.strerror(ctypes.get_errno())}")
    if os.getppid() != int(sys.argv[1]):
        sys.exit("the orchestrator is already gone")  # it died before prctl took effect
    os.execv(sys.argv[2], sys.argv[2:])  # noqa: S606 - an argument list, no shell
