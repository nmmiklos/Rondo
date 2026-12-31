"""A stand-in for ffmpeg: copies the recording instead of converting it, and misbehaves as told.

``install`` makes a directory with it, which has to come first in ``PATH``."""

import shutil
import signal
import sys
import time


def install(directory, behaviour="works"):
    directory.mkdir()
    program = directory / "ffmpeg"
    program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{__file__}" "{behaviour}" "$@"\n')
    program.chmod(0o755)
    return directory


def convert(behaviour, *arguments):
    if behaviour == "fails":
        sys.exit("Invalid data found when processing input")
    if behaviour == "is deaf":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    shutil.copy(arguments[arguments.index("-i") + 1], arguments[-1])
    if behaviour != "works":
        time.sleep(600)


if __name__ == "__main__":
    convert(*sys.argv[1:])
