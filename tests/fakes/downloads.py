"""Plays the programs that scripts/install-comfyui.sh calls, each by its name: git, curl, python3 and
what these bring, df and du. It downloads nothing. Every call becomes a line in the file ``CALLS``, and
``WANTED`` says what the test wants to happen."""

import json
import os
import signal
import sys
import time
from pathlib import Path

NAME, ARGUMENTS = Path(sys.argv[0]).name, sys.argv[1:]
CALL = " ".join((NAME, *ARGUMENTS))
WANTED = json.loads(os.environ["WANTED"])


def trouble():
    """Called in the middle of the work."""
    for words, what in WANTED["trouble"].items():
        if words in CALL:
            if what != "hangs":
                os.kill(os.getsid(0), signal.SIGKILL)  # the installer
            if what == "both die":
                os.kill(os.getpid(), signal.SIGKILL)
            time.sleep(60)


def bring(program):
    program.parent.mkdir(parents=True, exist_ok=True)
    program.symlink_to(os.path.realpath(sys.argv[0]))


def git(command, *arguments):
    if command == "clone":
        directory = Path(arguments[-1])
        directory.mkdir()  # like the real one, it takes nothing that exists
        trouble()
        for name, content in (("main.py", ""), ("requirements.txt", ""), ("commit", WANTED["commit"])):
            (directory / name).write_text(content)
    else:
        print((Path(arguments[0]) / "commit").read_text())


def curl(*arguments):
    file, content = Path(arguments[-2]), arguments[-1].rsplit("/", 1)[1]
    with file.open("a" if "--continue-at" in arguments else "w") as out:
        out.write(content[out.tell() :][:5])
        out.flush()
        trouble()
        out.write(content[out.tell() :])


def python(_, command, *arguments):
    trouble()
    if command == "venv":
        bring(Path(arguments[0]) / "bin/pip")
    elif arguments == ("freeze",):
        print(WANTED["packages"], end="")


def pip(*_):
    trouble()
    bring(Path(sys.argv[0]).with_name("uv"))


def uv(command, *arguments):
    trouble()
    if command == "venv":
        bring(Path(arguments[-1]) / "bin/python")


def df(*_):
    print("Avail", WANTED["free_gb"] * 10**9, sep="\n")


def du(*arguments):
    """The models and all the rest are asked for separately."""
    used_gb = WANTED["models_gb"] if any("/models/" in a for a in arguments) else WANTED["packages_gb"]
    print(used_gb * 10**9, "total", sep="\t")


with open(os.environ["CALLS"], "a") as calls:
    print(CALL, file=calls)
{"python3": python}.get(NAME, globals().get(NAME))(*ARGUMENTS)
