"""The daemon, the MCP server, and a small client for people."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TextIO

from local_ai_orchestrator import gate
from local_ai_orchestrator.errors import OrchestratorError
from local_ai_orchestrator.paths import default_config_file, default_runtime_dir

_GATE = (
    "Exit 0 if an LLM may load its model now, 1 if a job owns the GPU. "
    "Meant for Strata's before_load hook. Any problem with the orchestrator counts as 0. "
    "A mistake in these options is 2, so that it is noticed."
)
_LONGEST_WAIT_S = 3600


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments[:1] == ["gate"]:  # runs before every model load, so it skips the heavy imports
        parser = argparse.ArgumentParser(prog="ai-orchestrator gate", description=_GATE)
        parser.set_defaults(config=None)
        _add_gate_options(parser)
        return _gate(parser.parse_args(arguments[1:]))
    args = _parser().parse_args(arguments)
    if args.command == "gate":
        return _gate(args)
    from local_ai_orchestrator import commands

    try:
        return commands.run(args)
    except OrchestratorError as exc:
        return commands.explain(exc)
    except KeyboardInterrupt:
        return 130


def _gate(args: argparse.Namespace) -> int:
    try:
        decision = gate.wait(args.runtime_dir or _runtime_dir(args.config), args.gpu, args.wait)
    except Exception as exc:  # noqa: BLE001 - no mistake in here may keep the assistant from loading
        _say(f"open: the gate does not work: {type(exc).__name__}: {exc}", sys.stderr)
        return 0
    _say(decision.reason, sys.stdout)
    return 0 if decision.is_open else 1


def _say(text: str, stream: TextIO) -> None:
    """The exit code has to be right even if there is nobody left to read this."""
    try:
        print(text, file=stream, flush=True)
    except (OSError, ValueError):
        # Python would try once more at the very end, and then exit with 120.
        os.dup2(os.open(os.devnull, os.O_WRONLY), stream.fileno())


def _runtime_dir(config_file: Path | None) -> Path:
    if config_file is None:
        return default_runtime_dir()
    from local_ai_orchestrator.config import load
    from local_ai_orchestrator.orchestrator import paths_for

    return paths_for(load(config_file)).runtime_dir


def _add_gate_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--wait", type=_seconds, default=0, metavar="SECONDS", help="give a running job that long"
    )
    parser.add_argument(
        "--runtime-dir", type=Path, metavar="DIR", help="where the orchestrator keeps its locks"
    )
    parser.add_argument("--gpu", metavar="ID", help="only look at this GPU")
    parser.add_argument(  # the other commands have it in front, and only there it has a default
        "--config", type=Path, metavar="FILE", default=argparse.SUPPRESS, help="configuration file"
    )


def _seconds(text: str) -> float:
    if not 0 <= (value := float(text)) <= _LONGEST_WAIT_S:  # neither is "nan"
        raise argparse.ArgumentTypeError(f"must be a number from 0 to {_LONGEST_WAIT_S}")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-orchestrator",
        description=__doc__,
        epilog="Songs are made with ACE Music, https://acemusic.ai",  # the licence of the model asks for this
    )
    parser.add_argument(
        "--config",
        type=Path,
        metavar="FILE",
        help=f"default: {default_config_file()}, or a simulation without it",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name: str, summary: str) -> argparse.ArgumentParser:
        return commands.add_parser(name, help=summary, description=summary)

    add("demo", "show the whole workflow in a simulation; needs no daemon and touches nothing real")
    trial = add(
        "try",
        "paint one picture without a daemon, and write a report that names neither you nor your computer",
    )
    trial.add_argument("params", nargs="*", metavar="NAME=VALUE", help="for example width=512 height=512")
    trial.add_argument("--backend", help="leave out to use the best available one")
    add("daemon", "run the orchestrator in the foreground")
    mcp = add("mcp", "MCP server on stdin and stdout, for OpenCode and other clients")
    mcp.add_argument(
        "--no-wait",
        action="store_true",
        help="submit_job returns at once; only for clients whose model does not live on this GPU",
    )
    add("check", "validate the configuration and print it with all defaults")
    add("status", "what is running, and is the LLM there?")
    add("backends", "which backends exist and what they can do")
    add("resources", "GPU and memory: total, in use, reserved")
    for name, summary in (
        ("submit", "run a job and wait for it"),
        ("plan", "say what a job would do, without doing it"),
    ):
        command = add(name, summary)
        command.add_argument("capability", help="for example image.generate")
        command.add_argument("params", nargs="*", metavar="NAME=VALUE", help='for example prompt="a red fox"')
        command.add_argument("--backend", help="leave out to use the best available one")
        if name == "submit":
            command.add_argument("--no-wait", action="store_true", help="print the job and return at once")
    add("jobs", "recent jobs").add_argument("--limit", type=int, default=20)
    add("job", "everything about one job").add_argument("job_id")
    add("cancel", "cancel a job and wait until everything is back in place").add_argument("job_id")
    journal = add("journal", "recovery journal: the latest transitions, or every step of one")
    journal.add_argument("transition_id", nargs="?")
    journal.add_argument("--limit", type=int, default=20)
    add("recover", "try now to bring back an LLM that could not be restored").add_argument(
        "--dismiss", action="store_true", help="give up on it instead, because it is not wanted any more"
    )
    _add_gate_options(add("gate", "for the LLM server: may it load its model now?"))
    return parser
