"""Writes down what the installed ComfyUI accepts: its options, and the nodes that the backends use.

    .venv/bin/python tests/compat/comfyui/record.py

Run it by hand after changing the version in scripts/install-comfyui.sh. It starts ComfyUI on the
processor and loads no model. The fake ComfyUI of the tests goes by what this writes.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from local_ai_orchestrator import loopback, paths
from local_ai_orchestrator.backends.comfyui import _FLAGS, ComfyUiOptions, _workflow
from local_ai_orchestrator.backends.music import MusicOptions, _api_prompt, _music_workflow
from local_ai_orchestrator.capabilities import ImageEdit, ImageGenerate, MusicGenerate

CONTRACT = Path(__file__).parents[2] / "fakes/comfyui_contract.json"
WITH_INPUTS = "COMFY_DYNAMICCOMBO_V3"  # a list of which each choice can bring inputs of its own
OPTIONS = """
import json, sys
sys.path.insert(0, sys.argv.pop())
from comfy.cli_args import parser
print(json.dumps({name: action.nargs != 0 for name, action in parser._option_string_actions.items()}))
"""


def main() -> None:
    root = paths.default_data_dir() / "comfyui"
    python, program = str(root / "venv/bin/python"), str(root / "app/main.py")
    options = subprocess.run([python, "-c", OPTIONS, str(root / "app")], capture_output=True, check=True)
    settings = ComfyUiOptions()
    flows = (
        _workflow(ImageGenerate(prompt="x", seed=1), settings),
        _workflow(ImageEdit(prompt="x", input_image=Path("/x.png"), seed=1), settings),
        _api_prompt(_music_workflow(MusicGenerate(prompt="x", seed=1), MusicOptions())),
    )
    with tempfile.TemporaryDirectory() as home:
        port = loopback.free_port()
        folders = [f"--{kind}-directory={home}" for kind in ("input", "output", "temp", "user")]
        arguments = [program, "--cpu", f"--port={port}", *folders, *_FLAGS, *settings.memory_flags]
        server = subprocess.Popen(
            [python, *arguments],
            cwd=root / "app",
            env={"PATH": os.environ["PATH"], "HOME": home, "TMPDIR": home},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            system = ask(port, "/api/system_stats")["system"]
            assert system["argv"] == arguments, "the backend recognises its own ComfyUI by them"
            contract = {
                "version": system["comfyui_version"],
                "takes_a_value": json.loads(options.stdout),
                "nodes": {
                    kind: node(ask(port, f"/api/object_info/{kind}")[kind])
                    for kind in sorted({n["class_type"] for flow in flows for n in flow.values()})
                },
            }
        finally:
            server.terminate()
            server.wait()
    CONTRACT.write_text(json.dumps(contract, indent=1) + "\n")
    print(f"ComfyUI {contract['version']}: {len(contract['nodes'])} nodes written to {CONTRACT}")


def ask(port: int, path: str) -> dict:
    give_up_at = time.monotonic() + 60
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30) as answer:
                return json.load(answer)
        except OSError:
            if time.monotonic() > give_up_at:
                sys.exit("ComfyUI does not answer")
            time.sleep(0.2)


def node(info: dict) -> dict:
    """What it needs, what it takes besides, and what it gives. Choices are left out: they are long,
    and those that matter here depend on the files that are installed. An input that comes with a choice
    of another one is called ``other.name``, as in a workflow, and counts as one that it takes besides."""

    def types(inputs: dict) -> dict:
        return {
            name: "COMBO" if isinstance(kind, list) or kind == WITH_INPUTS else kind
            for name, (kind, *_) in inputs.items()
        }

    needs, besides = (info["input"].get(group, {}) for group in ("required", "optional"))
    with_a_choice = {
        f"{name}.{inner}": spec
        for name, (kind, *more) in (needs | besides).items()
        if kind == WITH_INPUTS
        for choice in more[0]["options"]
        for inputs in choice["inputs"].values()
        for inner, spec in inputs.items()
    }
    return {"required": types(needs), "optional": types(besides | with_a_choice), "outputs": info["output"]}


if __name__ == "__main__":
    main()
