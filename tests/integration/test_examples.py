"""What the documentation tells people to copy has to work."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from local_ai_orchestrator import config as configuration
from local_ai_orchestrator.backends import registry
from local_ai_orchestrator.capabilities import parse_capability, parse_params
from local_ai_orchestrator.cli import _parser
from local_ai_orchestrator.errors import ErrorCode
from local_ai_orchestrator.journal import ALLOWED, TransitionState
from local_ai_orchestrator.mcp_server import _SKILLS
from local_ai_orchestrator.models import JobState
from local_ai_orchestrator.orchestrator import Orchestrator

ROOT = Path(__file__).parents[2]
EXAMPLES = ROOT / "examples"
PROGRAM = """#!{python}
import argparse, pathlib, sys
from local_ai_orchestrator.backends.testdata import write_png

parser = argparse.ArgumentParser()
for name in ("prompt-file", "output"):
    parser.add_argument("--" + name, type=pathlib.Path, required=True)
for name in ("width", "height", "seed", "steps"):
    parser.add_argument("--" + name, type=int, required=True)
a = parser.parse_args()
print("steps", a.steps)
if a.prompt_file.read_text() == "--too big":
    sys.exit("HIP out of memory. Tried to allocate 9.00 GiB")
write_png(a.output, a.width, a.height, a.seed)
"""


@pytest.fixture
def example_backend(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("example_backend", EXAMPLES / "example_backend.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setitem(registry.BUILT_IN, module.ProgramImage.kind, module.ProgramImage)
    program = tmp_path / "paint"
    program.write_text(PROGRAM.format(python=sys.executable))
    program.chmod(0o700)
    return {
        "name": "painter",
        "kind": "program-image",
        "options": {"program": str(program), "vram_mib": 9000},
    }


@pytest.mark.realtime
async def test_example_backend(world, example_backend):
    w = await world(backends=[example_backend], mode="live")
    job = await w.run()
    assert (job.state, job.simulated, job.error) == (JobState.SUCCEEDED, False, None)
    assert job.artifacts[0].details == {"width": 256, "height": 256}
    assert w.llm.calls == ["unload", "load"]

    failed = await w.run(params={"prompt": "--too big"})
    assert failed.error["code"] == ErrorCode.BACKEND_OUT_OF_MEMORY
    assert "HIP out of memory" in failed.error["details"]["last_output"]
    w.assert_as_before()


async def test_example_backend_without_its_program(world, example_backend):
    example_backend["options"]["program"] = "/nowhere/paint"
    w = await world(backends=[example_backend], mode="live")
    assert w.o.registry.usable() == {}
    assert "/nowhere/paint is not the absolute path of a program" in str(w.o.list_backends())


@pytest.mark.parametrize("file", sorted(EXAMPLES.glob("*.toml")), ids=lambda f: f.stem)
def test_example_configurations(file):
    config = configuration.load(file)
    assert config.mode == ("dry-run" if file.stem == "dry-run" else "live")
    assert any(s.allow_control for s in config.services) == (file.stem == "live")


async def test_dry_run_example_can_be_used():
    o = Orchestrator(configuration.load(EXAMPLES / "dry-run.toml"))
    await o.start()
    states = {}
    for name in ("mock-image", "broken-image"):
        job = o.scheduler.submit("image.generate", {"prompt": "x", "width": 256, "height": 256}, name)
        states[name] = (await o.scheduler.wait(job.id, timeout_s=1000)).state
    assert states == {"mock-image": "succeeded", "broken-image": "failed"}
    assert await o.close()


@pytest.mark.parametrize("file", sorted(EXAMPLES.glob("skills/*/SKILL.md")), ids=lambda f: f.parent.name)
def test_skills_describe_calls_that_are_accepted(file):
    text = file.read_text()
    name, description = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n", text).groups()
    assert name == file.parent.name
    assert len(description) <= 1024, "more is not allowed in a skill"
    (example,) = re.findall(r"```json\n(.+?)\n\s*```", text, re.DOTALL)
    call = json.loads(example)
    capability = parse_capability(call.pop("capability"))
    params = parse_params(capability, call.pop("params"))
    assert call == {}
    assert _SKILLS[capability] == name, "the tool tells the model to load this skill"
    for width, height in re.findall(r"(\d{3,4}) x (\d{3,4})", text):
        parse_params(capability, {"prompt": params.prompt, "width": int(width), "height": int(height)})


def test_other_examples():
    entry = json.loads((EXAMPLES / "opencode.json").read_text())["mcp"]["servers"]["orchestrator"]
    assert _parser().parse_args(entry["command"][1:]).command == "mcp"
    unit = (EXAMPLES / "ai-orchestrator.service").read_text()
    assert re.search(r"^ExecStart=\S+/ai-orchestrator daemon$", unit, re.MULTILINE)
    stop_after = int(re.search(r"^TimeoutStopSec=(\d+)$", unit, re.MULTILINE)[1])
    assert stop_after > configuration.Config().timeouts.shutdown_grace_s


def _anchors(page: str) -> set[str]:
    """What GitHub makes of the headings of a page."""
    headings = re.findall(r"^#+ (.+)$", re.sub(r"```.*?```", "", page, flags=re.DOTALL), re.MULTILINE)
    return {re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize(
    "file",
    sorted({*ROOT.glob("*.md"), *ROOT.glob("docs/**/*.md"), *ROOT.glob("tests/**/*.md")}),
    ids=lambda f: str(f.relative_to(ROOT)),
)
def test_links_and_commands_in_the_documentation(file):
    text = file.read_text()
    links = re.findall(r"\]\((?!https?:)([^)\s]+)\)", text)
    images = re.findall(r'(?:src|srcset)="([^"]+)"', text)
    for target in links + images:
        path, _, anchor = target.partition("#")
        page = file.parent / path if path else file
        assert page.exists(), target
        assert not anchor or anchor in _anchors(page.read_text()), target
    commands = _parser()._subparsers._group_actions[0].choices
    for command in re.findall(r"ai-orchestrator (?:--config \S+ )?([a-z]+)\b", text):
        assert command in commands, command


def test_journal_states_in_the_documentation():
    rows = re.findall(r"^\| `(\w+)` \| (.*) \|$", (ROOT / "ARCHITECTURE.md").read_text(), re.MULTILINE)
    documented = {
        TransitionState(state): {TransitionState(name) for name in re.findall(r"`(\w+)`", followers)}
        for state, followers in rows
    }
    actual = {state: set(followers) - {TransitionState.RECOVERING} for state, followers in ALLOWED.items()}
    assert documented == actual
