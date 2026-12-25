"""The ComfyUI backend, against a stand-in that is a real process with a real port."""

import json
import re
import threading
import tomllib
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from fakes import comfyui
from fakes.nvml import MIB, ON_WSL2, Card
from local_ai_orchestrator import config as configuration
from local_ai_orchestrator import loopback
from local_ai_orchestrator.backends.base import BackendContext
from local_ai_orchestrator.backends.comfyui import _AMOUNTS, _SWITCHES, ComfyUiOptions, _workflow
from local_ai_orchestrator.backends.process import owned_processes
from local_ai_orchestrator.backends.registry import create
from local_ai_orchestrator.backends.testdata import write_png
from local_ai_orchestrator.capabilities import ImageEdit, ImageGenerate
from local_ai_orchestrator.config import BackendConfig
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.models import JobState, LlmState
from local_ai_orchestrator.orchestrator import Orchestrator
from local_ai_orchestrator.resources.probe import MockGpu, MockHostMemory

pytestmark = pytest.mark.realtime
PROMPT = "a red sailboat; $(reboot) --port=1 {{seed}}"
PICTURE = {"prompt": PROMPT, "width": 512, "height": 256, "seed": 7}
NOT_NAMED = "a PyTorch that installed.txt does not name yet, see docs/backends/comfyui.md"


@pytest.fixture
def studio(world, tmp_path):
    """A world with this backend and nothing else: ``w = await studio("crashes")``."""

    async def open_studio(behaviour="works", **options):
        root = comfyui.install(tmp_path / "comfyui", behaviour)
        backend = {
            "name": "comfyui",
            "kind": "comfyui",
            "options": {"directory": str(root), **options},
        }
        w = await world(backends=[backend], mode="live")
        w.received = lambda: json.loads((root / "app/received.json").read_text())
        return w

    return open_studio


async def test_a_new_picture(studio):
    w = await studio()
    job = await w.run("image.generate", {**PICTURE, "steps": 9})
    assert (job.state, job.llm, job.warnings) == (JobState.SUCCEEDED, LlmState.RESTORED, [])
    (picture,) = job.artifacts
    assert picture.path == str(w.o.paths.artifact_dir / job.id / "image.png")
    assert picture.details == {"width": 512, "height": 256}
    workflow = w.received()["workflow"]
    assert workflow["prompt"]["inputs"]["text"] == PROMPT
    assert workflow["noise"]["inputs"] == {"noise_seed": 7}
    assert workflow["steps"]["inputs"] == {"steps": 9, "width": 512, "height": 256}
    assert not [a for a in w.received()["argv"] if "sailboat" in a]
    assert owned_processes(job.id) == []
    w.assert_as_before()


async def test_it_is_started_as_the_documentation_says(studio, tmp_path):
    w = await studio()
    job = await w.run("image.generate", PICTURE)
    given, root = w.received(), tmp_path / "comfyui"
    page = (Path(__file__).parents[2] / "docs/backends/comfyui.md").read_text()
    table = page.partition("The process gets these flags:")[2].partition("\n\n## ")[0]
    flags = re.findall(r"`(--[^`]+)`", table)
    names = {argument.partition("=")[0] for argument in given["argv"]}
    assert len(flags) == 11
    assert [flag for flag in flags if flag not in {*given["argv"], *names}] == []
    assert "--listen=127.0.0.1" in given["argv"]
    staging = str(w.o.paths.staging_dir / job.id)
    assert f"--output-directory={staging}" in given["argv"]
    assert given["cwd"] == str(root / "app")
    expected = {"HOME": str(root / "home"), "TMPDIR": staging, "HF_HUB_OFFLINE": "1"}
    assert {name: given["env"].get(name) for name in expected} == expected


async def test_nothing_has_changed_for_the_card_it_was_tried_on(studio, tmp_path):
    """The file was written before there were options for other cards. If something in it has to
    change, a real picture and a real change have to be made on that card again."""
    tried = json.loads((comfyui.HERE / "comfyui_on_the_rx9070xt.json").read_text())
    w = await studio()
    prompt = {"prompt": "a red sailboat", "width": 512, "height": 256, "seed": 7}
    first = await w.run("image.generate", prompt)
    given = w.received()
    root, staging = tmp_path / "comfyui", w.o.paths.staging_dir / first.id
    port = re.search(r"--port=(\d+)", " ".join(given["argv"]))[1]
    assert given["argv"] == [a.format(root=root, staging=staging, port=port) for a in tried["arguments"]]
    assert given["workflow"] == tried["workflows"]["image.generate"]
    change = {"prompt": "make the sail blue", "input_image": first.artifacts[0].path, "seed": 8, "steps": 5}
    assert (await w.run("image.edit", change)).state is JobState.SUCCEEDED
    assert w.received()["workflow"] == tried["workflows"]["image.edit"]
    plan = await w.o.plan_job("image.generate", prompt, None)
    assert plan["requirements"] == {"needs_gpu": True, **tried["needs"]}


async def test_a_changed_picture(studio):
    w = await studio()
    first = await w.run("image.generate", PICTURE)
    params = {"prompt": "make the sail blue", "input_image": first.artifacts[0].path}
    job = await w.run("image.edit", params)
    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    assert job.artifacts[0].details == {"width": 1360, "height": 768}
    workflow = w.received()["workflow"]
    assert workflow["file"]["inputs"]["image"] == "input_image.png", "a private copy"
    assert workflow["original"]["inputs"]["image"] == ["on white", 0], "what is transparent is not black"
    w.assert_as_before()


@pytest.mark.parametrize(
    ("behaviour", "code", "said"),
    [
        ("does not start", ErrorCode.BACKEND_CRASHED, "No module named 'torch'"),
        ("refuses", ErrorCode.BACKEND_FAILED, "Value not in list"),
        ("has an odd number for it", ErrorCode.BACKEND_FAILED, "X: y"),
        (
            "fails",
            ErrorCode.BACKEND_FAILED,
            "UnidentifiedImageError in LoadImage.*cannot identify image file",
        ),
        ("runs out of memory", ErrorCode.BACKEND_OUT_OF_MEMORY, "Tried to allocate"),
        ("cannot grow on the card", ErrorCode.BACKEND_OUT_OF_MEMORY, "VRAM grow failed"),
        ("is interrupted", ErrorCode.BACKEND_FAILED, "execution_interrupted"),
        ("only says that it has painted", ErrorCode.BACKEND_FAILED, "named a picture.*No such file"),
        ("crashes", ErrorCode.BACKEND_CRASHED, "not the real ComfyUI"),
        ("paints a single colour", ErrorCode.INVALID_ARTIFACT, ""),
        ("paints another size", ErrorCode.INVALID_ARTIFACT, ""),
    ],
)
async def test_what_can_go_wrong(studio, behaviour, code, said):
    w = await studio(behaviour)
    job = await w.run("image.generate", PICTURE)
    assert (job.state, job.llm, job.artifacts) == (JobState.FAILED, LlmState.RESTORED, [])
    assert job.error["code"] == code
    last_output = job.error.get("details", {}).get("last_output", "")
    assert re.search(said, f"{job.error['message']} {last_output}")
    assert "\x1b" not in last_output
    assert owned_processes(job.id) == []
    w.assert_as_before()


async def test_an_answer_that_never_comes_is_asked_for_again(studio):
    w = await studio("hangs up once")
    job = await w.run("image.generate", PICTURE)
    assert (job.state, job.warnings, w.steps(job).count("starting_backend")) == (JobState.SUCCEEDED, [], 1)


async def test_port_that_somebody_else_has_taken_meanwhile(studio, monkeypatch):
    """They must not see the prompt, and there are other ports."""
    asked = []

    class Stranger(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.command)
            body = b'{"system": {"argv": ["/opt/another/main.py"]}}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

        def log_message(self, *_):
            pass

    w = await studio()
    with ThreadingHTTPServer(("127.0.0.1", 0), Stranger) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        ports = iter([server.server_port, loopback.free_port()])
        monkeypatch.setattr(loopback, "free_port", lambda: next(ports))
        job = await w.run("image.generate", PICTURE)
        server.shutdown()
    assert (job.state, job.llm, w.steps(job).count("starting_backend")) == ("succeeded", "restored", 2)
    assert set(asked) == {"GET"}
    w.assert_as_before()


@pytest.mark.parametrize("name", ["{file}", "../" * 12 + "..{file}", "..", "", "image.png"])
async def test_a_name_that_leads_elsewhere(studio, tmp_path, name):
    file = tmp_path / "of somebody else.png"
    write_png(file, PICTURE["width"], PICTURE["height"], seed=1)
    w = await studio(f"says it is {name.format(file=file)}")
    job = await w.run("image.generate", PICTURE)
    assert (job.state, job.llm, job.artifacts) == (JobState.FAILED, LlmState.RESTORED, [])
    assert job.error["code"] == ErrorCode.BACKEND_FAILED
    assert file.exists()
    w.assert_as_before()


async def test_cancelled_while_it_paints(studio):
    w = await studio("hangs")
    job = w.submit("image.generate", PICTURE)
    w.when("executing", partial(w.o.scheduler.cancel, job.id))
    await w.finish(job)
    assert (job.state, job.llm) == (JobState.CANCELLED, LlmState.RESTORED)
    assert owned_processes(job.id) == []
    w.assert_as_before()


@pytest.mark.parametrize("extra", [{"strength": 0.5}, {"workflow": "mine"}])
async def test_what_it_cannot_do_is_refused_at_once(studio, tmp_path, extra):
    w = await studio()
    picture = (await w.run("image.generate", PICTURE)).artifacts[0].path
    params = {"prompt": "make the sail blue", "input_image": picture, **extra}
    with pytest.raises(OrchestratorError) as refusal:
        await w.o.submit_job("image.edit", params, None)
    assert refusal.value.code is ErrorCode.INVALID_REQUEST
    assert next(iter(extra)) in refusal.value.hint
    assert len(w.o.scheduler.recent(10)) == 1, "no job was made of it"


@pytest.mark.parametrize(
    ("option", "code", "message"),
    [
        ({"vram_mib": 16_000}, ErrorCode.INSUFFICIENT_VRAM, "plus a 512 MiB margin never fit into 16304 MiB"),
        ({"ram_mib": 10**7}, ErrorCode.INSUFFICIENT_RAM, "this computer has"),
    ],
    ids=["card", "RAM"],
)
async def test_a_computer_that_is_too_small_for_these_files(studio, option, code, message):
    """It learns at once, and where to read what would fit."""
    w = await studio(**option)
    with pytest.raises(OrchestratorError) as refusal:
        await w.o.plan_job("image.generate", PICTURE, None)
    assert refusal.value.code is code
    assert message in refusal.value.message
    assert "docs/backends/comfyui.md, Smaller cards" in refusal.value.hint
    job = await w.run("image.generate", PICTURE)
    assert (job.state, job.llm) == (JobState.FAILED, LlmState.UNTOUCHED)
    assert job.error["hint"] == refusal.value.hint
    assert not (w.o.paths.log_dir / f"{job.id}.comfyui.log").exists(), "nothing was started"
    w.assert_as_before()


@pytest.mark.parametrize("part", ["models/vae/flux2-vae.safetensors", "installed.txt"])
async def test_not_installed(studio, tmp_path, part):
    w = await studio()
    assert w.o.list_backends()["usable_capabilities"].keys() == {"image.generate", "image.edit"}
    (tmp_path / "comfyui" / part).unlink()
    (backend,) = w.o.list_backends()["backends"]
    assert backend["availability"] == "unavailable"
    assert f"{part} is missing" in backend["reason"]
    assert "scripts/install-comfyui.sh" in backend["reason"]
    with pytest.raises(OrchestratorError) as refusal:
        await w.o.submit_job("image.generate", PICTURE, None)
    assert refusal.value.code is ErrorCode.CAPABILITY_UNAVAILABLE


@pytest.mark.parametrize(
    ("installed", "what"),
    [
        (comfyui.packages_in("comfyui-packages-nvidia.txt"), "PyTorch 2.15.0+cu132 yet, see docs/nvidia.md"),
        ("torch==2.15.0\n", "PyTorch 2.15.0 yet, see docs/backends/comfyui.md"),
        ("numpy==2.5.1\n", NOT_NAMED),
        ("torch==2.15.0+rocm\x1b[31m\n", NOT_NAMED),
        (b"torch==2.15.0+\xff\n", NOT_NAMED),
    ],
    ids=["for CUDA", "for the processor", "not listed", "odd characters", "odd bytes"],
)
async def test_another_pytorch_than_the_one_that_has_painted(studio, tmp_path, installed, what):
    """Whatever measures the card. What is installed tells, before the LLM has to go."""
    w = await studio()
    assert w.o.list_backends()["backends"][0]["availability"] == "available"
    file = tmp_path / "comfyui/installed.txt"
    file.write_bytes(installed if isinstance(installed, bytes) else installed.encode())
    (backend,) = w.o.list_backends()["backends"]
    assert backend["availability"] == "untried"
    assert backend["reason"] == f"nobody has seen it paint with {what}"
    assert w.o.list_backends()["usable_capabilities"].keys() == {"image.generate", "image.edit"}
    job = await w.run("image.generate", PICTURE)
    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED), "untried is not forbidden"
    w.assert_as_before()


@pytest.mark.parametrize(
    ("part", "mode"), [("", 0o500), ("venv/bin/python", 0o600), ("models/vae/flux2-vae.safetensors", 0)]
)
async def test_installed_for_somebody_else(studio, tmp_path, part, mode):
    """The LLM must not have to go for a job that cannot work."""
    w = await studio()
    path = tmp_path / "comfyui" / part
    before = path.stat().st_mode
    path.chmod(mode)
    try:
        (backend,) = w.o.list_backends()["backends"]
    finally:
        path.chmod(before)
    assert backend["availability"] == "unavailable"
    assert backend["reason"] == f"this user is not allowed to use {path}"


@pytest.mark.parametrize(
    "params",
    [
        ImageGenerate(prompt="x", seed=1),
        ImageGenerate(prompt="x", seed=2**32 - 1, steps=50, width=2048, height=2048),
        ImageEdit(prompt="x", seed=1, input_image=Path("/staging/input_image.webp")),
    ],
)
def test_the_workflow_fits_what_comfyui_has_said_about_its_nodes(params):
    contract = json.loads((comfyui.HERE / "comfyui_contract.json").read_text())
    assert list(comfyui.objections(_workflow(params, ComfyUiOptions()), contract["nodes"])) == []


def test_comfyui_knows_all_the_memory_flags():
    known = json.loads((comfyui.HERE / "comfyui_contract.json").read_text())["takes_a_value"]
    assert {known[f"--{name}"] for name in _SWITCHES} == {False}
    assert {known[f"--{name}"] for name in _AMOUNTS} == {True}


@pytest.mark.parametrize(
    "option",
    [
        {"memory_flags": ["--listen=0.0.0.0"]},
        {"memory_flags": ["--lowvram", "--reserve-vram"]},
        {"memory_flags": ["--reserve-vram=a lot"]},
        {"memory_flags": ["--lowvram=1"]},
        {"memory_flags": ["--lowvram --listen"]},
        {"memory_flags": ["--lowvram\n"]},
        {"memory_flags": "--lowvram"},
        {"diffusion_model": "../elsewhere.safetensors"},
        {"diffusion_model": "a model.gguf"},
        {"text_encoder": "/etc/passwd"},
        {"vae": "--x.safetensors"},
        {"vae": ""},
    ],
    ids=str,
)
def test_mistakes_in_the_options(tmp_path, option):
    """Found when the configuration is read, and not when the LLM has already gone for a job."""
    context = BackendContext(gpu=MockGpu(), log_dir=tmp_path)
    with pytest.raises(OrchestratorError, match=next(iter(option))) as error:
        create(BackendConfig(name="comfyui", kind="comfyui", options=option), context)
    assert error.value.code is ErrorCode.INVALID_CONFIG


# -- a small NVIDIA card under WSL2, and no LLM ----------------------------------------------


@pytest.fixture
def laptop(tmp_path, nvidia):
    """The example for it, in which only the directories are changed. The driver, the memory and
    ComfyUI are stand-ins."""

    async def switch_on(behaviour="works", card=None, models=comfyui.SMALL_MODELS):
        nvidia(card or Card()).codes |= ON_WSL2
        root = comfyui.install(tmp_path / "comfyui", behaviour, models, "comfyui-packages-nvidia.txt")
        names = ("state_dir", "runtime_dir", "artifact_dir")
        example = tomllib.loads((Path(__file__).parents[2] / "examples/nvidia.toml").read_text())
        example["paths"] = {name: str(tmp_path / name) for name in names}
        example["backends"][0]["options"]["directory"] = str(root)
        o = Orchestrator(configuration.parse(example), memory=MockHostMemory())
        await o.start()
        o.received = lambda: json.loads((root / "app/received.json").read_text())
        return o

    return switch_on


@pytest.mark.parametrize(
    ("behaviour", "state"), [("works", JobState.SUCCEEDED), ("crashes", JobState.FAILED)]
)
async def test_painting_without_any_llm(laptop, behaviour, state):
    o = await laptop(behaviour)
    job = await o.submit_job("image.generate", PICTURE, None)
    await o.scheduler.wait(job.id, timeout_s=30)
    assert (job.state, job.llm, job.warnings) == (state, LlmState.UNTOUCHED, [])
    steps = [entry["state"] for entry in o.transition(job.id)["entries"] if "state" in entry]
    assert steps[:2] == ["planned", "starting_backend"]
    assert steps[-2:] == ["backend_stopped", "completed"], "there is nobody to bring back"
    assert owned_processes(job.id) == []
    status = await o.status()
    assert (status["services"], status["recovery"]) == ({}, {"state": "ok", "pending": []})
    assert await o.close()


async def test_small_files_and_other_memory_flags(laptop):
    o = await laptop()
    job = await o.submit_job("image.generate", PICTURE, None)
    await o.scheduler.wait(job.id, timeout_s=30)
    given = o.received()
    names = {
        name: node["inputs"] for name, node in given["workflow"].items() if "Loader" in node["class_type"]
    }
    assert names["model"]["unet_name"] == "flux-2-klein-4b-fp8.safetensors"
    assert names["text encoder"]["clip_name"] == "qwen_3_4b_fp4_flux2.safetensors"
    assert names["vae"]["vae_name"] == "flux2-vae.safetensors"
    after = given["argv"].index("--cache-none") + 1
    assert given["argv"][after:] == ["--disable-comfy-compiler"], "dynamic VRAM is on without a flag"
    assert (await o.plan_job("image.generate", PICTURE, None))["requirements"]["vram_mib"] == 2000
    assert await o.close()


async def test_nobody_says_that_it_works_there(laptop):
    o = await laptop()
    (backend,) = o.list_backends()["backends"]
    assert backend["availability"] == "untried"
    assert backend["reason"] == "nobody has seen it paint with PyTorch 2.15.0+cu132 yet, see docs/nvidia.md"
    assert o.list_backends()["usable_capabilities"].keys() == {"image.generate", "image.edit"}
    assert await o.close()


async def test_installed_without_the_small_files(laptop):
    o = await laptop(models=comfyui.MODELS)
    (backend,) = o.list_backends()["backends"]
    assert backend["availability"] == "unavailable"
    assert "flux-2-klein-4b-fp8.safetensors is missing" in backend["reason"]
    assert "scripts/install-comfyui.sh --nvidia --small installs everything" in backend["reason"]
    assert await o.close()


async def test_card_that_is_too_full(laptop):
    """What is most likely to happen there, so it should be clear what to do."""
    o = await laptop(card=Card(used=1700 * MIB))
    job = await o.submit_job("image.generate", PICTURE, None)
    await o.scheduler.wait(job.id, timeout_s=30)
    assert (job.state, job.error["code"]) == (JobState.FAILED, ErrorCode.INSUFFICIENT_VRAM)
    assert "2000 MiB of VRAM plus a 512 MiB margin are needed, 2396 MiB are free" in job.error["message"]
    assert job.error["hint"].startswith(
        "Close programs that use the graphics card if you want the job to run. "
        "The driver does not say which ones do. "
    )
    assert o.journal.load(job.id) is None, "nothing was started"
    assert await o.close()
