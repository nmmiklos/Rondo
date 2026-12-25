"""scripts/install-comfyui.sh, with everything played that it would get from outside."""

import hashlib
import json
import re
import shutil
import signal
import subprocess
import sys
from collections import namedtuple
from pathlib import Path

import pytest

from fakes import comfyui
from local_ai_orchestrator.backends.comfyui import ComfyUiOptions

SCRIPTS = Path(__file__).parents[2] / "scripts"
SCRIPT = (SCRIPTS / "install-comfyui.sh").read_text()
COMMIT = re.search(r"^comfyui_commit=(\w{40})$", SCRIPT, re.MULTILINE)[1]
MODELS = {file.rsplit("/", 1)[1]: f"models/{file}" for file in comfyui.MODELS}
VAE = "flux2-vae.safetensors"
SMALL_MODELS = {
    "flux-2-klein-4b-fp8.safetensors": "models/diffusion_models/flux-2-klein-4b-fp8.safetensors",
    "qwen_3_4b_fp4_flux2.safetensors": "models/text_encoders/qwen_3_4b_fp4_flux2.safetensors",
    VAE: MODELS[VAE],
}
PROGRAMS = [part for part in ComfyUiOptions(directory="/nowhere").files if not part.startswith("models/")]


PACKAGES = comfyui.packages_in("comfyui-packages.txt")
NVIDIA_PACKAGES = comfyui.packages_in("comfyui-packages-nvidia.txt")

Run = namedtuple("Run", "code output calls")


@pytest.fixture
def root(tmp_path):
    return tmp_path / "comfyui"


@pytest.fixture
def install(tmp_path, root):
    """``install("--small", trouble={"git clone": "both die"})`` starts it and waits for its end. A model
    consists of its name here, so the checksums in the script are replaced by those of the names."""
    script, programs = tmp_path / "scripts/install.sh", tmp_path / "bin"
    for directory in (script.parent, programs):
        directory.mkdir()
    checksum = {name: hashlib.sha256(name.encode()).hexdigest() for name in MODELS | SMALL_MODELS}
    script.write_text(re.sub(r"(\S+) \\\n +\w{64}", lambda m: f"{m[1]} {checksum[m[1]]}", SCRIPT))
    for name in SCRIPTS.glob("comfyui-packages*.txt"):
        shutil.copy(name, script.parent)
    fake = programs / "fake"
    fake.write_text(f"#!{sys.executable} -IS\n{(comfyui.HERE / 'downloads.py').read_text()}")
    fake.chmod(0o700)
    for name in ("git", "curl", "python3", "df", "du"):
        (programs / name).symlink_to(fake)
    sessions = []

    def start(*options, directory=root, **wanted):
        usual = {"trouble": {}, "commit": COMMIT, "packages": PACKAGES}
        wanted = usual | {"free_gb": 99, "models_gb": 0, "packages_gb": 0} | wanted
        # Files of its own: what an earlier one has left running may still write into the others.
        calls, output_file = tmp_path / f"calls-{len(sessions)}", tmp_path / f"output-{len(sessions)}"
        calls.touch()
        with output_file.open("w+") as output:
            process = subprocess.Popen(
                ["bash", script, *options, directory],
                env={"PATH": f"{programs}:/usr/bin:/bin", "CALLS": str(calls), "WANTED": json.dumps(wanted)},
                cwd=tmp_path,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            sessions.append(str(process.pid))
            process.wait(timeout=30)
            output.seek(0)
            return Run(process.returncode, output.read(), calls.read_text().splitlines())

    yield start
    subprocess.run(["pkill", "-KILL", "--session", ",".join(sessions)], check=False)


def nobody_is_at_it(root):
    return subprocess.run(["flock", "--timeout=5", root / ".lock", "true"], check=False).returncode == 0


def assert_complete(root, models=MODELS, packages=PACKAGES):
    assert [part for part in PROGRAMS if not (root / part).is_file()] == []
    assert [*root.rglob("*.part"), *root.glob("cache")] == []
    found = {file.name: file for file in root.glob("models/*/*")}
    assert {name: str(file.relative_to(root)) for name, file in found.items()} == models
    assert [name for name, file in found.items() if file.read_text() != name] == []
    assert (root / "installed.txt").read_text() == packages


@pytest.mark.parametrize(
    ("size", "models"), [((), MODELS), (("--small",), SMALL_MODELS)], ids=["usual", "small"]
)
@pytest.mark.parametrize(
    ("card", "listed", "packages", "source"),
    [
        ((), "comfyui-packages.txt", PACKAGES, "--index-url https://stable.repo.amd.com/rocm/whl-next/ "),
        (
            ("--nvidia",),
            "comfyui-packages-nvidia.txt",
            NVIDIA_PACKAGES,
            "--extra-index-url https://download.pytorch.org/whl/cu132 ",
        ),
    ],
    ids=["amd", "nvidia"],
)
def test_installs_what_was_wanted_and_only_once(install, root, card, listed, packages, source, size, models):
    first = install(*card, *size, packages=packages)
    assert first.code == 0, first.output
    assert "these packages are not" not in first.output
    assert_complete(root, models, packages)
    pytorch, others = [call for call in first.calls if call.startswith("python -m pip install")]
    assert f"--constraint {root.parent}/scripts/{listed} {source}" in pytorch
    assert f"--constraint {root.parent}/scripts/{listed} --requirement" in others
    # pip would refuse these versions if the list had others.
    versions = re.sub(r"\[.*?\]", "", pytorch.partition(source)[2]).split()
    assert [version.partition("==")[0] for version in versions] == ["torch", "torchvision", "torchaudio"]
    assert set(versions) <= set(packages.splitlines())
    again = install(*card, *size, packages=packages)
    assert again.code == 0, again.output
    needless = ("git clone", "curl", "python3", "pip", "uv", "python -m pip install")
    assert [call for call in again.calls if call.startswith(needless)] == []
    assert_complete(root, models, packages)


def test_the_backend_looks_for_what_is_installed():
    """For the small files if their names are its options."""
    small = {
        "diffusion_model": "flux-2-klein-4b-fp8.safetensors",
        "text_encoder": "qwen_3_4b_fp4_flux2.safetensors",
    }
    assert {*PROGRAMS, *MODELS.values()} == set(ComfyUiOptions(directory="/nowhere").files)
    assert {*PROGRAMS, *SMALL_MODELS.values()} == set(ComfyUiOptions(directory="/nowhere", **small).files)


@pytest.mark.parametrize(
    ("option", "directory"),
    [("--nvida", "here"), ("--help", "here"), ("here", "--nvidia"), ("here", "there")],
)
def test_does_nothing_if_it_does_not_understand(install, tmp_path, option, directory):
    """A slip of the finger must not download gigabytes for another card."""
    run = install(option, directory=directory)
    assert (run.code, run.calls) == (2, [])
    assert run.output == "usage: install.sh [--nvidia] [--small] [DIRECTORY]\n"
    assert not (tmp_path / "here").exists()


@pytest.mark.parametrize(
    "step", ["clone", "qwen", "-m venv", "uv==", "uv venv", "torchvision", "--requirement", "freeze"]
)
def test_goes_on_after_an_interruption(install, root, step):
    assert install(trouble={step: "both die"}).code == -signal.SIGKILL
    assert nobody_is_at_it(root)
    assert not (root / "installed.txt").exists()
    again = install()
    assert again.code == 0, again.output
    assert_complete(root)


def test_downloads_that_outlive_the_installer(install, root):
    assert install(trouble={VAE: "the installer dies"}).code == -signal.SIGKILL
    second = install()
    assert (second.code, second.calls) == (1, [])
    assert f"somebody is installing into {root} already" in second.output


def test_failure_ends_the_downloads(install, root):
    run = install(trouble={"curl": "hangs"}, commit="0" * 40)
    assert run.code == 1
    assert "is not the commit that was checked" in run.output
    assert nobody_is_at_it(root)
    assert not (root / "app").exists()


def test_wrong_checksum(install, root):
    part = root / f"{MODELS[VAE]}.part"
    part.parent.mkdir(parents=True)
    part.write_text("of something else")
    run = install()
    assert run.code == 1
    assert f"{VAE} has a wrong checksum and was deleted" in run.output
    assert list(part.parent.iterdir()) == []
    assert install().code == 0
    assert_complete(root)


def test_leaves_another_version_alone(install, root):
    install()
    (root / "app/commit").write_text("0" * 40)
    run = install()
    assert run.code == 1
    assert f"{root}/app is not ComfyUI v" in run.output
    assert (root / "app/main.py").exists()


def test_python_that_is_gone(install, root):
    install()
    shutil.rmtree(root / "venv")
    assert install(trouble={"torchvision": "both die"}).code == -signal.SIGKILL
    assert install().code == 0
    assert_complete(root)


@pytest.mark.parametrize(
    ("options", "packages", "listed"),
    [((), PACKAGES, "tried"), (("--nvidia",), NVIDIA_PACKAGES, "resolved beforehand")],
    ids=["amd", "nvidia"],
)
def test_tells_if_the_packages_are_others_than_those_listed(install, root, options, packages, listed):
    run = install(*options, packages=packages.replace("aiohttp==", "aiohttp==9"))
    assert run.code == 0
    assert "> aiohttp==9" in run.output
    assert f"these packages are not those that were {listed} (above, < was {listed}, > is here)" in run.output


@pytest.mark.parametrize(
    ("options", "needed"),
    [((), 30), (("--small",), 22), (("--nvidia",), 32), (("--nvidia", "--small"), 24)],
    ids=lambda value: " ".join(value) or "amd" if isinstance(value, tuple) else None,
)
def test_space_on_the_disk(install, root, options, needed):
    """What an earlier attempt has left there is not needed once more."""
    packages = NVIDIA_PACKAGES if "--nvidia" in options else PACKAGES
    for free, models, others in ((needed - 1, 0, 0), (needed - 9, 5, 3)):
        run = install(*options, free_gb=free, models_gb=models, packages_gb=others, packages=packages)
        assert run.code == 1
        assert f"{free} GB of free space, {needed - models - others} GB are needed" in run.output
        assert not (root / "app").exists()
    run = install(*options, free_gb=0, models_gb=needed, packages=packages)
    assert run.code == 0, run.output


@pytest.mark.parametrize(
    ("first", "again", "models_gb", "without_venv", "needed"),
    [
        ((), (), 16, True, 14),
        (("--small",), (), 0, False, 16),
        ((), ("--small",), 0, False, 8),
        ((), (), 16, False, 0),
    ],
    ids=["python is gone", "larger files", "smaller files", "everything is there"],
)
def test_space_for_what_is_missing(install, root, first, again, models_gb, without_venv, needed):
    assert install(*first).code == 0
    if without_venv:
        shutil.rmtree(root / "venv")
    if needed:
        run = install(*again, free_gb=needed - 1, models_gb=models_gb)
        assert run.code == 1
        assert f"{needed - 1} GB of free space, {needed} GB are needed" in run.output
    run = install(*again, free_gb=needed, models_gb=models_gb)
    assert run.code == 0, run.output


@pytest.mark.parametrize(
    ("first", "packages", "again", "others"),
    [((), PACKAGES, ("--nvidia",), NVIDIA_PACKAGES), (("--nvidia",), NVIDIA_PACKAGES, (), PACKAGES)],
    ids=["amd", "nvidia"],
)
def test_pytorch_for_another_card(install, root, first, packages, again, others):
    """Whoever has forgotten the option the first time must not be told that all is well."""
    install(*first, packages=packages)
    run = install(*again, packages=packages)
    assert run.code == 1
    version = re.search(r"^torch==.*$", packages, re.MULTILINE)[0]
    assert f"{root} has the PyTorch for another card, {version}. Delete {root}/venv and start" in run.output
    assert "done" not in run.output
    assert [call for call in run.calls if not call.startswith("df")] == [], "nothing was begun"
    assert_complete(root, packages=packages)
    shutil.rmtree(root / "venv")
    run = install(*again, packages=others)
    assert run.code == 0, run.output
    assert_complete(root, packages=others)


def test_list_without_pytorch(install, root):
    """Somebody has changed the installation by hand."""
    install()
    (root / "installed.txt").write_text("aiohttp==3.14.5\n")
    run = install()
    assert run.code == 1
    assert f"{root} has the PyTorch for another card, or none at all. Delete {root}/venv" in run.output


def test_relative_directory(install, tmp_path):
    run = install(directory="some/where")
    assert run.code == 0, run.output
    assert_complete(tmp_path / "some/where")
    assert [call for call in run.calls if " some/where" in call] == []
