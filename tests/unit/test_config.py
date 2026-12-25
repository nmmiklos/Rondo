from pathlib import Path

import pytest

from local_ai_orchestrator import config
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.orchestrator import paths_for

STRATA = {"name": "glimmer", "kind": "strata", "base_url": "http://127.0.0.1:8082", "model": "m"}
MOCK = {"name": "mock-llm", "kind": "mock"}


def rejected(data):
    with pytest.raises(OrchestratorError) as error:
        config.parse(data)
    assert error.value.code is ErrorCode.INVALID_CONFIG
    return error.value.message


def test_without_a_file_everything_is_simulated():
    c = config.load()
    assert c.dry_run
    assert c.gpu.probe == "mock"
    assert {s.kind for s in c.services} == {"mock"}
    assert {b.kind for b in c.backends} >= {"mock-image", "mock-speech"}


@pytest.mark.parametrize(
    ("mode", "probe", "simulated"),
    [
        ("dry-run", "mock", True),
        ("dry-run", "amd", True),
        ("live", "mock", True),
        ("live", "amd", False),
        ("live", "nvidia", False),
        ("live", "torch", False),
    ],
)
def test_simulation_never_shares_directories_with_the_real_thing(tmp_path, mode, probe, simulated):
    """Its LLM is always there, so it would tick off what is still to be done for the real one."""
    directories = {name: str(tmp_path / name) for name in ("state_dir", "runtime_dir", "artifact_dir")}
    c = config.parse({"mode": mode, "gpu": {"probe": probe}, "services": [], "paths": directories})
    assert c.simulated is simulated
    p = paths_for(c)
    own = [p.state_dir.parent, p.runtime_dir.parent, p.artifact_dir.parent]
    assert own == ([Path(d) for d in directories.values()] if simulated else [tmp_path] * 3)


def test_file_that_was_asked_for_has_to_exist(tmp_path):
    with pytest.raises(OrchestratorError, match="does not exist"):
        config.load(tmp_path / "missing.toml")


def test_reads_the_default_file(tmp_path):
    file = config.paths.default_config_file()
    file.parent.mkdir(parents=True)
    file.write_text('[limits]\nmax_queued_jobs = 3\n[[backends]]\nname = "x"\nkind = "mock-image"\n')
    c = config.load()
    assert c.limits.max_queued_jobs == 3
    assert [b.name for b in c.backends] == ["x"]


def test_broken_toml_names_the_file(tmp_path):
    file = tmp_path / "c.toml"
    file.write_text("mode = ")
    with pytest.raises(OrchestratorError, match=r"c\.toml"):
        config.load(file)


def test_real_services_are_read_only_unless_allowed():
    c = config.parse({"mode": "live", "gpu": {"probe": "amd"}, "services": [STRATA]})
    assert not c.services[0].allow_control


@pytest.mark.parametrize(
    ("mode", "probe", "services"),
    [
        ("live", "amd", []),
        ("live", "nvidia", []),
        ("live", "torch", []),
        ("live", "mock", ["mock-llm"]),
        ("dry-run", "nvidia", ["mock-llm"]),
    ],
)
def test_no_llm_is_made_up_for_a_real_card(mode, probe, services):
    c = config.parse({"mode": mode, "gpu": {"probe": probe}})
    assert [s.name for s in c.services] == services


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"mode": "production"}, "mode"),
        ({"limtis": {}}, "limtis"),
        ({"timeouts": {"job_s": 0}}, r"timeouts.job_s"),
        ({"retries": {"llm_load_attempts": 0}}, "llm_load_attempts"),
        ({"gpu": {"pci_address": "3:0"}}, "pci_address"),
        ({"paths": {"state_dir": "relative"}}, "absolute"),
        ({"backends": [{"name": "a b", "kind": "mock-image"}]}, "name"),
        ({"backends": [{"name": "a", "kind": "mock-image"}] * 2}, "unique"),
        ({"services": [STRATA] * 2}, "unique"),
        ({"services": [{"name": "x", "kind": "strata"}]}, "needs base_url and model"),
        ({"services": [{**STRATA, "api_key": "secret-value"}]}, "api_key"),
        ({"mode": "live", "services": [STRATA]}, "cannot be combined"),
        ({"mode": "live", "gpu": {"probe": "amd"}, "services": [MOCK]}, "cannot be combined"),
        ({"mode": "live", "gpu": {"probe": "nvidia"}, "services": [MOCK]}, "cannot be combined"),
        ({"mode": "live", "gpu": "nvidia"}, "gpu: "),
        ({"gpu": {"probe": "torch", "pci_address": "0000:03:00.0"}}, "pci_address is not used with"),
        ({"gpu": {"probe": "amd", "python": "/usr/bin/python3"}}, "python is only used with"),
        ({"gpu": {"probe": "torch", "python": "venv/bin/python"}}, "gpu.python: Value error, must be"),
    ],
)
def test_mistakes_are_explained(data, message):
    assert message in rejected(data)


@pytest.mark.parametrize(
    ("written", "meant"),
    [
        ("0000:0a:00.0", "0000:0a:00.0"),
        ("00000000:0A:00.0", "0000:0a:00.0"),  # by nvidia-smi
        ("00010001:01:00.0", "10001:01:00.0"),
        ("10001:01:00.0", "10001:01:00.0"),
        ("0a00:01:00.0", "0a00:01:00.0"),
        (None, None),
    ],
)
def test_address_of_a_card(written, meant):
    assert config.parse({"gpu": {"pci_address": written}}).gpu.pci_address == meant


def test_nothing_but_the_mistake_is_explained():
    message = rejected({"mode": "live", "gpu": {"probe": "intel"}})
    assert message == "configuration: gpu.probe: Input should be 'mock', 'amd', 'nvidia' or 'torch'"


@pytest.mark.parametrize(
    "url",
    [
        "http://192.168.1.5:8082",
        "http://example.com:8082",
        "https://127.0.0.1:8082",
        "http://127.0.0.1",
        "http://user:pw@127.0.0.1:8082",
        "http://127.0.0.1:8082/v1",
        "http://127.0.0.1:99999",
        "http://127.0.0.1.example.com:80",
        "file:///etc/passwd",
    ],
)
def test_services_have_to_be_on_this_machine(url):
    assert "base_url" in rejected({"services": [{**STRATA, "base_url": url}]})


@pytest.mark.parametrize("url", ["http://127.0.0.1:8082/", "http://localhost:8082", "http://[::1]:8082"])
def test_every_way_to_write_loopback(url):
    assert config.parse({"services": [{**STRATA, "base_url": url}]})


def test_rejected_values_are_not_repeated():
    """They could be secrets that were put into the wrong place."""
    assert "secret-value" not in rejected({"services": [{**STRATA, "api_key": "secret-value"}]})
