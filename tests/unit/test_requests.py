"""Capabilities and parameters."""

import pytest

from local_ai_orchestrator.capabilities import (
    PARAMS,
    Capability,
    parse_capability,
    parse_params,
)
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError


def refused(function, *args):
    with pytest.raises(OrchestratorError) as error:
        function(*args)
    assert error.value.code is ErrorCode.INVALID_REQUEST
    return error.value


def test_every_capability_has_parameters():
    assert set(PARAMS) == set(Capability)
    error = refused(parse_capability, "video.generate")
    assert "image.generate" in error.details["known"]


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"prompt": ""},
        {"prompt": "   "},
        {"prompt": "x" * 4001},
        {"prompt": "x", "width": 100},
        {"prompt": "x", "width": 1000},
        {"prompt": "x", "height": 4096},
        {"prompt": "x", "seed": -1},
        {"prompt": "x", "command": "rm -rf /"},
        {"prompt": "x", "workflow": "../../etc/passwd"},
        "prompt",
        None,
    ],
)
def test_bad_image_parameters(raw):
    error = refused(parse_params, Capability.IMAGE_GENERATE, raw)
    assert "schema" in error.details, "the caller learns what would be right"


def test_numbers_may_arrive_as_text():
    """The command line has nothing else, and small models do it, too."""
    params = parse_params(Capability.IMAGE_GENERATE, {"prompt": "x", "width": "512", "seed": "9"})
    assert (params.width, params.seed) == (512, 9)


def test_hungarian_is_the_default_language():
    assert parse_params(Capability.SPEECH_SYNTHESIZE, {"text": "Szia"}).language == "hu"
