import io
import json
import logging

import pytest

from local_ai_orchestrator import logs


@pytest.fixture
def output():
    root = logging.getLogger("local_ai_orchestrator")
    before = (root.handlers[:], root.level, root.propagate)
    stream = io.StringIO()
    logs.configure("info", stream)
    yield lambda: [json.loads(line) for line in stream.getvalue().splitlines()]
    root.handlers[:], root.level, root.propagate = before


def test_one_json_object_per_event(output):
    log = logs.Log("local_ai_orchestrator.x")
    log.debug("invisible")
    log.info("job.finished", job_id="job-1", seconds=1.5, path=__file__)
    (line,) = output()
    assert (line["event"], line["level"], line["logger"]) == ("job.finished", "info", "x")
    assert (line["job_id"], line["seconds"]) == ("job-1", 1.5)


def test_line_is_not_lost_because_of_one_character():
    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")  # as strict as an ordinary file
    record = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", None, None)
    record.fields = {"error": "cannot read caf\udce9.png"}
    stream.write(logs.JsonFormatter().format(record))
    stream.seek(0)
    assert json.load(stream)["error"] == "cannot read caf?.png"


def test_private_texts_and_secrets_never_appear(output):
    logs.register_secret("s3cr3t-key")
    log = logs.Log("local_ai_orchestrator.x")
    log.info("e", prompt="my diary", nested={"text": "my diary", "list": ["Bearer s3cr3t-key"]})
    try:
        raise RuntimeError("request with s3cr3t-key failed")
    except RuntimeError:
        log.exception("failed")
    everything = json.dumps(output())
    assert "diary" not in everything
    assert "s3cr3t" not in everything
    assert "traceback" in everything
