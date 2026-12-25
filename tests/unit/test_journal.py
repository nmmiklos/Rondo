import json
import os

import pytest

from local_ai_orchestrator.journal import (
    ALLOWED,
    FREE_VRAM,
    KEPT,
    LOADED,
    NOT_LOADED,
    UNLOADED,
    IllegalTransition,
    Journal,
)
from local_ai_orchestrator.journal import TransitionState as S


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path)


def test_survives_the_process_that_wrote_it(tmp_path, journal):
    t = journal.begin("job-1", backend="image")
    t.record(S.RELEASING_SERVICES, services=["glimmer"])
    t.note("service released", service="glimmer")
    t.record(S.SERVICES_RELEASED)

    again = Journal(tmp_path).load("job-1")
    assert again.state is S.SERVICES_RELEASED
    assert again.released_services == ["glimmer"]
    assert again.header["backend"] == "image"
    assert [e.note for e in again.entries if e.note] == ["service released"]
    assert not again.is_finished
    assert [u.id for u in Journal(tmp_path).unfinished()] == ["job-1"]


def test_every_step_is_on_disk_before_record_returns(tmp_path, journal, monkeypatch):
    synced = []
    monkeypatch.setattr("os.fsync", lambda fd: synced.append(fd))
    t = journal.begin("job-1")
    assert len(synced) == 2, "the file and the directory it is in"
    t.record(S.STARTING_BACKEND)
    assert len(synced) == 3
    assert json.loads((tmp_path / "job-1.jsonl").read_text().splitlines()[-1])["state"] == "starting_backend"


def test_free_vram_is_listed_as_far_as_it_was_measured(journal):
    t = journal.begin("job-1", plan={"services_to_unload": [], FREE_VRAM: 1004})
    t.record(S.STARTING_BACKEND, free_vram_mib=16004)
    t.record(S.STOPPING_BACKEND)
    t.record(S.BACKEND_STOPPED, free_vram_mib="plenty")
    listed = journal.load("job-1").to_dict(entries=False)
    assert listed["free_vram_mib"] == {"planned": 1004, "starting_backend": 16004}
    assert "free_vram_mib" not in journal.begin("job-2").to_dict()


def test_impossible_steps_are_refused(journal):
    t = journal.begin("job-1")
    with pytest.raises(IllegalTransition):
        t.record(S.EXECUTING)
    assert t.state is S.PLANNED


def test_recovery_can_take_over_from_every_unfinished_state():
    assert set(ALLOWED) == set(S)
    for state in set(S) - {S.COMPLETED}:
        assert S.RECOVERING in ALLOWED[state]
    assert S.COMPLETED in ALLOWED[S.RECOVERING]
    assert ALLOWED[S.COMPLETED] == frozenset()


def test_line_cut_off_by_a_power_failure_is_ignored(tmp_path, journal):
    t = journal.begin("job-1")
    t.record(S.RELEASING_SERVICES, services=["glimmer"])
    with t.path.open("a") as file:
        file.write('{"at": 1, "state": "services_rel')
    again = Journal(tmp_path).load("job-1")
    assert again.state is S.RELEASING_SERVICES
    assert again.released_services == ["glimmer"]


def test_cut_off_line_does_not_swallow_the_next_one(tmp_path, journal):
    t = journal.begin("job-1")
    with t.path.open("a") as file:
        file.write('{"at": 1, "sta')
    Journal(tmp_path).load("job-1").record(S.RECOVERING)
    assert Journal(tmp_path).load("job-1").state is S.RECOVERING


def test_half_written_line_does_not_swallow_the_next_one(tmp_path, journal, monkeypatch):
    t = journal.begin("job-1")
    write = os.write
    monkeypatch.setattr("os.write", lambda fd, data: write(fd, data[:10]))
    with pytest.raises(OSError, match="only part"):
        t.record(S.STARTING_BACKEND)
    monkeypatch.undo()
    assert t.state is S.PLANNED
    t.record(S.COMPLETED)
    assert Journal(tmp_path).load("job-1").is_finished


@pytest.mark.parametrize("content", [b"", b"\n", b"garbage\n", b"\x00\xff\n", b"[]\n"])
def test_file_without_a_beginning_is_skipped(tmp_path, journal, content):
    (tmp_path / "job-0.jsonl").write_bytes(content)
    journal.begin("job-1")
    assert [t.id for t in journal] == ["job-1"]


def test_only_finished_transitions_are_forgotten(journal):
    for number in range(5):
        t = journal.begin(f"job-{number}")
        if number != 0:
            t.record(S.COMPLETED)
    journal.prune(keep=2)
    assert [t.id for t in journal] == ["job-0", "job-3", "job-4"]


def test_cannot_be_led_out_of_its_directory(tmp_path, journal):
    (tmp_path / "inner").mkdir()
    inner = Journal(tmp_path / "inner")
    journal.begin("job-1")
    assert inner.load("../job-1") is None


def test_files_are_private(tmp_path, journal):
    assert journal.begin("job-1").path.stat().st_mode & 0o777 == 0o600


# -- what has to be put back --------------------------------------------------------------


@pytest.mark.parametrize(
    ("result", "released", "unanswered"),
    [
        ("no note", True, True),  # it died before it could write one
        (None, True, True),
        (UNLOADED, True, False),
        (LOADED, True, False),
        (NOT_LOADED, False, False),
        (KEPT, False, False),
    ],
)
def test_only_what_may_have_been_unloaded_is_put_back(tmp_path, journal, result, released, unanswered):
    t = journal.begin("job-1")
    t.record(S.RELEASING_SERVICES, services=["a", "b"], models={"a": "muse", "b": None})
    t.note("service released", service="b", result=UNLOADED)
    if result != "no note":
        t.note("something happened", service="a", **({"result": result} if result else {}))
    again = Journal(tmp_path).load("job-1")
    assert again.announced_services == ["a", "b"]
    assert again.released_services == (["a", "b"] if released else ["b"])
    assert again.unanswered_services == (["a"] if unanswered else [])
    assert (again.model_of("a"), again.model_of("b"), again.model_of("c")) == ("muse", None, None)


# -- damaged files ------------------------------------------------------------------------


@pytest.fixture
def interrupted(journal):
    models = {"glimmer": "muse"}
    t = journal.begin("job-1", backend="image", plan={"services_to_unload": ["glimmer"]}, models=models)
    t.record(S.RELEASING_SERVICES, services=["glimmer"], models=models)
    t.record(S.SERVICES_RELEASED)
    return t


def replace_line(transition, number, line):
    lines = transition.path.read_bytes().splitlines(keepends=True)
    lines[number - 1] = line
    transition.path.write_bytes(b"".join(lines))


@pytest.mark.parametrize(
    "line",
    [
        b"{damaged\n",
        b"\x00\x00\xff\n",
        b"[]\n",
        b'{"at": 1, "state": "no such state"}\n',
        b'{"at": 1, "state": "releasing_services"}\n',
        b'{"at": 1, "state": "releasing_services", "data": []}\n',
        b'{"at": 1, "state": "releasing_services", "data": {"services": null}}\n',
        b'{"at": 1, "state": "releasing_services", "data": {"services": [1]}}\n',
        b'{"at": 1, "note": "service released", "data": {"result": "kept"}}\n',
        b'{"at": 1%s, "state": "releasing_services", "data": {"services": []}}\n' % (b"0" * 320),
        b"[" * 100_000 + b"\n",
    ],
    ids=range(11),
)
def test_llm_is_not_forgotten_when_its_line_is_damaged(journal, interrupted, line):
    replace_line(interrupted, 2, line)
    (again,) = journal.unfinished()
    assert again.state is S.SERVICES_RELEASED
    assert again.released_services == ["glimmer"]
    assert again.model_of("glimmer") == "muse"
    assert "line 2" in again.damage
    assert again.to_dict()["damage"] == again.damage
    assert again.backend_was_started, "nobody knows, so look for leftovers"


@pytest.mark.parametrize("first", [b"", b"?\n", b'{"at": 1, "state": "planned", "data": {"plan": 1}}\n'])
def test_llm_is_not_forgotten_when_the_beginning_is_missing(journal, interrupted, first):
    replace_line(interrupted, 1, first)
    (again,) = journal.unfinished()
    assert again.damage
    assert again.header == {}
    assert again.released_services == ["glimmer"]
    assert again.model_of("glimmer") == "muse"
    assert not again.lost_track

    replace_line(interrupted, 2 if first else 1, b"?\n")
    (again,) = journal.unfinished()
    assert again.released_services == []
    assert again.lost_track


def test_llm_is_not_forgotten_when_only_its_line_is_left(tmp_path, journal):
    """The number of lines alone does not tell whether anything had been done."""
    t = journal.begin("job-1", plan={"services_to_unload": ["glimmer"]})
    assert journal.unfinished()[0].damage == ""
    t.record(S.RELEASING_SERVICES, services=["glimmer"])
    replace_line(t, 1, b"")
    (again,) = journal.unfinished()
    assert again.damage == "its first line is missing"
    assert again.released_services == ["glimmer"]

    t.path.write_bytes(b'{"at": 1, "sta')  # and this is how far ``begin`` can get
    assert journal.unfinished() == []


def test_llm_is_not_forgotten_when_its_line_is_gone(journal, interrupted):
    """Every line that is left can be read. Only their order tells that there was another."""
    replace_line(interrupted, 2, b"")
    (again,) = journal.unfinished()
    assert again.damage == "a step is missing before line 2"
    assert again.released_services == ["glimmer"]


def test_llm_is_not_forgotten_when_its_line_is_gone_and_no_other_step_follows(journal):
    """It died right after the unload."""
    t = journal.begin("job-1", plan={"services_to_unload": ["glimmer"]})
    t.record(S.RELEASING_SERVICES, services=["glimmer"])
    t.note("service released", service="glimmer", result=UNLOADED)
    replace_line(t, 2, b"")
    (again,) = journal.unfinished()
    assert again.damage == "a step is missing before line 2"
    assert again.released_services == ["glimmer"]


def test_llm_that_was_only_asked_is_not_forgotten_either(journal):
    """It said that it was not loaded, and may have been loading. Files of older releases do not
    know about this."""
    for name, more in (("job-1", {"services_to_ask": ["llm"]}), ("job-2", {})):
        t = journal.begin(name, plan={"services_to_unload": [], **more})
        t.record(S.RELEASING_SERVICES, services=["llm"])
        t.record(S.SERVICES_RELEASED)
        replace_line(t, 2, b"{damaged\n")
    asked, older = journal
    assert (asked.damage != "", asked.released_services) == (True, ["llm"])
    assert (older.damage != "", older.released_services) == (True, [])


@pytest.mark.parametrize("key", ["services_to_unload", "services_to_ask"])
@pytest.mark.parametrize("names", ["llm", [7], None])
def test_plan_that_names_no_services_is_damage(journal, key, names):
    t = journal.begin("job-1", plan={"services_to_unload": [], "services_to_ask": [], key: names})
    t.record(S.STARTING_BACKEND, backend="image")
    (again,) = journal
    assert (again.damage != "", again.lost_track) == (True, True)


def test_unload_without_an_answer_is_not_forgotten_when_only_a_note_names_it(journal):
    t = journal.begin("job-1")
    t.record(S.RELEASING_SERVICES, services=["glimmer"])
    t.note("no answer to the unload, so it may still happen", service="glimmer")
    for number in (1, 2):
        replace_line(t, number, b"?\n")
    (again,) = journal.unfinished()
    assert again.unanswered_services == ["glimmer"]
    assert not again.lost_track


def test_llm_is_not_forgotten_when_only_a_note_names_it(journal, interrupted):
    interrupted.note("service released", service="glimmer", result=UNLOADED)
    interrupted.record(S.STARTING_BACKEND, backend="image")
    for number in (1, 2):
        replace_line(interrupted, number, b"?\n")
    (again,) = journal.unfinished()
    assert again.released_services == ["glimmer"]
    assert not again.lost_track
    assert again.backend == "image"


def test_file_that_cannot_be_read_is_reported_and_can_be_put_away(tmp_path, journal, interrupted):
    interrupted.path.chmod(0)
    (again,) = journal.unfinished()
    assert "cannot be read" in again.damage
    assert again.lost_track
    journal.set_aside(again)
    assert list(journal) == []
    assert (tmp_path / "job-1.damaged").exists()


def test_what_cannot_be_written_down_still_counts(journal, monkeypatch):
    def no_space(_):
        raise OSError(28, "No space left on device")

    t = journal.begin("job-1")
    t.record(S.RELEASING_SERVICES, services=["a", "b"])
    monkeypatch.setattr("os.fsync", no_space)
    t.note("service released", service="a", result=UNLOADED)
    t.note("service not unloaded", service="b", result=KEPT)
    assert (t.released_services, t.unanswered_services) == (["a"], [])


def test_clean_up_goes_on_whatever_the_journal_thinks_of_it(tmp_path, journal):
    t = journal.begin("job-1")
    t.record(S.STARTING_BACKEND)
    t.record_if_possible(S.RESTORING_SERVICES)
    assert Journal(tmp_path).load("job-1").state is S.RESTORING_SERVICES
    t.record_if_possible(S.COMPLETED)
    t.record_if_possible(S.RESTORING_SERVICES)
    assert Journal(tmp_path).load("job-1").is_finished, "what is finished stays finished"


def test_what_was_written_down_does_not_change_any_more(journal):
    t = journal.begin("job-1")
    names = ["glimmer"]
    t.record(S.RELEASING_SERVICES, services=names)
    names.clear()
    assert t.released_services == ["glimmer"]


def test_words_of_other_programs_need_not_be_utf8(tmp_path, journal):
    t = journal.begin("job-1")
    t.note("service not restored", service="glimmer", error="caf\udce9.png is missing")
    assert Journal(tmp_path).load("job-1").entries[-1].data["error"] == "caf?.png is missing"


HERE, ELSEWHERE = "11111111-2222-3333-4444-555555555555", "99999999-2222-3333-4444-555555555555"


@pytest.mark.parametrize(
    ("before", "now", "another"),
    [
        (HERE, HERE, False),
        (ELSEWHERE, HERE, True),
        (ELSEWHERE, None, False),
        (None, HERE, False),
        ("", HERE, False),
        ("unknown", HERE, False),
        (7, HERE, False),
    ],
)
def test_reboot_has_to_be_certain(journal, monkeypatch, before, now, another):
    """The LLM is not loaded after one, so it must not be concluded from damaged data."""
    monkeypatch.setattr("local_ai_orchestrator.journal.boot_id", lambda: now)
    assert journal.begin("job-1", boot_id=before).is_from_another_boot == another


@pytest.mark.parametrize(("llm", "answer"), [("restored", "restored"), (["restored"], None), (None, None)])
def test_end_tells_what_became_of_the_llm(tmp_path, journal, llm, answer):
    t = journal.begin("job-1")
    assert t.llm is None
    t.record(S.COMPLETED, outcome="succeeded", llm=llm)
    assert Journal(tmp_path).load("job-1").llm == answer
