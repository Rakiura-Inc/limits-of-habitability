"""The hand-in cell: the notebook itself, the answers table and the plots go on the step.

The Rakiura helper is a stand-in here; rakiura.hand_in() is tested in rakiura-py.
"""

import inspect
import json
import sys
import types
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import habtrain as ht

PART = "planet-weighed"


@pytest.fixture
def helper(monkeypatch):
    """A stand-in for the Rakiura helper (0.4.0, with hand_in) that records every call it gets."""
    calls = []
    module = types.ModuleType("rakiura")
    module._session = types.SimpleNamespace(quiet=False, run_id="run-1")
    module.started = True
    module.handed_in = True

    def record(name):
        def call(*args, **kwargs):
            calls.append((name, args, kwargs))
            return True

        return call

    def start(**kwargs):
        calls.append(("start", (), kwargs))
        return module.started

    def hand_in(**kwargs):
        calls.append(("hand_in", (), kwargs))
        return module.handed_in

    def stage(body):
        calls.append(("stage", (body,), {"quiet": module._session.quiet}))
        return True

    module.start = start
    module.done = record("done")
    module.stage_text = record("stage_text")
    module.submit = record("submit")
    module.hand_in = hand_in
    module._artifacts = types.SimpleNamespace(stage=stage)
    module.me = lambda show: {"member": {"name": "Ada"}}
    module._colab_secret = lambda: None
    module._credentials_path = lambda: "/nowhere/credentials"
    module.calls = calls
    monkeypatch.setitem(sys.modules, "rakiura", module)
    monkeypatch.setenv("HABTRAIN_STEPS", "/nowhere.json")  # no step ids: files go on the part's step
    return module


@pytest.fixture
def answered():
    """One answer and one kept plot for PART, and one question left blank."""
    ht.record.save("k", 9.5, "the wobble")
    fig, ax = plt.subplots()
    ax.plot([1, 2])
    ht.record.keep_figure(PART, "orbit", fig)
    return fig


def names(helper) -> list[str]:
    return [name for name, _, _ in helper.calls]


def backup_folder() -> Path:
    return Path(ht.portal.state.handin_dir) / PART


def test_connected_hands_in_the_notebook_answers_and_plots(helper, answered, monkeypatch, capsys):
    monkeypatch.setenv("RAKIURA_LIVE", "1")
    ht.portal.connect("notebooks/01_find_your_test_planet.ipynb")
    capsys.readouterr()
    ht.record.handin(PART, ["k", "mass"], numbers={"k": 9.5})
    assert names(helper) == ["start", "done", "stage", "stage", "hand_in"]
    done = helper.calls[1]
    assert done[1] == (PART,)
    assert done[2]["figures"] == [answered]
    staged = [call[1][0] for call in helper.calls if call[0] == "stage"]
    assert [body["title"] for body in staged] == [f"{PART} results.md", f"{PART} results.json"]
    assert all(body["checkpoint"] == PART and body["runId"] == "run-1" for body in staged)
    assert staged[0]["mimeType"] == "text/plain"
    assert staged[0]["fileText"].startswith("| Question | Your answer |")
    assert json.loads(staged[1]["fileText"])["missing"] == ["mass"]
    assert all(call[2]["quiet"] for call in helper.calls if call[0] == "stage")
    assert helper._session.quiet is False  # the helper speaks again for the hand-in
    assert helper.calls[-1] == ("hand_in", (), {"part": PART})
    printed = capsys.readouterr().out
    assert ht.record.HANDED_IN in printed
    assert "1 question(s) still unanswered" in printed
    assert "Saved in the folder" not in printed
    assert not backup_folder().exists()  # live, nothing is written beside the notebook


def test_not_connected_the_hand_in_cell_signs_in_first(helper, answered, monkeypatch, capsys):
    monkeypatch.delenv("RAKIURA_LIVE")
    assert ht.portal.connect("notebooks/01_find_your_test_planet.ipynb") == "offline"  # no key: no click asked
    assert helper.calls == []
    ht.record.handin("no-plots", ["k"])
    assert helper.calls[0] == (
        "start",
        (),
        {"notebook": "notebooks/01_find_your_test_planet.ipynb", "repo": ht.portal.DEFAULT_REPO, "quiet": False},
    )
    assert names(helper)[1:] == ["done", "stage", "stage", "hand_in"]
    assert ht.record.HANDED_IN_NO_PLOTS in capsys.readouterr().out  # this part kept no plots


def test_a_sign_in_that_does_not_happen_hands_in_nothing(helper, answered, monkeypatch, capsys):
    monkeypatch.delenv("RAKIURA_LIVE")
    monkeypatch.setattr(ht.portal, "in_colab", lambda: True)
    helper.started = False
    ht.record.handin(PART, ["k"])
    assert names(helper) == ["start"]
    printed = capsys.readouterr().out
    assert ht.record.NOT_HANDED_IN in printed
    assert "Saved in the folder" not in printed
    assert "backup" not in printed
    assert not backup_folder().exists()  # in Colab the folder would only look like something to hand in


def test_offline_outside_colab_keeps_a_backup_that_says_it_is_not_the_hand_in(answered, capsys):
    ht.record.handin(PART, ["k", "mass"])
    out = backup_folder()
    assert sorted(p.name for p in out.iterdir()) == ["orbit.png", "results.json", "results.md"]
    assert (out / "results.md").read_text().startswith("| Question | Your answer |")
    printed = capsys.readouterr().out
    assert "backup of your answers and plots" in printed
    assert "It is not the hand-in." in printed
    assert ht.record.NOT_HANDED_IN in printed
    assert "Saved in the folder" not in printed


@pytest.mark.parametrize(("colab", "says"), [(True, "File > Download"), (False, "Save the notebook")])
def test_a_hand_in_that_fails_says_what_to_do_and_never_stops_the_cell(
    helper, answered, monkeypatch, capsys, colab, says
):
    monkeypatch.setenv("RAKIURA_LIVE", "1")
    monkeypatch.setattr(ht.portal, "in_colab", lambda: colab)
    ht.portal.connect("notebooks/01_find_your_test_planet.ipynb")
    helper.handed_in = False
    assert ht.record.handin(PART, ["k"]) is None
    printed = capsys.readouterr().out
    assert "Your notebook did not reach the step." in printed
    assert says in printed
    assert ht.record.HANDED_IN not in printed


def test_a_hand_in_that_raises_never_stops_the_cell(helper, answered, monkeypatch, capsys):
    monkeypatch.setenv("RAKIURA_LIVE", "1")
    ht.portal.connect("notebooks/01_find_your_test_planet.ipynb")

    def broken(**kwargs):
        raise RuntimeError

    helper.hand_in = broken
    helper._artifacts = None  # and a helper whose staging call moved
    ht.record.handin(PART, ["k"])
    assert "Your notebook did not reach the step." in capsys.readouterr().out
    assert helper._session.quiet is False


def test_an_older_helper_without_hand_in_says_so(helper, answered, monkeypatch, capsys):
    monkeypatch.setenv("RAKIURA_LIVE", "1")
    ht.portal.connect("notebooks/01_find_your_test_planet.ipynb")
    del helper.hand_in
    ht.record.handin(PART, ["k"])
    printed = capsys.readouterr().out
    assert "too old to hand in the notebook itself" in printed
    assert "Your notebook did not reach the step." in printed


def test_a_configured_step_id_still_takes_the_files(helper, answered, monkeypatch, tmp_path):
    steps = tmp_path / "steps.json"
    steps.write_text(json.dumps({"notebooks": {"01_find_your_test_planet.ipynb": {"step": "s1"}}}))
    monkeypatch.setenv("HABTRAIN_STEPS", str(steps))
    monkeypatch.setenv("RAKIURA_LIVE", "1")
    ht.portal.connect("notebooks/01_find_your_test_planet.ipynb")
    ht.record.handin(PART, ["k"])
    assert names(helper) == ["start", "done", "stage_text", "stage_text", "hand_in"]
    assert helper.calls[2][2] == {"step": "s1", "mime": "text/plain"}


def test_the_real_helper_takes_what_the_hand_in_cell_sends(monkeypatch):
    """Against the installed helper (the helper-contract CI job): the calls habtrain makes still exist."""
    rakiura = pytest.importorskip("rakiura")
    assert "part" in inspect.signature(rakiura.hand_in).parameters
    sent = []
    monkeypatch.setattr(rakiura._artifacts, "call", lambda *args: sent.append(args) or {"created": True})
    monkeypatch.setattr(rakiura._session, "run_id", "run-1")
    monkeypatch.setattr(ht.portal.state, "helper", rakiura)
    monkeypatch.setattr(ht.portal.state, "mode", "live")
    assert ht.portal.stage_file("| Question | Your answer |", f"{PART} results.md", part=PART)
    assert sent == [
        (
            "POST",
            "/artifacts",
            {
                "runId": "run-1",
                "checkpoint": PART,
                "title": f"{PART} results.md",
                "fileText": "| Question | Your answer |",
                "mimeType": "text/plain",
            },
        )
    ]
    assert rakiura._session.quiet is False
