"""Progress speakers and the operator can see (docs/decisions/0026, step 2)."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from flywheel import cli, layout
from flywheel.cycle.config import CycleConfig, plan
from flywheel.cycle.run import CycleState
from flywheel.raters import picks
from flywheel.raters.report import LanguageReport, Version
from flywheel.raters.store import PICK, Item, RaterStore
from flywheel.raters.web import admin_app, rater_app
from flywheel.registry.store import Registry
from flywheel.schema import (
    Candidate,
    Consent,
    EventContext,
    FeedbackEvent,
    ModelRecord,
    PreferenceSignal,
    TranslationInput,
)
from flywheel.storage import write_jsonl
from tests.test_raters import FakeApp

CYCLE = Path(__file__).parent.parent / "configs" / "cycle.toml"
ONE_ROW = [Item(row="p0", source="S.", translation="A.", alternative="B.")]


@pytest.fixture
def store(tmp_path):
    found = RaterStore(tmp_path / "raters.sqlite")
    yield found
    found.close()


def speaker(store: RaterStore) -> tuple[str, str]:
    rater_id, token = store.invite("ceb")
    store.accept_terms(rater_id)
    return rater_id, token


def a_report(**changes) -> LanguageReport:
    fields = {
        "language": "ceb",
        "at": datetime(2027, 1, 20, 6, 5, tzinfo=UTC),
        "stage": "idle",
        "counted": 137,
        "needed": 200,
        "spent_month_usd": 1.25,
        "cap_usd": 25.0,
        "shared_left_usd": 23.75,
        "versions": [
            Version(
                number=1,
                model="qwen-secret-1",
                live_from=datetime(2026, 12, 25, tzinfo=UTC),
                live_until=datetime(2027, 1, 15, tzinfo=UTC),
            ),
            Version(
                number=2,
                model="qwen-secret-2",
                live_from=datetime(2027, 1, 15, tzinfo=UTC),
                rows={"ceb-rater-1": 312, "ceb-rater-2": 5},
            ),
        ],
        "waiting": {"ceb-rater-1": 40},
    }
    return LanguageReport(**{**fields, **changes})


# --- the store ---


def test_activity_counts_scores_and_picks_today_and_in_all(store):
    rater_id, token = speaker(store)
    rater = store.rater(token)
    assert store.activity()[rater_id].total == 0 and store.activity()[rater_id].last is None
    store.publish("audit-v2", "ceb", "audit", [Item(row="r0", source="S.", translation="T.")])
    store.submit(rater, "audit-v2", "r0", 4, 4)
    items = [Item(row=f"p{n}", source="S.", translation="A.", alternative="B.") for n in range(2)]
    store.publish("picks-ceb-1", "ceb", PICK, items)
    store.submit_pick(rater, "picks-ceb-1", "p0", "a")
    found = store.activity()[rater_id]
    assert (found.today, found.total) == (2, 2) and found.last is not None
    tomorrow = datetime.now(UTC) + timedelta(days=1)
    assert store.activity(tomorrow)[rater_id].today == 0


def test_the_newest_report_is_kept_for_each_language(store):
    assert store.report("ceb") is None
    store.save_report(a_report(counted=10))
    store.save_report(a_report(counted=11))
    found = store.report("ceb")
    assert found is not None and found.counted == 11 and found.live().number == 2
    assert [r.language for r in store.reports()] == ["ceb"]


# --- the pages ---


def test_a_speaker_sees_their_progress_on_every_row(store):
    _rater_id, token = speaker(store)
    items = [Item(row=f"p{n}", source="S.", translation="A.", alternative="B.") for n in range(3)]
    store.publish("picks-ceb-1", "ceb", PICK, items)
    web = TestClient(rater_app(store, lambda code: "Cebuano"))
    web.post(f"/r/{token}/pick/picks-ceb-1/p0", data={"choice": "a"})
    page = web.get(f"/r/{token}").text
    assert "2 of 3 in this set · 1 today · 1 in all" in page
    assert f"href='/r/{token}/work'" in page


def test_your_work_shows_only_this_speakers_numbers_and_no_model(store):
    _rater_id, token = speaker(store)
    web = TestClient(rater_app(store, lambda code: "Cebuano"))
    before = web.get(f"/r/{token}/work").text
    assert "fills in after the next daily update" in before and "You are ceb-rater-1" in before

    store.save_report(a_report())
    page = web.get(f"/r/{token}/work").text
    assert "Version 2 of AI Translate Cebuano, live since 15 January 2027" in page
    assert "learned from 312 of your picks and translations" in page
    assert "40 more of them are ready for the next version" in page
    assert "when 200 new picks and votes are in. So far: 137" in page
    assert "qwen-secret" not in page  # no model ids
    assert "ceb-rater-2" not in page and ">5<" not in page  # nobody else's numbers
    assert "Version 1" not in page  # this speaker's work isn't in it

    store.save_report(a_report(stage="training"))
    assert "being trained and tested now" in web.get(f"/r/{token}/work").text


def test_your_work_needs_the_terms_and_a_known_link(store):
    _rater_id, token = store.invite("ceb")
    web = TestClient(rater_app(store, lambda code: "Cebuano"))
    assert "Before you start" in web.get(f"/r/{token}/work").text
    assert web.get("/r/nope/work").status_code == 404


def test_the_operators_page_shows_each_language(store):
    store.save_report(a_report())
    page = TestClient(admin_app(store)).get("/").text
    assert "137 of 200" in page and "2: qwen-secret-2" in page and "$1.25 of $25.00" in page


# --- the cycle's report ---


def pick_event(round_name: str, row: str, rater: str) -> FeedbackEvent:
    return FeedbackEvent(
        id=f"{round_name}:{row}:{rater}",
        source=picks.SOURCE,
        origin="human",
        created_at=datetime(2027, 1, 2, tzinfo=UTC),
        input=TranslationInput(text=f"Sentence {row}.", src_lang="en", tgt_lang="ceb"),
        candidates=[
            Candidate(label="A", model_id="flywheel/v1", output="A."),
            Candidate(label="B", model_id="google/gemma-4-31b-it", output="B."),
        ],
        signal=PreferenceSignal(chosen=["flywheel/v1"]),
        context=EventContext(blind=True, model_set=round_name, rater_id=rater),
        consent=Consent(training=True, publish=False),
    )


def snapshot(data: Path, digest: str, event_ids: list[str]) -> None:
    path = data / "datasets" / f"sft-{digest[:12]}" / "examples.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"event_id": e}) + "\n" for e in event_ids))


def model(registry: Registry, name: str, digest: str) -> None:
    registry.register(
        ModelRecord(
            id=name,
            language="ceb",
            base_model="Qwen/Qwen3.5-9B",
            method="sft",
            dataset_hash=digest,
            run_config=f"{name}.toml",
            run_config_hash="1" * 64,
            provider="together",
            cost_usd=4.0,
            status="candidate",
            created_at=datetime(2027, 1, 1, tzinfo=UTC),
        )
    )


@pytest.fixture
def history(tmp_path, store, monkeypatch, no_real_deploys):
    """Two versions live one after the other, and a newer snapshot not trained yet."""
    data = tmp_path / "data"
    one = [pick_event("picks-ceb-1", f"p{n}", "ceb-rater-1") for n in range(3)]
    two = [pick_event("picks-ceb-2", f"p{n}", "ceb-rater-2") for n in range(2)]
    write_jsonl(layout.events_dir(data, "ceb") / "picks-ceb-1.jsonl", one)
    write_jsonl(layout.events_dir(data, "ceb") / "picks-ceb-2.jsonl", two)
    teacher = ["teacher-wikinews:1", "teacher-wikinews:2"]
    snapshot(data, "a" * 64, teacher)
    # A DPO snapshot lists one pick several times: it counts once.
    snapshot(data, "b" * 64, [*teacher, one[0].id, one[0].id, one[1].id])
    snapshot(data, "c" * 64, [*teacher, *(e.id for e in one), *(e.id for e in two)])
    registry = Registry(data / "registry" / "registry.sqlite")
    model(registry, "v1", "a" * 64)
    registry.transition("v1", "challenger", "passed the gate", {})
    model(registry, "v2", "b" * 64)
    registry.transition("v2", "challenger", "passed the gate", {})
    registry.close()
    state = CycleState(counted=8, counted_in="c" * 64)
    state.save(layout.state_path(data, "ceb"))
    app = FakeApp(store)
    monkeypatch.setattr(cli, "_rater_app", lambda: app)
    return data, app, plan(CycleConfig.from_toml(CYCLE), "ceb")


def test_the_report_counts_each_speakers_rows_in_each_version(history):
    data, _, cebuano = history
    report = cli._progress_report(cebuano, data)
    assert [(v.number, v.model, v.live_until is None) for v in report.versions] == [
        (1, "v1", False),
        (2, "v2", True),
    ]
    assert report.versions[0].rows == {}
    assert report.versions[1].rows == {"ceb-rater-1": 2}
    assert report.waiting == {"ceb-rater-1": 1, "ceb-rater-2": 2}
    assert (report.counted, report.needed, report.stage) == (8, 200, "idle")
    assert report.live() is not None and report.live().model == "v2"


def test_the_report_reaches_the_app_and_notes_a_speaker_who_is_away(history, store):
    data, _app, cebuano = history
    _rater_id, token = speaker(store)
    store.publish(
        "picks-ceb-3",
        "ceb",
        PICK,
        ONE_ROW,
    )
    cli._report_progress(cebuano, data)
    assert store.report("ceb") is not None
    log = CycleState.load(layout.state_path(data, "ceb")).log
    assert log[-1].endswith("ceb-rater-1 has 1 rows waiting and hasn't answered yet")

    store.submit_pick(store.rater(token), "picks-ceb-3", "p0", "a")
    store.publish(
        "picks-ceb-4",
        "ceb",
        PICK,
        ONE_ROW,
    )
    cli._report_progress(cebuano, data)  # answered today: not away
    assert len(CycleState.load(layout.state_path(data, "ceb")).log) == 1
    week = datetime.now(UTC) + timedelta(days=8)
    cli._report_progress(cebuano, data, now=week)
    assert "hasn't answered since" in CycleState.load(layout.state_path(data, "ceb")).log[-1]


def test_a_report_that_fails_never_stops_the_pass(history, monkeypatch):
    data, app, cebuano = history

    def refuse(body):
        raise ConnectionError("the app is down")

    monkeypatch.setattr(app, "report", refuse)
    cli._report_progress(cebuano, data)
    log = CycleState.load(layout.state_path(data, "ceb")).log
    assert log[-1].endswith("couldn't send progress to the rater app: the app is down")


def test_raters_status_shows_activity_and_each_language(history, store, monkeypatch):
    data, app, cebuano = history
    _rater_id, token = speaker(store)
    store.publish(
        "picks-ceb-3",
        "ceb",
        PICK,
        ONE_ROW,
    )
    store.submit_pick(store.rater(token), "picks-ceb-3", "p0", "a")
    store.save_report(cli._progress_report(cebuano, data))
    monkeypatch.setattr(cli, "_deployed_raters", lambda: app)
    shown = CliRunner().invoke(cli.app, ["raters", "status"]).output
    assert "ceb-rater-1 (ceb): active; 1 today, 1 in all, last " in shown
    assert "ceb: idle, 8 of 200 toward the next run" in shown and "version 2 (v2)" in shown
    assert "version 2 learned from: ceb-rater-1 2" in shown
    assert "waiting for the next version: ceb-rater-1 1, ceb-rater-2 2" in shown


def test_pick_events_carry_the_speakers_id():
    key = {
        "p0": {"segment_id": "s0", "source": "S.", "a": "x", "a_text": "A.", "b": "y",
               "b_text": "B.", "check": None}
    }  # fmt: skip
    found = picks.to_events(
        [
            {
                "row": "p0",
                "rater_id": "ceb-rater-1",
                "choice": "a",
                "at": "2027-01-02T00:00:00+00:00",
            }
        ],
        key,
        "picks-ceb-1",
        "en",
        "ceb",
    )
    assert [e.context.rater_id for e in found.events] == ["ceb-rater-1"]
    assert json.loads(found.events[0].model_dump_json())["context"]["rater_id"] == "ceb-rater-1"
