"""Pick rounds: a speaker picks the better of two translations, and may write their own."""

import json
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from flywheel import cli
from flywheel.curate.config import CurationConfig
from flywheel.curate.pipeline import curate
from flywheel.cycle.config import CycleConfig, plan
from flywheel.datasets.builders import build_dpo, build_sft
from flywheel.datasets.config import DatasetConfig
from flywheel.evals.rating import Pair
from flywheel.raters import picks
from flywheel.raters.store import PICK, TERMS_VERSION, Item, RaterStore
from flywheel.raters.web import admin_app, rater_app
from flywheel.schema import EvalSegment, FeedbackEvent, SourceText, TranslationRecord
from flywheel.storage import read_jsonl, write_jsonl
from tests.test_raters import FakeApp, two_live_versions

CYCLE = Path(__file__).parent.parent / "configs" / "cycle.toml"


@pytest.fixture
def store(tmp_path):
    found = RaterStore(tmp_path / "raters.sqlite")
    yield found
    found.close()


def pick_items(count: int = 2) -> list[Item]:
    rows = [
        Item(row=f"p{n}", source=f"Sentence {n}.", translation=f"A {n}.", alternative=f"B {n}.")
        for n in range(count)
    ]
    rows.append(
        Item(row="pc", source="Check.", translation="Lahi.", alternative="Sakto.", check="b")
    )
    return rows


def ready(store: RaterStore) -> tuple[str, Any]:
    rater_id, token = store.invite("ceb")
    store.accept_terms(rater_id)
    rater = store.rater(token)
    assert rater is not None
    return token, rater


# --- the store ---


def test_a_pick_round_serves_two_translations_and_keeps_the_pick_and_the_text(store):
    store.publish("picks-ceb-1", "ceb", PICK, pick_items())
    _, rater = ready(store)
    task = store.next_task(rater)
    assert task is not None and (task.translation, task.alternative) == ("A 0.", "B 0.")
    with pytest.raises(KeyError):  # a pick row takes no score
        store.submit(rater, "picks-ceb-1", "p0", 5, 5)

    store.submit_pick(rater, "picks-ceb-1", "p0", "a", "  ")
    store.submit_pick(rater, "picks-ceb-1", "p1", "neither", "Akong hubad.")
    assert not store.collect("picks-ceb-1").complete
    store.submit_pick(rater, "picks-ceb-1", "pc", "b")
    found = store.collect("picks-ceb-1")
    assert found.complete and found.scores == []
    assert [(p.row, p.choice, p.correction) for p in found.picks] == [
        ("p0", "a", None),  # an empty box is no correction
        ("p1", "neither", "Akong hubad."),
        ("pc", "b", None),
    ]
    (progress,) = store.progress()
    assert progress.by_rater == {"ceb-rater-1": 3} and progress.check_pass == {"ceb-rater-1": 1.0}

    assert store.forget("ceb-rater-1") == 3
    assert store.collect("picks-ceb-1").picks == []


def test_a_round_is_either_scored_or_picked(store):
    with pytest.raises(ValueError, match="pick round"):
        store.publish("picks-ceb-1", "ceb", PICK, [Item(row="r", source="S.", translation="T.")])
    with pytest.raises(ValueError, match="pick round"):
        store.publish("audit-v2", "ceb", "audit", pick_items())
    with pytest.raises(ValueError, match="side"):
        Item(row="r", source="S.", translation="T.", check="a")
    _, rater = ready(store)
    store.publish("audit-v2", "ceb", "audit", [Item(row="r", source="S.", translation="T.")])
    with pytest.raises(KeyError):
        store.submit_pick(rater, "audit-v2", "r", "a")


def test_a_database_from_before_pick_rounds_gains_the_column(tmp_path):
    path = tmp_path / "old.sqlite"
    db = sqlite3.connect(path)
    db.executescript(
        "CREATE TABLE items (round TEXT NOT NULL, row TEXT NOT NULL, position INTEGER NOT NULL, "
        "source TEXT NOT NULL, translation TEXT NOT NULL, check_kind TEXT, "
        "PRIMARY KEY (round, row));"
    )
    db.close()
    store = RaterStore(path)
    store.publish("picks-ceb-1", "ceb", PICK, pick_items())
    store.close()


def test_the_new_terms_say_picks_train_and_raters_accept_them_again(store):
    assert TERMS_VERSION == 2
    rater_id, token = store.invite("ceb")
    store._db.execute("UPDATE raters SET terms_version = 1 WHERE id = ?", (rater_id,))
    rater = store.rater(token)
    assert rater is not None and not rater.accepted_terms
    web = TestClient(rater_app(store, lambda code: "Cebuano"))
    page = web.get(f"/r/{token}").text
    assert "Before you start" in page
    assert "train new versions of the model" in page and "How to pick" in page
    assert "keep what they learned" in page


# --- the pages ---


def test_a_speaker_picks_and_corrects_through_the_page(store):
    store.publish("picks-ceb-1", "ceb", PICK, pick_items(1))
    token, _ = ready(store)
    web = TestClient(rater_app(store, lambda code: "Cebuano"))
    page = web.get(f"/r/{token}").text
    assert "A 0." in page and "B 0." in page and "<textarea" in page
    assert "Which is the better Cebuano?" in page

    bad = web.post(f"/r/{token}/pick/picks-ceb-1/p0", data={"choice": "c"})
    assert bad.status_code == 422
    web.post(f"/r/{token}/pick/picks-ceb-1/p0", data={"choice": "b", "correction": "B, fixed."})
    web.post(f"/r/{token}/pick/picks-ceb-1/pc", data={"choice": "a"})
    waiting = web.get(f"/r/{token}").text  # the app asked for the next round
    assert "The next set is being prepared" in waiting and "http-equiv='refresh'" in waiting
    store.set_pick_state("ceb", "ready")  # the cycle answered with nothing new
    done = web.get(f"/r/{token}").text
    assert "All done" in done and "nothing left to do" in done
    assert [(p.row, p.choice, p.correction) for p in store.collect("picks-ceb-1").picks] == [
        ("p0", "b", "B, fixed."),
        ("pc", "a", None),
    ]
    admin = TestClient(admin_app(store)).get("/").text
    assert "ceb-rater-1: 2 of 2, checks 0%" in admin


def test_a_pick_page_escapes_both_translations(store):
    hostile = Item(row="p", source="S.", translation="<b>a</b>", alternative="<script>x</script>")
    store.publish("picks-ceb-1", "ceb", PICK, [hostile])
    token, _ = ready(store)
    page = TestClient(rater_app(store, lambda code: "Cebuano")).get(f"/r/{token}").text
    assert "<script>x" not in page and "&lt;script&gt;" in page and "<b>a</b>" not in page


# --- building a round and reading it back ---

LIVE, RIVAL = "flywheel/v2", "google/gemma-4-31b-it"


def sentences(count: int) -> list[SourceText]:
    return [
        SourceText(id=f"s{n}", corpus="tatoeba", document=None, text=f"Sentence {n}.")
        for n in range(count)
    ]


def good(count: int = 6) -> list[Pair]:
    return [Pair(f"dev{n}", f"Dev sentence {n}.", f"Dev hubad {n}.") for n in range(count)]


def test_a_round_hides_which_side_is_the_live_version_and_leaves_out_ties():
    outputs = {(LIVE, f"s{n}"): f"Live {n}." for n in range(12)} | {
        (RIVAL, f"s{n}"): f"Rival {n}." for n in range(11)
    }
    outputs[(RIVAL, "s0")] = "Live 0."  # the same answer: nothing to pick
    made = picks.build("picks-ceb-1", sentences(12), outputs, LIVE, RIVAL, good(), 3)
    assert made.dropped == Counter(same_translation=1, missing_translation=1)
    assert len(made.items) == 10 + 3
    assert all("flywheel" not in json.dumps(item) for item in made.items)
    real = [entry for entry in made.key.values() if entry["check"] is None]
    assert {entry["a"] for entry in real} == {LIVE, RIVAL}  # each side is sometimes the live one
    for entry in made.key.values():
        if entry["check"] is not None:
            right = entry[f"{entry['check']}_text"]
            assert (
                right.startswith("Dev hubad")
                and right != entry["b_text" if entry["check"] == "a" else "a_text"]
            )
    again = picks.build("picks-ceb-1", sentences(12), outputs, LIVE, RIVAL, good(), 3)
    assert again.items == made.items  # set by hashes, not chance


def answered(made: picks.Round, answers: dict[str, tuple[str, str | None]]) -> list[dict]:
    return [
        {"row": row, "rater_id": "ceb-rater-1", "choice": choice, "correction": text,
         "at": "2027-01-02T10:00:00+00:00"}
        for row, (choice, text) in answers.items()
    ]  # fmt: skip


def test_picks_and_corrections_become_events_that_train_sft_and_dpo():
    outputs = {(LIVE, f"s{n}"): f"Live {n}." for n in range(5)} | {
        (RIVAL, f"s{n}"): f"Rival {n}." for n in range(5)
    }
    made = picks.build("picks-ceb-1", sentences(5), outputs, LIVE, RIVAL, good(), 1)
    by_segment = {entry["segment_id"]: row for row, entry in made.key.items()}
    side_of_live = {
        entry["segment_id"]: "a" if entry["a"] == LIVE else "b" for entry in made.key.values()
    }
    other = {"a": "b", "b": "a"}
    answers = {
        by_segment["s0"]: (other[side_of_live["s0"]], None),  # the rival is better
        by_segment["s1"]: ("both", None),
        by_segment["s2"]: ("neither", "Hubad sa tawo 2."),  # the speaker's own
        by_segment["s3"]: ("neither", None),  # nothing to learn from
        by_segment["s4"]: ("a", "  " + outputs[(LIVE, "s4")] + " "),  # typed the live answer
    }
    (check,) = [row for row, entry in made.key.items() if entry["check"] is not None]
    answers[check] = ("a", None)  # a check never trains
    converted = picks.to_events(answered(made, answers), made.key, "picks-ceb-1", "en", "ceb")
    assert converted.counts == Counter(
        picks=2, both=1, corrections=1, neither_without_text=1, checks=1
    )
    events = {event.input.text: event for event in converted.events}
    assert events["Sentence 0."].signal.chosen == [RIVAL]
    assert events["Sentence 2."].signal.kind == "correction"
    assert events["Sentence 2."].chosen_output == "Hubad sa tawo 2."
    assert events["Sentence 4."].signal.chosen == [LIVE]
    for event in converted.events:
        assert event.source == picks.SOURCE and event.origin == "human"
        assert event.consent.training and not event.consent.publish
        FeedbackEvent.model_validate_json(event.model_dump_json())

    result = curate(converted.events, [], CurationConfig(heldout_pct=0))
    dataset = DatasetConfig(target_languages=["ceb"])
    sft = build_sft(result.train, dataset).examples
    assert {example.target for example in sft} >= {"Rival 0.", "Hubad sa tawo 2.", "Live 4."}
    dpo = build_dpo(result.train, dataset).examples
    pairs = {(pair.chosen, pair.rejected) for pair in dpo}
    assert ("Rival 0.", "Live 0.") in pairs
    assert ("Hubad sa tawo 2.", "Live 2.") in pairs and ("Hubad sa tawo 2.", "Rival 2.") in pairs
    assert not any(pair.source == "Sentence 1." for pair in dpo)  # both chosen: no pair


# --- keeping rounds ahead of the speaker (0026) ---


def test_the_app_asks_for_the_next_round_when_a_speaker_runs_low(store):
    from datetime import timedelta

    from flywheel.raters.store import ASK_EVERY

    asked: list[str] = []
    web = TestClient(rater_app(store, lambda code: "Cebuano", asked.append))
    items = [
        Item(row=f"p{n}", source=f"S {n}.", translation=f"A {n}.", alternative=f"B {n}.")
        for n in range(12)
    ]
    store.publish("picks-ceb-1", "ceb", PICK, items)
    token, rater = ready(store)
    web.get(f"/r/{token}")
    assert asked == []  # 12 rows left
    for n in range(3):
        web.post(f"/r/{token}/pick/picks-ceb-1/p{n}", data={"choice": "a"})
    assert store.pick_rows_left(rater) == 9 and asked == ["ceb"]
    web.get(f"/r/{token}")
    assert asked == ["ceb"]  # once, not on every page

    store.set_pick_state("ceb", "today")
    soon = datetime.now(UTC) + ASK_EVERY + timedelta(minutes=1)
    if soon.date() == datetime.now(UTC).date():
        assert not store.ask_for_picks("ceb", soon)  # the day's budget is used up
    assert store.ask_for_picks("ceb", soon + timedelta(days=1))  # tomorrow


def test_a_waiting_speaker_is_told_why(store):
    web = TestClient(rater_app(store, lambda code: "Cebuano"))
    token, _rater = ready(store)
    assert "All done" in web.get(f"/r/{token}").text  # no pick round yet: no promise
    store.publish("picks-ceb-1", "ceb", PICK, pick_items(0))
    web.post(f"/r/{token}/pick/picks-ceb-1/pc", data={"choice": "b"})
    assert "being prepared" in web.get(f"/r/{token}").text
    store.set_pick_state("ceb", "today")
    today = web.get(f"/r/{token}").text
    assert "Today's set is done" in today and "refresh" not in today
    store.set_pick_state("ceb", "stopped")
    assert "All done" in web.get(f"/r/{token}").text


def test_the_cycle_may_only_say_a_known_state(store):
    with pytest.raises(ValueError, match="unknown pick state"):
        store.set_pick_state("ceb", "soon")


def test_a_small_batch_has_a_shorter_gpu_limit():
    from flywheel.evals import hosted, modal_host

    assert modal_host.timeout_for(44) == modal_host.SMALL_TIMEOUT_SECONDS
    assert modal_host.timeout_for(1012) == modal_host.TIMEOUT_SECONDS
    assert round(hosted.worst_case_usd(40), 2) == 0.18
    assert round(hosted.worst_case_usd(), 2) == 0.54


# --- the cycle keeps rounds ready ahead ---


@pytest.fixture
def world(tmp_path, store, monkeypatch, no_real_deploys):
    data = tmp_path / "data"
    two_live_versions(data)
    write_jsonl(data / "sources" / "picks.jsonl", sentences(100))
    write_jsonl(
        data / "eval" / "flores200-dev-en-ceb.jsonl",
        [
            EvalSegment(id=p.id, corpus="flores200", split="dev", src_lang="en", tgt_lang="ceb",
                        source=p.source, reference=p.translation)
            for p in good()
        ],
    )  # fmt: skip
    translated: list[str] = []

    def translate(config, limit, yes, data_dir):
        name = config.name.removeprefix("picks.").removesuffix(".toml")
        segments = read_jsonl(data_dir / "eval" / f"{name}.jsonl", EvalSegment)
        write_jsonl(
            data_dir / "runs" / name / "translations.jsonl",
            [
                TranslationRecord(segment_id=s.id, model_id=model, output=f"{model[:5]} {s.id}",
                                  cost_usd=0.005)
                for s in segments
                for model in (LIVE, RIVAL)
            ],
        )  # fmt: skip
        translated.append(name)

    app = FakeApp(store)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(cli, "eval_translate", translate)
    monkeypatch.setattr(cli, "_rater_app", lambda: app)
    cebuano = plan(CycleConfig.from_toml(CYCLE), "ceb")
    return data, app, cebuano, translated


def answer(store: RaterStore, rater: Any, rows: int) -> None:
    for _ in range(rows):
        task = store.next_task(rater)
        assert task is not None
        store.submit_pick(rater, task.round, task.row, "b", "")


def test_the_cycle_keeps_a_round_ready_ahead_of_the_speaker(world, store):
    data, app, cebuano, translated = world
    no_speaker = ["no speaker has accepted the terms, so no pick round"]
    assert cli._picks_step(cebuano, data, True) == no_speaker
    store.invite("ceb")  # invited, but hasn't accepted the terms: nothing is spent yet
    assert cli._picks_step(cebuano, data, True) == no_speaker
    assert translated == [] and app.states == [("ceb", "stopped"), ("ceb", "stopped")]

    _, rater = ready(store)
    assert cli._picks_step(cebuano, data, False) == [
        "picks-ceb-1 would start here with spending allowed"
    ]
    assert len(app.states) == 2  # a pass without spending leaves the app as it was
    (said,) = cli._picks_step(cebuano, data, True)
    assert said.startswith("picks-ceb-1 is open: 44 rows") and "$0.40" in said
    assert app.states[-1] == ("ceb", "ready")
    ((name, language, rows),) = app.published
    assert (name, language) == ("picks-ceb-1", "ceb")
    assert "flywheel" not in json.dumps(rows)
    waiting = ["picks-ceb-1 open, 44 rows left; waiting for a speaker"]
    assert cli._picks_step(cebuano, data, True) == waiting

    answer(store, rater, 34)  # 10 left: still enough
    assert cli._picks_step(cebuano, data, True) == [
        "picks-ceb-1 open, 10 rows left; waiting for a speaker"
    ]
    answer(store, rater, 1)  # 9 left: the next round is made before the first is done
    (opened,) = cli._picks_step(cebuano, data, True)
    assert opened.startswith("picks-ceb-2 is open")
    assert cli._picks_step(cebuano, data, True) == [
        "picks-ceb-1, picks-ceb-2 open, 53 rows left; waiting for a speaker"
    ]

    answer(store, rater, 9)  # the first round is finished
    finished, ahead = cli._picks_step(cebuano, data, True)
    assert finished.startswith("picks-ceb-1 is finished") and "40 may train" in finished
    assert ahead == "picks-ceb-2 open, 44 rows left; waiting for a speaker"
    events = read_jsonl(data / "events" / "ceb" / "picks-ceb-1.jsonl", FeedbackEvent)
    assert len(events) == 40 and all(e.source == picks.SOURCE for e in events)
    assert {p.name: p.closed for p in store.progress()} == {
        "picks-ceb-1": True,
        "picks-ceb-2": False,
    }
    first = {e.input.text for e in events}
    second = {r["source"] for r in app.published[1][2]}
    assert not first & second  # a sentence is never picked twice
    assert translated == ["picks-ceb-1", "picks-ceb-2"]


def test_state_from_one_round_at_a_time_carries_on(world, store):
    data, _app, cebuano, _translated = world
    _, _rater = ready(store)
    cli._picks_step(cebuano, data, True)
    path = data / "cycle" / "ceb" / "picks.json"
    state = json.loads(path.read_text())
    path.write_text(json.dumps({**state, "open": "picks-ceb-1"}))  # as before 0026
    assert cli._picks_step(cebuano, data, True) == [
        "picks-ceb-1 open, 44 rows left; waiting for a speaker"
    ]


def test_a_pick_round_waits_for_tomorrow_when_the_days_budget_is_spent(world, store):
    from flywheel.cycle import ledger

    data, app, cebuano, translated = world
    ready(store)
    ledger.record(data / "cycle" / "ledger.jsonl", "picks-ceb-0", "ceb", "picks", 1.9)
    (said,) = cli._picks_step(cebuano, data, True)
    assert said == (
        "picks-ceb-1 could cost $0.43 and $0.10 of today's pick budget is left; tomorrow"
    )
    assert translated == [] and app.states == [("ceb", "today")]


def test_a_pick_round_waits_for_money(world, store, monkeypatch):
    data, _, cebuano, translated = world
    ready(store)
    monkeypatch.setattr(cli.hosted, "worst_case_usd", lambda sentences=None: 30.0)
    (said,) = cli._picks_step(cebuano, data, True)
    assert "is left; next month" in said and translated == []


def test_a_rival_whose_answers_may_not_train_is_refused():
    from flywheel.cycle.config import Picks

    with pytest.raises(ValueError, match="may not train"):
        Picks.model_validate(
            {"sentences": 40, "checks": 4, "pool": 2000, "max_cost_usd": 0.25, "daily_usd": 2.0,
             "rival": {"id": "google/gemini-3.8-flash"}}
        )  # fmt: skip


def test_a_pick_round_needs_the_rivals_key_before_anything_is_spent(world, store, monkeypatch):
    data, _, cebuano, translated = world
    ready(store)
    monkeypatch.delenv("OPENROUTER_API_KEY")
    (said,) = cli._picks_step(cebuano, data, True)
    assert said == "picks-ceb-1 needs OPENROUTER_API_KEY for the rival, google/gemma-4-31b-it"
    assert translated == [] and not (data / "eval" / "picks-ceb-1.jsonl").exists()


def test_the_picks_command_runs_the_pick_step_for_one_language(world, store):
    from typer.testing import CliRunner

    data, _, _, translated = world
    ready(store)
    runner = CliRunner()
    made = runner.invoke(cli.app, ["picks", "ceb", "--yes", "--data-dir", str(data)])
    assert made.exit_code == 0, made.output
    assert "ceb: picks-ceb-1 is open: 44 rows" in made.output and translated == ["picks-ceb-1"]
    again = runner.invoke(cli.app, ["picks", "ceb", "--yes", "--data-dir", str(data)])
    assert "picks-ceb-1 open, 44 rows left" in again.output and translated == ["picks-ceb-1"]
