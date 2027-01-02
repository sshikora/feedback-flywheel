"""The rater app: its store, its pages, and the cycle handing it an audit."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from flywheel import cli
from flywheel.cycle import configs
from flywheel.cycle.config import CycleConfig, plan
from flywheel.evals.rating import SheetRow
from flywheel.raters import client as rater_client
from flywheel.raters.store import Item, RaterStore
from flywheel.raters.web import admin_app, rater_app
from flywheel.registry.store import Registry
from flywheel.schema import HumanRating, ModelRecord
from flywheel.storage import read_jsonl, write_json

CYCLE = Path(__file__).parent.parent / "configs" / "cycle.toml"


@pytest.fixture
def store(tmp_path):
    writes: list[int] = []
    found = RaterStore(tmp_path / "raters.sqlite", after_write=lambda: writes.append(1))
    found.writes = writes  # type: ignore[attr-defined]
    yield found
    found.close()


def items(count: int = 3, checks: bool = True) -> list[Item]:
    rows = [
        Item(row=f"r{n}", source=f"Sentence {n}.", translation=f"Tudling {n}.")
        for n in range(count)
    ]
    if checks:
        rows += [
            Item(row="cg", source="Sentence 0.", translation="Tudling 0.", check="good"),
            Item(row="cw", source="Sentence 0.", translation="Lahi nga tudling.", check="wrong"),
        ]
    return rows


def score_all(store: RaterStore, token: str, adequacy: int = 4) -> None:
    rater = store.rater(token)
    assert rater is not None
    while (task := store.next_task(rater)) is not None:
        value = 1 if task.row == "cw" else adequacy
        store.submit(rater, task.round, task.row, value, 4)


# --- the store ---


def test_a_token_is_shown_once_and_kept_only_as_its_hash(store, tmp_path):
    rater_id, token = store.invite("ceb")
    assert rater_id == "ceb-rater-1"
    assert store.invite("ceb")[0] == "ceb-rater-2"
    rater = store.rater(token)
    assert rater is not None and (rater.id, rater.language) == ("ceb-rater-1", "ceb")
    assert not rater.accepted_terms
    assert store.rater("guess") is None
    dump = "\n".join(sqlite3.connect(tmp_path / "raters.sqlite").iterdump())
    assert token not in dump
    assert store.writes  # every change commits the volume


def test_a_round_is_published_once_and_never_changed(store):
    assert store.publish("audit-v2", "ceb", "audit", items()) == 5
    assert store.publish("audit-v2", "ceb", "audit", items()) == 5
    with pytest.raises(ValueError, match="other rows"):
        store.publish("audit-v2", "ceb", "audit", items(4))
    with pytest.raises(ValueError, match="repeats a row"):
        store.publish("x", "ceb", "audit", [*items(), items()[0]])


def test_a_rater_sees_only_open_rounds_of_their_language_in_order(store):
    _, cebuano = store.invite("ceb")
    _, other = store.invite("tst")
    store.publish("first", "ceb", "audit", items(2, checks=False))
    store.publish("second", "ceb", "audit", items(1, checks=False))
    rater = store.rater(cebuano)
    assert rater is not None
    task = store.next_task(rater)
    assert task is not None and (task.round, task.row, task.done, task.total) == (
        "first",
        "r0",
        0,
        2,
    )
    store.submit(rater, "first", "r0", 5, 5)
    store.submit(rater, "first", "r1", 5, 5)
    task = store.next_task(rater)
    assert task is not None and task.round == "second"
    tester = store.rater(other)
    assert tester is not None and store.next_task(tester) is None
    with pytest.raises(KeyError):
        store.submit(tester, "second", "r0", 5, 5)
    store.close_round("second")
    assert store.next_task(rater) is None
    with pytest.raises(KeyError):
        store.submit(rater, "second", "r0", 5, 5)


def test_a_round_is_complete_once_a_rater_has_scored_every_row(store):
    store.publish("audit-v2", "ceb", "audit", items())
    _, first = store.invite("ceb")
    _, second = store.invite("ceb")
    rater = store.rater(second)
    assert rater is not None
    store.submit(rater, "audit-v2", "r0", 3, 3)
    assert not store.collect("audit-v2").complete
    score_all(store, first)
    found = store.collect("audit-v2")
    assert found.complete and found.finished == ["ceb-rater-1"]
    assert {s.rater_id for s in found.scores} == {"ceb-rater-1"}  # partial work is left out
    assert len(found.scores) == 5
    progress = {p.name: p for p in store.progress()}["audit-v2"]
    assert progress.by_rater == {"ceb-rater-1": 5, "ceb-rater-2": 1}
    assert progress.check_pass == {"ceb-rater-1": 1.0, "ceb-rater-2": None}


def test_a_rater_can_be_forgotten(store):
    store.publish("audit-v2", "ceb", "audit", items())
    _, token = store.invite("ceb")
    score_all(store, token)
    assert store.forget("ceb-rater-1") == 5
    assert store.rater(token) is None
    assert store.collect("audit-v2").scores == []


# --- the pages ---


@pytest.fixture
def web(store):
    return TestClient(rater_app(store, lambda code: {"ceb": "Cebuano"}[code]))


def test_an_unknown_link_says_so(web):
    response = web.get("/r/nope")
    assert response.status_code == 404
    assert "isn't recognized" in response.text


def test_a_rater_accepts_the_terms_then_scores_one_row_at_a_time(store, web):
    store.publish("audit-v2", "ceb", "audit", items(1, checks=False))
    _, token = store.invite("ceb")
    first = web.get(f"/r/{token}")
    assert "Before you start" in first.text and "ceb-rater-1" in first.text
    assert "stay out of training" in first.text
    assert first.headers["Referrer-Policy"] == "no-referrer"
    assert "noindex" in first.headers["X-Robots-Tag"]

    early = web.post(f"/r/{token}/score/audit-v2/r0", data={"adequacy": 5, "fluency": 5})
    assert "Before you start" in early.text  # no scores before the terms
    assert store.collect("audit-v2").scores == []

    web.post(f"/r/{token}/terms")
    task = web.get(f"/r/{token}")
    assert "1 of 1" in task.text and "Sentence 0." in task.text and "natural Cebuano" in task.text
    bad = web.post(f"/r/{token}/score/audit-v2/r0", data={"adequacy": 9, "fluency": 5})
    assert bad.status_code == 422
    done = web.post(f"/r/{token}/score/audit-v2/r0", data={"adequacy": 4, "fluency": 3})
    assert "All done" in done.text
    (score,) = store.collect("audit-v2").scores
    assert (score.adequacy, score.fluency) == (4, 3)


def test_text_is_escaped_and_no_page_names_a_model(store, web):
    hostile = Item(row="r0", source="<script>alert(1)</script>", translation="flywheel/v2 <b>x</b>")
    store.publish("audit-v2", "ceb", "audit", [hostile])
    _, token = store.invite("ceb")
    web.post(f"/r/{token}/terms")
    page = web.get(f"/r/{token}").text
    assert "<script>alert" not in page and "&lt;script&gt;" in page
    assert "<b>x</b>" not in page


def test_the_admin_page_shows_progress_and_check_rates(store):
    store.publish("audit-v2", "ceb", "audit", items())
    _, token = store.invite("ceb")
    score_all(store, token)
    page = TestClient(admin_app(store)).get("/").text
    assert "audit-v2" in page and "ceb-rater-1: 5 of 5, checks 100%" in page


# --- the cycle hands the audit to the app ---


class FakeApp:
    def __init__(self, store: RaterStore) -> None:
        self.store = store
        self.published: list[tuple[str, str, list[dict[str, Any]]]] = []
        self.states: list[tuple[str, str]] = []

    def publish(self, name, language, purpose, rows, needed):
        self.published.append((name, language, rows))
        return self.store.publish(name, language, purpose, [Item(**r) for r in rows], needed)

    def collect(self, name):
        found = self.store.collect(name)
        return {
            "complete": found.complete,
            "finished": found.finished,
            "scores": [s.model_dump() for s in found.scores],
            "picks": [p.model_dump() for p in found.picks],
        }

    def close_round(self, name):
        self.store.close_round(name)

    def overview(self):
        return {
            "raters": self.store.raters(),
            "rounds": [vars(r) for r in self.store.progress()],
            "activity": {rater: vars(a) for rater, a in self.store.activity().items()},
            "reports": [r.model_dump(mode="json") for r in self.store.reports()],
        }

    def report(self, body):
        from flywheel.raters.report import LanguageReport

        self.store.save_report(LanguageReport.model_validate(body))

    def set_pick_state(self, language, state):
        self.states.append((language, state))
        self.store.set_pick_state(language, state)


def two_live_versions(data: Path) -> None:
    registry = Registry(data / "registry" / "registry.sqlite")
    for name in ("v1", "v2"):
        registry.register(
            ModelRecord(
                id=name,
                language="ceb",
                base_model="Qwen/Qwen3.5-9B",
                method="sft",
                dataset_hash="0" * 64,
                run_config=f"{name}.toml",
                run_config_hash="1" * 64,
                provider="together",
                cost_usd=4.0,
                status="candidate",
                created_at=datetime(2026, 12, 28, tzinfo=UTC),
            )
        )
        registry.transition(name, "challenger", "passed the gate", {})
    registry.close()


def audit_rows(sentences: int = 50) -> list[SheetRow]:
    rows = [
        SheetRow(f"{model[-2:]}{i:03d}", f"Sentence {i}.", f"Tudling {i}.", f"s{i}", model, None)
        for i in range(sentences)
        for model in ("flywheel/v2", "flywheel/v1")
    ]
    rows.append(SheetRow("chk-good", "Sentence 0.", "Tudling 0.", "s0", "check:reference", "good"))
    rows.append(SheetRow("chk-wrong", "Sentence 0.", "Lahi.", "s0", "check:mismatch", "wrong"))
    return rows


@pytest.mark.parametrize(("new", "outcome"), [(5, "audit passed"), (1, "audit failed: human")])
def test_the_cycle_publishes_the_audit_and_decides_it_from_the_apps_scores(
    tmp_path, store, monkeypatch, new, outcome, no_real_deploys
):
    data = tmp_path / "data"
    two_live_versions(data)
    cebuano = plan(CycleConfig.from_toml(CYCLE), "ceb")
    configs.write_all(data / "cycle" / "configs", cebuano, "v2", "a" * 64, "v1")
    rows = audit_rows()

    def export(round_name, config, models, data_dir):
        write_json(data_dir / "ratings" / round_name / "key.json", {
            r.row: {"segment_id": r.segment_id, "model_id": r.model_id, "check": r.check}
            for r in rows
        })  # fmt: skip
        return rows

    fake = FakeApp(store)
    monkeypatch.setattr(cli, "rate_export", export)
    monkeypatch.setattr(cli, "_rater_app", lambda: fake)
    steps = cli._cycle_steps(cebuano, lambda: None, data)

    where = steps.write_audit("v2")
    assert "round audit-v2 in the rater app" in where
    ((name, language, published),) = fake.published
    assert (name, language) == ("audit-v2", "ceb")
    assert "flywheel/v" not in json.dumps(published)  # no model names leave the pipeline
    assert not steps.audit_done("v2")  # nobody has scored yet

    _, token = store.invite("ceb")
    store.accept_terms("ceb-rater-1")
    rater = store.rater(token)
    assert rater is not None
    while (task := store.next_task(rater)) is not None:
        value = {"chk-good": 5, "chk-wrong": 1}.get(
            task.row, new if task.row.startswith("v2") else 3
        )
        store.submit(rater, task.round, task.row, value, value)

    assert steps.audit_done("v2")
    ratings = read_jsonl(data / "ratings" / "audit-v2" / "ratings-ceb-rater-1.jsonl", HumanRating)
    assert len(ratings) == len(rows)
    registry = Registry(data / "registry" / "registry.sqlite")
    reasons = [c.reason for c in registry.history("v2")]
    live = registry.live("ceb")
    registry.close()
    assert outcome in reasons
    assert live is not None and live.id == ("v2" if new == 5 else "v1")
    assert no_real_deploys == ([] if new == 5 else ["ceb:v1"])
    assert store.next_task(rater) is None and [p.closed for p in store.progress()] == [True]


def test_without_the_app_the_audit_goes_out_as_a_sheet(tmp_path, monkeypatch):
    data = tmp_path / "data"
    cebuano = plan(CycleConfig.from_toml(CYCLE), "ceb")
    configs.write_all(data / "cycle" / "configs", cebuano, "v2", "a" * 64, "v1")
    monkeypatch.setattr(cli, "rate_export", lambda *args: audit_rows(1))
    monkeypatch.setattr(cli, "_rater_app", lambda: None)
    steps = cli._cycle_steps(cebuano, lambda: None, data)
    assert "isn't deployed" in steps.write_audit("v2")

    class Broken:
        def publish(self, *args):
            raise RuntimeError("down")

    monkeypatch.setattr(cli, "_rater_app", lambda: Broken())
    assert "refused it: down" in steps.write_audit("v2")


def test_scores_join_the_key_as_the_sheet_import_does():
    key = {"a": {"segment_id": "s1", "model_id": "m", "check": None},
           "b": {"segment_id": "s1", "model_id": "check:reference", "check": "good"}}  # fmt: skip
    scores = [
        {"row": "a", "rater_id": "ceb-rater-1", "adequacy": 4, "fluency": 5},
        {"row": "b", "rater_id": "ceb-rater-1", "adequacy": 5, "fluency": 5},
    ]
    found = rater_client.to_ratings({"scores": scores}, key, "audit-x")
    assert [(r.model_id, r.check) for r in found["ceb-rater-1"]] == [
        ("m", None),
        ("check:reference", "good"),
    ]
    with pytest.raises(ValueError, match="not in the key"):
        rater_client.to_ratings({"scores": [{**scores[0], "row": "z"}]}, key, "audit-x")
