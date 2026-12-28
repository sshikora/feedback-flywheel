"""The promotion gate: each check, the decision, and the command end to end."""

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import pytest
from typer.testing import CliRunner

from flywheel.cli import app
from flywheel.evals.config import EvalConfig, RatingSettings
from flywheel.evals.report import EvalInputs, build_report
from flywheel.promote import gate
from flywheel.registry.store import Registry
from flywheel.schema import HumanRating, JudgeVerdict, ModelRecord, TranslationRecord
from flywheel.storage import write_jsonl
from flywheel.train.config import GateConfig, config_hash
from tests.factories import make_segment

runner = CliRunner()
CANDIDATE = "flywheel/cand-1"
BASE = "modal/base"
RUN_CONFIG = """
name = "cand-1"
description = "A test run."
base_model = "Org/Base"
method = "sft"
dataset = "{dataset}"
seed = 1
max_cost_usd = 5.0

[hyperparameters]
epochs = 1
learning_rate = 0.0001
batch_size = 8
lora_rank = 8
lora_alpha = 16

[gate]
min_judge_win_rate = 0.55
guard_set = "guard-set"
human_check = true
"""
EVAL_CONFIG = """
name = "{name}"
purpose = "candidate"
eval_set = "{eval_set}"
resamples = 200

[[models]]
id = "{candidate}"
role = "base"
host = "modal"
weights = "run:cand-1"

[[models]]
id = "{base}"
role = "compare"
host = "modal"
weights = "hf:{base_weights}"

[rating]
sentences = 10
"""


def segments(count: int = 30, split: str = "devtest"):
    return [
        make_segment(i, f"Source sentence {split} {i}.", f"Reperensya {split} nga tudling {i}.")
        for i in range(count)
    ]


def config(**overrides) -> EvalConfig:
    fields = {
        "name": "cand-vs-base",
        "purpose": "candidate",
        "eval_set": "eval-set",
        "resamples": 200,
        "models": [
            {"id": CANDIDATE, "role": "base", "host": "modal", "weights": "run:cand-1"},
            {"id": BASE, "role": "compare", "host": "modal", "weights": "hf:Org/Base"},
        ],
        "rating": {"sentences": 10},
    }
    return EvalConfig.model_validate(fields | overrides)


def translations(segs, outputs):
    """Records for each model, where outputs maps a model id to a function of the segment."""
    return {
        (model, s.id): TranslationRecord(segment_id=s.id, model_id=model, output=output(s))
        for model, output in outputs.items()
        for s in segs
    }


def verdicts(segs, winner):
    return {
        (s.id, first, second): JudgeVerdict(
            segment_id=s.id, first=first, second=second, winner=winner
        )
        for s in segs
        for first, second in ((CANDIDATE, BASE), (BASE, CANDIDATE))
    }


def ratings(segs, scores, round_name="h1"):
    """Scores maps a model id to (adequacy, fluency). Adds passed hidden checks."""
    rows = [
        HumanRating(
            segment_id=s.id,
            model_id=model,
            rater_id="speaker-1",
            round=round_name,
            adequacy=adequacy,
            fluency=fluency,
        )
        for model, (adequacy, fluency) in scores.items()
        for s in segs
    ]
    for check, score in (("good", 5), ("wrong", 1)):
        rows.append(
            HumanRating(
                segment_id=segs[0].id,
                model_id=f"check:{check}",
                rater_id="speaker-1",
                round=round_name,
                adequacy=score,
                fluency=score,
                check=check,
            )
        )
    return rows


def good(s):
    return s.reference


def weak(s):
    return s.reference[:9]


def record(**overrides) -> ModelRecord:
    fields = {
        "id": "cand-1",
        "language": "ceb",
        "base_model": "Org/Base",
        "method": "sft",
        "dataset_hash": "0" * 64,
        "run_config": "configs/runs/cand-1.toml",
        "run_config_hash": "1" * 64,
        "provider": "together",
        "cost_usd": 4.0,
        "status": "candidate",
        "created_at": datetime(2026, 12, 9, tzinfo=UTC),
    }
    return ModelRecord.model_validate(fields | overrides)


GATE = GateConfig(min_judge_win_rate=0.55, guard_set="guard-set", human_check=True)


class TestChecks:
    def test_the_first_version_must_beat_its_own_base_and_later_ones_the_live_version(self):
        assert gate.weights_to_beat(record(), None) == "hf:Org/Base"
        live = record(id="cand-0", status="challenger")
        assert gate.weights_to_beat(record(), live) == "run:cand-0"

    def test_an_eval_of_the_wrong_pair_is_refused(self):
        assert gate.pair_in(config(), record(), "hf:Org/Base") == (CANDIDATE, BASE)
        with pytest.raises(gate.GateError, match="the gate needs run:cand-0"):
            gate.pair_in(config(), record(), "run:cand-0")
        with pytest.raises(gate.GateError, match="not run:cand-2"):
            gate.pair_in(config(), record(id="cand-2"), "hf:Org/Base")

    def test_chrf_must_be_higher_beyond_its_range(self):
        segs = segments()
        better = build_report(
            EvalInputs(config(), segs, translations(segs, {CANDIDATE: good, BASE: weak}))
        )
        tie = build_report(
            EvalInputs(config(), segs, translations(segs, {CANDIDATE: good, BASE: good}))
        )
        assert gate.chrf_check(better).outcome == "pass"
        assert gate.chrf_check(tie).outcome == "fail"

    def test_the_guard_set_fails_only_on_a_clear_drop(self):
        segs = segments()
        tie = build_report(
            EvalInputs(config(), segs, translations(segs, {CANDIDATE: good, BASE: good}))
        )
        worse = build_report(
            EvalInputs(config(), segs, translations(segs, {CANDIDATE: weak, BASE: good}))
        )
        assert gate.guard_check("guard-set", tie).outcome == "pass"
        assert gate.guard_check("guard-set", worse).outcome == "fail"
        assert gate.guard_check("guard-set", None).outcome == "waiting"

    def test_the_judge_threshold_comes_from_the_run_config(self):
        segs = segments()
        outputs = translations(segs, {CANDIDATE: good, BASE: weak})
        unjudged = build_report(EvalInputs(config(), segs, outputs))
        won = build_report(EvalInputs(config(), segs, outputs, verdicts(segs, CANDIDATE)))
        lost = build_report(EvalInputs(config(), segs, outputs, verdicts(segs, BASE)))
        assert gate.judge_check(unjudged, GATE).outcome == "waiting"
        assert gate.judge_check(won, GATE).outcome == "pass"
        assert gate.judge_check(lost, GATE).outcome == "fail"

    def human(self, scored, required=True):
        return gate.human_check(
            scored, CANDIDATE, BASE, RatingSettings(sentences=10), 200, "seed", required
        )

    def test_the_human_check_waits_for_a_round_that_scored_both(self):
        segs = segments(10)
        assert self.human([]).outcome == "waiting"
        alone = ratings(segs, {CANDIDATE: (5, 5)}, "a") + ratings(segs, {BASE: (3, 3)}, "b")
        assert self.human(alone).outcome == "waiting"
        too_few = ratings(segs[:8], {CANDIDATE: (5, 5), BASE: (3, 3)})
        assert self.human(too_few).measured["needed"] == 9

    def test_the_human_check_vetoes_a_clear_drop_on_either_trait(self):
        segs = segments(10)
        assert self.human(ratings(segs, {CANDIDATE: (4, 4), BASE: (4, 4)})).outcome == "pass"
        assert self.human(ratings(segs, {CANDIDATE: (4, 2), BASE: (4, 4)})).outcome == "fail"
        assert self.human([], required=False).outcome == "skipped"

    def test_a_round_that_missed_its_hidden_checks_does_not_count(self):
        segs = segments(10)
        careless = [
            r.model_copy(update={"adequacy": 1}) if r.check == "good" else r
            for r in ratings(segs, {CANDIDATE: (5, 5), BASE: (3, 3)})
        ]
        assert self.human(careless).outcome == "waiting"

    def test_any_failure_fails_and_anything_missing_waits(self):
        def check(outcome):
            return gate.Check("x", "rule", outcome, {})

        assert gate.decide([check("pass"), check("skipped")]) == "pass"
        assert gate.decide([check("pass"), check("waiting")]) == "waiting"
        assert gate.decide([check("waiting"), check("fail")]) == "fail"

    def test_positioning_pairs_the_candidate_with_each_production_model(self):
        segs = segments()
        production_config = EvalConfig.model_validate(
            {
                "name": "baseline",
                "eval_set": "eval-set",
                "resamples": 200,
                "models": [
                    {"id": "google/strong", "role": "compare"},
                    {"id": "qwen/small", "role": "base"},
                ],
            }
        )
        production = EvalInputs(
            production_config,
            segs,
            translations(segs, {"google/strong": good, "qwen/small": weak}),
        )
        candidate = EvalInputs(config(), segs, translations(segs, {CANDIDATE: weak, BASE: weak}))
        rows = gate.positioning(candidate, CANDIDATE, production)
        assert [row["model"] for row in rows] == ["google/strong", CANDIDATE]
        assert rows[0]["gap"]["high"] < 0
        assert "## Against the app's compare models" in gate.render(
            {
                "model": "cand-1",
                "against": "hf:Org/Base",
                "outcome": "pass",
                "run_config": "r.toml",
                "run_config_hash": "1" * 64,
                "checks": [],
                "positioning": rows,
            }
        )


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A registered candidate with stored eval and guard results, and no human round yet."""
    monkeypatch.chdir(tmp_path)
    run_config = Path("configs/runs/cand-1.toml")
    run_config.parent.mkdir(parents=True)
    run_config.write_text(RUN_CONFIG.format(dataset="0" * 64))
    for name, eval_set in (("cand-vs-base", "eval-set"), ("cand-guard", "guard-set")):
        Path(f"configs/{name}.toml").write_text(
            EVAL_CONFIG.format(
                name=name,
                eval_set=eval_set,
                candidate=CANDIDATE,
                base=BASE,
                base_weights="Org/Base",
            )
        )
    data = Path("data")
    main, guard = segments(30, "devtest"), segments(30, "dev")
    write_jsonl(data / "eval" / "eval-set.jsonl", main)
    write_jsonl(data / "eval" / "guard-set.jsonl", guard)
    write_jsonl(
        data / "runs" / "cand-vs-base" / "translations.jsonl",
        translations(main, {CANDIDATE: good, BASE: weak}).values(),
    )
    write_jsonl(
        data / "runs" / "cand-vs-base" / "verdicts.jsonl", verdicts(main, CANDIDATE).values()
    )
    write_jsonl(
        data / "runs" / "cand-guard" / "translations.jsonl",
        translations(guard, {CANDIDATE: good, BASE: good}).values(),
    )
    registry = Registry(data / "registry" / "registry.sqlite")
    registry.register(
        record(run_config=run_config.as_posix(), run_config_hash=config_hash(run_config))
    )
    registry.close()
    return main


class Ran(NamedTuple):
    exit_code: int
    output: str


def promote(eval_config: str = "configs/cand-vs-base.toml", guard: str = "configs/cand-guard.toml"):
    """The command's exit code and output, without the box and wrapping around errors."""
    result = runner.invoke(app, ["promote", "cand-1", "--eval", eval_config, "--guard", guard])
    text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    return Ran(result.exit_code, " ".join(re.sub(r"[│╭╮╰╯─]", " ", text).split()))


def status_and_history():
    registry = Registry(Path("data/registry/registry.sqlite"))
    try:
        return registry.get("cand-1").status, [c.reason for c in registry.history("cand-1")]
    finally:
        registry.close()


def test_the_gate_waits_for_the_human_round_then_promotes(project):
    result = promote()
    assert result.exit_code == 0, result.output
    assert "human: waiting" in result.output
    assert "nothing recorded" in result.output
    assert status_and_history() == ("candidate", ["registered"])

    write_jsonl(
        Path("data/ratings/h1/ratings-speaker-1.jsonl"),
        ratings(project[:10], {CANDIDATE: (5, 5), BASE: (3, 3)}),
    )
    result = promote()
    assert result.exit_code == 0, result.output
    assert "now the challenger" in result.output
    status, reasons = status_and_history()
    assert status == "challenger"
    assert reasons[-1] == "gate passed against hf:Org/Base"
    report = Path("data/gates/cand-1.md").read_text()
    assert "passed the gate" in report
    assert "| human |" in report
    assert "not a candidate" in promote().output


def test_a_failed_gate_holds_the_candidate_once(project):
    write_jsonl(
        Path("data/ratings/h1/ratings-speaker-1.jsonl"),
        ratings(project[:10], {CANDIDATE: (2, 2), BASE: (5, 5)}),
    )
    result = promote()
    assert result.exit_code == 0, result.output
    assert "failed the gate" in result.output
    assert status_and_history() == ("candidate", ["registered", "gate failed: human"])
    assert "already failed the gate" in promote().output


def test_the_gate_refuses_an_edited_run_config_or_the_wrong_guard_set(project):
    Path("configs/runs/cand-1.toml").write_text(
        RUN_CONFIG.format(dataset="0" * 64).replace("0.55", "0.51")
    )
    assert "has changed since cand-1 was trained" in promote().output
    Path("configs/runs/cand-1.toml").write_text(RUN_CONFIG.format(dataset="0" * 64))
    assert "the guard set is guard-set" in promote(guard="configs/cand-vs-base.toml").output
