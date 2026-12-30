"""The loop's order and rules, with every step faked."""

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from flywheel.cycle import ledger
from flywheel.cycle.run import CycleState, Settings, Steps, advance


@dataclass
class World:
    votes: int = 300
    live: str | None = "v1"
    price: float = 4.0
    training: str = "running"
    evaluated: bool = True
    gate: str = "pass"
    audited: bool = False
    audit_where: str | None = "sheet at audit.csv"
    spent: float = 0.0
    calls: list[str] = field(default_factory=list)
    spends: list[tuple[str, str, float]] = field(default_factory=list)

    def steps(self) -> Steps:
        def call(name, value=None):
            def step(*args):
                self.calls.append(name)
                return value() if callable(value) else value

            return step

        def spend(run, kind, usd):
            self.spends.append((run, kind, usd))
            self.spent += usd

        return Steps(
            refresh_data=call("refresh", "hash-1"),
            new_votes=call("count", lambda: self.votes),
            live=call("live", lambda: self.live),
            next_name=call("name", "v2"),
            write_configs=call("configs"),
            estimate_training=call("estimate", lambda: self.price),
            start_training=call("start"),
            training_status=call("status", lambda: self.training),
            evaluate=call("evaluate", lambda: self.evaluated),
            gate=call("gate", lambda: self.gate),
            go_live=call("go_live"),
            write_audit=call("audit_sheet", lambda: self.audit_where),
            audit_done=call("audit_done", lambda: self.audited),
            spent_this_month=lambda: self.spent,
            record_spend=spend,
        )


def settings(spend=True, monthly=25.0):
    return Settings(min_new_votes=200, monthly_usd=monthly, eval_usd=3.0, spend=spend)


def test_too_few_new_votes_does_nothing(tmp_path):
    world = World(votes=50)
    state = advance(tmp_path / "state.json", world.steps(), settings())
    assert state.stage == "idle"
    assert "start" not in world.calls
    assert "50 new votes" in state.log[-1]


def test_without_spending_allowed_it_stops_before_anything_is_sent(tmp_path):
    world = World()
    state = advance(tmp_path / "state.json", world.steps(), settings(spend=False))
    assert state.stage == "idle"
    assert "estimate" not in world.calls
    assert "spending allowed" in state.log[-1]


def test_a_run_that_would_pass_the_budget_never_starts(tmp_path):
    world = World(price=20.0, spent=5.0)
    state = advance(tmp_path / "state.json", world.steps(), settings())
    assert state.stage == "idle"
    assert "start" not in world.calls
    assert "$20.00 is left" in state.log[-1]


def test_a_spent_month_waits_for_the_next(tmp_path):
    world = World(spent=23.0)
    state = advance(tmp_path / "state.json", world.steps(), settings())
    assert "waiting for next month" in state.log[-1]
    assert "estimate" not in world.calls


def test_a_run_goes_from_votes_to_live_across_several_passes(tmp_path):
    path = tmp_path / "state.json"
    world = World()
    state = advance(path, world.steps(), settings())
    assert (state.stage, state.run, state.against) == ("training", "v2", "v1")
    assert world.spends == [("v2", "training", 4.0)]
    assert "still training" in state.log[-1]

    state = advance(path, world.steps(), settings())
    assert state.stage == "training"
    assert world.calls.count("start") == 1

    world.training = "completed"
    state = advance(path, world.steps(), settings())
    assert state.stage == "audit"
    assert world.calls.index("evaluate") < world.calls.index("gate") < world.calls.index("go_live")
    assert ("v2", "evaluation", 3.0) in world.spends
    assert "audit sheet at audit.csv" in " ".join(state.log)

    world.audited = True
    world.votes = 0
    state = advance(path, world.steps(), settings())
    assert (state.stage, state.run) == ("idle", None)
    assert CycleState.load(path).stage == "idle"


def test_a_version_checked_before_release_goes_live_with_no_audit_after(tmp_path):
    world = World(training="completed", audit_where=None)
    state = advance(tmp_path / "state.json", world.steps(), settings())
    assert (state.stage, state.run) == ("idle", None)
    assert "go_live" in world.calls and "audit_done" not in world.calls
    assert "passed the gate, with a speaker's check, and is live" in " ".join(state.log)


@pytest.mark.parametrize(
    ("configured", "first", "trusted", "chosen"),
    [
        (True, True, True, True),  # every first version is checked before release
        ("after", True, None, True),
        (True, False, False, True),  # a judge the speakers didn't back keeps the check
        ("after", False, False, True),
        (True, False, True, "after"),  # once the judge is shown to agree, audit after
        (True, False, None, True),  # no round 1: the setting holds
        ("after", False, None, "after"),  # Cebuano, added before 0025
        (False, False, True, False),
    ],
)
def test_the_check_before_release(configured, first, trusted, chosen):
    from flywheel.cycle.configs import release_check

    assert release_check(configured, first, trusted) == chosen


def test_the_cycles_own_run_names_load_as_eval_configs(tmp_path):
    """Run names carry the base model's version, so they have dots."""
    from flywheel.cycle import configs
    from flywheel.cycle.config import CycleConfig, plan
    from flywheel.evals.config import EvalConfig

    config = plan(CycleConfig.from_toml(Path("configs/cycle.toml")), "ceb")
    name = f"{config.name_prefix}-1"
    assert "." in name
    paths = configs.write_all(tmp_path, config, name, "a" * 64, "qwen3.5-9b-sft-teacher-1")
    assert EvalConfig.from_toml(paths.eval).name == f"{name}-on-flores200-devtest-en-ceb"
    assert EvalConfig.from_toml(paths.guard).eval_set == "flores200-dev-en-ceb"


def test_a_failed_gate_keeps_the_new_version_offline(tmp_path):
    path = tmp_path / "state.json"
    world = World(training="completed", gate="fail")
    state = advance(path, world.steps(), settings())
    assert state.stage == "idle"
    assert "go_live" not in world.calls
    assert "failed the gate" in " ".join(state.log)


def test_evaluation_waits_for_spending_to_be_allowed(tmp_path):
    path = tmp_path / "state.json"
    world = World(training="completed")
    advance(path, world.steps(), settings())
    CycleState(stage="evaluating", run="v2").save(path)
    world.calls.clear()
    state = advance(path, world.steps(), settings(spend=False))
    assert state.stage == "evaluating"
    assert "evaluate" not in world.calls


def test_the_ledger_counts_this_month_only(tmp_path):
    from datetime import UTC, datetime

    path = tmp_path / "ledger.jsonl"
    ledger.record(path, "v1", "ceb", "training", 4.0, datetime(2026, 11, 30, tzinfo=UTC))
    ledger.record(path, "v2", "ceb", "training", 5.0, datetime(2026, 12, 2, tzinfo=UTC))
    ledger.record(path, "v2", "ceb", "evaluation", 3.0, datetime(2026, 12, 3, tzinfo=UTC))
    ledger.record(path, "x1", "fil", "training", 2.0, datetime(2026, 12, 4, tzinfo=UTC))
    december = datetime(2026, 12, 25, tzinfo=UTC)
    assert ledger.spent_in_month(path, december) == pytest.approx(10.0)
    assert ledger.spent_in_month(path, december, language="ceb") == pytest.approx(8.0)
    assert ledger.spent_in_month(tmp_path / "none.jsonl") == 0.0


def test_the_written_configs_load_and_meet_the_live_version(tmp_path):
    from datetime import UTC, datetime

    from flywheel.cycle import configs
    from flywheel.cycle.config import CycleConfig, plan
    from flywheel.evals.config import EvalConfig
    from flywheel.train.config import RunConfig

    config = plan(CycleConfig.from_toml(Path("configs/cycle.toml")), "ceb")
    assert config.training_from == datetime(2026, 12, 25, 7, 3, tzinfo=UTC)
    paths = configs.write_all(tmp_path, config, "cycle-1", "a" * 64, "qwen3.5-9b-sft-teacher-1")
    run = RunConfig.from_toml(paths.run)
    assert run.gate.human_check == "after"
    assert run.language == "ceb"
    assert run.description.startswith("English to Cebuano translation, LoRA SFT")
    assert run.gate.guard_set == "flores200-dev-en-ceb"
    assert run.dataset == "a" * 64
    main, guard = EvalConfig.from_toml(paths.eval), EvalConfig.from_toml(paths.guard)
    assert guard.eval_set == run.gate.guard_set != main.eval_set
    rival = next(m for m in main.models if m.role == "compare")
    assert rival.weights == "run:qwen3.5-9b-sft-teacher-1"
    assert main.rating.sentences == 50

    first = configs.write_all(tmp_path / "first", config, "cycle-1", "a" * 64, None)
    rival = next(m for m in EvalConfig.from_toml(first.eval).models if m.role == "compare")
    assert rival.weights == "hf:Qwen/Qwen3.5-9B"

    configs.write_all(tmp_path, config, "cycle-1", "a" * 64, "qwen3.5-9b-sft-teacher-1")
    with pytest.raises(ValueError, match="other settings"):
        configs.write_all(tmp_path, config, "cycle-1", "b" * 64, "qwen3.5-9b-sft-teacher-1")


@pytest.mark.parametrize(
    ("new", "old", "outcome"), [((5, 5), (3, 3), "pass"), ((2, 2), (5, 5), "fail")]
)
def test_an_audit_keeps_a_good_version_and_rolls_back_a_worse_one(
    tmp_path, monkeypatch, new, old, outcome, no_real_deploys
):
    from datetime import UTC, datetime

    from typer.testing import CliRunner

    from flywheel import cli
    from flywheel.cycle import configs
    from flywheel.cycle.config import CycleConfig, plan
    from flywheel.registry.store import Registry
    from flywheel.schema import HumanRating, ModelRecord
    from flywheel.storage import write_jsonl

    data = tmp_path / "data"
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
                created_at=datetime(2026, 12, 25, tzinfo=UTC),
            )
        )
        registry.transition(name, "challenger", "passed the gate", {})
    registry.close()
    config = plan(CycleConfig.from_toml(Path("configs/cycle.toml")), "ceb")
    configs.write_all(data / "cycle" / "configs", config, "v2", "a" * 64, "v1")

    rows = []
    for i in range(50):
        for model, (adequacy, fluency) in (("flywheel/v2", new), ("flywheel/v1", old)):
            rows.append(
                HumanRating(
                    segment_id=f"s{i}",
                    model_id=model,
                    rater_id="speaker-1",
                    round="audit-v2",
                    adequacy=adequacy,
                    fluency=fluency,
                )
            )
    write_jsonl(data / "ratings" / "audit-v2" / "ratings-speaker-1.jsonl", rows)
    result = CliRunner().invoke(cli.app, ["audit", "decide", "v2", "--data-dir", str(data)])
    assert result.exit_code == 0, result.output
    registry = Registry(data / "registry" / "registry.sqlite")
    live = registry.live("ceb")
    registry.close()
    if outcome == "pass":
        assert "passed its audit" in result.output
        assert live is not None and live.id == "v2"
        assert no_real_deploys == []
    else:
        assert "v1 is live again" in result.output
        assert live is not None and live.id == "v1"
        assert no_real_deploys == ["ceb:v1"]
    again = CliRunner().invoke(cli.app, ["audit", "decide", "v2", "--data-dir", str(data)])
    assert "already decided" in again.output


def test_the_scan_asks_only_for_votes_into_the_language_and_reads_every_page(tmp_path):
    import json

    from flywheel.cycle.scan import scan_votes, write_scan
    from flywheel.ingest.comparisons import load_comparisons

    fixture = json.loads(Path("tests/fixtures/comparisons_scan.json").read_text())["Items"]
    asked: dict[str, object] = {}

    class Pages:
        def paginate(self, **kwargs):
            asked.update(kwargs)
            return [{"Items": fixture[:1]}, {"Items": fixture[1:]}, {}]

    class Client:
        def get_paginator(self, name):
            assert name == "scan"
            return Pages()

    items = scan_votes(Client(), "app-comparisons", ["ceb"])
    assert items == fixture
    assert asked["TableName"] == "app-comparisons"
    assert asked["ExpressionAttributeValues"] == {":target0": {"S": "ceb"}}
    assert "#target IN (:target0)" in str(asked["FilterExpression"])
    assert "attribute_exists(#vote)" in str(asked["FilterExpression"])
    path = tmp_path / "scan" / "comparisons.json"
    write_scan(path, items)
    assert path.stat().st_mode & 0o077 == 0
    assert load_comparisons(path).events


def test_seeding_leaves_out_weights_and_the_archive(tmp_path):
    from flywheel.cli import seed_files

    data = tmp_path / "data"
    for name in (
        "registry/registry.sqlite",
        "training/v1/state.json",
        "training/v1/adapter.tar.zst",
        "archive/old/pr.json",
        "events/opus.jsonl",
        "cycle/.DS_Store",
    ):
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        (data / name).write_text("x")
    names = [path.relative_to(data).as_posix() for path in seed_files(data)]
    assert names == ["events/opus.jsonl", "registry/registry.sqlite", "training/v1/state.json"]


def test_status_names_the_live_version_the_stage_and_the_spend(tmp_path):
    from datetime import UTC, datetime

    from typer.testing import CliRunner

    from flywheel import cli

    data = tmp_path / "data"
    CycleState(stage="audit", run="v2", log=["2026-12-26 06:01 v2 is live"]).save(
        data / "cycle" / "ceb" / "state.json"
    )
    ledger.record(data / "cycle" / "ledger.jsonl", "v2", "ceb", "training", 4.5, datetime.now(UTC))
    result = CliRunner().invoke(cli.app, ["status", "--data-dir", str(data)])
    assert result.exit_code == 0, result.output
    assert "live: none" in result.output
    assert "stage: audit (v2)" in result.output
    assert "$4.50 of $25.00" in result.output
    assert "flywheel remote sheet v2" in result.output
    assert "v2 is live" in result.output


def test_on_modal_the_serve_key_comes_from_its_secret(monkeypatch, tmp_path):
    from flywheel import cli

    monkeypatch.setattr(cli, "SERVE_KEY", tmp_path / "missing")
    monkeypatch.setenv("VLLM_API_KEY", "from-the-secret")
    assert cli._serve_key() == "from-the-secret"
    assert not (tmp_path / "missing").exists()
