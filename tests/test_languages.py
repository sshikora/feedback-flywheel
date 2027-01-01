"""Languages as config (decision 0025): the files, the move of the first language's
data, and a second language that never touches the first."""

import json
import shutil
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from flywheel import cli, languages, layout
from flywheel.cycle import ledger
from flywheel.cycle.config import CycleConfig, plan
from flywheel.cycle.run import CycleState, advance
from flywheel.ingest.comparisons import load_comparisons
from flywheel.prompts import translation_prompt
from flywheel.registry.store import NeedsMigration, Registry
from flywheel.schema import HumanRating, ModelRecord
from flywheel.storage import write_jsonl
from tests.factories import make_event
from tests.test_cycle import World, settings

REPO_LANGUAGES = Path(__file__).parent.parent / "configs" / "languages"
CYCLE = Path(__file__).parent.parent / "configs" / "cycle.toml"

# A new language needs only what makes it different from default.toml.
TEST_LANGUAGE = """\
code = "tst"
name = "Testish"
flores = "tst_Latn"
status = "live"
"""


@pytest.fixture
def two_languages(tmp_path, monkeypatch) -> Path:
    """The repository's languages, and a second live one."""
    directory = tmp_path / "languages"
    shutil.copytree(REPO_LANGUAGES, directory)
    (directory / "tst.toml").write_text(TEST_LANGUAGE)
    monkeypatch.setenv(languages.ENV, str(directory))
    return directory


def model(model_id: str, language: str, **overrides) -> ModelRecord:
    fields = {
        "id": model_id,
        "language": language,
        "base_model": "Qwen/Qwen3.5-9B",
        "method": "sft",
        "dataset_hash": "0" * 64,
        "run_config": f"configs/runs/{model_id}.toml",
        "run_config_hash": "1" * 64,
        "provider": "together",
        "cost_usd": 4.0,
        "status": "candidate",
        "created_at": datetime(2026, 12, 27, tzinfo=UTC),
    }
    return ModelRecord(**(fields | overrides))


def live(registry: Registry, *models: ModelRecord) -> None:
    for record in models:
        registry.register(record)
        registry.transition(record.id, "challenger", "passed the gate", {})


def invoke(*args: object) -> str:
    result = CliRunner().invoke(cli.app, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output
    return result.output


# --- the files ---


def test_cebuano_is_the_first_language_with_the_settings_it_had():
    known = languages.load(REPO_LANGUAGES)
    cebuano = known.get("ceb")
    assert known.first() is cebuano
    assert (cebuano.name, cebuano.flores, cebuano.status) == ("Cebuano", "ceb_Latn", "live")
    assert cebuano.source == "en" and known.name("en") == "English"
    settings = cebuano.settings
    assert settings.training_from == datetime(2026, 12, 25, 7, 3, tzinfo=UTC)
    assert (settings.min_new_votes, settings.monthly_usd) == (200, 25.0)
    assert (settings.min_judge_win_rate, settings.human_check) == (0.55, "after")
    assert sorted(cebuano.corpora) == ["bible-uedin", "tatoeba", "translatewiki"]
    assert [language.code for language in known.targets("live")] == ["ceb"]


def test_the_cycle_plan_for_cebuano_matches_what_it_ran_before():
    cebuano = plan(CycleConfig.from_toml(CYCLE), "ceb")
    assert cebuano.name_prefix == "qwen3.5-9b-sft-cycle"
    assert cebuano.eval_set == "flores200-devtest-en-ceb"
    assert cebuano.gate.guard_set == "flores200-dev-en-ceb"
    assert cebuano.description == (
        "English to Cebuano translation, LoRA SFT on the curated pairs and the votes "
        "cleared for training when the run started."
    )


def test_a_new_language_takes_the_defaults_and_its_own_names(two_languages):
    known = languages.load()
    testish = known.get("tst")
    assert not testish.first and testish.source == "en"
    assert testish.settings.human_check is True  # a speaker checks before release
    assert testish.settings.training_from is None  # no votes train until it is set
    assert [language.code for language in known.targets("live")] == ["ceb", "tst"]
    test_plan = plan(CycleConfig.from_toml(CYCLE), "tst")
    assert test_plan.name_prefix == "qwen3.5-9b-sft-cycle-tst"
    assert test_plan.gate.guard_set == "flores200-dev-en-tst"
    assert translation_prompt("Hi", "tst", "en").startswith(
        "Translate the following text from English to Testish."
    )


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("tst.toml", TEST_LANGUAGE + "first = true\n", "exactly one language"),
        ("xyz.toml", TEST_LANGUAGE, "name it tst.toml"),
        ("tst.toml", TEST_LANGUAGE.replace('"tst_Latn"', '"Testish"'), "flores"),
        ("tst.toml", TEST_LANGUAGE + 'source = "ceb"\n', "not a source language"),
        ("tst.toml", TEST_LANGUAGE + "[cycle]\nmin_judge_win_rate = 0.5\n", "min_judge"),
    ],
)
def test_a_bad_language_file_is_refused(tmp_path, name, text, message):
    directory = tmp_path / "languages"
    shutil.copytree(REPO_LANGUAGES, directory)
    (directory / name).write_text(text)
    with pytest.raises(ValueError, match=message):
        languages.load(directory)


def test_an_unknown_language_says_which_file_to_add():
    with pytest.raises(KeyError, match=r"configs/languages/xx\.toml"):
        languages.get("xx")


def test_votes_clear_for_training_by_each_languages_own_time(tmp_path):
    def item(item_id: str, target: str, voted: str) -> dict:
        return {
            "id": {"S": item_id},
            "createdAt": {"S": voted},
            "sourceText": {"S": "Hello"},
            "sourceLanguage": {"S": "en"},
            "targetLanguage": {"S": target},
            "candidates": {"L": [{"M": {"label": {"S": "A"}, "model": {"S": "GEMMA"},
                                         "translatedText": {"S": "x"}}}]},
            "vote": {"M": {"label": {"S": "A"}, "model": {"S": "GEMMA"},
                           "votedAt": {"S": voted}}},
        }  # fmt: skip

    path = tmp_path / "scan.json"
    items = [
        item("1", "ceb", "2026-12-26T00:00:00Z"),
        item("2", "tst", "2026-12-26T00:00:00Z"),
        item("3", "ceb", "2026-12-24T00:00:00Z"),
    ]
    path.write_text(json.dumps({"Items": items}))
    cutoff = {"ceb": datetime(2026, 12, 25, tzinfo=UTC)}
    cleared = {e.id: e.consent.training for e in load_comparisons(path, cutoff).events}
    assert cleared == {"cmp_1": True, "cmp_2": False, "cmp_3": False}


# --- the move of the first language's data ---


def legacy_data(data: Path) -> None:
    """A data directory as it was before 0025."""
    (data / "events").mkdir(parents=True)
    for name in ("comparisons.jsonl", "opus-tatoeba.jsonl", "teacher-wikinews.jsonl"):
        (data / "events" / name).write_text("")
    (data / "teacher").mkdir()
    (data / "teacher" / "wikinews.jsonl").write_text("")
    CycleState(log=["2026-12-26 06:00 0 new votes"]).save(data / "cycle" / "state.json")
    entry = {"at": "2026-12-05T00:00:00Z", "run": "v1", "kind": "training", "usd": 4.0}
    (data / "cycle" / "ledger.jsonl").write_text(json.dumps(entry) + "\n")
    registry = Registry(data / "registry" / "registry.sqlite")
    registry.register(model("v1", "ceb"))
    registry.close()
    db = sqlite3.connect(data / "registry" / "registry.sqlite")
    with db:
        db.execute("UPDATE models SET record = json_remove(record, '$.language')")
    db.close()


def test_old_data_is_refused_until_it_is_migrated(tmp_path):
    data = tmp_path / "data"
    legacy_data(data)
    with pytest.raises(NeedsMigration, match="flywheel migrate"):
        Registry(data / "registry" / "registry.sqlite")
    with pytest.raises(layout.NeedsMigration, match="flywheel migrate"):
        layout.require_migrated(data, "ceb")
    refused = CliRunner().invoke(cli.app, ["status", "--data-dir", str(data)])
    assert refused.exit_code != 0 and "flywheel migrate" in refused.output


def test_migrating_moves_the_first_languages_data_once(tmp_path):
    data = tmp_path / "data"
    legacy_data(data)
    shown = invoke("migrate", "--data-dir", data)
    assert "move events/opus-tatoeba.jsonl to events/ceb/opus-tatoeba.jsonl" in shown
    assert "Nothing was changed" in shown
    assert (data / "cycle" / "state.json").exists()

    invoke("migrate", "--yes", "--data-dir", data)
    assert sorted(p.name for p in (data / "events").glob("*.jsonl")) == ["comparisons.jsonl"]
    assert (data / "events" / "ceb" / "teacher-wikinews.jsonl").exists()
    assert (data / "teacher" / "ceb" / "wikinews.jsonl").exists()
    state = CycleState.load(layout.state_path(data, "ceb"))
    assert state.log == ["2026-12-26 06:00 0 new votes"]
    december = datetime(2026, 12, 25, tzinfo=UTC)
    assert ledger.spent_in_month(layout.ledger_path(data), december, "ceb") == 4.0
    registry = Registry(data / "registry" / "registry.sqlite")
    assert registry.get("v1").language == "ceb"
    registry.close()

    assert layout.pending(data, "ceb") == []
    assert "nothing to migrate" in invoke("migrate", "--yes", "--data-dir", data)
    assert "live: none" in invoke("status", "--data-dir", data)


# --- a second language never touches the first ---


def test_promoting_and_rolling_back_a_second_language_leaves_cebuano_live(tmp_path):
    registry = Registry(tmp_path / "registry.sqlite")
    live(registry, model("ceb-1", "ceb"))
    live(registry, model("tst-1", "tst"))
    assert registry.get("ceb-1").status == "challenger"
    assert registry.live("tst").id == "tst-1"

    live(registry, model("tst-2", "tst"))
    assert registry.get("tst-1").status == "retired"
    assert registry.live("ceb").id == "ceb-1"

    restored = registry.rollback("tst-2", "audit failed: human", {})
    assert restored is not None and restored.id == "tst-1"
    assert registry.rollback("tst-1", "audit failed: human", {}) is None
    assert registry.live("tst") is None
    assert registry.live("ceb").id == "ceb-1"
    assert [c.model_id for c in registry.history() if c.model_id.startswith("ceb")] == [
        "ceb-1",
        "ceb-1",
    ]
    assert registry.languages() == ["ceb", "tst"]
    registry.close()


def test_a_failed_audit_in_a_second_language_redeploys_with_cebuano_unchanged(
    tmp_path, two_languages, no_real_deploys
):
    from flywheel.cycle import configs

    data = tmp_path / "data"
    registry = Registry(data / "registry" / "registry.sqlite")
    live(registry, model("ceb-1", "ceb"), model("tst-1", "tst"), model("tst-2", "tst"))
    registry.close()
    test_plan = plan(CycleConfig.from_toml(CYCLE), "tst")
    configs.write_all(data / "cycle" / "configs", test_plan, "tst-2", "a" * 64, "tst-1")
    rows = [
        HumanRating(
            segment_id=f"s{i}",
            model_id=model_id,
            rater_id="speaker-1",
            round="audit-tst-2",
            adequacy=score,
            fluency=score,
        )
        for i in range(50)
        for model_id, score in (("flywheel/tst-2", 2), ("flywheel/tst-1", 5))
    ]
    write_jsonl(data / "ratings" / "audit-tst-2" / "ratings-speaker-1.jsonl", rows)
    output = invoke("audit", "decide", "tst-2", "--data-dir", data)
    assert "tst-1 is live again" in output
    assert no_real_deploys == ["ceb:ceb-1,tst:tst-1"]
    registry = Registry(data / "registry" / "registry.sqlite")
    assert (registry.live("ceb").id, registry.live("tst").id) == ("ceb-1", "tst-1")
    registry.close()


def test_the_endpoint_serves_every_languages_live_version(tmp_path, two_languages, no_real_deploys):
    registry = Registry(tmp_path / "registry" / "registry.sqlite")
    live(registry, model("tst-1", "tst"))
    registry.close()
    shown = invoke("serve", "deploy", "--data-dir", tmp_path)
    assert "tst: tst-1" in shown and "(merged)" in shown and "Nothing was deployed" in shown
    assert no_real_deploys == []

    registry = Registry(tmp_path / "registry" / "registry.sqlite")
    live(registry, model("ceb-1", "ceb"))
    registry.close()
    shown = invoke("serve", "deploy", "--data-dir", tmp_path)
    assert "ceb: ceb-1" in shown and "tst: tst-1" in shown and "(adapters)" in shown


def test_each_language_has_its_own_stage_and_cap_in_one_budget(tmp_path, two_languages):
    data = tmp_path / "data"
    CycleState(stage="audit", run="ceb-2").save(layout.state_path(data, "ceb"))
    CycleState(log=["2026-12-27 06:00 3 new votes"]).save(layout.state_path(data, "tst"))
    now = datetime.now(UTC)
    ledger.record(layout.ledger_path(data), "ceb-2", "ceb", "training", 4.5, now)
    ledger.record(layout.ledger_path(data), "tst-1", "tst", "training", 2.0, now)
    output = invoke("status", "--data-dir", data)
    assert "spent this month: $6.50 of $25.00" in output
    cebuano, testish = output.split("Testish (tst)")
    assert "stage: audit (ceb-2)" in cebuano and "$4.50 of $25.00" in cebuano
    assert "stage: idle" in testish and "$2.00 of $25.00" in testish
    assert "3 new votes" in testish


def test_a_pass_covers_each_live_language_with_its_own_state(tmp_path, two_languages):
    data = tmp_path / "data"
    write_jsonl(data / "events" / "ceb" / "opus-tatoeba.jsonl", [make_event("c1")])
    output = invoke("cycle", "--data-dir", data)
    assert "ceb: 0 new votes and picks cleared for training, 200 needed" in output
    assert "tst: 0 new votes and picks cleared for training, 200 needed" in output
    assert output.count("train ") == 1  # curated once for both
    for code in ("ceb", "tst"):
        assert CycleState.load(layout.state_path(data, code)).stage == "idle"
    only = invoke("cycle", "--language", "tst", "--data-dir", data)
    assert "ceb:" not in only and "tst: stage idle" in only


def test_a_language_waits_at_its_own_cap_while_the_shared_budget_has_room(tmp_path):
    world = World(spent=10.0)
    capped = replace(world.steps(), spent_on_language=lambda: 10.0)
    run_settings = settings()
    run_settings.language_usd = 12.0
    state = advance(tmp_path / "state.json", capped, run_settings)
    assert "of this language's $12.00 spent" in state.log[-1]
    assert "estimate" not in world.calls


def test_a_language_without_its_own_cutoff_trains_from_an_hour_after_it_went_live(
    tmp_path, two_languages, monkeypatch
):
    from datetime import timedelta

    data = tmp_path / "data"
    assert "tst" not in cli._training_from(data)  # nothing registered yet

    registry = Registry(data / "registry" / "registry.sqlite")
    registry.register(model("tst-1", "tst"))
    registry.close()
    assert "tst" not in cli._training_from(data)  # a candidate isn't live

    registry = Registry(data / "registry" / "registry.sqlite")
    registry.transition("tst-1", "challenger", "passed the gate", {})
    live(registry, model("ceb-1", "ceb"))
    went_live = registry.history("tst-1")[-1].at
    registry.close()
    found = cli._training_from(data)
    assert found["ceb"] == datetime(2026, 12, 25, 7, 3, tzinfo=UTC)  # its own, as written
    assert found["tst"] == max(went_live + timedelta(hours=1), cli.PRIVACY_COVERS_EVERY_LANGUAGE)
    assert found["tst"] >= went_live + timedelta(hours=1)

    # Never before the privacy page covered every language.
    later = went_live + timedelta(days=30)
    monkeypatch.setattr(cli, "PRIVACY_COVERS_EVERY_LANGUAGE", later)
    assert cli._training_from(data)["tst"] == later

    # A later version going live doesn't move the cutoff.
    registry = Registry(data / "registry" / "registry.sqlite")
    live(registry, model("tst-2", "tst"))
    registry.close()
    monkeypatch.setattr(cli, "PRIVACY_COVERS_EVERY_LANGUAGE", datetime(2027, 1, 1, tzinfo=UTC))
    assert cli._training_from(data)["tst"] == went_live + timedelta(hours=1)
