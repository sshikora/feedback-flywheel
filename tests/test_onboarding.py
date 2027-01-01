"""Adding a language (decision 0025, step 3): the command, the stages, the rules, and a
new language carried from `language add` to a decided round 1 with no hand steps."""

import io
import json
import random
import shutil
import tarfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from flywheel import cli, languages, layout
from flywheel.cycle import configs, ledger
from flywheel.cycle.config import CycleConfig
from flywheel.cycle.onboarding import (
    OnboardingState,
    Round1,
    Settings,
    Steps,
    advance,
    judge_agreement,
    teacher_adequacy,
)
from flywheel.evals import metrics
from flywheel.ingest import flores, teacher
from flywheel.raters.store import RaterStore
from flywheel.schema import (
    EvalSegment,
    HumanRating,
    JudgeVerdict,
    SourceText,
    TranslationRecord,
)
from flywheel.storage import append_jsonl, write_jsonl
from flywheel.train.together import Estimate
from tests.test_raters import FakeApp

REPO_LANGUAGES = Path(__file__).parent.parent / "configs" / "languages"
CYCLE = Path(__file__).parent.parent / "configs" / "cycle.toml"
RULES = CycleConfig.from_toml(CYCLE).onboarding
runner = CliRunner()


# --- the stages, with fake work ---


class World:
    """Fake work behind each stage, counting what was called."""

    def __init__(self, headroom: float = 12.0, adequacy: float = 4.7) -> None:
        self.calls: list[str] = []
        self.spent: list[tuple[str, float]] = []
        self.headroom_value = headroom
        self.adequacy = adequacy
        self.app = True
        self.finished = False
        self.closed = False
        self.agreement = (60, 50)
        self.first: tuple[str, str] = ("waiting", "training tst-1")

    def steps(self) -> Steps:
        def call(name: str, result: object = None):  # type: ignore[no-untyped-def]
            def run():  # type: ignore[no-untyped-def]
                self.calls.append(name)
                return result

            return run

        def publish() -> tuple[bool, str]:
            self.calls.append("publish")
            return (True, "two rounds") if self.app else (False, "the rater app isn't deployed")

        def collect() -> Round1 | str:
            self.calls.append("collect")
            if not self.finished:
                return "a speaker to finish onboard-tst-baseline"
            interval = metrics.Interval(self.adequacy, self.adequacy - 0.2, self.adequacy + 0.2)
            return Round1(interval, *self.agreement)

        def close() -> None:
            self.closed = True

        def first_version() -> tuple[str, str]:
            self.calls.append("first")
            return self.first

        return Steps(
            prepare=call("prepare"),
            baseline=call("baseline"),
            headroom=lambda: self.headroom_value,
            teacher=call("teacher"),
            publish_round1=publish,
            collect_round1=collect,
            close_round1=close,
            first_version=first_version,  # type: ignore[arg-type]
            spent_this_month=lambda: sum(usd for _, usd in self.spent),
            spent_on_language=lambda: sum(usd for _, usd in self.spent),
            record_spend=lambda kind, usd: self.spent.append((kind, usd)),
        )


def settings(spend: bool = True, monthly: float = 25.0, cap: float = 25.0) -> Settings:
    return Settings(rules=RULES, monthly_usd=monthly, language_usd=cap, spend=spend)


def test_without_spending_allowed_it_stops_before_the_baseline(tmp_path):
    world = World()
    state = advance(tmp_path / "o.json", world.steps(), settings(spend=False))
    assert state.stage == "baseline"
    assert world.calls == ["prepare"]
    assert world.spent == []


def test_a_language_goes_from_its_file_to_live_across_passes(tmp_path):
    world, path = World(), tmp_path / "o.json"
    state = advance(path, world.steps(), settings())
    assert state.stage == "round1" and state.published
    assert world.calls == ["prepare", "baseline", "teacher", "publish", "collect"]
    assert world.spent == [("baseline", RULES.baseline_usd), ("teacher", RULES.teacher_usd)]
    assert state.headroom_chrf == 12.0

    # Round 1 is published once; later passes only collect.
    advance(path, world.steps(), settings())
    assert world.calls[-1] == "collect" and world.calls.count("publish") == 1

    world.finished = True
    state = advance(path, world.steps(), settings())
    assert state.stage == "first"
    assert world.closed and world.calls[-1] == "first"  # the first version starts at once
    assert state.judge is not None and state.judge.trusted and state.judge.pairs == 60
    assert state.teacher_adequacy is not None and state.teacher_adequacy.value == 4.7
    # The first version's wait is the cycle's to log, not this state's.
    log = len(state.log)
    found = settings()
    advance(path, world.steps(), found)
    assert found.messages == ["first version: training tst-1"]
    assert len(OnboardingState.load(path).log) == log

    world.first = ("live", "tst-1")
    state = advance(path, world.steps(), settings())
    assert state.stage == "live" and "tst-1, is live" in state.log[-1]
    calls = len(world.calls)
    found = settings()
    advance(path, world.steps(), found)
    assert found.messages == ["live; the cycle carries it"] and len(world.calls) == calls


def test_a_first_version_that_fails_the_gate_stops_the_language(tmp_path):
    world = World()
    world.finished, world.first = True, ("failed", "tst-1")
    state = advance(tmp_path / "o.json", world.steps(), settings())
    assert state.stage == "stopped"
    assert "first version, tst-1, failed the gate" in (state.reason or "")


def test_a_base_close_to_the_app_models_stops_with_a_reason(tmp_path):
    world = World(headroom=3.2)
    state = advance(tmp_path / "o.json", world.steps(), settings())
    assert state.stage == "stopped"
    assert "3.20 chrF++" in (state.reason or "")
    assert "teacher" not in world.calls


def test_a_teacher_that_fails_the_speaker_stops_the_language(tmp_path):
    world = World(adequacy=3.9)
    world.finished = True
    state = advance(tmp_path / "o.json", world.steps(), settings())
    assert state.stage == "stopped"
    assert "teacher's pairs scored 3.90" in (state.reason or "")
    assert world.closed


@pytest.mark.parametrize(
    ("pairs", "agreed", "trusted"), [(60, 45, True), (60, 44, False), (29, 29, False)]
)
def test_the_judge_is_trusted_at_75_percent_over_30_pairs(tmp_path, pairs, agreed, trusted):
    world = World()
    world.finished, world.agreement = True, (pairs, agreed)
    state = advance(tmp_path / "o.json", world.steps(), settings())
    assert state.stage == "first"
    assert state.judge is not None and state.judge.trusted is trusted


def test_spending_stays_inside_the_budget_and_the_language_cap(tmp_path):
    world = World()
    state = advance(tmp_path / "o.json", world.steps(), settings(cap=2.0))
    assert state.stage == "baseline" and world.spent == []
    world = World()
    state = advance(tmp_path / "p.json", world.steps(), settings(cap=3.5))
    assert state.stage == "teacher"
    assert world.spent == [("baseline", RULES.baseline_usd)]


def test_without_the_rater_app_round_1_waits(tmp_path):
    world = World()
    world.app = False
    state = advance(tmp_path / "o.json", world.steps(), settings())
    assert state.stage == "round1" and not state.published
    assert "isn't deployed" in state.log[-1]


# --- the rules ---


def rated(model: str, segment: str, adequacy: int, check: str | None = None) -> HumanRating:
    return HumanRating(
        segment_id=segment,
        model_id=model,
        rater_id="tst-rater-1",
        round="r",
        adequacy=adequacy,
        fluency=4,
        check=check,  # type: ignore[arg-type]
    )


def segment(index: int) -> EvalSegment:
    return EvalSegment(
        id=f"flores200:devtest:en-tst:{index}",
        corpus="flores200",
        split="devtest",
        src_lang="en",
        tgt_lang="tst",
        source=f"Sentence {index}.",
        reference=f"Tudling {index}.",
    )


def verdicts(seg: EvalSegment, base: str, other: str, winners: tuple[str, str]):
    found = {}
    for (first, second), winner in zip(((base, other), (other, base)), winners, strict=True):
        found[(seg.id, first, second)] = JudgeVerdict(
            segment_id=seg.id, first=first, second=second, winner=winner
        )
    return found


def test_the_judge_agrees_only_when_both_orders_pick_the_speakers_side():
    base, other = "q/base", "g/app"
    segments = [segment(i) for i in range(4)]
    outputs = {(m, s.id): f"{m} {s.id}" for m in (base, other) for s in segments}
    ratings = []
    for s in segments:
        ratings += [rated(base, s.id, 2), rated(other, s.id, 5)]
    found = {}
    found |= verdicts(segments[0], base, other, (other, other))  # agrees
    found |= verdicts(segments[1], base, other, (base, base))  # disagrees
    found |= verdicts(segments[2], base, other, (base, other))  # split: counts against
    # segments[3] has no verdict, so it is left out
    pairs, agreed = judge_agreement(ratings, base, [other], segments, outputs, found)
    assert (pairs, agreed) == (3, 1)


def test_equal_scores_and_equal_answers_are_left_out():
    base, other = "q/base", "g/app"
    segments = [segment(0), segment(1)]
    outputs = {(base, segments[0].id): "same", (other, segments[0].id): "same"}
    outputs |= {(base, segments[1].id): "a", (other, segments[1].id): "b"}
    ratings = [rated(base, segments[0].id, 2), rated(other, segments[0].id, 5)]
    ratings += [rated(base, segments[1].id, 4), rated(other, segments[1].id, 4)]
    found = verdicts(segments[1], base, other, (other, other))
    assert judge_agreement(ratings, base, [other], segments, outputs, found) == (0, 0)


def test_teacher_adequacy_averages_each_pair_and_skips_the_checks():
    ratings = [rated("t", "e1", 5), rated("t", "e1", 3), rated("t", "e2", 4)]
    ratings.append(rated("check:reference", "g", 1, check="good"))
    found = teacher_adequacy(ratings, 500, "seed")
    assert found is not None and found.value == pytest.approx(4.0)
    assert teacher_adequacy([], 500, "seed") is None


# --- the command and a full dry run ---


def flores_archive(path: Path, code: str) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for split in flores.SPLITS:
            data = b"line\n"
            info = tarfile.TarInfo(f"./flores200_dataset/{split}/{code}.{split}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.fixture
def language_dir(tmp_path, monkeypatch) -> Path:
    directory = tmp_path / "languages"
    shutil.copytree(REPO_LANGUAGES, directory)
    monkeypatch.setenv(languages.ENV, str(directory))
    archive = flores_archive(tmp_path / "flores.tar.gz", "tst_Latn")
    monkeypatch.setattr(cli.flores, "fetch_archive", lambda cache_dir: archive)
    yield directory
    languages.reload()


def add(*extra: str):  # type: ignore[no-untyped-def]
    return runner.invoke(
        cli.app,
        ["language", "add", "tst", "--name", "Testish", "--flores", "tst_Latn", *extra],
    )


def test_language_add_shows_the_cost_and_writes_only_with_yes(language_dir):
    result = add()
    assert result.exit_code == 0, result.output
    assert f"up to ${RULES.baseline_usd:.2f}" in result.output
    assert "Nothing was written" in result.output
    assert not (language_dir / "tst.toml").exists()

    result = add("--yes")
    assert result.exit_code == 0, result.output
    found = languages.load().target("tst")
    assert (found.status, found.name, found.flores, found.source) == (
        "onboarding",
        "Testish",
        "tst_Latn",
        "en",
    )
    assert found.settings.training_from is None  # votes train only from after it goes live
    assert "already exists" in add("--yes").output


def test_language_add_refuses_what_flores_lacks(language_dir):
    result = runner.invoke(
        cli.app, ["language", "add", "zzz", "--name", "Nowhere", "--flores", "zzz_Latn", "--yes"]
    )
    assert result.exit_code != 0
    assert "no dev split" in result.output
    assert not (language_dir / "zzz.toml").exists()


APP_MODELS = [model.id for model in RULES.app_models]


def sentence(seed: str) -> str:
    """Words drawn at random, so no two sentences are near duplicates for curation."""
    draw = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    words = ["".join(draw.choices(letters, k=draw.randint(3, 8))) for _ in range(8)]
    return " ".join(words).capitalize() + "."


def fake_world(data: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Every paid call replaced: the app's models answer like the reference, the base
    model badly, the judge prefers the app's models, and the teacher answers everything."""
    dev = [segment(i).model_copy(update={"id": f"flores200:dev:en-tst:{i}", "split": "dev"})
           for i in range(20)]  # fmt: skip
    devtest = [
        segment(i).model_copy(update={"source": f"The council met on day {i}.",
                                      "reference": f"Nagtigom ang konseho sa adlaw {i}."})
        for i in range(60)
    ]  # fmt: skip
    write_jsonl(data / "eval" / "flores200-dev-en-tst.jsonl", dev)
    write_jsonl(data / "eval" / "flores200-devtest-en-tst.jsonl", devtest)
    for corpus in cli.TEACHER_SOURCES:
        texts = [
            SourceText(id=f"{corpus}:{i}", corpus=corpus, document=None,
                       text=sentence(f"{corpus}:{i}"))
            for i in range(80)
        ]  # fmt: skip
        write_jsonl(data / "sources" / f"{corpus}.jsonl", texts)
    for key in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.setenv(key, "test")

    def good(settings: cli.EvalConfig, role: str) -> bool:
        """The app's models beat the base; a trained first version beats the base."""
        return role == ("base" if settings.purpose == "candidate" else "compare")

    def translate(config, limit, yes, data_dir):  # type: ignore[no-untyped-def]
        settings = cli.EvalConfig.from_toml(config)
        records = [
            TranslationRecord(
                segment_id=s.id,
                model_id=m.id,
                output=s.reference if good(settings, m.role) else f"wala {s.id}",
                cost_usd=0.001,
            )
            for s in cli._load_segments(settings, data_dir)
            for m in settings.models
        ]
        path = cli._run_dir(settings, data_dir) / "translations.jsonl"
        path.unlink(missing_ok=True)
        append_jsonl(path, records)

    def judge(config, yes, data_dir):  # type: ignore[no-untyped-def]
        settings = cli.EvalConfig.from_toml(config)
        base = settings.model_ids("base")[0]
        found = [
            JudgeVerdict(
                segment_id=s.id,
                first=first,
                second=second,
                winner=base if settings.purpose == "candidate" else other,
            )
            for s in cli._load_segments(settings, data_dir)
            for other in settings.model_ids("compare")
            for first, second in ((base, other), (other, base))
        ]
        write_jsonl(cli._run_dir(settings, data_dir) / "verdicts.jsonl", found)

    def teach(name, tgt, max_cost_usd, yes, data_dir):  # type: ignore[no-untyped-def]
        texts = cli.read_jsonl(data_dir / "sources" / f"{name}.jsonl", SourceText)
        records = {
            (teacher.TEACHER, t.id): TranslationRecord(
                segment_id=t.id, model_id=teacher.TEACHER, output=sentence(f"teacher:{t.id}")
            )
            for t in texts
        }
        cli._store_events(
            teacher.to_events(texts, records, tgt), teacher.source_name(name), data_dir, tgt
        )

    monkeypatch.setattr(cli, "eval_translate", translate)
    monkeypatch.setattr(cli, "eval_judge", judge)
    monkeypatch.setattr(cli, "ingest_teacher", teach)
    monkeypatch.setattr(cli, "_together", lambda: FakeTogether())


class FakeTogether:
    """Training that takes the file, prices it at $3 and finishes at once."""

    def upload(self, path: Path) -> str:
        assert path.read_text().strip()  # the teacher's pairs, in the app's prompt
        return "file-1"

    def file_status(self, file_id: str) -> tuple[str, dict[str, object]]:
        return "COMPLETED", {}

    def estimate(self, request: object) -> Estimate:
        return Estimate(total_usd=3.0, allowed=True, limit_usd=None, train_tokens=1000)

    def create(self, request: object) -> str:
        return "ft-1"

    def job(self, job_id: str) -> dict[str, object]:
        return {"status": "completed"}

    def delete_file(self, file_id: str) -> None:
        pass


def speaker_scores(store: RaterStore, token: str, data: Path, *rounds: str) -> None:
    """A careful speaker: everything but the untrained base model scores well."""
    keys = {}
    for name in rounds or cli._onboarding_rounds("tst"):
        keys[name] = json.loads((data / "ratings" / name / "key.json").read_text())
    rater = store.rater(token)
    assert rater is not None
    store.accept_terms(rater.id)
    while (task := store.next_task(rater)) is not None:
        entry = keys[task.round][task.row]
        if entry["check"] == "wrong":
            adequacy = 1
        elif entry["model_id"] in (RULES.base, configs.BASE_ID):
            adequacy = 2
        else:
            adequacy = 5
        store.submit(rater, task.round, task.row, adequacy, 4)


def test_a_new_language_goes_from_its_file_to_live_with_no_hand_steps(
    language_dir, tmp_path, monkeypatch, no_real_deploys
):
    data = tmp_path / "data"
    fake_world(data, monkeypatch)
    store = RaterStore(tmp_path / "raters.sqlite")
    app = FakeApp(store)
    monkeypatch.setattr(cli, "_rater_app", lambda: app)
    picked: list[str] = []  # pick rounds have their own tests, in test_picks
    monkeypatch.setattr(
        cli, "_picks_step", lambda each, data_dir, spend: picked.append(each.code) or []
    )

    assert add("--yes").exit_code == 0

    def cycle(*extra: str) -> str:
        args = ["cycle", "--language", "tst", "--data-dir", str(data), "--config", str(CYCLE)]
        result = runner.invoke(cli.app, [*args, *extra])
        assert result.exit_code == 0, result.output
        return result.output

    assert "the baseline would spend up to $3.00" in cycle()
    assert ledger.spent_in_month(layout.ledger_path(data)) == 0

    out = cycle("--yes")
    assert "round 1 is out" in out
    assert [name for name, _, _ in app.published] == list(cli._onboarding_rounds("tst"))
    baseline_rows, teacher_rows = (len(rows) for _, _, rows in app.published)
    assert baseline_rows == RULES.rating_sentences * (len(APP_MODELS) + 1) + 10
    assert teacher_rows == RULES.teacher_sample + 2 * RULES.teacher_checks
    assert ledger.spent_in_month(layout.ledger_path(data), language="tst") == pytest.approx(4.0)
    # No model id reaches the app.
    published = json.dumps([rows for _, _, rows in app.published])
    assert all(model not in published for model in [*APP_MODELS, RULES.base, teacher.TEACHER])

    assert "waiting: a speaker to finish onboard-tst-baseline" in cycle("--yes")

    _, token = store.invite("tst")
    speaker_scores(store, token, data)
    out = cycle("--yes")
    assert "round 1 passed" in out
    state = OnboardingState.load(layout.onboarding_path(data, "tst"))
    assert state.stage == "first"
    assert state.judge is not None and state.judge.trusted
    assert state.judge.pairs == RULES.rating_sentences * len(APP_MODELS)
    assert state.teacher_adequacy is not None and state.teacher_adequacy.value == 5.0
    assert all(store.collect(name).complete for name in cli._onboarding_rounds("tst"))

    # The same pass started the first version, on the teacher's pairs, with no votes.
    # Fake training finishes at once, so it was also evaluated, and the gate waits for
    # the speaker's check before release.
    run = "qwen3.5-9b-sft-cycle-tst-1"
    assert f"started {run} on 0 new votes, $3.00 to train, against the base model" in out
    human = configs.RunPaths.under(data / "cycle" / "configs", run)
    assert "human_check = true" in human.run.read_text()  # every first version gets the check
    assert f"round gate-{run} in the rater app" in out
    assert f"tst: first version: {run} is waiting on a gate check" in out
    assert no_real_deploys == []
    task = store.next_task(store.rater(token))  # type: ignore[arg-type]
    assert task is not None and task.round == f"gate-{run}"
    ((name, language, rows),) = [p for p in app.published if p[0].startswith("gate-")]
    assert (name, language) == (f"gate-{run}", "tst")
    assert run not in json.dumps(rows) and configs.BASE_ID not in json.dumps(rows)

    speaker_scores(store, token, data, f"gate-{run}")
    out = cycle("--yes")
    assert f"{run} passed the gate, with a speaker's check, and is live" in out
    assert no_real_deploys == [f"tst:{run}"]  # served by the shared endpoint
    state = OnboardingState.load(layout.onboarding_path(data, "tst"))
    assert state.stage == "live"
    assert store.collect(f"gate-{run}").complete
    spent = ledger.spent_in_month(layout.ledger_path(data), language="tst")
    assert spent == pytest.approx(4.0 + 3.0 + CycleConfig.from_toml(CYCLE).budget.eval_usd)

    # From here the cycle carries it like any live language: it waits for votes, and
    # keeps a pick round open for its speaker.
    picked.clear()
    out = cycle("--yes")
    assert "tst: 0 new votes and picks cleared for training, 200 needed" in out
    assert picked == ["tst"]
    status = runner.invoke(
        cli.app, ["status", "--data-dir", str(data), "--config", str(CYCLE)]
    ).output
    assert f"live: {run}" in status and "onboarding: at live" in status
