"""The `flywheel` command line. Each stage reads and writes files under --data-dir."""

import hashlib
import json
import os
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import anthropic
import httpx
import typer

from flywheel import languages, layout
from flywheel.curate.config import CurationConfig
from flywheel.curate.leakage import LeakageIndex
from flywheel.curate.pipeline import curate as run_curation
from flywheel.cycle.config import CycleConfig, LanguagePlan
from flywheel.datasets import builders, snapshot
from flywheel.datasets.config import DatasetConfig
from flywheel.evals import hosted, rating, report
from flywheel.evals import judge as judging
from flywheel.evals import translate as translating
from flywheel.evals.config import EvalConfig, ModelSpec
from flywheel.ingest import comparisons, flores, jsonl, opus, sources, teacher
from flywheel.promote import gate
from flywheel.raters import client as rater_client
from flywheel.raters import picks
from flywheel.raters import report as rater_report
from flywheel.registry.card import render_card as render_model_card
from flywheel.registry.store import NeedsMigration, Registry
from flywheel.schema import (
    CuratedEvent,
    EvalSegment,
    FeedbackEvent,
    HumanRating,
    ModelRecord,
    SourceText,
)
from flywheel.schema.export import stale_schemas, write_schemas
from flywheel.schema.registry import LIVE as LIVE_STATUSES
from flywheel.scrub import scrub_events
from flywheel.serve import live
from flywheel.storage import append_jsonl, read_jsonl, write_json, write_jsonl
from flywheel.text import normalize_text
from flywheel.train import run as training
from flywheel.train.config import RunConfig, config_hash
from flywheel.train.together import TERMINAL as TERMINAL_STATUSES
from flywheel.train.together import Together, TogetherError

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
ingest_app = typer.Typer(
    no_args_is_help=True, help="Load a source into scrubbed, canonical records."
)
app.add_typer(ingest_app, name="ingest")
eval_app = typer.Typer(no_args_is_help=True, help="Run models and the judge over an eval set.")
app.add_typer(eval_app, name="eval")
rate_app = typer.Typer(no_args_is_help=True, help="Blind human rating by spreadsheet.")
app.add_typer(rate_app, name="rate")
build_app = typer.Typer(no_args_is_help=True, help="Build training datasets from curated events.")
app.add_typer(build_app, name="build")
registry_app = typer.Typer(no_args_is_help=True, help="Trained models, their status and cards.")
app.add_typer(registry_app, name="registry")
train_app = typer.Typer(no_args_is_help=True, help="Fine-tune through Together AI.")
app.add_typer(train_app, name="train")
serve_app = typer.Typer(no_args_is_help=True, help="Serve a trained model on Modal.")
app.add_typer(serve_app, name="serve")

DataDir = Annotated[Path, typer.Option(help="Where pipeline data lives. Never committed.")]
Config = Annotated[Path, typer.Option(help="An eval TOML file.")]
Confirm = Annotated[
    bool, typer.Option("--yes", help="Spend money. Without it, only show the plan.")
]


def _store_events(
    events: list[FeedbackEvent], name: str, data_dir: Path, language: str | None = None
) -> None:
    """Under events/, or under the language's own folder for an import into one language."""
    scrubbed = scrub_events(events)
    folder = layout.events_dir(data_dir, language) if language else data_dir / "events"
    write_jsonl(folder / f"{name}.jsonl", scrubbed.events)
    typer.echo(
        f"stored {len(scrubbed.events)} events "
        f"({scrubbed.redacted} redacted, {scrubbed.dropped_for_secrets} dropped for secrets)"
    )


@ingest_app.command("jsonl")
def ingest_jsonl(path: Path, name: str = "jsonl", data_dir: DataDir = Path("data")) -> None:
    """Import a file of FeedbackEvent records."""
    _store_events(jsonl.load_events(path), name, data_dir)


@ingest_app.command("comparisons")
def ingest_comparisons(
    path: Path,
    data_dir: DataDir = Path("data"),
    training_from: Annotated[
        datetime | None,
        typer.Option(
            help="One time, in UTC, for every language in the export, in place of each "
            "language's `training_from`: its own in configs/languages, or for a language "
            "added with `language add`, an hour after its first version went live. Only "
            "votes from then on may train. A language with neither has none cleared."
        ),
    ] = None,
) -> None:
    """Import an export of the translation app's comparisons table."""
    if training_from is not None and training_from.tzinfo is None:
        training_from = training_from.replace(tzinfo=UTC)
    _import_comparisons(path, data_dir, training_from or _training_from(data_dir))


# When the app's privacy page began covering every language with a house model:
# the deploy of ai-translation-app PR #51 finished at 17:39:47 UTC (docs/decisions/0025).
PRIVACY_COVERS_EVERY_LANGUAGE = datetime(2027, 1, 1, 17, 40, tzinfo=UTC)
# The page promises no vote trains from before a language's model first answered in
# comparisons. The app rereads the list of live languages every 10 minutes, so votes
# count from an hour after the first version went live.
AFTER_FIRST_LIVE = timedelta(hours=1)


def _training_from(data_dir: Path | None = None) -> dict[str, datetime]:
    """When each target language's votes may start to train.

    A language's own `training_from` in configs/languages holds as written, as
    Cebuano's does. A language without one may train on votes from an hour after its
    first version went live, and never before the privacy page covered every language.
    Before any version of it is live, none of its votes may train.
    """
    found = {
        language.code: language.settings.training_from
        for language in languages.load().targets()
        if language.settings.training_from
    }
    if data_dir is None or not (data_dir / "registry" / "registry.sqlite").exists():
        return found
    registry = _registry(data_dir)
    try:
        first_live: dict[str, datetime] = {}
        for change in registry.history():
            if change.to_status not in LIVE_STATUSES:
                continue
            code = registry.get(change.model_id).language
            if code not in first_live or change.at < first_live[code]:
                first_live[code] = change.at
    finally:
        registry.close()
    for language in languages.load().targets():
        if language.code in found or language.code not in first_live:
            continue
        found[language.code] = max(
            first_live[language.code] + AFTER_FIRST_LIVE, PRIVACY_COVERS_EVERY_LANGUAGE
        )
    return found


def _import_comparisons(path: Path, data_dir: Path, training_from: Any) -> None:
    result = comparisons.load_comparisons(path, training_from)
    for reason, count in sorted(result.skipped.items()):
        typer.echo(f"skipped {count} ({reason})")
    cleared = sum(event.consent.training for event in result.events)
    typer.echo(f"{cleared} of {len(result.events)} votes cleared for training")
    _store_events(result.events, "comparisons", data_dir)


LanguageArgument = Annotated[
    str, typer.Argument(help="A target language's code, with a file in configs/languages.")
]


def _target(code: str) -> languages.Language:
    try:
        return languages.load().target(code)
    except (KeyError, ValueError) as err:
        raise typer.BadParameter(str(err).strip("'\"")) from None


def _first() -> str:
    return languages.load().first().code


def _require_migrated(data_dir: Path) -> None:
    try:
        layout.require_migrated(data_dir, _first())
    except layout.NeedsMigration as err:
        raise typer.BadParameter(str(err)) from None


@ingest_app.command("flores")
def ingest_flores(
    tgt: LanguageArgument,
    split: str = "devtest",
    data_dir: DataDir = Path("data"),
    cache_dir: Annotated[Path, typer.Option(help="Where the download is kept.")] = Path(".cache"),
) -> None:
    """Download FLORES-200 and store one split into a language as an eval set."""
    language = _target(tgt)
    src = language.source or ""
    segments = flores.load_segments(flores.fetch_archive(cache_dir), src, tgt, split)
    write_jsonl(data_dir / "eval" / f"{language.eval_set(split)}.jsonl", segments)
    typer.echo(f"stored {len(segments)} {split} segments for {language.pair}")


@ingest_app.command("opus")
def ingest_opus(
    corpus: Annotated[str, typer.Argument(help="A corpus pinned in the language's file.")],
    tgt: LanguageArgument,
    data_dir: DataDir = Path("data"),
    cache_dir: Annotated[Path, typer.Option(help="Where the download is kept.")] = Path(".cache"),
) -> None:
    """Download a human-translated OPUS corpus and store its pairs as training events."""
    _target(tgt)
    _require_migrated(data_dir)
    try:
        spec = opus.corpus(corpus, tgt)
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    result = opus.load_events(opus.fetch_archive(corpus, tgt, cache_dir), corpus, tgt)
    for reason, count in sorted(result.skipped.items()):
        typer.echo(f"skipped {count} ({reason})")
    typer.echo(f"{spec.opus_name} {spec.version}, {spec.license}. {spec.attribution}")
    _store_events(result.events, opus.source_name(corpus), data_dir, tgt)


@ingest_app.command("source")
def ingest_source(
    name: Annotated[str, typer.Argument(help=f"One of: {', '.join(sources.SOURCES)}.")],
    size: Annotated[int, typer.Option(min=1, help="How many sentences to draw.")] = 5000,
    seed: str = "flywheel-v1",
    data_dir: DataDir = Path("data"),
    cache_dir: Annotated[Path, typer.Option(help="Where the download is kept.")] = Path(".cache"),
) -> None:
    """Download English text and store a sample for a teacher to translate."""
    if name not in sources.SOURCES:
        raise typer.BadParameter(
            f"unknown source {name!r}, expected one of {list(sources.SOURCES)}"
        )
    result = _draw_source(name, size, seed, cache_dir)
    for reason, count in sorted(result.skipped.items()):
        typer.echo(f"skipped {count} ({reason})")
    spec = sources.SOURCES[name]
    typer.echo(f"{spec.license}. {spec.attribution}")
    write_jsonl(data_dir / "sources" / f"{name}.jsonl", result.texts)
    typer.echo(f"stored {len(result.texts)} of {result.available} sentences")


def _draw_source(name: str, size: int, seed: str, cache_dir: Path) -> sources.SourceImport:
    """Draw English sentences from a shared source, none of them close to FLORES."""
    archive = flores.fetch_archive(cache_dir)
    used = {language.source or "" for language in languages.load().targets()}
    if len(used) != 1:
        raise typer.BadParameter(f"source text is in one language; the targets use {used}")
    (source_language,) = used
    texts = [
        text
        for split in flores.SPLITS
        for text in flores.load_texts(archive, source_language, split)
    ]
    titles = [t for url in flores.source_urls(archive) if (t := sources.wikinews_title(url))]
    return sources.load(
        name,
        sources.fetch_archive(name, cache_dir),
        size,
        seed,
        LeakageIndex(texts, CurationConfig().near_dup_threshold),
        exclude_documents=titles,
    )


@ingest_app.command("teacher")
def ingest_teacher(
    name: Annotated[str, typer.Argument(help=f"One of: {', '.join(sources.SOURCES)}.")],
    tgt: LanguageArgument,
    max_cost_usd: Annotated[float, typer.Option(min=0, help="Stop spending past this.")] = 1.0,
    yes: Confirm = False,
    data_dir: DataDir = Path("data"),
) -> None:
    """Translate stored source text into a language with the teacher, as synthetic events."""
    _target(tgt)
    _require_migrated(data_dir)
    source_path = data_dir / "sources" / f"{name}.jsonl"
    if not source_path.exists():
        raise typer.BadParameter(f"{source_path} is missing. Run `flywheel ingest source {name}`.")
    human = {
        normalize_text(event.input.text)
        for path in layout.event_files(data_dir)
        for event in read_jsonl(path, FeedbackEvent)
        if event.origin == "human" and event.input.tgt_lang == tgt
    }
    loaded = read_jsonl(source_path, SourceText)
    texts = [text for text in loaded if normalize_text(text.text) not in human]
    if len(texts) < len(loaded):
        typer.echo(f"skipped {len(loaded) - len(texts)} (already has a human translation)")
    path = layout.teacher_path(data_dir, tgt, name)
    done = translating.read_translations(path)
    work = [
        (teacher.TEACHER, text)
        for text in texts
        if (found := done.get((teacher.TEACHER, text.id))) is None or found.output is None
    ]
    spent = sum(record.cost_usd for record in done.values())
    estimate = teacher.estimate_usd((text for _, text in work), tgt)
    typer.echo(
        f"{len(work)} sentences for {teacher.TEACHER_NAME}, at most about ${estimate:.2f}. "
        f"${spent:.2f} spent so far, limit ${max_cost_usd:.2f}"
    )
    if not yes:
        typer.echo("Nothing was sent. Pass --yes to run this.")
        return
    if work:
        if estimate > max_cost_usd - spent:
            typer.echo(f"stopped: this could cost ${estimate:.2f}, over the limit.", err=True)
            raise typer.Exit(code=1)
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            typer.echo("DEEPSEEK_API_KEY is not set.", err=True)
            raise typer.Exit(code=1)
        completer = teacher.DeepSeek(api_key)
        try:
            spent = translating.complete_all(
                work, lambda text: teacher.prompt(text, tgt), completer, path, max_cost_usd, spent
            )
        except (translating.BudgetExceeded, translating.RequestRejected) as err:
            typer.echo(f"stopped: {err}. Finished work is saved.", err=True)
            raise typer.Exit(code=1) from err
    records = translating.read_translations(path)
    failed = sum(record.output is None for record in records.values())
    typer.echo(f"${spent:.2f} spent in total, {failed} failed. Run again to retry failures.")
    _store_events(teacher.to_events(texts, records, tgt), teacher.source_name(name), data_dir, tgt)


@app.command()
def curate(
    data_dir: DataDir = Path("data"),
    config: Annotated[Path | None, typer.Option(help="A curation TOML file.")] = None,
) -> None:
    """Dedupe, score, split and leak-check stored events."""
    settings = CurationConfig.from_toml(config) if config else CurationConfig()
    events = [
        event for path in layout.event_files(data_dir) for event in read_jsonl(path, FeedbackEvent)
    ]
    segments = [
        segment
        for path in sorted((data_dir / "eval").glob("*.jsonl"))
        for segment in read_jsonl(path, EvalSegment)
    ]
    result = run_curation(events, segments, settings)
    write_jsonl(data_dir / "curated" / "train.jsonl", result.train)
    write_jsonl(data_dir / "curated" / "heldout.jsonl", result.heldout)
    write_json(data_dir / "curated" / "report.json", result.report)
    typer.echo(f"train {len(result.train)}, held out {len(result.heldout)}")
    for reason, count in result.report["dropped"].items():
        typer.echo(f"dropped {count} ({reason})")


DatasetConfigOption = Annotated[Path | None, typer.Option("--config", help="A dataset TOML file.")]


@build_app.command("sft")
def build_sft(data_dir: DataDir = Path("data"), config: DatasetConfigOption = None) -> None:
    """Build an SFT snapshot: each input with the answer voters chose."""
    _build("sft", data_dir, config)


@build_app.command("dpo")
def build_dpo(data_dir: DataDir = Path("data"), config: DatasetConfigOption = None) -> None:
    """Build a DPO snapshot: the chosen answer against each answer voters passed over."""
    _build("dpo", data_dir, config)


def _build(kind: snapshot.Kind, data_dir: Path, config: Path | None) -> None:
    _build_snapshot(kind, data_dir, DatasetConfig.from_toml(config) if config else DatasetConfig())


def _build_snapshot(
    kind: snapshot.Kind, data_dir: Path, settings: DatasetConfig
) -> snapshot.Snapshot:
    path = data_dir / "curated" / "train.jsonl"
    if not path.exists():
        raise typer.BadParameter(f"{path} is missing. Run `flywheel curate` first.")
    items = read_jsonl(path, CuratedEvent)
    build = (builders.build_sft if kind == "sft" else builders.build_dpo)(items, settings)
    report_path = data_dir / "curated" / "report.json"
    source = {
        "path": "curated/train.jsonl",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "curated_events": len(items),
        "curation_config": json.loads(report_path.read_text())["config"]
        if report_path.exists()
        else None,
    }
    meta = snapshot.manifest(kind, build, settings, source)
    result = snapshot.write_snapshot(data_dir / "datasets", kind, build.examples, meta)
    state = "built" if result.created else "already built, unchanged:"
    typer.echo(
        f"{state} {result.directory} ({len(build.examples)} examples, {len(build.used)} events)"
    )
    for reason, count in sorted(build.dropped.items()):
        typer.echo(f"dropped {count} ({reason})")
    return result


def _registry(data_dir: Path) -> Registry:
    try:
        return Registry(data_dir / "registry" / "registry.sqlite")
    except NeedsMigration as err:
        raise typer.BadParameter(str(err)) from None


def _snapshot_manifest(data_dir: Path, digest: str) -> dict[str, Any] | None:
    for path in sorted((data_dir / "datasets").glob(f"*-{digest[:12]}/manifest.json")):
        meta: dict[str, Any] = json.loads(path.read_text())
        if meta["hash"] == digest:
            return meta
    return None


@registry_app.command("add")
def registry_add(
    run_config: Path,
    provider: Annotated[str, typer.Option(help="Where it was trained, such as together.")],
    job_id: Annotated[str | None, typer.Option(help="The provider's job id.")] = None,
    weights: Annotated[str | None, typer.Option(help="Where the merged weights are kept.")] = None,
    cost: Annotated[float, typer.Option(help="Training cost in US dollars.")] = 0.0,
    data_dir: DataDir = Path("data"),
) -> None:
    """Register a trained model as a candidate, named after its run config."""
    config = RunConfig.from_toml(run_config)
    if _snapshot_manifest(data_dir, config.dataset) is None:
        raise typer.BadParameter(
            f"no snapshot in {data_dir / 'datasets'} has hash {config.dataset}"
        )
    registry = _registry(data_dir)
    try:
        if config.start_from is not None:
            registry.get(config.start_from)
        record = registry.register(
            ModelRecord(
                id=config.name,
                language=config.target_language,
                base_model=config.base_model,
                start_from=config.start_from,
                method=config.method,
                dataset_hash=config.dataset,
                run_config=run_config.as_posix(),
                run_config_hash=config_hash(run_config),
                provider=provider,
                provider_job_id=job_id,
                weights=weights,
                cost_usd=cost,
                status="candidate",
                created_at=datetime.now(UTC),
            )
        )
    except KeyError as missing:
        raise typer.BadParameter(f"start_from {missing} is not registered") from None
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    finally:
        registry.close()
    typer.echo(f"registered {record.id} as a candidate")


@registry_app.command("list")
def registry_list(data_dir: DataDir = Path("data")) -> None:
    """Every registered model and its status."""
    registry = _registry(data_dir)
    try:
        for record in registry.models():
            typer.echo(f"{record.id}  {record.status}  {record.method}  {record.base_model}")
    finally:
        registry.close()


@registry_app.command("card")
def registry_card(model_id: str, data_dir: DataDir = Path("data")) -> None:
    """Write a model's card from the registry, its run config and its dataset."""
    registry = _registry(data_dir)
    try:
        record = registry.get(model_id)
        history = registry.history(model_id)
    except KeyError:
        raise typer.BadParameter(f"{model_id} is not registered") from None
    finally:
        registry.close()
    config = RunConfig.from_toml(Path(record.run_config))
    if config_hash(Path(record.run_config)) != record.run_config_hash:
        raise typer.BadParameter(f"{record.run_config} has changed since {model_id} was trained")
    card = render_model_card(
        record, config, history, _snapshot_manifest(data_dir, record.dataset_hash)
    )
    path = data_dir / "registry" / "cards" / f"{model_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(card, encoding="utf-8")
    typer.echo(f"wrote {path}")


def _together() -> Together:
    api_key = os.environ.get("TOGETHER_API_KEY")
    if not api_key:
        typer.echo("TOGETHER_API_KEY is not set.", err=True)
        raise typer.Exit(code=1)
    return Together(api_key)


@contextmanager
def _training_errors() -> Iterator[None]:
    try:
        yield
    except (training.RunRefused, TogetherError) as err:
        typer.echo(str(err), err=True)
        raise typer.Exit(code=1) from err


def _from_checkpoint(config: RunConfig, data_dir: Path) -> str | None:
    if config.start_from is None:
        return None
    registry = _registry(data_dir)
    try:
        parent = registry.get(config.start_from)
    except KeyError:
        raise typer.BadParameter(f"start_from {config.start_from} is not registered") from None
    finally:
        registry.close()
    if parent.provider != training.PROVIDER or parent.provider_job_id is None:
        raise typer.BadParameter(f"{parent.id} was not trained on Together, so it cannot continue")
    return parent.provider_job_id


@train_app.command("start")
def train_start(run_config: Path, yes: Confirm = False, data_dir: DataDir = Path("data")) -> None:
    """Upload the dataset and price the job, then start it with --yes."""
    config = RunConfig.from_toml(run_config)
    registry = _registry(data_dir)
    try:
        if any(m.id == config.name for m in registry.models()):
            raise typer.BadParameter(f"{config.name} is already registered. Use a new run name.")
    finally:
        registry.close()
    parent = _from_checkpoint(config, data_dir)
    client = _together()
    with _training_errors():
        state = training.prepare(config, run_config, data_dir, client, parent, time.sleep)
        if state.job_id is not None:
            typer.echo(f"{config.name} already started as job {state.job_id} ({state.status})")
            return
        typer.echo(
            f"{config.base_model}, LoRA {config.method.upper()}: {state.lines} examples, "
            f"about {state.estimate_tokens} training tokens, estimated ${state.estimate_usd:.2f} "
            f"(limit ${config.max_cost_usd:.2f})"
        )
        for reason, count in sorted(state.skipped.items()):
            typer.echo(f"skipped {count} ({reason})")
        typer.echo("The training file is uploaded to Together, which is free, to get this price.")
        meta = _snapshot_manifest(data_dir, config.dataset)
        writers = (
            (meta or {})
            .get("counts", {})
            .get("target_models" if config.method == "sft" else "chosen_models", {})
        )
        if writers:
            listed = ", ".join(f"{model} ({count})" for model, count in writers.items())
            typer.echo(f"answers to learn were written by: {listed}")
        if not yes:
            typer.echo("No job started. Add --yes to start it.")
            return
        state = training.submit(config, run_config, data_dir, client, parent)
    typer.echo(
        f"started job {state.job_id}. Check on it with `flywheel train status {config.name}`."
    )


@train_app.command("status")
def train_status(name: str, data_dir: DataDir = Path("data")) -> None:
    """Check a job, and register the model as a candidate once it completes."""
    if not (training.run_dir(data_dir, name) / "state.json").exists():
        raise typer.BadParameter(f"no training run named {name}")
    with _training_errors():
        state = training.refresh(data_dir, name, _together())
    typer.echo(f"{name}: {state.status}")
    if state.status in TERMINAL_STATUSES:
        with _training_errors():
            if not training.delete_training_file(data_dir, name, _together()).file_deleted:
                typer.echo("the training file is still at Together", err=True)
            else:
                typer.echo("deleted the training file from Together")
    if state.status in ("error", "cancelled"):
        typer.echo("Together refunds failed jobs. Cancelled jobs bill completed steps only.")
    if state.status != "completed":
        return
    registry = _registry(data_dir)
    try:
        if not any(m.id == name for m in registry.models()):
            config = RunConfig.from_toml(Path(state.run_config))
            registry.register(training.candidate_record(state, config))
            typer.echo(f"registered {name} as a candidate")
    finally:
        registry.close()


@train_app.command("download")
def train_download(name: str, data_dir: DataDir = Path("data")) -> None:
    """Download the merged weights of a completed job. A 9B model is about 19 GB."""
    state_path = training.run_dir(data_dir, name) / "state.json"
    if not state_path.exists():
        raise typer.BadParameter(f"no training run named {name}")
    state = training.TrainingState.load(state_path)
    if state.status != "completed" or state.job_id is None:
        raise typer.BadParameter(f"{name} is {state.status}, not completed")
    destination = training.run_dir(data_dir, name) / "merged.tar.zst"
    with _training_errors():
        size = _together().download(state.job_id, destination)
    state.weights = destination.as_posix()
    state.save(state_path)
    registry = _registry(data_dir)
    try:
        if any(m.id == name for m in registry.models()):
            registry.update(name, weights=state.weights)
    finally:
        registry.close()
    typer.echo(f"wrote {destination} ({size / 1e9:.1f} GB)")


def _load_segments(config: EvalConfig, data_dir: Path) -> list[EvalSegment]:
    path = data_dir / "eval" / f"{config.eval_set}.jsonl"
    if not path.exists():
        raise typer.BadParameter(f"{path} is missing. Run `flywheel ingest flores` first.")
    return read_jsonl(path, EvalSegment)


def _run_dir(config: EvalConfig, data_dir: Path) -> Path:
    return data_dir / "runs" / config.name


def _load_ratings(data_dir: Path) -> list[HumanRating]:
    return [
        rating_record
        for path in sorted((data_dir / "ratings").glob("*/ratings-*.jsonl"))
        for rating_record in read_jsonl(path, HumanRating)
    ]


def _load_inputs(config: EvalConfig, data_dir: Path) -> report.EvalInputs:
    run = _run_dir(config, data_dir)
    return report.EvalInputs(
        config=config,
        segments=_load_segments(config, data_dir),
        translations=translating.read_translations(run / "translations.jsonl"),
        verdicts=judging.read_verdicts(run / "verdicts.jsonl"),
        ratings=_load_ratings(data_dir),
    )


@eval_app.command("translate")
def eval_translate(
    config: Config = Path("configs/eval.baseline.toml"),
    limit: Annotated[int | None, typer.Option(help="Use only the first N sentences.")] = None,
    yes: Confirm = False,
    data_dir: DataDir = Path("data"),
) -> None:
    """Run every model over the eval set. Reruns fetch only what is missing."""
    settings = EvalConfig.from_toml(config)
    every_segment = _load_segments(settings, data_dir)
    segments = every_segment[:limit]
    path = _run_dir(settings, data_dir) / "translations.jsonl"
    done = translating.read_translations(path)
    models = [model.id for model in settings.models]
    work = translating.missing_work(segments, models, done)
    spent = sum(record.cost_usd for record in done.values())
    typer.echo(
        f"{len(work)} requests across {len(models)} models, "
        f"${spent:.2f} spent so far, limit ${settings.max_cost_usd:.2f}"
    )
    self_hosted = {m.id: m for m in settings.models if m.host == "modal"}
    if any(model in self_hosted for model, _ in work):
        typer.echo(f"each Modal model costs at most ${hosted.worst_case_usd():.2f}")
    if not yes:
        typer.echo("Nothing was sent. Pass --yes to run this.")
        return
    routed = [(model, segment) for model, segment in work if model not in self_hosted]
    if routed:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            typer.echo("OPENROUTER_API_KEY is not set.", err=True)
            raise typer.Exit(code=1)
        efforts = {m.id: m.reasoning_effort for m in settings.models if m.reasoning_effort}
        completer = translating.OpenRouter(api_key, efforts)
        try:
            spent = translating.translate(routed, completer, path, settings.max_cost_usd, spent)
        except (translating.BudgetExceeded, translating.RequestRejected) as err:
            typer.echo(f"stopped: {err}. Finished work is saved.", err=True)
            raise typer.Exit(code=1) from err
    for spec in self_hosted.values():
        todo = [segment for model, segment in work if model == spec.id]
        if todo:
            left = settings.max_cost_usd - spent
            spent += _translate_on_modal(spec, todo, every_segment, path, left, data_dir)
    failed = sum(record.output is None for record in translating.read_translations(path).values())
    typer.echo(f"done, ${spent:.2f} spent in total, {failed} failed")


def _translate_on_modal(
    spec: ModelSpec,
    segments: list[EvalSegment],
    every_segment: list[EvalSegment],
    path: Path,
    left_usd: float,
    data_dir: Path,
) -> float:
    """Run one self-hosted model and return what it cost.

    The call's id is saved before waiting, so after a lost connection the next
    run collects that call instead of starting and paying for another.
    """
    calls_path = path.parent / "modal-calls.json"
    calls: dict[str, Any] = json.loads(calls_path.read_text()) if calls_path.exists() else {}
    pending = calls.get(spec.id)
    rest: list[EvalSegment] = []
    if pending is not None:
        by_id = {segment.id: segment for segment in every_segment}
        rest = [segment for segment in segments if segment.id not in set(pending["segments"])]
        segments = [by_id[segment_id] for segment_id in pending["segments"]]
        call_id = str(pending["call_id"])
        typer.echo(f"{spec.id}: collecting {call_id}, started by an earlier run")
    else:
        worst = hosted.worst_case_usd(len(segments))
        if worst > left_usd:
            typer.echo(
                f"stopped: {spec.id} could cost up to ${worst:.2f}, and ${left_usd:.2f} is left.",
                err=True,
            )
            raise typer.Exit(code=1)
        url = None
        kind, _, name = (spec.weights or "").partition(":")
        if kind == "run":
            state_path = training.run_dir(data_dir, name) / "state.json"
            if not state_path.exists():
                raise typer.BadParameter(f"no training run named {name}")
            state = training.TrainingState.load(state_path)
            if state.status != "completed" or state.job_id is None:
                raise typer.BadParameter(f"{name} is {state.status}, not completed")
            with _training_errors():
                url = _together().download_url(state.job_id)
        try:
            call_id = hosted.start_on_modal(spec, segments, url)
        except hosted.HostError as err:
            typer.echo(f"stopped: Modal said {err}. Finished work is saved.", err=True)
            raise typer.Exit(code=1) from err
        calls[spec.id] = {"call_id": call_id, "segments": [segment.id for segment in segments]}
        write_json(calls_path, calls)
        typer.echo(f"{spec.id}: {len(segments)} sentences started on Modal as {call_id}")
    try:
        records = hosted.collect_from_modal(call_id, spec, segments)
    except hosted.StillRunning as err:
        typer.echo(
            f"lost contact with Modal ({err}). {spec.id} carries on there as {call_id}. "
            "Run the same command again to collect it.",
            err=True,
        )
        raise typer.Exit(code=1) from err
    except hosted.HostError as err:
        del calls[spec.id]
        write_json(calls_path, calls)
        typer.echo(f"stopped: Modal said {err}. Finished work is saved.", err=True)
        raise typer.Exit(code=1) from err
    append_jsonl(path, records)
    del calls[spec.id]
    write_json(calls_path, calls)
    cost = sum(record.cost_usd for record in records)
    if rest:
        cost += _translate_on_modal(spec, rest, every_segment, path, left_usd - cost, data_dir)
    return cost


@eval_app.command("judge")
def eval_judge(
    config: Config = Path("configs/eval.baseline.toml"),
    yes: Confirm = False,
    data_dir: DataDir = Path("data"),
) -> None:
    """Compare each base with each compare model, blind and in both orders."""
    settings = EvalConfig.from_toml(config)
    inputs = _load_inputs(settings, data_dir)
    covered = {segment_id for _, segment_id in inputs.translations}
    sample = judging.choose_segments(
        [s for s in inputs.segments if s.id in covered], settings.judge.sentences, settings.seed
    )
    pairs = [
        (base, teacher)
        for base in settings.model_ids("base")
        for teacher in settings.model_ids("compare")
    ]
    comparisons_needed = [
        comparison
        for comparison in judging.plan_comparisons(sample, pairs, report.stored_outputs(inputs))
        if (segment_key := (comparison.segment.id, comparison.first, comparison.second))
        not in inputs.verdicts
        or inputs.verdicts[segment_key].winner is None
    ]
    typer.echo(
        f"{len(comparisons_needed)} comparisons on {len(sample)} sentences "
        f"with {settings.judge.model}, batched at half price"
    )
    if not yes or not comparisons_needed:
        typer.echo("Nothing was sent." + (" Pass --yes to run this." if comparisons_needed else ""))
        return
    run = _run_dir(settings, data_dir)
    try:
        client = anthropic.Anthropic()
        judge = judging.BatchJudge(
            client, settings.judge.model, settings.judge.effort, run / "judge-batch.json"
        )
        answers = judge.decide(comparisons_needed)
    except anthropic.AnthropicError as err:
        typer.echo(f"judge failed: {err}", err=True)
        raise typer.Exit(code=1) from err
    verdicts = [
        judging.to_verdict(comparison, answers.get(comparison.request_id, judging.Answer(None)))
        for comparison in comparisons_needed
    ]
    append_jsonl(run / "verdicts.jsonl", verdicts)
    (run / "judge-batch.json").unlink(missing_ok=True)
    unusable = sum(verdict.winner is None for verdict in verdicts)
    typer.echo(f"stored {len(verdicts)} verdicts, {unusable} unusable")


@rate_app.command("export")
def rate_export(
    round_name: Annotated[str, typer.Option("--round", help="For example m2-a.")],
    config: Annotated[
        list[Path] | None,
        typer.Option(help="An eval TOML file. Repeat it to put several runs on one sheet."),
    ] = None,
    models: Annotated[
        str | None, typer.Option(help="Comma-separated model ids. Defaults to all of them.")
    ] = None,
    data_dir: DataDir = Path("data"),
) -> list[rating.SheetRow]:
    """Write a blind sheet for raters, and a key that stays with you.

    Several runs can share one sheet when they rate the same sentences, such as a
    baseline round and a candidate's human check sent to the speaker together.
    """
    runs = [EvalConfig.from_toml(path) for path in config or [Path("configs/eval.baseline.toml")]]
    settings = runs[0]
    for other in runs[1:]:
        if (other.eval_set, other.seed, other.rating) != (
            settings.eval_set,
            settings.seed,
            settings.rating,
        ):
            raise typer.BadParameter(f"{other.name} rates different sentences from {settings.name}")
    owner: dict[str, list[str]] = {}
    for run in runs:
        for model in run.models:
            owner.setdefault(model.id, []).append(run.name)
    chosen = models.split(",") if models else list(owner)
    unknown = set(chosen) - set(owner)
    if unknown:
        raise typer.BadParameter(f"not in these runs: {sorted(unknown)}")
    shared = sorted(model for model in chosen if len(owner[model]) > 1)
    if shared:
        raise typer.BadParameter(f"in more than one run, so its answers are ambiguous: {shared}")
    segments = _load_segments(settings, data_dir)
    outputs: dict[tuple[str, str], str] = {}
    for run in runs:
        outputs |= report.stored_outputs(_load_inputs(run, data_dir))
    rows = rating.build_rows(
        segments,
        outputs,
        chosen,
        settings.seed,
        round_name,
        settings.rating.sentences,
        settings.rating.checks,
    )
    directory = data_dir / "ratings" / round_name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sheet.csv").write_text(rating.render_sheet(rows), encoding="utf-8")
    write_json(directory / "key.json", rating.key_entries(rows))
    typer.echo(f"wrote {len(rows)} rows to {directory / 'sheet.csv'}")
    typer.echo(f"Keep {directory / 'key.json'} away from raters.")
    return rows


@rate_app.command("sample")
def rate_sample(
    round_name: Annotated[str, typer.Option("--round", help="For example m3-t1.")],
    size: Annotated[int, typer.Option(min=1, help="Pairs to check, split evenly by source.")] = 100,
    checks: Annotated[int, typer.Option(min=0, help="Hidden checks of each kind.")] = 6,
    prefix: Annotated[str, typer.Option(help="Check sources whose name starts with this.")] = (
        "teacher-"
    ),
    good_from: Annotated[
        str,
        typer.Option(help="The human source for good checks. Pick one that reads like the pairs."),
    ] = "opus-tatoeba",
    seed: str = "flywheel-v1",
    data_dir: DataDir = Path("data"),
) -> None:
    """Write a blind sheet of curated training pairs for a speaker to check."""
    curated = [
        item.event for item in read_jsonl(data_dir / "curated" / "train.jsonl", CuratedEvent)
    ]
    pairs = [event for event in curated if event.source.startswith(prefix)]
    if not pairs:
        raise typer.BadParameter(f"no curated training pairs from sources named {prefix}*")
    human = [event for event in curated if event.source == good_from and event.origin == "human"]
    if len(human) < checks:
        raise typer.BadParameter(f"{good_from} has {len(human)} human pairs, fewer than --checks")
    rows = rating.build_sample_rows(pairs, rating.pairs_from(human), seed, round_name, size, checks)
    directory = data_dir / "ratings" / round_name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sheet.csv").write_text(rating.render_sheet(rows), encoding="utf-8")
    write_json(directory / "key.json", rating.key_entries(rows))
    typer.echo(f"wrote {len(rows)} rows to {directory / 'sheet.csv'}")
    typer.echo(f"Keep {directory / 'key.json'} away from raters.")


@rate_app.command("import")
def rate_import(
    path: Path,
    round_name: Annotated[str, typer.Option("--round", help="The round this sheet belongs to.")],
    rater: Annotated[str, typer.Option(help="A pseudonymous id. Never a name or email.")],
    config: Config = Path("configs/eval.baseline.toml"),
    data_dir: DataDir = Path("data"),
) -> None:
    """Load a scored sheet and report how the hidden checks went."""
    settings = EvalConfig.from_toml(config)
    directory = data_dir / "ratings" / round_name
    key = json.loads((directory / "key.json").read_text(encoding="utf-8"))
    imported = rating.import_sheet(path, key, rater, round_name)
    write_jsonl(directory / f"ratings-{rater}.jsonl", imported.ratings)
    typer.echo(f"stored {len(imported.ratings)} ratings, {imported.blank} blank")
    rate = rating.check_pass_rate(imported.ratings)
    if rate is not None:
        status = "ok" if rate >= settings.rating.min_check_pass else "below the limit, left out"
        typer.echo(f"hidden checks passed: {rate:.0%} ({status})")


@app.command("report")
def write_report(
    config: Config = Path("configs/eval.baseline.toml"),
    data_dir: DataDir = Path("data"),
) -> None:
    """Build the report from stored results. Makes no API calls."""
    settings = EvalConfig.from_toml(config)
    results = report.build_report(_load_inputs(settings, data_dir))
    run = _run_dir(settings, data_dir)
    write_json(run / "report.json", results)
    (run / "report.html").write_text(report.render_html(results), encoding="utf-8")
    typer.echo(f"wrote {run / 'report.html'}")
    if results["partial"]:
        typer.echo(f"partial: {results['sentences']} of {results['sentences_in_set']} sentences")


GATE_FAILED = "gate failed"


@app.command()
def promote(
    model_id: str,
    eval_config: Annotated[
        Path, typer.Option("--eval", help="The candidate's eval against the version to beat.")
    ],
    guard: Annotated[Path, typer.Option(help="The same pair on the run config's guard set.")],
    position: Annotated[
        Path | None, typer.Option(help="An eval of the app's compare models, for positioning.")
    ] = None,
    data_dir: DataDir = Path("data"),
) -> None:
    """Run the gate a candidate's run config set before training. Makes no API calls.

    A pass makes the candidate the challenger, a fail holds it as a candidate, and
    both are written to the registry with their evidence. A gate that is still
    waiting on a check records nothing.
    """
    registry = _registry(data_dir)
    try:
        try:
            record = registry.get(model_id)
        except KeyError:
            raise typer.BadParameter(f"{model_id} is not registered") from None
        if record.status != "candidate":
            raise typer.BadParameter(f"{model_id} is {record.status}, not a candidate")
        if any(c.reason.startswith(GATE_FAILED) for c in registry.history(model_id)):
            raise typer.BadParameter(f"{model_id} already failed the gate; train a new version")
        run_path = Path(record.run_config)
        if config_hash(run_path) != record.run_config_hash:
            raise typer.BadParameter(f"{run_path} has changed since {model_id} was trained")
        gate_config = RunConfig.from_toml(run_path).gate
        against = gate.weights_to_beat(record, registry.live(record.language))

        main = EvalConfig.from_toml(eval_config)
        guarded = EvalConfig.from_toml(guard)
        if guarded.eval_set != gate_config.guard_set:
            raise typer.BadParameter(
                f"{guard} runs on {guarded.eval_set}; the guard set is {gate_config.guard_set}"
            )
        if main.eval_set == gate_config.guard_set:
            raise typer.BadParameter("the eval set and the guard set must differ")
        try:
            tested, beaten = gate.pair_in(main, record, against)
            if gate.pair_in(guarded, record, against) != (tested, beaten):
                raise gate.GateError(f"{eval_config} and {guard} name the models differently")
            main_inputs = _load_inputs(main, data_dir)
            guard_inputs = _load_inputs(guarded, data_dir)
            main_report = report.build_report(main_inputs)
            guard_report = report.build_report(guard_inputs) if guard_inputs.translations else None
        except (gate.GateError, ValueError) as err:
            raise typer.BadParameter(str(err)) from None
        for name, built in (("eval", main_report), ("guard", guard_report)):
            if built is not None and built["partial"]:
                raise typer.BadParameter(f"the {name} run covers only part of its set")

        checks = [
            gate.chrf_check(main_report),
            gate.judge_check(main_report, gate_config),
            gate.guard_check(gate_config.guard_set, guard_report),
            gate.human_check(
                main_inputs.ratings,
                tested,
                beaten,
                main.rating,
                main.resamples,
                main.seed,
                gate_config.human_check,
            ),
        ]
        outcome = gate.decide(checks)
        result: dict[str, Any] = {
            "model": model_id,
            "against": against,
            "outcome": outcome,
            "run_config": record.run_config,
            "run_config_hash": record.run_config_hash,
            "eval": main.name,
            "guard": guarded.name,
            "checks": [check.as_json() for check in checks],
            "positioning": None,
        }
        if position is not None:
            production = EvalConfig.from_toml(position)
            try:
                result["positioning"] = gate.positioning(
                    main_inputs, tested, _load_inputs(production, data_dir)
                )
            except gate.GateError as err:
                raise typer.BadParameter(str(err)) from None

        directory = data_dir / "gates"
        write_json(directory / f"{model_id}.json", result)
        (directory / f"{model_id}.md").write_text(gate.render(result), encoding="utf-8")
        evidence = {key: result[key] for key in ("against", "eval", "guard", "checks")}
        if outcome == "pass":
            registry.transition(model_id, "challenger", f"gate passed against {against}", evidence)
        elif outcome == "fail":
            failed = ", ".join(c.name for c in checks if c.outcome == "fail")
            registry.hold(model_id, f"{GATE_FAILED}: {failed}", evidence)
    finally:
        registry.close()

    for check in checks:
        typer.echo(f"{check.name}: {check.outcome}")
    message = {
        "pass": f"{model_id} passed and is now the challenger",
        "fail": f"{model_id} failed the gate and stays a candidate",
        "waiting": f"{model_id} is waiting on a check; nothing recorded",
    }[outcome]
    typer.echo(f"{message}. Report: {directory / f'{model_id}.md'}")


SERVE_KEY = Path(".cache/serve-key")


def _serve_key() -> str:
    """The endpoint's key, kept out of the repo. Made once, and stored as a Modal secret.

    On Modal the scheduled cycle has the key from that secret, and must never make
    a new one, which would lock the app out.
    """
    if os.environ.get("VLLM_API_KEY"):
        return os.environ["VLLM_API_KEY"]
    if SERVE_KEY.exists():
        return SERVE_KEY.read_text().strip()
    import secrets
    import subprocess

    key = secrets.token_urlsafe(32)
    SERVE_KEY.parent.mkdir(parents=True, exist_ok=True)
    SERVE_KEY.touch(mode=0o600)
    SERVE_KEY.write_text(key)
    subprocess.run(
        ["modal", "secret", "create", "flywheel-serve", f"VLLM_API_KEY={key}", "--force"],
        check=True,
        capture_output=True,
    )
    return key


def _running_containers(app_id: str) -> int:
    import subprocess

    listed = subprocess.run(
        ["modal", "container", "list", "--app-id", app_id, "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    return len(json.loads(listed.stdout or "[]"))


def _live_served(data_dir: Path) -> list[live.Served]:
    """Each language's live version, as the endpoint serves it."""
    registry = _registry(data_dir)
    try:
        records = [registry.live(code) for code in registry.languages()]
    finally:
        registry.close()
    known = languages.load()
    served = []
    for record in records:
        if record is None:
            continue
        if record.language not in known:
            typer.echo(f"{record.id} is live in {record.language}, which has no language file")
            continue
        source = known.target(record.language).source or "en"
        served.append(
            live.Served(
                target=record.language,
                source=source,
                target_name=known.name(record.language),
                source_name=known.name(source),
                run=record.id,
            )
        )
    return served


def _serving_app(served: list[live.Served], mode: str, shape: str | None = None) -> Any:
    """The serving module, loaded for these settings. It reads them when imported."""
    import importlib

    os.environ["FLYWHEEL_SERVE_MODE"] = mode
    os.environ["FLYWHEEL_SERVE_LIVE"] = live.encode(served)
    os.environ["FLYWHEEL_SERVE_SHAPE"] = shape or ""
    os.environ.pop("FLYWHEEL_SERVE_WEIGHTS", None)
    from flywheel.serve import modal_app

    wanted = (mode == "live", live.decode(live.encode(served)), shape)
    if (modal_app.LIVE, modal_app.SERVED, shape and modal_app.SHAPE) != wanted:
        modal_app = importlib.reload(modal_app)
    return modal_app


def _fetch_adapters(served: list[live.Served], data_dir: Path) -> None:
    """Put each version's adapter in the weights volume, from Together, if it isn't there."""
    from flywheel.evals import modal_host

    deployed = False
    for each in served:
        key = f"adapters/{each.run}"
        try:
            entries = modal_host.volume.listdir(key)
        except Exception:  # not there yet
            entries = []
        if any(entry.path.endswith(".complete") for entry in entries):
            continue
        state = training.TrainingState.load(training.run_dir(data_dir, each.run) / "state.json")
        if state.job_id is None:
            raise typer.BadParameter(f"{each.run} has no training job to fetch its adapter from")
        with _training_errors():
            url = _together().download_url(state.job_id, "adapter")
        if not deployed:
            modal_host.app.deploy()
            deployed = True
        modal_host.fetch.remote(key, url=url)
        typer.echo(f"fetched {each.run}'s adapter into the weights volume")


def _serve_live(data_dir: Path) -> str:
    """Deploy the endpoint for what the registry says is live, in every language.

    Called when a version goes live or is rolled back. With nothing live, the endpoint
    is stopped. Returns what was done.
    """
    served = _live_served(data_dir)
    if not served:
        return _stop_serving()
    _serve_key()
    modal_app = _serving_app(served, "live")
    if modal_app.SHAPE == "adapters":
        _fetch_adapters(served, data_dir)
    modal_app.app.deploy()
    names = ", ".join(f"{s.target} ({s.run})" for s in served)
    return f"the endpoint serves {names}, as {modal_app.SHAPE}"


def _stop_serving() -> str:
    """Stop the live endpoint and its list, so neither can be woken until the next deploy."""
    import subprocess

    stopped = subprocess.run(
        ["modal", "app", "stop", "flywheel-serve", "--yes"], capture_output=True, text=True
    )
    if stopped.returncode != 0:  # already stopped, or never deployed
        return f"nothing is live in any language; stopping the endpoint said: {stopped.stderr}"
    return "nothing is live in any language, so the endpoint is stopped"


@serve_app.command("deploy")
def serve_deploy(yes: Confirm = False, data_dir: DataDir = Path("data")) -> None:
    """Deploy the live endpoint: each language's live version, under its language code.

    Merged while one language is live, adapters on the shared base from the second.
    Deploying costs nothing until a request wakes it. Every route needs Modal's proxy
    auth, and the vLLM key in `.cache/serve-key`. The daily job deploys on its own
    whenever a version goes live or is rolled back.
    """
    served = _live_served(data_dir)
    if not served:
        raise typer.BadParameter("no version is live in any language; nothing to serve")
    shape = live.shape_for(len(served))
    for each in served:
        typer.echo(f"{each.target}: {each.run}")
    typer.echo(f"deploys these as the live endpoint ({shape}), behind Modal's proxy auth")
    if not yes:
        typer.echo("Nothing was deployed. Pass --yes to deploy.")
        return
    typer.echo(_serve_live(data_dir))
    import modal

    from flywheel.serve import modal_app

    url = modal.Cls.from_name(modal_app.APP_NAME, "Snapshot")().serve.get_web_url()
    listed = modal.Function.from_name(modal_app.APP_NAME, "live_languages").get_web_url()
    typer.echo(f"live at {url}; its languages at {listed}. The vLLM key is in {SERVE_KEY}.")


SMOKE_SENTENCES = 10  # per language, from FLORES devtest


@serve_app.command("smoke")
def serve_smoke(
    adapters: Annotated[
        bool,
        typer.Option("--adapters", help="Serve as adapters, even with one language live."),
    ] = False,
    yes: Confirm = False,
    data_dir: DataDir = Path("data"),
) -> None:
    """Deploy a test copy of the live endpoint, try every route once, and stop it.

    Reads the list of live languages, asks each language's model by its code for a few
    FLORES sentences, and with adapters checks that the old model name is refused, so
    nothing can reach the untrained base. One cold start, on its own app: the live
    endpoint is never touched.
    """
    from flywheel.evals import metrics
    from flywheel.serve import coldstart

    served = _live_served(data_dir)
    if not served:
        raise typer.BadParameter("no version is live in any language; nothing to serve")
    shape: live.Shape = "adapters" if adapters else live.shape_for(len(served))
    modal_app = _serving_app(served, "test", shape)
    if modal_app.LIVE:
        raise typer.BadParameter("the serving app loaded in live mode; run this on its own")
    requests = len(served) * SMOKE_SENTENCES + 1
    worst = coldstart.worst_start_usd(
        float(modal_app.START_TIMEOUT_SECONDS), requests, modal_app.usd_per_second()
    )
    typer.echo(
        f"one start of {', '.join(f'{s.target} ({s.run})' for s in served)} as {shape}, "
        f"on {modal_app.APP_NAME}, {requests} answers: ${worst:.2f} at most."
    )
    if not yes:
        typer.echo("Nothing was started. Pass --yes to run this.")
        return
    segments = {
        each.target: judging.choose_segments(
            read_jsonl(data_dir / "eval" / f"{_eval_set(each)}.jsonl", EvalSegment),
            SMOKE_SENTENCES,
            "flywheel-v1|smoke",
        )
        for each in served
    }
    key = _serve_key()
    import modal

    if shape == "adapters":
        _fetch_adapters(served, data_dir)
    modal_app.app.deploy()
    results: dict[str, Any] = {"shape": shape, "served": [s.run for s in served]}
    try:
        url = str(modal.Cls.from_name(modal_app.APP_NAME, "Snapshot")().serve.get_web_url())
        listed_url = modal.Function.from_name(modal_app.APP_NAME, "live_languages").get_web_url()
        with httpx.Client() as client:
            listed = client.get(str(listed_url), timeout=120).raise_for_status().json()
            results["listed"] = listed["languages"]
            typer.echo(f"list: {json.dumps(listed['languages'])}")
            expected = sorted(s.target for s in served)
            if [entry["model"] for entry in listed["languages"]] != expected:
                raise typer.BadParameter(f"the list doesn't name {expected}")
            probe = coldstart.Probe(
                client, url, key, live.LEGACY_NAME, float(modal_app.START_TIMEOUT_SECONDS)
            )
            results["ready_s"] = round(probe.ready(), 1)
            typer.echo(f"ready in {results['ready_s']}s")
            for entry in listed["languages"]:
                chosen = segments[entry["target"]]
                answers, seconds = [], []
                for segment in chosen:
                    text, took = probe.translate(translating.build_prompt(segment), entry["model"])
                    answers.append(text)
                    seconds.append(took)
                score = metrics.chrf(
                    metrics.chrf_stats(answers, [segment.reference for segment in chosen])
                )
                results[entry["target"]] = {
                    "chrf": round(score, 2),
                    "median_s": round(statistics.median(seconds), 2),
                    "answers": answers[:3],
                }
                typer.echo(
                    f"{entry['target']}: chrF++ {score:.2f} on {len(chosen)} sentences, "
                    f"{statistics.median(seconds):.1f}s a warm answer; first: {answers[0]!r}"
                )
            if shape == "adapters":
                refused = client.post(
                    f"{url}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": live.LEGACY_NAME,
                        "messages": [{"role": "user", "content": "Good morning."}],
                    },
                    timeout=60,
                )
                results["legacy_name_status"] = refused.status_code
                typer.echo(f"the old name {live.LEGACY_NAME!r} answers {refused.status_code}")
                if refused.status_code != 404:
                    raise typer.BadParameter("with adapters, the old model name must be refused")
    finally:
        modal_app.app_stop()
        typer.echo(f"stopped {modal_app.APP_NAME}")
    write_json(data_dir / "serve" / f"smoke-{shape}.json", results)


def _eval_set(each: live.Served) -> str:
    return languages.load().target(each.target).eval_set("devtest")


# Saved answers from each merged model's own eval, to compare the adapters with.
MERGED_RUNS = {
    "cebuano": ("sft-teacher-1-vs-base", "flywheel/qwen3.5-9b-sft-teacher-1"),
    "human-pairs": ("sft-opus-1-vs-base", "flywheel/qwen3.5-9b-sft-opus-1"),
}


@serve_app.command("test-adapters")
def serve_test_adapters(
    sentences: Annotated[int, typer.Option(min=10, help="Sentences per adapter.")] = 100,
    timed: Annotated[int, typer.Option(min=2, help="Answers timed one at a time.")] = 10,
    snapshot_starts: Annotated[int, typer.Option(min=0, help="Restored starts to time.")] = 2,
    yes: Confirm = False,
    data_dir: DataDir = Path("data"),
) -> None:
    """Serve one base model with every trained adapter, and check quality and speed.

    The requests run from a small Modal container, so a sleeping laptop can't
    break the test; rerun the command to collect a run that is still going.
    """
    os.environ["FLYWHEEL_SERVE_MODE"] = "test"
    from flywheel.evals import metrics
    from flywheel.serve import modal_app

    if modal_app.LIVE:
        raise typer.BadParameter("the serving app was loaded in live mode; run the test on its own")
    rate = modal_app.usd_per_second()
    typer.echo(
        f"one start with {len(modal_app.ADAPTERS)} adapters on {modal_app.BASE_KEY}: "
        f"{sentences} sentences each and {2 * timed} timed answers, then "
        f"{snapshot_starts} restored starts after the snapshot is made. "
        f"At ${rate * 3600:.2f} an hour; the driver stops after "
        f"{modal_app.DRIVER_TIMEOUT_SECONDS // 60} minutes, about "
        f"${modal_app.DRIVER_TIMEOUT_SECONDS * rate:.2f} at most."
    )
    if not yes:
        typer.echo("Nothing was started. Pass --yes to run this.")
        return

    segments = _load_segments(EvalConfig.from_toml(Path("configs/eval.baseline.toml")), data_dir)
    chosen = judging.choose_segments(segments, sentences, "flywheel-v1")
    prompts = [translating.build_prompt(segment) for segment in chosen]
    references = [segment.reference for segment in chosen]
    key = _serve_key()
    import modal

    path = data_dir / "serve" / "adapters.json"
    call_path = data_dir / "serve" / "adapters-call.json"
    pending = json.loads(call_path.read_text()) if call_path.exists() else None
    if pending is None:
        modal_app.app.deploy()

        def endpoint(name: str) -> str:
            return str(modal.Cls.from_name(modal_app.APP_NAME, name)().serve.get_web_url())

        spec = {
            "urls": {"plain": endpoint("Adapters"), "snapshot": endpoint("AdapterSnapshot")},
            "key": key,
            "prompts": prompts,
            "adapters": list(modal_app.ADAPTERS),
            "timed": timed,
            "snapshot_starts": 1 + snapshot_starts,
            "start_limit": float(modal_app.START_TIMEOUT_SECONDS),
            "idle_seconds": float(modal_app.IDLE_SECONDS),
            "workers": modal_app.MAX_SERVING_SEQS,
        }
        driver = modal.Function.from_name(modal_app.APP_NAME, "drive_adapter_test")
        call_id = driver.spawn(spec).object_id
        write_json(call_path, {"call_id": call_id, "started": datetime.now(UTC).isoformat()})
        typer.echo(f"started on Modal as {call_id}; it runs for up to 40 minutes")
    else:
        call_id = pending["call_id"]
        typer.echo(f"collecting {call_id}, started {pending['started']}")
    raw: dict[str, Any] | None = None
    try:
        while raw is None:
            try:
                raw = modal.FunctionCall.from_id(call_id).get(timeout=120)
            except (TimeoutError, modal.exception.ConnectionError, OSError):
                typer.echo("still running")
    except modal.exception.Error as err:
        raw = {"stopped": f"the driver failed: {err}"}
    finally:
        if raw is not None:
            modal_app.app_stop()
            call_path.unlink(missing_ok=True)

    results: dict[str, Any] = {"base": modal_app.BASE_KEY, "adapters": modal_app.ADAPTERS}
    results |= {k: v for k, v in raw.items() if k != "answers"}
    quality: dict[str, Any] = {}
    for name, answers in (raw.get("answers") or {}).items():
        run, model_id = MERGED_RUNS[name]
        merged = translating.read_translations(data_dir / "runs" / run / "translations.jsonl")
        kept = [i for i, segment in enumerate(chosen) if (model_id, segment.id) in merged]
        ours = metrics.chrf_stats([answers[i] for i in kept], [references[i] for i in kept])
        theirs = metrics.chrf_stats(
            [merged[(model_id, chosen[i].id)].output or "" for i in kept],
            [references[i] for i in kept],
        )
        weights = metrics.resample_weights(len(kept), 2000, f"flywheel-v1|adapters|{name}")
        difference = metrics.chrf_difference(ours, theirs, weights)
        quality[name] = {
            "sentences": len(kept),
            "adapter_chrf": round(metrics.chrf(ours), 2),
            "merged_chrf": round(metrics.chrf(theirs), 2),
            "difference": {k: round(v, 2) for k, v in difference._asdict().items()},
            "examples": [
                {"adapter": answers[i], "merged": merged[(model_id, chosen[i].id)].output}
                for i in kept[:3]
            ],
        }
        typer.echo(f"{name}: adapter minus merged chrF++ {quality[name]['difference']}")
    results["quality"] = quality
    write_json(path, results)
    if results.get("stopped"):
        typer.echo(str(results["stopped"]), err=True)
    for start in results.get("snapshot_starts", []):
        typer.echo(f"snapshot start: {start}")
    typer.echo(f"wrote {path}")


@serve_app.command("test")
def serve_test(
    variant: Annotated[str, typer.Argument(help="plain or snapshot.")],
    starts: Annotated[int, typer.Option(min=1, help="Cold starts to measure.")] = 10,
    setup: Annotated[
        int | None,
        typer.Option(help="Starts left out first, while a snapshot is made. 3 for snapshot."),
    ] = None,
    warm: Annotated[int, typer.Option(min=0, help="Warm answers after each first one.")] = 10,
    max_cost_usd: Annotated[float, typer.Option(min=0, help="Stop before passing this.")] = 2.0,
    start_limit: Annotated[
        float, typer.Option(min=30, help="Seconds a start may take before it counts as failed.")
    ] = 600.0,
    yes: Confirm = False,
    data_dir: DataDir = Path("data"),
) -> None:
    """Measure cold starts of the serving endpoint, as the app would see them."""
    os.environ["FLYWHEEL_SERVE_MODE"] = "test"
    from flywheel.serve import coldstart, modal_app

    if modal_app.LIVE:
        raise typer.BadParameter("the serving app was loaded in live mode; run the test on its own")

    classes = {"plain": "Plain", "snapshot": "Snapshot"}
    if variant not in classes:
        raise typer.BadParameter("variant must be plain or snapshot")
    setup_starts = setup if setup is not None else (3 if variant == "snapshot" else 0)
    rate = modal_app.usd_per_second()
    worst = coldstart.worst_start_usd(start_limit, warm + 1, rate)
    total = setup_starts + starts
    typer.echo(
        f"{total} cold starts of {modal_app.WEIGHTS_KEY} ({variant}), {warm + 1} answers each, "
        f"at ${rate * 3600:.2f} an hour. Each start costs at most ${worst:.2f}, "
        f"and the test stops before passing ${max_cost_usd:.2f}."
    )
    if not yes:
        typer.echo("Nothing was started. Pass --yes to run this.")
        return

    segments = _load_segments(EvalConfig.from_toml(Path("configs/eval.baseline.toml")), data_dir)
    prompts = [
        translating.build_prompt(segment)
        for segment in judging.choose_segments(segments, warm + 1, "coldstart")
    ]
    key = _serve_key()
    import modal

    modal_app.app.deploy()
    app_id = str(modal_app.app.app_id)
    url = modal.Cls.from_name(modal_app.APP_NAME, classes[variant])().serve.get_web_url()
    results_path = data_dir / "serve" / f"coldstart-{variant}.json"
    measured: list[coldstart.Start] = []
    failure: str | None = None
    try:
        with httpx.Client() as client:
            probe = coldstart.Probe(client, str(url), key, modal_app.SERVED_NAME, start_limit)
            for index in range(total):
                spent = sum(start.up_s for start in measured) * rate
                if spent + worst > max_cost_usd:
                    failure = f"stopped before start {index + 1}: ${spent:.2f} spent"
                    break
                coldstart.wait_until_cold(lambda: _running_containers(app_id), 300)
                try:
                    measured.append(probe.start(prompts))
                except (coldstart.StartFailed, httpx.HTTPError) as err:
                    failure = f"start {index + 1} failed: {err}"
                    break
                last = measured[-1]
                typer.echo(
                    f"start {index + 1}: ready {last.ready_s:.1f}s, first answer "
                    f"{last.first_s:.1f}s, warm median "
                    f"{statistics.median(last.warm_s) if last.warm_s else 0:.1f}s"
                )
                write_json(
                    results_path,
                    {
                        "variant": variant,
                        "weights": modal_app.WEIGHTS_KEY,
                        "starts": [start.as_json() for start in measured],
                        "summary": coldstart.summarize(measured, setup_starts, rate),
                        "stopped": None,
                    },
                )
    finally:
        modal_app.app_stop()
    summary = coldstart.summarize(measured, setup_starts, rate)
    write_json(
        results_path,
        {
            "variant": variant,
            "weights": modal_app.WEIGHTS_KEY,
            "starts": [start.as_json() for start in measured],
            "summary": summary,
            "stopped": failure,
        },
    )
    if failure:
        typer.echo(failure, err=True)
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"wrote {results_path}")


COMPARISONS_SOURCE = "ai-lang-translation"
POSITION_CONFIG = Path("configs/eval.baseline.toml")


def _cycle_steps(plan: LanguagePlan, refresh: Callable[[], None], data_dir: Path) -> Any:
    """The real work behind each stage of `flywheel cycle`, for one language."""
    from flywheel.cycle import configs as cycle_configs
    from flywheel.cycle import ledger
    from flywheel.cycle.run import Steps, TrainStatus

    root = data_dir / "cycle"
    ledger_path = layout.ledger_path(data_dir)
    code = plan.code

    def paths(name: str) -> cycle_configs.RunPaths:
        return cycle_configs.RunPaths.under(root / "configs", name)

    def refresh_data() -> str:
        refresh()
        dataset = DatasetConfig(target_languages=[code])
        return _build_snapshot("sft", data_dir, dataset).digest

    def votes_in(digest: str) -> int:
        """The app's votes and the speakers' picks and corrections in a snapshot."""
        meta = _snapshot_manifest(data_dir, digest) or {}
        counted = meta.get("counts", {}).get("sources", {})
        return sum(int(counted.get(name, 0)) for name in (COMPARISONS_SOURCE, picks.SOURCE))

    def live() -> str | None:
        registry = _registry(data_dir)
        try:
            record = registry.live(code)
            return record.id if record else None
        finally:
            registry.close()

    def new_votes(digest: str) -> int:
        current = live()
        if current is None:
            return votes_in(digest)
        registry = _registry(data_dir)
        try:
            seen = votes_in(registry.get(current).dataset_hash)
        finally:
            registry.close()
        return votes_in(digest) - seen

    def next_name() -> str:
        registry = _registry(data_dir)
        try:
            taken = [
                m.id for m in registry.models(language=code) if m.id.startswith(plan.name_prefix)
            ]
        finally:
            registry.close()
        return f"{plan.name_prefix}-{len(taken) + 1}"

    def write_configs(name: str, digest: str, against: str | None) -> None:
        human = cycle_configs.release_check(
            plan.gate.human_check, against is None, _judge_trusted(data_dir, code)
        )
        cycle_configs.write_all(root / "configs", plan, name, digest, against, human)

    def human_check_of(name: str) -> bool | str:
        return RunConfig.from_toml(paths(name).run).gate.human_check

    def estimate_training(name: str) -> float:
        config = RunConfig.from_toml(paths(name).run)
        with _training_errors():
            state = training.prepare(
                config, paths(name).run, data_dir, _together(), None, time.sleep
            )
        return float(state.estimate_usd or 0.0)

    def start_training(name: str) -> None:
        config = RunConfig.from_toml(paths(name).run)
        with _training_errors():
            training.submit(config, paths(name).run, data_dir, _together(), None)

    def training_status(name: str) -> TrainStatus:
        train_status(name, data_dir)
        state = training.TrainingState.load(training.run_dir(data_dir, name) / "state.json")
        if state.status == "completed":
            return "completed"
        return "failed" if state.status in TERMINAL_STATUSES else "running"

    def evaluate(name: str) -> bool:
        run = paths(name)
        try:
            for config in (run.eval, run.guard):
                eval_translate(config, None, True, data_dir)
            eval_judge(run.eval, True, data_dir)
            for config in (run.eval, run.guard):
                write_report(config, data_dir)
        except typer.Exit:
            return False
        return True

    def gated(name: str) -> "gate.Outcome":
        run = paths(name)
        position = POSITION_CONFIG if code == _first() else None
        promote(name, run.eval, run.guard, position, data_dir)
        registry = _registry(data_dir)
        try:
            status = registry.get(name).status
            failed = any(c.reason.startswith(GATE_FAILED) for c in registry.history(name))
        finally:
            registry.close()
        if status in LIVE_STATUSES:
            return "pass"
        return "fail" if failed else "waiting"

    def gate_step(name: str) -> "gate.Outcome":
        """The gate, and the speaker's check before release when the run needs one.

        The check goes to the rater app as round `gate-<run>`, the same sentences and
        rule as an audit, and the gate is applied again once a speaker has finished it.
        """
        outcome = gated(name)
        if outcome != "waiting" or human_check_of(name) is not True:
            return outcome
        run = paths(name)
        rival = next(m.id for m in EvalConfig.from_toml(run.eval).models if m.role == "compare")
        round_name = f"gate-{name}"
        try:
            app = _rater_app()
            if app is None:
                typer.echo(f"{name}'s check before release needs the rater app, which isn't up")
                return "waiting"
            rows = rate_export(
                round_name, [run.eval], f"{cycle_configs.model_id(name)},{rival}", data_dir
            )
            app.publish(round_name, code, "gate", rater_client.items(rows), 1)
            if not _collect_round(app, round_name, data_dir):
                typer.echo(f"{name}'s check before release is round {round_name} in the rater app")
                return "waiting"
        except Exception as err:  # the round and its scores stay in the app; try again next pass
            typer.echo(f"couldn't reach the rater app for {round_name}: {err}")
            return "waiting"
        outcome = gated(name)
        if outcome != "waiting":
            app.close_round(round_name)
        return outcome

    def write_audit(name: str) -> str | None:
        if human_check_of(name) != "after":
            return None
        run = paths(name)
        rival = next(m.id for m in EvalConfig.from_toml(run.eval).models if m.role == "compare")
        round_name = f"audit-{name}"
        rows = rate_export(
            round_name, [run.eval], f"{cycle_configs.model_id(name)},{rival}", data_dir
        )
        sheet = f"sheet at {data_dir / 'ratings' / round_name / 'sheet.csv'}"
        try:
            app = _rater_app()
            if app is None:
                return f"{sheet}; the rater app isn't deployed"
            app.publish(round_name, code, "audit", rater_client.items(rows), 1)
        except Exception as err:  # the version is already live, so the sheet must still go out
            return f"{sheet}; the rater app refused it: {err}"
        return f"round {round_name} in the rater app ({len(rows)} rows), or as a {sheet}"

    def decided(name: str) -> bool:
        registry = _registry(data_dir)
        try:
            return any(c.reason.startswith("audit ") for c in registry.history(name))
        finally:
            registry.close()

    def audit_done(name: str) -> bool:
        """Decided already, or decided now from the rater app's finished scores."""
        if decided(name):
            return True
        round_name = f"audit-{name}"
        try:
            app = _rater_app()
            if app is None or not _collect_round(app, round_name, data_dir):
                return False
        except Exception as err:  # the scores stay in the app; the next pass tries again
            typer.echo(f"couldn't collect {round_name} from the rater app: {err}")
            return False
        audit_decide(name, None, data_dir)
        if decided(name):
            app.close_round(round_name)
            return True
        return False

    return Steps(
        refresh_data=refresh_data,
        new_votes=new_votes,
        live=live,
        next_name=next_name,
        write_configs=write_configs,
        estimate_training=estimate_training,
        start_training=start_training,
        training_status=training_status,
        evaluate=evaluate,
        gate=gate_step,
        go_live=lambda name: typer.echo(_serve_live(data_dir)),
        write_audit=write_audit,
        audit_done=audit_done,
        spent_this_month=lambda: ledger.spent_in_month(ledger_path),
        record_spend=lambda run, kind, usd: ledger.record(ledger_path, run, code, kind, usd),
        spent_on_language=lambda: ledger.spent_in_month(ledger_path, language=code),
    )


def _rater_app() -> "rater_client.RaterApp | None":
    """The deployed rater app, or None. Tests put a fake here."""
    return rater_client.remote()


def _collect_round(app: "rater_client.RaterApp", round_name: str, data_dir: Path) -> bool:
    """Store a round's scores from the rater app once enough raters have finished it."""
    collected = app.collect(round_name)
    if not collected["complete"]:
        return False
    directory = data_dir / "ratings" / round_name
    key = json.loads((directory / "key.json").read_text(encoding="utf-8"))
    for rater_id, ratings in rater_client.to_ratings(collected, key, round_name).items():
        write_jsonl(directory / f"ratings-{rater_id}.jsonl", ratings)
        rate = rating.check_pass_rate(ratings)
        checks = "no hidden checks" if rate is None else f"hidden checks passed: {rate:.0%}"
        typer.echo(f"stored {len(ratings)} ratings from {rater_id} for {round_name}, {checks}")
    return True


PICK_POOL = "picks"  # data/sources/picks.jsonl


def _pick_pool(data_dir: Path, size: int, cache_dir: Path = Path(".cache")) -> list[SourceText]:
    """Public English sentences for pick rounds, made once and kept on the volume.

    Each shared source is drawn again with the teacher's seed and a larger size, and
    the teacher's sample is left out, so the live version never trained on these.
    The two sources alternate, so each round has some of each.
    """
    path = data_dir / "sources" / f"{PICK_POOL}.jsonl"
    if path.exists():
        return read_jsonl(path, SourceText)
    drawn: list[list[SourceText]] = []
    for name in TEACHER_SOURCES:
        stored = read_jsonl(data_dir / "sources" / f"{name}.jsonl", SourceText)
        taken = {normalize_text(text.text) for text in stored}
        more = _draw_source(name, len(stored) + size, "flywheel-v1", cache_dir).texts
        drawn.append([text for text in more if normalize_text(text.text) not in taken][:size])
    pool = [text for group in zip(*drawn, strict=False) for text in group]
    write_jsonl(path, pool)
    return pool


def _picks_step(each: LanguagePlan, data_dir: Path, spend: bool) -> list[str]:
    """Keep pick rounds ready ahead of a live language's speakers (0025 step 5, 0026).

    Finished rounds' picks and corrections become events that may train. A new round
    is made when a speaker who accepted the terms has fewer than `PICKS_AHEAD` rows
    left, with at most `MAX_OPEN_PICKS` open: the live version and the rival
    translate new sentences from the pick pool, inside the day's pick budget. The
    rater app is told what happened, so a waiting speaker sees why.
    """
    from flywheel.cycle import configs as cycle_configs
    from flywheel.cycle import ledger
    from flywheel.raters.store import MAX_OPEN_PICKS, PICK, PICKS_AHEAD

    app = _rater_app()
    if app is None:
        return []
    code = each.code
    rules = each.config.picks
    state_path = layout.state_path(data_dir, code).with_name("picks.json")
    state: dict[str, Any] = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.exists()
        else {"made": 0, "open": [], "translating": None, "used": []}
    )
    if not isinstance(state["open"], list):  # one round at a time, before 0026
        state["open"] = [state["open"]] if state["open"] else []
    said: list[str] = []

    def answer(pick_state: str, *messages: str) -> list[str]:
        if spend:  # a pass without spending leaves the app as it was
            app.set_pick_state(code, pick_state)
        return [*said, *messages]

    for name in list(state["open"]):
        collected = app.collect(name)
        if not collected["complete"]:
            continue
        directory = data_dir / "ratings" / name
        key = json.loads((directory / "key.json").read_text(encoding="utf-8"))
        converted = picks.to_events(collected["picks"], key, name, each.language.source or "", code)
        write_json(directory / "picks.json", collected["picks"])
        _store_events(converted.events, name, data_dir, code)
        app.close_round(name)
        state["open"].remove(name)
        write_json(state_path, state)
        counts = ", ".join(f"{count} {kind}" for kind, count in sorted(converted.counts.items()))
        said.append(f"{name} is finished ({counts}); {len(converted.events)} may train")

    registry = _registry(data_dir)
    try:
        live = registry.live(code)
    finally:
        registry.close()
    if live is None:
        return answer("stopped")
    overview = app.overview()
    speakers = [r[0] for r in overview["raters"] if r[1] == code and r[2] and r[3]]
    if not speakers:
        return answer("stopped", "no speaker has accepted the terms, so no pick round")

    name = picks.round_name(code, state["made"] + 1)
    eval_set = data_dir / "eval" / f"{name}.jsonl"
    config_path = data_dir / "cycle" / "configs" / f"picks.{name}.toml"
    live_id = cycle_configs.model_id(live.id)
    if state["translating"] != name:
        open_rounds = [
            r
            for r in overview["rounds"]
            if r["name"] in state["open"] and r["purpose"] == PICK and not r["closed"]
        ]
        left = min(
            sum(r["rows"] - r["by_rater"].get(speaker, 0) for r in open_rounds)
            for speaker in speakers
        )
        if state["open"] and (left >= PICKS_AHEAD or len(state["open"]) >= MAX_OPEN_PICKS):
            opened = ", ".join(state["open"])
            return answer("ready", f"{opened} open, {left} rows left; waiting for a speaker")
        if not spend:
            return answer("stopped", f"{name} would start here with spending allowed")
        if not os.environ.get("OPENROUTER_API_KEY"):
            return answer(
                "stopped", f"{name} needs OPENROUTER_API_KEY for the rival, {rules.rival.id}"
            )
        ledger_path = layout.ledger_path(data_dir)
        need = hosted.worst_case_usd(rules.sentences) + rules.max_cost_usd
        left_usd = min(
            each.config.budget.monthly_usd - ledger.spent_in_month(ledger_path),
            each.monthly_usd - ledger.spent_in_month(ledger_path, language=code),
        )
        if need > left_usd:
            return answer(
                "stopped", f"{name} could cost ${need:.2f} and ${left_usd:.2f} is left; next month"
            )
        today = rules.daily_usd - ledger.spent_today(ledger_path, code, "picks")
        if need > today:
            return answer(
                "today",
                f"{name} could cost ${need:.2f} and ${today:.2f} of today's pick budget "
                "is left; tomorrow",
            )
        used = set(state["used"])
        sentences = [text for text in _pick_pool(data_dir, rules.pool) if text.id not in used][
            : rules.sentences
        ]
        if len(sentences) < rules.sentences:
            return answer("stopped", "the pick pool is used up; raise [picks] pool to draw more")
        write_jsonl(
            eval_set,
            [
                EvalSegment(
                    id=text.id,
                    corpus=text.corpus,
                    split=PICK_POOL,
                    src_lang=each.language.source or "",
                    tgt_lang=code,
                    source=text.text,
                    reference="",
                )
                for text in sentences
            ],
        )
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            cycle_configs.picks_toml(name, live.id, rules.rival, rules.max_cost_usd),
            encoding="utf-8",
        )
        state["translating"] = name
        state["used"] = [*state["used"], *(text.id for text in sentences)]
        write_json(state_path, state)
    if not spend:
        return answer("stopped", f"{name} is ready to translate; run with spending allowed")
    try:
        eval_translate(config_path, None, True, data_dir)
    except typer.Exit:
        return answer("ready", f"{name}'s translations didn't finish; the next pass carries on")
    records = translating.read_translations(data_dir / "runs" / name / "translations.jsonl")
    cost = sum(record.cost_usd for record in records.values())
    ledger.record(layout.ledger_path(data_dir), name, code, "picks", cost)
    outputs = {key: record.output for key, record in records.items() if record.output}
    sentences = [
        SourceText(id=s.id, corpus=s.corpus, document=None, text=s.source)
        for s in read_jsonl(eval_set, EvalSegment)
    ]
    good = rating.reference_pairs(
        read_jsonl(data_dir / "eval" / f"{each.language.eval_set('dev')}.jsonl", EvalSegment)
    )
    made = picks.build(name, sentences, outputs, live_id, rules.rival.id, good, rules.checks)
    write_json(data_dir / "ratings" / name / "key.json", made.key)
    app.publish(name, code, PICK, made.items, 1)
    state.update(made=state["made"] + 1, open=[*state["open"], name], translating=None)
    write_json(state_path, state)
    left_out = sum(made.dropped.values())
    return answer(
        "ready",
        f"{name} is open: {len(made.items)} rows, {left_out} sentences left out "
        f"(the same, or a translation missing), ${cost:.2f}",
    )


IDLE_SPEAKER_DAYS = 7  # the log notes a speaker with work waiting who is away this long


def _snapshot_events(data_dir: Path, digest: str | None) -> set[str]:
    """The events a snapshot's examples came from."""
    if digest is None:
        return set()
    for path in sorted((data_dir / "datasets").glob(f"*-{digest[:12]}/examples.jsonl")):
        with path.open(encoding="utf-8") as lines:
            return {str(json.loads(line)["event_id"]) for line in lines if line.strip()}
    return set()


def _progress_report(each: LanguagePlan, data_dir: Path) -> "rater_report.LanguageReport":
    """Where the language stands, for the rater app (0026 step 2).

    A version's rows are the speaker's picks and translations its training examples
    came from, counted once each, so several DPO pairs from one pick count as one.
    """
    from flywheel.cycle import ledger
    from flywheel.cycle.run import CycleState
    from flywheel.schema.registry import LIVE

    code = each.code
    speakers: dict[str, str] = {}  # event id to speaker
    for path in sorted(layout.events_dir(data_dir, code).glob("picks-*.jsonl")):
        for event in read_jsonl(path, FeedbackEvent):
            if event.context.rater_id:
                speakers[event.id] = event.context.rater_id

    def by_speaker(events: set[str]) -> dict[str, int]:
        return dict(Counter(speakers[e] for e in events if e in speakers))

    versions: list[rater_report.Version] = []
    registry = _registry(data_dir)
    try:
        spans = []
        for model in registry.models(language=code):
            live_from = live_until = None
            for change in registry.history(model.id):
                if live_from is None and change.to_status in LIVE:
                    live_from = change.at
                elif live_from is not None and live_until is None and change.to_status not in LIVE:
                    live_until = change.at
            if live_from is not None:
                spans.append((live_from, live_until, model))
    finally:
        registry.close()
    trained: set[str] = set()
    for number, (live_from, live_until, model) in enumerate(sorted(spans, key=lambda x: x[0]), 1):
        used = _snapshot_events(data_dir, model.dataset_hash)
        if live_until is None:
            trained = used
        versions.append(
            rater_report.Version(
                number=number,
                model=model.id,
                live_from=live_from,
                live_until=live_until,
                rows=by_speaker(used),
            )
        )
    state = CycleState.load(layout.state_path(data_dir, code))
    ledger_path = layout.ledger_path(data_dir)
    return rater_report.LanguageReport(
        language=code,
        at=datetime.now(UTC),
        stage=state.stage,
        counted=state.counted,
        needed=each.min_new_votes,
        spent_month_usd=ledger.spent_in_month(ledger_path, language=code),
        cap_usd=each.monthly_usd,
        shared_left_usd=each.config.budget.monthly_usd - ledger.spent_in_month(ledger_path),
        versions=versions,
        waiting=by_speaker(_snapshot_events(data_dir, state.counted_in) - trained),
    )


def _report_progress(each: LanguagePlan, data_dir: Path, now: datetime | None = None) -> None:
    """Send the language's report to the rater app, and note any speaker who has
    work waiting and has been away a week. A failure here never stops a pass."""
    app = _rater_app()
    if app is None:
        return
    try:
        app.report(_progress_report(each, data_dir).model_dump(mode="json"))
        overview = app.overview()
    except Exception as err:
        _note_picks(each, [f"couldn't send progress to the rater app: {err}"], data_dir)
        return
    now = now or datetime.now(UTC)
    waiting: Counter[str] = Counter()
    for found in overview["rounds"]:
        if found["language"] == each.code and not found["closed"]:
            for rater_id, language, accepted, active in overview["raters"]:
                if language == each.code and accepted and active:
                    waiting[rater_id] += found["rows"] - found["by_rater"].get(rater_id, 0)
    away = []
    for rater_id, rows in sorted(waiting.items()):
        last = overview.get("activity", {}).get(rater_id, {}).get("last")
        since = datetime.fromisoformat(last) if last else None
        if rows and (since is None or now - since >= timedelta(days=IDLE_SPEAKER_DAYS)):
            when = f"since {since:%Y-%m-%d}" if since else "yet"
            away.append(f"{rater_id} has {rows} rows waiting and hasn't answered {when}")
    _note_picks(each, away, data_dir)


def _carried_live(lang: languages.Language, data_dir: Path) -> bool:
    """Whether the cycle carries a language as live: its status is live, or its
    onboarding reached a live version."""
    from flywheel.cycle import onboarding

    if lang.status == "live":
        return True
    return (
        lang.status == "onboarding"
        and onboarding.OnboardingState.load(layout.onboarding_path(data_dir, lang.code)).stage
        == "live"
    )


def _note_picks(each: LanguagePlan, messages: list[str], data_dir: Path) -> None:
    """Print the pick step's messages and keep them in the language's cycle log."""
    from flywheel.cycle.run import CycleState

    if not messages:
        return
    path = layout.state_path(data_dir, each.code)
    log = CycleState.load(path)
    for message in messages:
        log.note(message)
        typer.echo(f"{each.code}: {message}")
    log.save(path)


def _judge_trusted(data_dir: Path, code: str) -> bool | None:
    """Whether round 1 showed the judge agrees with this language's speakers.

    None for a language with no round 1, such as one added before 0025.
    """
    from flywheel.cycle.onboarding import OnboardingState

    path = layout.onboarding_path(data_dir, code)
    if not path.exists():
        return None
    judge = OnboardingState.load(path).judge
    return judge.trusted if judge is not None else None


def _cycle_languages(only: str | None) -> list[languages.Language]:
    """The languages a pass covers: every live or onboarding one, or the one asked for."""
    if only is not None:
        return [_target(only)]
    return languages.load().targets("live", "onboarding")


TEACHER_SOURCES = ("wikinews", "tatoeba")  # the shared English text every language gets


def _onboarding_rounds(code: str) -> tuple[str, str]:
    return f"onboard-{code}-baseline", f"onboard-{code}-teacher"


def _write_round(round_name: str, rows: list[rating.SheetRow], data_dir: Path) -> None:
    """The sheet and key for a round, as `rate export` writes them."""
    directory = data_dir / "ratings" / round_name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sheet.csv").write_text(rating.render_sheet(rows), encoding="utf-8")
    write_json(directory / "key.json", rating.key_entries(rows))


def _onboarding_steps(
    code: str,
    config: CycleConfig,
    data_dir: Path,
    cache_dir: Path = Path(".cache"),
    spend: bool = False,
    refresh: Callable[[], None] = lambda: None,
) -> Any:
    """The real work behind each stage of a new language's onboarding."""
    from flywheel.cycle import configs as cycle_configs
    from flywheel.cycle import ledger, onboarding

    language = _target(code)
    rules = config.onboarding
    ledger_path = layout.ledger_path(data_dir)
    baseline_config = cycle_configs.baseline_path(data_dir / "cycle" / "configs", language)
    baseline_round, teacher_round = _onboarding_rounds(code)

    def missing_keys(*names: str) -> str | None:
        absent = [name for name in names if not os.environ.get(name)]
        return f"{', '.join(absent)} not set" if absent else None

    def prepare() -> str | None:
        for name in TEACHER_SOURCES:
            if not (data_dir / "sources" / f"{name}.jsonl").exists():
                return f"no shared English text from {name}; run `flywheel ingest source {name}`"
        for split in flores.SPLITS:
            if not (data_dir / "eval" / f"{language.eval_set(split)}.jsonl").exists():
                ingest_flores(code, split, data_dir, cache_dir)
        cycle_configs.write_once(baseline_config, cycle_configs.baseline_toml(language, rules))
        return None

    def baseline() -> str | None:
        if missing := missing_keys("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
            return missing
        try:
            eval_translate(baseline_config, None, True, data_dir)
            eval_judge(baseline_config, True, data_dir)
            write_report(baseline_config, data_dir)
        except typer.Exit:
            return "stopped part way; the finished work is saved and the next pass carries on"
        return None

    def headroom() -> float:
        settings = EvalConfig.from_toml(baseline_config)
        found = json.loads((_run_dir(settings, data_dir) / "report.json").read_text())
        chrf = {row["model"]: row["chrf"]["value"] for row in found["models"]}
        best = max(chrf[model] for model in settings.model_ids("compare"))
        return float(best - chrf[settings.model_ids("base")[0]])

    def teacher_step() -> str | None:
        if missing := missing_keys("DEEPSEEK_API_KEY"):
            return missing
        share = rules.teacher_usd / len(TEACHER_SOURCES)
        try:
            for name in TEACHER_SOURCES:
                ingest_teacher(name, code, share, True, data_dir)
        except typer.Exit:
            return "stopped part way; the finished work is saved and the next pass carries on"
        return None

    def teacher_rows() -> list[rating.SheetRow]:
        curated = [
            item.event for item in read_jsonl(data_dir / "curated" / "train.jsonl", CuratedEvent)
        ]
        pairs = [
            event
            for event in curated
            if event.input.tgt_lang == code and event.source.startswith(teacher.source_name(""))
        ]
        dev = read_jsonl(data_dir / "eval" / f"{language.eval_set('dev')}.jsonl", EvalSegment)
        return rating.build_sample_rows(
            pairs,
            rating.reference_pairs(dev),
            "flywheel-v1",
            teacher_round,
            rules.teacher_sample,
            rules.teacher_checks,
        )

    def publish_round1() -> tuple[bool, str]:
        app = _rater_app()
        if app is None:
            return False, "the rater app isn't deployed"
        curate(data_dir, None)
        scored = rate_export(baseline_round, [baseline_config], None, data_dir)
        checked = teacher_rows()
        _write_round(teacher_round, checked, data_dir)
        try:
            for name, purpose, rows in (
                (baseline_round, "baseline", scored),
                (teacher_round, "teacher", checked),
            ):
                app.publish(name, code, purpose, rater_client.items(rows), 1)
        except Exception as err:  # the next pass publishes again; the same rows are a no-op
            return False, f"the rater app refused round 1: {err}"
        return True, (
            f"{baseline_round} ({len(scored)} rows) and {teacher_round} ({len(checked)} rows) "
            "in the rater app"
        )

    def collect_round1() -> "onboarding.Round1 | str":
        app = _rater_app()
        if app is None:
            return "the rater app isn't deployed"
        try:
            for name in (baseline_round, teacher_round):
                if not _collect_round(app, name, data_dir):
                    return f"a speaker to finish {name} in the rater app"
        except Exception as err:  # the scores stay in the app; the next pass tries again
            return f"couldn't collect round 1 from the rater app: {err}"
        settings = EvalConfig.from_toml(baseline_config)
        every = _load_ratings(data_dir)
        trusted = {
            name: [
                r
                for r in rating.trusted_ratings(
                    [r for r in every if r.round == name], settings.rating.min_check_pass
                )
                if r.check is None
            ]
            for name in (baseline_round, teacher_round)
        }
        for name, kept in trusted.items():
            if not kept:
                return (
                    f"a speaker who passes the hidden checks to finish {name}; "
                    "those who finished it missed them"
                )
        inputs = _load_inputs(settings, data_dir)
        pairs, agreed = onboarding.judge_agreement(
            trusted[baseline_round],
            settings.model_ids("base")[0],
            settings.model_ids("compare"),
            inputs.segments,
            report.stored_outputs(inputs),
            inputs.verdicts,
        )
        adequacy = onboarding.teacher_adequacy(
            trusted[teacher_round], settings.resamples, settings.seed
        )
        return onboarding.Round1(adequacy, pairs, agreed)

    def close_round1() -> None:
        app = _rater_app()
        if app is not None:
            for name in (baseline_round, teacher_round):
                app.close_round(name)

    def first_version_stands() -> "tuple[onboarding.FirstVersion, str] | None":
        registry = _registry(data_dir)
        try:
            current = registry.live(code)
            if current is not None:
                return "live", current.id
            for record in registry.models(language=code):
                if any(c.reason.startswith(GATE_FAILED) for c in registry.history(record.id)):
                    return "failed", record.id
        finally:
            registry.close()
        return None

    def first_version() -> "tuple[onboarding.FirstVersion, str]":
        """The language's first pass of the cycle: no votes needed, the teacher's data."""
        from flywheel.cycle.config import plan
        from flywheel.cycle.run import Settings, advance

        if (known := first_version_stands()) is not None:
            return known
        first_plan = plan(config, code)
        run_settings = Settings(
            min_new_votes=0,
            monthly_usd=config.budget.monthly_usd,
            eval_usd=config.budget.eval_usd,
            spend=spend,
            language_usd=first_plan.monthly_usd,
        )
        state = advance(
            layout.state_path(data_dir, code),
            _cycle_steps(first_plan, refresh, data_dir),
            run_settings,
        )
        for message in run_settings.messages:
            typer.echo(f"{code}: {message}")
        if (known := first_version_stands()) is not None:
            return known
        said = run_settings.messages[-1] if run_settings.messages else f"at {state.stage}"
        return "waiting", said

    return onboarding.Steps(
        prepare=prepare,
        baseline=baseline,
        headroom=headroom,
        teacher=teacher_step,
        publish_round1=publish_round1,
        collect_round1=collect_round1,
        close_round1=close_round1,
        first_version=first_version,
        spent_this_month=lambda: ledger.spent_in_month(ledger_path),
        spent_on_language=lambda: ledger.spent_in_month(ledger_path, language=code),
        record_spend=lambda kind, usd: ledger.record(
            ledger_path, f"onboard-{code}", code, kind, usd
        ),
    )


@app.command()
def migrate(
    yes: Annotated[bool, typer.Option("--yes", help="Make the changes.")] = False,
    data_dir: DataDir = Path("data"),
) -> None:
    """Move data from before languages were config into the first language's places, once."""
    first = _first()
    changes = layout.pending(data_dir, first)
    if not changes:
        typer.echo("nothing to migrate")
        return
    for line in changes:
        typer.echo(line)
    if not yes:
        typer.echo("Nothing was changed. Pass --yes to migrate.")
        return
    layout.migrate(data_dir, first)
    typer.echo(f"migrated {len(changes)} items to {first}")


@app.command()
def cycle(
    config: Annotated[Path, typer.Option(help="The cycle TOML file.")] = Path("configs/cycle.toml"),
    comparisons_export: Annotated[
        Path | None,
        typer.Option("--comparisons", help="An export of the app's comparisons table to load."),
    ] = None,
    language: Annotated[
        str | None, typer.Option(help="Only this language. Default: every live one.")
    ] = None,
    yes: Annotated[
        bool,
        typer.Option("--yes", help="Allow spending, inside the monthly budget in the config."),
    ] = False,
    data_dir: DataDir = Path("data"),
) -> None:
    """Move the loop forward: new votes, a new version, the gate, live, the audit.

    Safe to run on a schedule. Each run carries on from where the last one stopped,
    and stops when it has to wait, such as for training or for the audit. Each live
    language has its own pass, one after another, and then each language being added
    moves toward its first speaker round.
    """
    from flywheel.cycle import onboarding
    from flywheel.cycle.config import plan
    from flywheel.cycle.run import Settings, advance

    settings = CycleConfig.from_toml(config)
    _require_migrated(data_dir)
    chosen = _cycle_languages(language)
    carried = [lang for lang in chosen if _carried_live(lang, data_dir)]
    plans = [plan(settings, lang.code) for lang in carried]
    joining = [lang for lang in chosen if lang.status == "onboarding" and lang not in carried]
    for lang in chosen:
        if lang.status == "paused":
            typer.echo(f"{lang.code}: paused")
    refreshed: list[bool] = []

    def refresh() -> None:
        """Load the scan and curate once a pass, for whichever language needs it first."""
        if refreshed:
            return
        if comparisons_export is not None:
            _import_comparisons(comparisons_export, data_dir, _training_from(data_dir))
        curate(data_dir, None)
        refreshed.append(True)

    if not plans and not joining:
        typer.echo("no language is live or being added")
    for each in plans:
        run_settings = Settings(
            min_new_votes=each.min_new_votes,
            monthly_usd=settings.budget.monthly_usd,
            eval_usd=settings.budget.eval_usd,
            spend=yes,
            language_usd=each.monthly_usd,
        )
        state = advance(
            layout.state_path(data_dir, each.code),
            _cycle_steps(each, refresh, data_dir),
            run_settings,
        )
        for message in run_settings.messages:
            typer.echo(f"{each.code}: {message}")
        typer.echo(f"{each.code}: stage {state.stage}" + (f" ({state.run})" if state.run else ""))
        _note_picks(each, _picks_step(each, data_dir, yes), data_dir)
        if yes:  # a pass without spending leaves the app as it was
            _report_progress(each, data_dir)
    for lang in joining:
        joined = onboarding.Settings(
            rules=settings.onboarding,
            monthly_usd=settings.budget.monthly_usd,
            language_usd=lang.settings.monthly_usd,
            spend=yes,
        )
        found = onboarding.advance(
            layout.onboarding_path(data_dir, lang.code),
            _onboarding_steps(lang.code, settings, data_dir, spend=yes, refresh=refresh),
            joined,
        )
        for message in joined.messages:
            typer.echo(f"{lang.code}: {message}")
        typer.echo(f"{lang.code}: onboarding, at {found.stage}")


@app.command("picks")
def picks_now(
    tgt: LanguageArgument,
    config: Annotated[Path, typer.Option(help="The cycle TOML file.")] = Path("configs/cycle.toml"),
    yes: Annotated[
        bool, typer.Option("--yes", help="Allow spending, inside the day's pick budget.")
    ] = False,
    data_dir: DataDir = Path("data"),
) -> None:
    """Collect finished pick rounds for a live language and make the next, as the daily
    pass does. The rater app starts this when a speaker is running out of rows."""
    from flywheel.cycle.config import plan

    settings = CycleConfig.from_toml(config)
    _require_migrated(data_dir)
    lang = _target(tgt)
    if not _carried_live(lang, data_dir):
        typer.echo(f"{lang.code}: not live, so no pick rounds")
        app = _rater_app()
        if app is not None and yes:
            app.set_pick_state(lang.code, "stopped")
        return
    each = plan(settings, lang.code)
    _note_picks(each, _picks_step(each, data_dir, yes), data_dir)
    if yes:
        _report_progress(each, data_dir)


@app.command()
def status(
    config: Annotated[Path, typer.Option(help="The cycle TOML file.")] = Path("configs/cycle.toml"),
    data_dir: DataDir = Path("data"),
) -> None:
    """Where the loop stands: each language's live version, stage and log, and the spending."""
    from flywheel.cycle import ledger
    from flywheel.cycle.onboarding import OnboardingState
    from flywheel.cycle.run import CycleState

    settings = CycleConfig.from_toml(config)
    _require_migrated(data_dir)
    ledger_path = layout.ledger_path(data_dir)
    spent = ledger.spent_in_month(ledger_path)
    typer.echo(f"spent this month: ${spent:.2f} of ${settings.budget.monthly_usd:.2f}")
    registry = _registry(data_dir)
    try:
        registered = registry.languages()
        live = {code: registry.live(code) for code in registered}
    finally:
        registry.close()
    known = languages.load()
    shown = sorted({lang.code for lang in known.targets("live", "onboarding")} | set(registered))
    for code in shown:
        state = CycleState.load(layout.state_path(data_dir, code))
        record = live.get(code)
        name = known.name(code) if code in known else code
        cap = known.get(code).settings.monthly_usd if code in known else None
        here = ledger.spent_in_month(ledger_path, language=code)
        typer.echo(f"{name} ({code}), {known.get(code).status if code in known else 'no file'}")
        joining = code in known and known.get(code).status == "onboarding"
        onboarding_state = OnboardingState.load(layout.onboarding_path(data_dir, code))
        typer.echo(f"  live: {record.id if record else 'none'}")
        if not joining or onboarding_state.stage in ("first", "live"):
            typer.echo(f"  stage: {state.stage}" + (f" ({state.run})" if state.run else ""))
        typer.echo(f"  spent this month: ${here:.2f}" + (f" of ${cap:.2f}" if cap else ""))
        if state.stage == "audit" and state.run:
            typer.echo(
                f"  waiting for the audit of {state.run}, in the rater app, or as a sheet "
                f"from `flywheel remote sheet {state.run}`"
            )
        for line in state.log[-10:]:
            typer.echo(f"    {line}")
        if joining:
            typer.echo(f"  onboarding: at {onboarding_state.stage}")
            for line in onboarding_state.log[-10:]:
                typer.echo(f"    {line}")


audit_app = typer.Typer(no_args_is_help=True, help="The blind audit of a version after release.")
app.add_typer(audit_app, name="audit")


@audit_app.command("decide")
def audit_decide(
    model_id: str,
    round_name: Annotated[
        str | None, typer.Option("--round", help="Defaults to audit-<model>.")
    ] = None,
    data_dir: DataDir = Path("data"),
) -> None:
    """Apply the gate's human rule to a scored audit. A failure rolls back to the last version."""
    from flywheel.cycle import configs as cycle_configs

    run = cycle_configs.RunPaths.under(data_dir / "cycle" / "configs", model_id)
    settings = EvalConfig.from_toml(run.eval)
    round_name = round_name or f"audit-{model_id}"
    tested = cycle_configs.model_id(model_id)
    rival = next(m.id for m in settings.models if m.role == "compare")
    ratings = [r for r in _load_ratings(data_dir) if r.round == round_name]
    check = gate.human_check(
        ratings, tested, rival, settings.rating, settings.resamples, settings.seed, True
    )
    evidence = {"round": round_name, "check": check.as_json()}
    registry = _registry(data_dir)
    try:
        if any(c.reason.startswith("audit ") for c in registry.history(model_id)):
            raise typer.BadParameter(f"{model_id}'s audit is already decided")
        if check.outcome == "waiting":
            typer.echo(f"waiting: {check.measured}")
            return
        if check.outcome == "pass":
            registry.hold(model_id, "audit passed", evidence)
            typer.echo(f"{model_id} passed its audit and stays live")
            return
        language = registry.get(model_id).language
        restored = registry.rollback(model_id, "audit failed: human", evidence)
    finally:
        registry.close()
    name = languages.name(language)
    found = f"{restored.id} is live again" if restored else f"{name} has no version live now"
    typer.echo(f"{model_id} failed its audit; {found}. {_serve_live(data_dir)}.")


language_app = typer.Typer(
    no_args_is_help=True, help="Add a target language, which the daily job then carries forward."
)
app.add_typer(language_app, name="language")

NEW_LANGUAGE = """\
# {name}, added with `flywheel language add` on {day}. See docs/decisions/0025.
# The daily job carries it through the baseline, the teacher, the first speaker round and
# its first version to live, spending at most what this file and configs/cycle.toml allow.

code = "{code}"
name = "{name}"
flores = "{flores}"
status = "onboarding"

# Its votes may train from an hour after its first version goes live, when the app
# starts showing that model; the app's privacy page covers every language with one.
# Set [cycle] training_from only to start later than that.
"""


@language_app.command("add")
def language_add(
    code: Annotated[str, typer.Argument(help="The app's code for it, such as ilo.")],
    name: Annotated[str, typer.Option(help="Its name in English, as prompts use it.")],
    flores_code: Annotated[
        str, typer.Option("--flores", help="FLORES-200's code for it, such as ilo_Latn.")
    ],
    yes: Annotated[
        bool, typer.Option("--yes", help="Write the file, which approves this spending.")
    ] = False,
    config: Annotated[Path, typer.Option(help="The cycle TOML file.")] = Path("configs/cycle.toml"),
    cache_dir: Annotated[Path, typer.Option(help="Where the download is kept.")] = Path(".cache"),
) -> None:
    """Add a target language: write its file, which the daily job then moves forward.

    Checks that FLORES-200 has the language, shows what onboarding may spend, and
    with --yes writes configs/languages/<code>.toml with the status `onboarding`.
    Merging that file and deploying the cycle starts it.
    """
    import re
    import tarfile

    settings = CycleConfig.from_toml(config)
    directory = languages.directory()
    path = directory / f"{code}.toml"
    if not re.fullmatch(r"[a-z]{2,3}", code):
        raise typer.BadParameter(f"{code!r} is not a two- or three-letter code")
    if path.exists():
        raise typer.BadParameter(f"{path} already exists")
    if not re.fullmatch(r"[A-Za-z][A-Za-z ()'-]*", name):
        raise typer.BadParameter(f"{name!r} is not a language name")
    if not re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", flores_code):
        raise typer.BadParameter(f"{flores_code!r} is not a FLORES-200 code, such as ilo_Latn")
    taken = [lang.code for lang in languages.load().targets() if lang.flores == flores_code]
    if taken:
        raise typer.BadParameter(f"{taken[0]} already uses {flores_code}")
    with tarfile.open(flores.fetch_archive(cache_dir), "r:gz") as tar:
        present = set(tar.getnames())
    for split in flores.SPLITS:
        if f"./flores200_dataset/{split}/{flores_code}.{split}" not in present:
            raise typer.BadParameter(f"FLORES-200 has no {split} split for {flores_code}")
    rules = settings.onboarding
    text = NEW_LANGUAGE.format(
        code=code, name=name, flores=flores_code, day=datetime.now(UTC).date().isoformat()
    )
    added = languages.parse(text, directory)
    typer.echo(f"{name} ({code}): FLORES-200 has {flores_code}.")
    typer.echo("Onboarding, in daily passes, inside the shared budget:")
    typer.echo(
        f"  baseline: the base and {len(rules.app_models)} app models on FLORES devtest, "
        f"and the judge, up to ${rules.baseline_usd:.2f}. It stops here unless the base is "
        f"at least {rules.min_headroom_chrf:.1f} chrF++ below the best app model."
    )
    typer.echo(f"  teacher: the shared English text, up to ${rules.teacher_usd:.2f}")
    typer.echo(
        f"  round 1 in the rater app: {rules.rating_sentences} FLORES sentences per model and "
        f"{rules.teacher_sample} teacher pairs for a speaker, free. It stops here unless the "
        "teacher passes."
    )
    typer.echo(
        f"  first version: trained on the teacher's pairs, up to "
        f"${settings.run.max_cost_usd:.2f} as Together prices it before it starts, plus "
        f"${settings.budget.eval_usd:.2f} to evaluate it. It stops here unless it passes the "
        "gate."
    )
    typer.echo(
        f"  round 2 in the rater app: {settings.evaluation.audit_sentences} sentences from the "
        "first version and the base for a speaker, free. A pass puts it live on the shared "
        "endpoint."
    )
    typer.echo(f"  at most ${added.settings.monthly_usd:.2f} a month on {code}, from default.toml")
    if not yes:
        typer.echo("Nothing was written. Pass --yes to write the file and approve this.")
        return
    path.write_text(text, encoding="utf-8")
    languages.reload()
    try:
        languages.load().target(code)
    except Exception:
        path.unlink()
        languages.reload()
        raise
    typer.echo(f"wrote {path}")
    typer.echo(
        f"Next: merge it in a pull request, run `flywheel remote deploy`, and invite a speaker "
        f"with `flywheel raters invite {code}`. The daily job does the rest; "
        "`flywheel remote status` shows how far it has got."
    )


remote_app = typer.Typer(
    no_args_is_help=True,
    help="The cycle on Modal: its schedule, its data volume, its status and audits.",
)
app.add_typer(remote_app, name="remote")

# Downloaded weights stay here; Modal has its own copies. The archive is old PRs.
SEED_SKIP_DIRS = {"archive"}
SEED_SKIP_SUFFIXES = (".tar.zst",)


def seed_files(data_dir: Path) -> list[Path]:
    """The files of a data directory that the cycle needs on Modal."""
    return sorted(
        path
        for path in data_dir.rglob("*")
        if path.is_file()
        and path.relative_to(data_dir).parts[0] not in SEED_SKIP_DIRS
        and not path.name.endswith(SEED_SKIP_SUFFIXES)
        and path.name != ".DS_Store"
    )


def _remote(name: str) -> Any:
    import modal

    from flywheel.cycle import modal_job

    return modal.Function.from_name(modal_job.APP_NAME, name)


@remote_app.command("deploy")
def remote_deploy() -> None:
    """Deploy the daily cycle. Run from the repository root."""
    if not Path("pyproject.toml").exists():
        raise typer.BadParameter("run this from the repository root")
    from flywheel.cycle import modal_job

    modal_job.app.deploy()
    typer.echo(f"deployed {modal_job.APP_NAME}; it runs at {modal_job.SCHEDULE} (cron, UTC)")


@remote_app.command("seed")
def remote_seed(
    yes: Annotated[bool, typer.Option("--yes")] = False, data_dir: DataDir = Path("data")
) -> None:
    """Copy this data directory to the Modal volume, once, before the first scheduled run."""
    import modal

    from flywheel.cycle import modal_job

    files = seed_files(data_dir)
    size = sum(path.stat().st_size for path in files)
    typer.echo(f"{len(files)} files, {size / 1e6:.1f} MB, to the {modal_job.VOLUME_NAME} volume")
    volume = modal.Volume.from_name(modal_job.VOLUME_NAME, create_if_missing=True)
    try:
        if volume.listdir("/registry"):
            raise typer.BadParameter("the volume already holds a registry; it is not seeded twice")
    except modal.exception.NotFoundError:
        pass
    if not yes:
        typer.echo("Nothing was copied. Pass --yes to copy.")
        return
    with volume.batch_upload() as batch:
        for path in files:
            batch.put_file(path, "/" + path.relative_to(data_dir).as_posix())
    typer.echo("copied. From now on the volume is the cycle's data; this directory is a copy.")


@remote_app.command("run")
def remote_run(
    yes: Annotated[
        bool, typer.Option("--yes", help="Allow spending, inside the monthly budget.")
    ] = False,
) -> None:
    """Run a pass of the cycle on Modal now, as the schedule would."""
    typer.echo(_remote("work").remote("cycle", spend=yes), nl=False)


@remote_app.command("status")
def remote_status() -> None:
    """Where the loop on Modal stands."""
    typer.echo(_remote("status").remote(), nl=False)


@remote_app.command("sheet")
def remote_sheet(model_id: str, data_dir: DataDir = Path("data")) -> None:
    """Fetch a version's blind audit sheet for the speaker. Its key stays on Modal."""
    import modal

    from flywheel.cycle import modal_job

    volume = modal.Volume.from_name(modal_job.VOLUME_NAME)
    round_name = f"audit-{model_id}"
    try:
        content = b"".join(volume.read_file(f"ratings/{round_name}/sheet.csv"))
    except modal.exception.NotFoundError:
        raise typer.BadParameter(f"no audit sheet for {model_id} yet") from None
    destination = data_dir / "ratings" / round_name / "sheet.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    typer.echo(f"wrote {destination}. Never commit it.")


@remote_app.command("audit")
def remote_audit(
    model_id: str,
    scored: Path,
    rater: Annotated[str, typer.Option(help="A pseudonymous id. Never a name or email.")] = (
        "speaker-1"
    ),
) -> None:
    """Send a scored audit sheet to Modal and decide: keep the version, or roll back."""
    typer.echo(
        _remote("work").remote("audit", model=model_id, sheet=scored.read_bytes(), rater=rater),
        nl=False,
    )


raters_app = typer.Typer(
    no_args_is_help=True,
    help="The rater app on Modal: native speakers score rounds through a private link.",
)
app.add_typer(raters_app, name="raters")


def _deployed_raters() -> Any:
    found = rater_client.remote()
    if found is None:
        raise typer.BadParameter("the rater app isn't deployed; run `flywheel raters deploy`")
    return found


@raters_app.command("deploy")
def raters_deploy() -> None:
    """Deploy the rater app. It costs nothing while nobody is scoring."""
    if not Path("pyproject.toml").exists():
        raise typer.BadParameter("run this from the repository root")
    from flywheel.raters import modal_app

    modal_app.app.deploy()
    typer.echo(f"deployed {rater_client.APP_NAME}")


@raters_app.command("invite")
def raters_invite(tgt: LanguageArgument) -> None:
    """Make a private link for a new rater of a language. It is shown only this once."""
    language = _target(tgt)
    found = _deployed_raters()
    rater_id, token = found.invite(language.code)
    typer.echo(f"{rater_id}, a {language.name} rater: {found.url()}/r/{token}")
    typer.echo("Send it to the speaker privately. Anyone with the link can score as them.")


@raters_app.command("status")
def raters_status() -> None:
    """Each rater, and each round's progress and hidden-check pass rates."""
    overview = _deployed_raters().overview()
    if not overview["raters"]:
        typer.echo("no raters yet; invite one with `flywheel raters invite <code>`")
    if not overview["rounds"]:
        typer.echo("no rounds yet")
    activity = overview.get("activity", {})
    for rater_id, language, accepted, active in overview["raters"]:
        state = ("active" if active else "off") + ("" if accepted else ", terms not accepted yet")
        done = activity.get(rater_id)
        if done:
            last = f", last {done['last'][:16].replace('T', ' ')} UTC" if done["last"] else ""
            state += f"; {done['today']} today, {done['total']} in all{last}"
        typer.echo(f"{rater_id} ({language}): {state}")
    for found in overview.get("reports", []):
        report = rater_report.LanguageReport.model_validate(found)
        live = report.live()
        toward = (
            f"{report.counted} of {report.needed} toward the next run"
            if report.counted is not None
            else "not counted yet"
        )
        typer.echo(
            f"{report.language}: {report.stage}, {toward}, "
            f"${report.spent_month_usd:.2f} of ${report.cap_usd:.2f} this month, "
            f"live: {f'version {live.number} ({live.model})' if live else 'none'} "
            f"(as of {report.at:%Y-%m-%d %H:%M} UTC)"
        )
        for version in report.versions:
            if version.rows:
                rows = ", ".join(f"{r} {n}" for r, n in sorted(version.rows.items()))
                typer.echo(f"  version {version.number} learned from: {rows}")
        if report.waiting:
            rows = ", ".join(f"{r} {n}" for r, n in sorted(report.waiting.items()))
            typer.echo(f"  waiting for the next version: {rows}")
    for found in overview["rounds"]:
        status = "closed" if found["closed"] else "open"
        typer.echo(f"{found['name']} ({found['language']}, {found['purpose']}, {status})")
        for rater_id, count in found["by_rater"].items():
            rate = found["check_pass"].get(rater_id)
            checks = "no checks yet" if rate is None else f"checks {rate:.0%}"
            typer.echo(f"  {rater_id}: {count} of {found['rows']}, {checks}")


@raters_app.command("forget")
def raters_forget(
    rater_id: str, yes: Annotated[bool, typer.Option("--yes", help="Delete them.")] = False
) -> None:
    """Delete a rater's scores in the app and turn off their link, at their request."""
    if not yes:
        typer.echo(f"Nothing was deleted. Pass --yes to delete {rater_id}'s scores.")
        return
    removed = _deployed_raters().forget(rater_id)
    typer.echo(
        f"deleted {removed} scores and turned off {rater_id}'s link. Ratings already "
        "imported into data/ratings stay until you remove them there."
    )


@app.command()
def schema(
    out: Path = Path("schemas"),
    check: Annotated[bool, typer.Option(help="Fail if the files are out of date.")] = False,
) -> None:
    """Export JSON Schema for the canonical records."""
    if not check:
        write_schemas(out)
        typer.echo(f"wrote schemas to {out}")
        return
    stale = stale_schemas(out)
    if stale:
        typer.echo(f"out of date: {', '.join(stale)}. Run `flywheel schema`.", err=True)
        raise typer.Exit(code=1)
    typer.echo("schemas are current")


if __name__ == "__main__":
    app()
