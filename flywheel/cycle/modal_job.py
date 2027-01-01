"""Run the cycle on Modal once a day, with its data on a private Modal volume.

The volume holds what `data/` holds on a laptop: events, snapshots, the registry,
runs, ratings and the cycle's state and ledger, but not downloaded weights. Each
day the job scans the app's comparisons table for new votes into every live
language, then runs `flywheel cycle --yes`, which gives each language a pass and
spends only inside the monthly budget. The raw scan
stays on the container's own disk and is deleted once the importer has scrubbed
it, so only scrubbed events reach the volume.

Work that changes the data runs in one function that never has more than one
container, so the daily run, an audit and a pick round can't write at the same
time: a call waits for the one before it. The rater app calls it for a pick round
when a speaker is running out of rows (docs/decisions/0026). Status only reads.

The keys come from three Modal secrets: `flywheel-cycle` (Together and the judge),
`flywheel-reader` (an AWS key that may only scan the comparisons table) and
`flywheel-serve` (the live endpoint's key). Starting evaluations and deploying the
live endpoint use the job's own Modal identity, so no Modal token is stored.

Deploy it from the repository root with `flywheel remote deploy`.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

APP_NAME = "flywheel-cycle"
VOLUME_NAME = "flywheel-data"
ROOT = Path("/app")
DATA = ROOT / "data"
SCHEDULE = "0 6 * * *"  # 06:00 UTC each day, 14:00 in the Philippines
# A pass that evaluates waits for two GPU calls, each capped at 30 minutes, then
# the judge. A pass with nothing to do takes a minute or two.
TIMEOUT_SECONDS = 4 * 3600
SOURCE = "/root"  # where Modal puts the flywheel package

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
# The function runs from /root, so the language files are named, not found from cwd.
LANGUAGES_DIR = ROOT / "configs" / "languages"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(extras=["cycle"])
    .env({"FLYWHEEL_LANGUAGES": str(LANGUAGES_DIR)})
    .add_local_dir("configs", str(ROOT / "configs"))
    .add_local_python_source("flywheel")
)
secrets = [
    modal.Secret.from_name(
        "flywheel-cycle", required_keys=["TOGETHER_API_KEY", "ANTHROPIC_API_KEY"]
    ),
    modal.Secret.from_name(
        "flywheel-reader",
        required_keys=[
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_REGION",
            "COMPARISONS_TABLE",
        ],
    ),
    modal.Secret.from_name("flywheel-serve", required_keys=["VLLM_API_KEY"]),
]
app = modal.App(APP_NAME)


def _flywheel(*args: str) -> str:
    """Run one flywheel command against the volume, and return what it printed."""
    done = subprocess.run(
        [sys.executable, "-m", "flywheel.cli", *args],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": SOURCE},
        capture_output=True,
        text=True,
    )
    output = done.stdout + done.stderr
    print(output, end="")
    if done.returncode != 0:
        raise RuntimeError(f"flywheel {args[0]} exited with {done.returncode}")
    return output


def _scan(path: Path) -> None:
    import boto3

    from flywheel import languages
    from flywheel.cycle.scan import scan_votes, write_scan

    # Onboarding languages too: one whose first version is live gets votes, and the
    # importer clears only those cast after its cutoff.
    targets = [language.code for language in languages.load().targets("live", "onboarding")]
    client = boto3.client("dynamodb", region_name=os.environ["AWS_REGION"])
    items = scan_votes(client, os.environ["COMPARISONS_TABLE"], targets)
    write_scan(path, items)
    print(f"scanned {len(items)} voted comparisons into {', '.join(targets) or 'no language'}")


def _migrate() -> str:
    """Move data from before languages were config, once. Does nothing after that."""
    return _flywheel("migrate", "--yes")


def _cycle(spend: bool) -> str:
    migrated = _migrate()
    with tempfile.TemporaryDirectory() as scratch:
        export = Path(scratch) / "comparisons.json"
        _scan(export)
        return migrated + _flywheel(
            "cycle", "--comparisons", str(export), *(["--yes"] if spend else [])
        )


def _picks(language: str) -> str:
    """Collect and make pick rounds for one language, inside the day's pick budget."""
    _migrate()
    return _flywheel("picks", language, "--yes")


def _audit(model: str, sheet: bytes, rater: str) -> str:
    _migrate()
    with tempfile.TemporaryDirectory() as scratch:
        scored = Path(scratch) / "scored.csv"
        scored.write_bytes(sheet)
        round_name = f"audit-{model}"
        config = f"data/cycle/configs/eval.{model}.toml"
        imported = _flywheel(
            "rate", "import", str(scored), "--round", round_name, "--rater", rater,
            "--config", config,
        )  # fmt: skip
    return imported + _flywheel("audit", "decide", model)


@app.function(
    image=image,
    volumes={str(DATA): volume},
    secrets=secrets,
    timeout=TIMEOUT_SECONDS,
    max_containers=1,
    cpu=1.0,
    memory=2048,
)
def work(
    task: str,
    spend: bool = False,
    model: str = "",
    sheet: bytes = b"",
    rater: str = "",
    language: str = "",
) -> str:
    """Change the data: a pass of the cycle, a scored audit, or one language's pick
    rounds. One at a time."""
    volume.reload()
    try:
        if task == "cycle":
            return _cycle(spend)
        if task == "audit":
            return _audit(model, sheet, rater)
        if task == "picks":
            if not spend:
                raise ValueError("a pick round is made only with spending allowed")
            return _picks(language)
        raise ValueError(f"unknown task {task}")
    finally:
        volume.commit()


@app.function(
    image=image, secrets=secrets, timeout=TIMEOUT_SECONDS + 600, schedule=modal.Cron(SCHEDULE)
)
def daily() -> None:
    """The scheduled pass, with spending allowed inside the budget."""
    work.remote("cycle", spend=True)


@app.function(image=image, volumes={str(DATA): volume}, timeout=300)
def status() -> str:
    """Where the loop stands. Reads only."""
    volume.reload()
    return _flywheel("status")
