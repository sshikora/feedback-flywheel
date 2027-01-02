"""The rater app on Modal: a web app for raters, a page for the operator, and the
calls the pipeline makes, all in one container that scales to zero.

The data sits in SQLite on its own volume, `flywheel-raters`. Every route and call
runs in one container at a time, and the volume is committed after each change,
so there is one writer. Raters reach the public app through their link. The
operator's page needs Modal's proxy auth. The daily cycle publishes rounds and
collects scores through `publish` and `collect`, which only code in this Modal
workspace can call.

When a speaker is running out of pick rows, the app starts the cycle's pick step
for their language (`_ask_cycle`). The test deployment never does, so it can't
make rounds for real speakers or spend.

Deploy it from the repository root with `flywheel raters deploy`.
"""

from pathlib import Path
from typing import Any

import modal

from flywheel.raters.client import APP_NAME, TEST

CYCLE_APP = "flywheel-cycle"
CYCLE_WORK = "work"  # the cycle's one writer, which runs one task at a time

VOLUME_NAME = APP_NAME
DATA = Path("/data")
LANGUAGES_DIR = "/app/configs/languages"
IDLE_SECONDS = 300  # a rater's next row finds the container awake

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(extras=["raters"])
    .env({"FLYWHEEL_LANGUAGES": LANGUAGES_DIR, "FLYWHEEL_RATERS_MODE": "test" if TEST else ""})
    .add_local_dir("configs/languages", LANGUAGES_DIR)
    .add_local_python_source("flywheel")
)
app = modal.App(APP_NAME)


def _ask_cycle(language: str) -> None:
    """Start the cycle's pick step for a language, and don't wait for it.

    It queues behind any other work on the cycle's data, such as the daily pass. A
    failure here only means the daily pass makes the round instead.
    """
    if TEST:
        print(f"test deployment: not asking the cycle for {language}'s next pick round")
        return
    try:
        work = modal.Function.from_name(CYCLE_APP, CYCLE_WORK)
        work.spawn("picks", spend=True, language=language)
    except Exception as err:
        print(f"couldn't ask the cycle for {language}'s next pick round: {err}")


@app.cls(
    image=image,
    volumes={str(DATA): volume},
    max_containers=1,
    scaledown_window=IDLE_SECONDS,
    cpu=0.25,
    memory=512,
    timeout=300,
)
@modal.concurrent(max_inputs=20)
class Raters:
    @modal.enter()
    def open(self) -> None:
        from flywheel.raters.store import RaterStore

        self.store = RaterStore(DATA / "raters.sqlite", after_write=volume.commit)

    @modal.exit()
    def shut(self) -> None:
        self.store.close()

    @modal.asgi_app(label=APP_NAME)
    def web(self) -> Any:
        from flywheel import languages
        from flywheel.raters.web import rater_app

        return rater_app(self.store, languages.name, _ask_cycle)

    @modal.asgi_app(label=f"{APP_NAME}-admin", requires_proxy_auth=True)
    def admin(self) -> Any:
        from flywheel.raters.web import admin_app

        return admin_app(self.store)

    @modal.method()
    def invite(self, language: str) -> tuple[str, str]:
        return self.store.invite(language)

    @modal.method()
    def publish(
        self, name: str, language: str, purpose: str, items: list[dict[str, Any]], needed: int
    ) -> int:
        from flywheel.raters.store import Item

        rows = [Item.model_validate(item) for item in items]
        return self.store.publish(name, language, purpose, rows, needed)

    @modal.method()
    def collect(self, name: str) -> dict[str, Any]:
        found = self.store.collect(name)
        return {
            "complete": found.complete,
            "finished": found.finished,
            "scores": [score.model_dump() for score in found.scores],
            "picks": [pick.model_dump() for pick in found.picks],
        }

    @modal.method()
    def close_round(self, name: str) -> None:
        self.store.close_round(name)

    @modal.method()
    def forget(self, rater_id: str) -> int:
        return self.store.forget(rater_id)

    @modal.method()
    def set_pick_state(self, language: str, state: str) -> None:
        self.store.set_pick_state(language, state)

    @modal.method()
    def report(self, body: dict[str, Any]) -> None:
        from flywheel.raters.report import LanguageReport

        self.store.save_report(LanguageReport.model_validate(body))

    @modal.method()
    def overview(self) -> dict[str, Any]:
        return {
            "raters": self.store.raters(),
            "rounds": [vars(r) for r in self.store.progress()],
            "activity": {rater: vars(a) for rater, a in self.store.activity().items()},
            "reports": [r.model_dump(mode="json") for r in self.store.reports()],
        }
