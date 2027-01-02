"""How the pipeline reaches the rater app: publish a round, collect its scores.

The round goes out as a blind sheet does, without the key: row ids, sentences,
translations, and which rows are hidden checks. The key stays with the pipeline,
which joins the scores back to models when they come in.
"""

import os
from collections.abc import Iterable, Mapping
from typing import Any, Protocol

from flywheel.evals.rating import SheetRow
from flywheel.schema import HumanRating

# A test deployment has its own app, volume and URLs, so it never touches real raters.
TEST = os.environ.get("FLYWHEEL_RATERS_MODE") == "test"
APP_NAME = "flywheel-raters-test" if TEST else "flywheel-raters"


class RaterApp(Protocol):
    def publish(
        self, name: str, language: str, purpose: str, items: list[dict[str, Any]], needed: int
    ) -> int: ...

    def collect(self, name: str) -> dict[str, Any]: ...

    def close_round(self, name: str) -> None: ...

    def overview(self) -> dict[str, Any]: ...

    def set_pick_state(self, language: str, state: str) -> None: ...

    def report(self, body: dict[str, Any]) -> None: ...


class _Remote:
    """The deployed app, called from this Modal workspace."""

    def __init__(self, handle: Any) -> None:
        self._handle = handle

    def publish(
        self, name: str, language: str, purpose: str, items: list[dict[str, Any]], needed: int
    ) -> int:
        return int(self._handle.publish.remote(name, language, purpose, items, needed))

    def collect(self, name: str) -> dict[str, Any]:
        return dict(self._handle.collect.remote(name))

    def close_round(self, name: str) -> None:
        self._handle.close_round.remote(name)

    def invite(self, language: str) -> tuple[str, str]:
        rater_id, token = self._handle.invite.remote(language)
        return str(rater_id), str(token)

    def forget(self, rater_id: str) -> int:
        return int(self._handle.forget.remote(rater_id))

    def overview(self) -> dict[str, Any]:
        return dict(self._handle.overview.remote())

    def set_pick_state(self, language: str, state: str) -> None:
        self._handle.set_pick_state.remote(language, state)

    def report(self, body: dict[str, Any]) -> None:
        self._handle.report.remote(body)

    def url(self) -> str:
        return str(self._handle.web.get_web_url())


def remote() -> _Remote | None:
    """The deployed app, or None if it isn't deployed."""
    import modal

    cls = modal.Cls.from_name(APP_NAME, "Raters")
    try:
        cls.hydrate()
    except modal.exception.NotFoundError:
        return None
    return _Remote(cls())


def items(rows: Iterable[SheetRow]) -> list[dict[str, Any]]:
    """The rows as the app stores them, with no model names."""
    return [
        {"row": r.row, "source": r.source, "translation": r.translation, "check": r.check}
        for r in rows
    ]


def to_ratings(
    collected: Mapping[str, Any], key: Mapping[str, Mapping[str, str | None]], round_name: str
) -> dict[str, list[HumanRating]]:
    """Each finished rater's scores joined to the key, as the spreadsheet import makes them."""
    found: dict[str, list[HumanRating]] = {}
    for score in collected["scores"]:
        entry = key.get(score["row"])
        if entry is None:
            raise ValueError(f"{round_name}: row {score['row']} is not in the key")
        check = entry["check"]
        found.setdefault(score["rater_id"], []).append(
            HumanRating(
                segment_id=str(entry["segment_id"]),
                model_id=str(entry["model_id"]),
                rater_id=score["rater_id"],
                round=round_name,
                adequacy=score["adequacy"],
                fluency=score["fluency"],
                check="good" if check == "good" else "wrong" if check == "wrong" else None,
            )
        )
    return found
