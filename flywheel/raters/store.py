"""The rater app's data: raters, rounds, the rows to score, and the scores.

The app never learns which model wrote a row. The pipeline publishes a round as
row ids, sentences and translations, as on a blind sheet, and keeps the key. The
app does know which rows are hidden checks, so its admin page can show each
rater's pass rate while a round is still open. A rater never sees that.

Raters are pseudonymous. An invite token is shown once and stored only as its
hash, so the database alone can't be used to score as someone.
"""

import hashlib
import secrets
import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from flywheel.evals.rating import GOOD_CHECK_MIN, WRONG_CHECK_MAX

# Raise this when the terms change, so every rater accepts the new ones.
TERMS_VERSION = 1

Check = Literal["good", "wrong"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS raters (
    id TEXT PRIMARY KEY,
    language TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    terms_version INTEGER,
    terms_accepted_at TEXT,
    active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS rounds (
    name TEXT PRIMARY KEY,
    language TEXT NOT NULL,
    purpose TEXT NOT NULL,
    raters_needed INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    closed_at TEXT
);
CREATE TABLE IF NOT EXISTS items (
    round TEXT NOT NULL REFERENCES rounds(name),
    row TEXT NOT NULL,
    position INTEGER NOT NULL,
    source TEXT NOT NULL,
    translation TEXT NOT NULL,
    check_kind TEXT,
    PRIMARY KEY (round, row)
);
CREATE TABLE IF NOT EXISTS scores (
    round TEXT NOT NULL,
    row TEXT NOT NULL,
    rater_id TEXT NOT NULL REFERENCES raters(id),
    adequacy INTEGER NOT NULL CHECK (adequacy BETWEEN 1 AND 5),
    fluency INTEGER NOT NULL CHECK (fluency BETWEEN 1 AND 5),
    at TEXT NOT NULL,
    PRIMARY KEY (round, row, rater_id),
    FOREIGN KEY (round, row) REFERENCES items(round, row)
);
"""


class Item(BaseModel):
    """One row to score, as the pipeline publishes it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    row: str = Field(min_length=1)
    source: str = Field(min_length=1)
    translation: str
    check: Check | None = None


class Score(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    row: str
    rater_id: str
    adequacy: int = Field(ge=1, le=5)
    fluency: int = Field(ge=1, le=5)


@dataclass(frozen=True)
class Rater:
    id: str
    language: str
    terms_version: int | None
    active: bool

    @property
    def accepted_terms(self) -> bool:
        return self.terms_version == TERMS_VERSION


@dataclass(frozen=True)
class Task:
    round: str
    row: str
    source: str
    translation: str
    done: int
    total: int


@dataclass(frozen=True)
class Collected:
    """A round's scores from the raters who finished it."""

    complete: bool
    scores: list[Score]
    finished: list[str]


@dataclass(frozen=True)
class RoundProgress:
    name: str
    language: str
    purpose: str
    rows: int
    raters_needed: int
    closed: bool
    by_rater: dict[str, int]
    check_pass: dict[str, float | None]


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class RaterStore:
    """Every read and write goes through one lock, so one container serves them in turn.

    `after_write` runs after each change, such as a commit of the Modal volume.
    """

    def __init__(self, path: Path, after_write: Callable[[], None] = lambda: None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()
        self._after_write = after_write

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._db
            except BaseException:
                self._db.rollback()
                raise
            self._db.commit()
            self._after_write()

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._db

    # --- raters ---

    def invite(self, language: str) -> tuple[str, str]:
        """A new rater for one language. Returns their id and the token, shown only now."""
        token = secrets.token_urlsafe(24)
        with self._write() as db:
            (count,) = db.execute(
                "SELECT COUNT(*) FROM raters WHERE language = ?", (language,)
            ).fetchone()
            rater_id = f"{language}-rater-{count + 1}"
            db.execute(
                "INSERT INTO raters (id, language, token_hash, created_at) VALUES (?, ?, ?, ?)",
                (rater_id, language, hash_token(token), _now()),
            )
        return rater_id, token

    def rater(self, token: str) -> Rater | None:
        """The active rater with this token, or None."""
        with self._read() as db:
            row = db.execute(
                "SELECT id, language, terms_version, active FROM raters WHERE token_hash = ?",
                (hash_token(token),),
            ).fetchone()
        if row is None or not row[3]:
            return None
        return Rater(row[0], row[1], row[2], bool(row[3]))

    def accept_terms(self, rater_id: str) -> None:
        with self._write() as db:
            db.execute(
                "UPDATE raters SET terms_version = ?, terms_accepted_at = ? WHERE id = ?",
                (TERMS_VERSION, _now(), rater_id),
            )

    def deactivate(self, rater_id: str) -> bool:
        """Turn off a rater's link. Their scores stay."""
        with self._write() as db:
            changed = db.execute("UPDATE raters SET active = 0 WHERE id = ?", (rater_id,))
        return changed.rowcount == 1

    def forget(self, rater_id: str) -> int:
        """Remove a rater's scores and turn off their link, at their request."""
        with self._write() as db:
            removed = db.execute("DELETE FROM scores WHERE rater_id = ?", (rater_id,)).rowcount
            db.execute("UPDATE raters SET active = 0 WHERE id = ?", (rater_id,))
        return removed

    def raters(self) -> list[tuple[str, str, bool, bool]]:
        """Each rater's id, language, whether they accepted the terms, and whether active."""
        with self._read() as db:
            rows = db.execute(
                "SELECT id, language, terms_version, active FROM raters ORDER BY id"
            ).fetchall()
        return [(r[0], r[1], r[2] == TERMS_VERSION, bool(r[3])) for r in rows]

    # --- rounds ---

    def publish(
        self, name: str, language: str, purpose: str, items: Iterable[Item], raters_needed: int = 1
    ) -> int:
        """Open a round. Publishing the same round again with the same rows does nothing."""
        rows = list(items)
        if not rows:
            raise ValueError(f"{name} has no rows")
        if len({item.row for item in rows}) != len(rows):
            raise ValueError(f"{name} repeats a row id")
        with self._write() as db:
            existing = db.execute(
                "SELECT language, purpose FROM rounds WHERE name = ?", (name,)
            ).fetchone()
            if existing is not None:
                stored = [
                    Item(row=r, source=s, translation=t, check=c)
                    for r, s, t, c in db.execute(
                        "SELECT row, source, translation, check_kind FROM items "
                        "WHERE round = ? ORDER BY position",
                        (name,),
                    )
                ]
                if tuple(existing) != (language, purpose) or stored != rows:
                    raise ValueError(f"{name} is already published with other rows")
                return len(rows)
            db.execute(
                "INSERT INTO rounds (name, language, purpose, raters_needed, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (name, language, purpose, raters_needed, _now()),
            )
            db.executemany(
                "INSERT INTO items (round, row, position, source, translation, check_kind) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (name, item.row, index, item.source, item.translation, item.check)
                    for index, item in enumerate(rows)
                ],
            )
        return len(rows)

    def close_round(self, name: str) -> None:
        """Take a round out of every queue. Its scores stay."""
        with self._write() as db:
            db.execute(
                "UPDATE rounds SET closed_at = ? WHERE name = ? AND closed_at IS NULL",
                (_now(), name),
            )

    # --- scoring ---

    def next_task(self, rater: Rater) -> Task | None:
        """The rater's next unscored row, in the oldest open round of their language."""
        with self._read() as db:
            rounds = db.execute(
                "SELECT name FROM rounds WHERE language = ? AND closed_at IS NULL "
                "ORDER BY created_at, name",
                (rater.language,),
            ).fetchall()
            for (name,) in rounds:
                found = db.execute(
                    "SELECT row, source, translation FROM items WHERE round = ? AND row NOT IN "
                    "(SELECT row FROM scores WHERE round = ? AND rater_id = ?) "
                    "ORDER BY position LIMIT 1",
                    (name, name, rater.id),
                ).fetchone()
                if found is None:
                    continue
                (total,) = db.execute(
                    "SELECT COUNT(*) FROM items WHERE round = ?", (name,)
                ).fetchone()
                (done,) = db.execute(
                    "SELECT COUNT(*) FROM scores WHERE round = ? AND rater_id = ?",
                    (name, rater.id),
                ).fetchone()
                return Task(name, found[0], found[1], found[2], done, total)
        return None

    def submit(self, rater: Rater, round_name: str, row: str, adequacy: int, fluency: int) -> None:
        """Score one row. A second score for the same row replaces the first."""
        Score(row=row, rater_id=rater.id, adequacy=adequacy, fluency=fluency)
        with self._write() as db:
            found = db.execute(
                "SELECT 1 FROM items JOIN rounds ON rounds.name = items.round "
                "WHERE items.round = ? AND items.row = ? AND rounds.language = ? "
                "AND rounds.closed_at IS NULL",
                (round_name, row, rater.language),
            ).fetchone()
            if found is None:
                raise KeyError(f"{round_name}/{row} is not an open row for {rater.language}")
            db.execute(
                "INSERT INTO scores (round, row, rater_id, adequacy, fluency, at) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (round, row, rater_id) DO UPDATE SET "
                "adequacy = excluded.adequacy, fluency = excluded.fluency, at = excluded.at",
                (round_name, row, rater.id, adequacy, fluency, _now()),
            )

    # --- results ---

    def collect(self, name: str) -> Collected:
        """Scores from every rater who has scored the whole round."""
        with self._read() as db:
            meta = db.execute("SELECT raters_needed FROM rounds WHERE name = ?", (name,)).fetchone()
            if meta is None:
                raise KeyError(f"no round named {name}")
            (total,) = db.execute("SELECT COUNT(*) FROM items WHERE round = ?", (name,)).fetchone()
            finished = [
                rater_id
                for (rater_id,) in db.execute(
                    "SELECT rater_id FROM scores WHERE round = ? GROUP BY rater_id "
                    "HAVING COUNT(*) = ? ORDER BY rater_id",
                    (name, total),
                )
            ]
            scores = [
                Score(row=row, rater_id=rater_id, adequacy=adequacy, fluency=fluency)
                for row, rater_id, adequacy, fluency in db.execute(
                    "SELECT row, rater_id, adequacy, fluency FROM scores WHERE round = ? "
                    "ORDER BY rater_id, row",
                    (name,),
                )
                if rater_id in finished
            ]
        return Collected(len(finished) >= meta[0], scores, finished)

    def progress(self) -> list[RoundProgress]:
        """Each round, how far each rater has got, and how they did on the hidden checks."""
        with self._read() as db:
            rounds = db.execute(
                "SELECT name, language, purpose, raters_needed, closed_at FROM rounds "
                "ORDER BY created_at DESC, name"
            ).fetchall()
            found = []
            for name, language, purpose, needed, closed in rounds:
                (rows,) = db.execute(
                    "SELECT COUNT(*) FROM items WHERE round = ?", (name,)
                ).fetchone()
                by_rater = dict(
                    db.execute(
                        "SELECT rater_id, COUNT(*) FROM scores WHERE round = ? "
                        "GROUP BY rater_id ORDER BY rater_id",
                        (name,),
                    ).fetchall()
                )
                checks = db.execute(
                    "SELECT scores.rater_id, items.check_kind, scores.adequacy FROM scores "
                    "JOIN items ON items.round = scores.round AND items.row = scores.row "
                    "WHERE scores.round = ? AND items.check_kind IS NOT NULL",
                    (name,),
                ).fetchall()
                found.append(
                    RoundProgress(
                        name,
                        language,
                        purpose,
                        rows,
                        needed,
                        closed is not None,
                        by_rater,
                        {rater: _pass_rate(rater, checks) for rater in by_rater},
                    )
                )
        return found


def _pass_rate(rater: str, checks: list[tuple[str, str, int]]) -> float | None:
    """The same rule as the spreadsheet's hidden checks (flywheel.evals.rating)."""
    mine = [(kind, adequacy) for who, kind, adequacy in checks if who == rater]
    if not mine:
        return None
    passed = sum(
        adequacy >= GOOD_CHECK_MIN if kind == "good" else adequacy <= WRONG_CHECK_MAX
        for kind, adequacy in mine
    )
    return passed / len(mine)
