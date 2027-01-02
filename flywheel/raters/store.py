"""The rater app's data: raters, rounds, their rows, and the raters' answers.

A round is either scored or picked. In a scored round each row is one
translation, scored for adequacy and fluency. In a pick round (purpose "pick")
each row shows two translations of one sentence: the rater picks the better, and
may correct it or write their own.

The app never learns which model wrote a row. The pipeline publishes a round as
row ids, sentences and translations, as on a blind sheet, and keeps the key. The
app does know which rows are hidden checks, so its admin page can show each
rater's pass rate while a round is still open. A rater never sees that.

Raters are pseudonymous. An invite token is shown once and stored only as its
hash, so the database alone can't be used to score as someone.

Pick rounds stay ready ahead of a speaker (docs/decisions/0026): when one has
fewer than `PICKS_AHEAD` rows left, the app asks the cycle for the next round, no
more often than every `ASK_EVERY`, and shows that it's being made. The cycle says
back when a day's pick budget is used up, so the page can say when more will come.
"""

import hashlib
import secrets
import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from flywheel.evals.rating import GOOD_CHECK_MIN, WRONG_CHECK_MAX
from flywheel.raters.report import LanguageReport

# Raise this when the terms change, so every rater accepts the new ones.
# 2: picks and corrections train the model (docs/decisions/0025, step 5).
TERMS_VERSION = 2

PICK = "pick"  # the purpose of a pick round
MAX_CORRECTION_CHARS = 2000
PICKS_AHEAD = 10  # ask for the next pick round when a speaker has fewer rows left
MAX_OPEN_PICKS = 2  # pick rounds open at once in one language
ASK_EVERY = timedelta(minutes=30)  # also how long the page says a round is being made

Check = Literal["good", "wrong"]
Side = Literal["a", "b"]
Choice = Literal["a", "b", "both", "neither"]
PickState = Literal["ready", "today", "stopped"]
"""What the cycle last said about a language's pick rounds: made or not needed, the
day's budget used up, or stopped for now (no key, the month's budget, no pool)."""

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
    alternative TEXT,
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
CREATE TABLE IF NOT EXISTS picks (
    round TEXT NOT NULL,
    row TEXT NOT NULL,
    rater_id TEXT NOT NULL REFERENCES raters(id),
    choice TEXT NOT NULL CHECK (choice IN ('a', 'b', 'both', 'neither')),
    correction TEXT,
    at TEXT NOT NULL,
    PRIMARY KEY (round, row, rater_id),
    FOREIGN KEY (round, row) REFERENCES items(round, row)
);
CREATE TABLE IF NOT EXISTS reports (
    language TEXT PRIMARY KEY,
    body TEXT NOT NULL,
    at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pick_requests (
    language TEXT PRIMARY KEY,
    asked_at TEXT,
    state TEXT CHECK (state IN ('ready', 'today', 'stopped')),
    state_at TEXT
);
"""


class Item(BaseModel):
    """One row, as the pipeline publishes it.

    A pick row has an alternative: it shows `translation` as A and `alternative`
    as B. A hidden check in a pick round names the side the rater should pick.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    row: str = Field(min_length=1)
    source: str = Field(min_length=1)
    translation: str
    check: Check | Side | None = None
    alternative: str | None = None

    @model_validator(mode="after")
    def _check_fits(self) -> "Item":
        if self.check in ("a", "b") and self.alternative is None:
            raise ValueError(f"row {self.row}: a side check needs two translations")
        if self.check in ("good", "wrong") and self.alternative is not None:
            raise ValueError(f"row {self.row}: a pick row's check names a side")
        return self


class Score(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    row: str
    rater_id: str
    adequacy: int = Field(ge=1, le=5)
    fluency: int = Field(ge=1, le=5)


class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    row: str
    rater_id: str
    choice: Choice
    correction: str | None = Field(default=None, min_length=1, max_length=MAX_CORRECTION_CHARS)
    at: str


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
    alternative: str | None = None


@dataclass(frozen=True)
class Collected:
    """A round's scores from the raters who finished it."""

    complete: bool
    scores: list[Score]
    finished: list[str]
    picks: list[Pick] = field(default_factory=list)


@dataclass(frozen=True)
class Activity:
    """A rater's answers: since midnight UTC, in all, and when they last answered."""

    today: int
    total: int
    last: str | None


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
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(items)")}
        if "alternative" not in columns:  # a database from before pick rounds
            self._db.execute("ALTER TABLE items ADD COLUMN alternative TEXT")
            self._db.commit()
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
        """Remove a rater's scores and picks and turn off their link, at their request."""
        with self._write() as db:
            removed = db.execute("DELETE FROM scores WHERE rater_id = ?", (rater_id,)).rowcount
            removed += db.execute("DELETE FROM picks WHERE rater_id = ?", (rater_id,)).rowcount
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
        if any((item.alternative is not None) != (purpose == PICK) for item in rows):
            raise ValueError(f"{name}: every row of a pick round, and only those, has two")
        if len({item.row for item in rows}) != len(rows):
            raise ValueError(f"{name} repeats a row id")
        with self._write() as db:
            existing = db.execute(
                "SELECT language, purpose FROM rounds WHERE name = ?", (name,)
            ).fetchone()
            if existing is not None:
                stored = [
                    Item(row=r, source=s, translation=t, check=c, alternative=b)
                    for r, s, t, c, b in db.execute(
                        "SELECT row, source, translation, check_kind, alternative FROM items "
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
                "INSERT INTO items "
                "(round, row, position, source, translation, check_kind, alternative) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        name,
                        item.row,
                        index,
                        item.source,
                        item.translation,
                        item.check,
                        item.alternative,
                    )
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
                "SELECT name, purpose FROM rounds WHERE language = ? AND closed_at IS NULL "
                "ORDER BY created_at, name",
                (rater.language,),
            ).fetchall()
            for name, purpose in rounds:
                answers = _answers(purpose)
                found = db.execute(
                    "SELECT row, source, translation, alternative FROM items "
                    f"WHERE round = ? AND row NOT IN (SELECT row FROM {answers} "
                    "WHERE round = ? AND rater_id = ?) ORDER BY position LIMIT 1",
                    (name, name, rater.id),
                ).fetchone()
                if found is None:
                    continue
                (total,) = db.execute(
                    "SELECT COUNT(*) FROM items WHERE round = ?", (name,)
                ).fetchone()
                (done,) = db.execute(
                    f"SELECT COUNT(*) FROM {answers} WHERE round = ? AND rater_id = ?",
                    (name, rater.id),
                ).fetchone()
                return Task(name, found[0], found[1], found[2], done, total, found[3])
        return None

    def submit(self, rater: Rater, round_name: str, row: str, adequacy: int, fluency: int) -> None:
        """Score one row. A second score for the same row replaces the first."""
        Score(row=row, rater_id=rater.id, adequacy=adequacy, fluency=fluency)
        with self._write() as db:
            found = db.execute(
                "SELECT 1 FROM items JOIN rounds ON rounds.name = items.round "
                "WHERE items.round = ? AND items.row = ? AND rounds.language = ? "
                "AND rounds.closed_at IS NULL AND rounds.purpose != ?",
                (round_name, row, rater.language, PICK),
            ).fetchone()
            if found is None:
                raise KeyError(f"{round_name}/{row} is not an open row for {rater.language}")
            db.execute(
                "INSERT INTO scores (round, row, rater_id, adequacy, fluency, at) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (round, row, rater_id) DO UPDATE SET "
                "adequacy = excluded.adequacy, fluency = excluded.fluency, at = excluded.at",
                (round_name, row, rater.id, adequacy, fluency, _now()),
            )

    def submit_pick(
        self, rater: Rater, round_name: str, row: str, choice: str, correction: str = ""
    ) -> None:
        """Pick in one row, with an optional correction. A second answer replaces the first."""
        text = correction.strip() or None
        Pick(row=row, rater_id=rater.id, choice=choice, correction=text, at=_now())
        with self._write() as db:
            found = db.execute(
                "SELECT 1 FROM items JOIN rounds ON rounds.name = items.round "
                "WHERE items.round = ? AND items.row = ? AND rounds.language = ? "
                "AND rounds.closed_at IS NULL AND rounds.purpose = ?",
                (round_name, row, rater.language, PICK),
            ).fetchone()
            if found is None:
                raise KeyError(f"{round_name}/{row} is not an open pick for {rater.language}")
            db.execute(
                "INSERT INTO picks (round, row, rater_id, choice, correction, at) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (round, row, rater_id) DO UPDATE SET "
                "choice = excluded.choice, correction = excluded.correction, at = excluded.at",
                (round_name, row, rater.id, choice, text, _now()),
            )

    # --- keeping pick rounds ahead (0026) ---

    def pick_rows_left(self, rater: Rater) -> int:
        """Rows the rater hasn't answered in their language's open pick rounds."""
        with self._read() as db:
            (left,) = db.execute(
                "SELECT COUNT(*) FROM items JOIN rounds ON rounds.name = items.round "
                "WHERE rounds.language = ? AND rounds.purpose = ? AND rounds.closed_at IS NULL "
                "AND NOT EXISTS (SELECT 1 FROM picks WHERE picks.round = items.round "
                "AND picks.row = items.row AND picks.rater_id = ?)",
                (rater.language, PICK, rater.id),
            ).fetchone()
        return int(left)

    def ask_for_picks(self, language: str, now: datetime | None = None) -> bool:
        """Whether to ask the cycle for the next pick round now, and note it if so.

        Not within `ASK_EVERY` of the last ask, and not again on a UTC day when the
        cycle said the day's budget was used up or rounds are stopped: the daily
        pass takes those up.
        """
        now = now or datetime.now(UTC)
        with self._write() as db:
            found = db.execute(
                "SELECT asked_at, state, state_at FROM pick_requests WHERE language = ?",
                (language,),
            ).fetchone()
            if found is not None:
                asked, state, state_at = found
                if asked is not None and now - datetime.fromisoformat(asked) < ASK_EVERY:
                    return False
                if (
                    state in ("today", "stopped")
                    and state_at is not None
                    and datetime.fromisoformat(state_at).date() == now.date()
                ):
                    return False
            db.execute(
                "INSERT INTO pick_requests (language, asked_at) VALUES (?, ?) "
                "ON CONFLICT (language) DO UPDATE SET asked_at = excluded.asked_at",
                (language, now.isoformat(timespec="seconds")),
            )
        return True

    def set_pick_state(self, language: str, state: str, now: datetime | None = None) -> None:
        """What the cycle found when it last looked at the language's pick rounds."""
        if state not in get_args(PickState):
            raise ValueError(f"unknown pick state {state}")
        at = (now or datetime.now(UTC)).isoformat(timespec="seconds")
        with self._write() as db:
            db.execute(
                "INSERT INTO pick_requests (language, state, state_at) VALUES (?, ?, ?) "
                "ON CONFLICT (language) DO UPDATE SET "
                "state = excluded.state, state_at = excluded.state_at",
                (language, state, at),
            )

    def pick_wait(
        self, language: str, now: datetime | None = None
    ) -> Literal["preparing", "today"] | None:
        """What a speaker with nothing to do is told: a round is being made, the day's
        set is done, or neither."""
        now = now or datetime.now(UTC)
        with self._read() as db:
            found = db.execute(
                "SELECT asked_at, state, state_at FROM pick_requests WHERE language = ?",
                (language,),
            ).fetchone()
            (picked,) = db.execute(
                "SELECT COUNT(*) FROM rounds WHERE language = ? AND purpose = ?", (language, PICK)
            ).fetchone()
        if found is None or not picked:  # a language with no pick rounds yet isn't told to wait
            return None
        asked, state, state_at = found
        said = datetime.fromisoformat(state_at) if state_at is not None else None
        if state == "today" and said is not None and said.date() == now.date():
            return "today"
        if asked is not None:
            asked_at = datetime.fromisoformat(asked)
            answered = said is not None and said >= asked_at
            if not answered and now - asked_at < ASK_EVERY:
                return "preparing"
        return None

    # --- progress (0026 step 2) ---

    def activity(self, now: datetime | None = None) -> dict[str, Activity]:
        """Every rater's answers, scores and picks together, hidden checks included."""
        midnight = (now or datetime.now(UTC)).replace(hour=0, minute=0, second=0, microsecond=0)
        with self._read() as db:
            rows = db.execute(
                "SELECT raters.id, COUNT(a.at), SUM(a.at >= ?), MAX(a.at) FROM raters "
                "LEFT JOIN (SELECT rater_id, at FROM scores UNION ALL "
                "SELECT rater_id, at FROM picks) AS a ON a.rater_id = raters.id "
                "GROUP BY raters.id ORDER BY raters.id",
                (midnight.isoformat(timespec="seconds"),),
            ).fetchall()
        return {r[0]: Activity(today=int(r[2] or 0), total=int(r[1]), last=r[3]) for r in rows}

    def save_report(self, report: LanguageReport) -> None:
        """Keep the cycle's newest report for a language."""
        with self._write() as db:
            db.execute(
                "INSERT INTO reports (language, body, at) VALUES (?, ?, ?) "
                "ON CONFLICT (language) DO UPDATE SET body = excluded.body, at = excluded.at",
                (report.language, report.model_dump_json(), report.at.isoformat()),
            )

    def report(self, language: str) -> LanguageReport | None:
        with self._read() as db:
            found = db.execute(
                "SELECT body FROM reports WHERE language = ?", (language,)
            ).fetchone()
        return LanguageReport.model_validate_json(found[0]) if found else None

    def reports(self) -> list[LanguageReport]:
        with self._read() as db:
            rows = db.execute("SELECT body FROM reports ORDER BY language").fetchall()
        return [LanguageReport.model_validate_json(body) for (body,) in rows]

    # --- results ---

    def collect(self, name: str) -> Collected:
        """Scores from every rater who has scored the whole round."""
        with self._read() as db:
            meta = db.execute(
                "SELECT raters_needed, purpose FROM rounds WHERE name = ?", (name,)
            ).fetchone()
            if meta is None:
                raise KeyError(f"no round named {name}")
            (total,) = db.execute("SELECT COUNT(*) FROM items WHERE round = ?", (name,)).fetchone()
            finished = [
                rater_id
                for (rater_id,) in db.execute(
                    f"SELECT rater_id FROM {_answers(meta[1])} WHERE round = ? "
                    "GROUP BY rater_id HAVING COUNT(*) = ? ORDER BY rater_id",
                    (name, total),
                )
            ]
            picks = [
                Pick(row=row, rater_id=rater_id, choice=choice, correction=correction, at=at)
                for row, rater_id, choice, correction, at in db.execute(
                    "SELECT row, rater_id, choice, correction, at FROM picks WHERE round = ? "
                    "ORDER BY rater_id, row",
                    (name,),
                )
                if rater_id in finished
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
        return Collected(len(finished) >= meta[0], scores, finished, picks)

    def progress(self) -> list[RoundProgress]:
        """Each round, how far each rater has got, and how they did on the hidden checks."""
        with self._read() as db:
            rounds = db.execute(
                "SELECT name, language, purpose, raters_needed, closed_at FROM rounds "
                "ORDER BY created_at DESC, name"
            ).fetchall()
            found = []
            for name, language, purpose, needed, closed in rounds:
                answers = _answers(purpose)
                (rows,) = db.execute(
                    "SELECT COUNT(*) FROM items WHERE round = ?", (name,)
                ).fetchone()
                by_rater = dict(
                    db.execute(
                        f"SELECT rater_id, COUNT(*) FROM {answers} WHERE round = ? "
                        "GROUP BY rater_id ORDER BY rater_id",
                        (name,),
                    ).fetchall()
                )
                answer = "choice" if answers == "picks" else "adequacy"
                checks = db.execute(
                    f"SELECT a.rater_id, items.check_kind, a.{answer} FROM {answers} AS a "
                    "JOIN items ON items.round = a.round AND items.row = a.row "
                    "WHERE a.round = ? AND items.check_kind IS NOT NULL",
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


def _answers(purpose: str) -> str:
    """The table a round's answers are in."""
    return "picks" if purpose == PICK else "scores"


def check_passed(kind: str, answer: int | str) -> bool:
    """A scored check uses the spreadsheet's rule (flywheel.evals.rating). A pick check
    passes when the rater picked the side it names: the other is a translation of a
    different sentence."""
    if kind == "good":
        return isinstance(answer, int) and answer >= GOOD_CHECK_MIN
    if kind == "wrong":
        return isinstance(answer, int) and answer <= WRONG_CHECK_MAX
    return answer == kind


def _pass_rate(rater: str, checks: list[tuple[str, str, int | str]]) -> float | None:
    mine = [(kind, answer) for who, kind, answer in checks if who == rater]
    if not mine:
        return None
    return sum(check_passed(kind, answer) for kind, answer in mine) / len(mine)
