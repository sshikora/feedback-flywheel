"""Where each language's data lives, and the one-time move to it (decision 0025).

Before 0025 the data directory held one language's data. Now:

- `events/comparisons.jsonl`: the app's votes in every language, from each scan
- `events/<lang>/<source>.jsonl`: imports for one language, from corpora or the teacher
- `teacher/<lang>/<corpus>.jsonl`: the teacher's answers, so a rerun asks only for
  what is missing
- `cycle/<lang>/state.json`: each language's place in the loop
- `cycle/<lang>/onboarding.json`: a new language's place on its way to going live
- `cycle/ledger.jsonl`: spending, each entry with its language
- the registry: each model with its language

Shared data stays where it was: English source text, eval sets, snapshots, runs,
ratings and gate reports, which are already named by pair or by run. `migrate`
moves the first language's data from the old places, once, and commands that
write per-language data refuse to run until it has.
"""

import json
import os
from pathlib import Path

from flywheel.registry.store import NeedsMigration, Registry

COMPARISONS = "comparisons.jsonl"
# Imports that hold one language. Before 0025 they sat at the top of events/.
_PER_LANGUAGE_PREFIXES = ("opus-", "teacher-")

__all__ = ["NeedsMigration", "migrate", "pending", "require_migrated"]


def events_dir(data_dir: Path, lang: str) -> Path:
    return data_dir / "events" / lang


def event_files(data_dir: Path) -> list[Path]:
    """Every stored event file: shared ones first, then each language's."""
    root = data_dir / "events"
    return sorted(root.glob("*.jsonl")) + sorted(root.glob("*/*.jsonl"))


def teacher_path(data_dir: Path, lang: str, corpus: str) -> Path:
    return data_dir / "teacher" / lang / f"{corpus}.jsonl"


def state_path(data_dir: Path, lang: str) -> Path:
    return data_dir / "cycle" / lang / "state.json"


def onboarding_path(data_dir: Path, lang: str) -> Path:
    """A new language's place on its way to its first speaker round."""
    return data_dir / "cycle" / lang / "onboarding.json"


def ledger_path(data_dir: Path) -> Path:
    return data_dir / "cycle" / "ledger.jsonl"


def _registry_path(data_dir: Path) -> Path:
    return data_dir / "registry" / "registry.sqlite"


def _moves(data_dir: Path, first: str) -> list[tuple[Path, Path]]:
    moves = [
        (path, events_dir(data_dir, first) / path.name)
        for path in sorted((data_dir / "events").glob("*.jsonl"))
        if path.name.startswith(_PER_LANGUAGE_PREFIXES)
    ]
    moves += [
        (path, teacher_path(data_dir, first, path.stem))
        for path in sorted((data_dir / "teacher").glob("*.jsonl"))
    ]
    old_state = data_dir / "cycle" / "state.json"
    if old_state.exists():
        moves.append((old_state, state_path(data_dir, first)))
    return moves


def _unlabeled_spending(data_dir: Path) -> int:
    path = ledger_path(data_dir)
    if not path.exists():
        return 0
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sum("language" not in json.loads(line) for line in lines)


def _unlabeled_models(data_dir: Path) -> list[str]:
    path = _registry_path(data_dir)
    if not path.exists():
        return []
    import sqlite3

    db = sqlite3.connect(path)
    try:
        rows = db.execute(
            "SELECT id FROM models WHERE json_extract(record, '$.language') IS NULL ORDER BY id"
        ).fetchall()
    except sqlite3.OperationalError:  # no models table yet
        rows = []
    finally:
        db.close()
    return [model_id for (model_id,) in rows]


def pending(data_dir: Path, first: str) -> list[str]:
    """What `migrate` would change, one line each. Empty once it has run."""
    lines = [
        f"move {old.relative_to(data_dir)} to {new.relative_to(data_dir)}"
        for old, new in _moves(data_dir, first)
    ]
    if spending := _unlabeled_spending(data_dir):
        lines.append(f"mark {spending} ledger entries as {first}'s")
    lines += [f"mark model {model_id} as {first}'s" for model_id in _unlabeled_models(data_dir)]
    return lines


def migrate(data_dir: Path, first: str) -> list[str]:
    """Move the first language's data to its own places. Safe to run again."""
    done = pending(data_dir, first)
    for old, new in _moves(data_dir, first):
        if new.exists():
            raise NeedsMigration(f"both {old} and {new} exist; keep one by hand")
        new.parent.mkdir(parents=True, exist_ok=True)
        os.replace(old, new)
    if _unlabeled_spending(data_dir):
        path = ledger_path(data_dir)
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        entries = [json.loads(line) for line in lines]
        content = "".join(
            json.dumps({**entry, "language": entry.get("language", first)}) + "\n"
            for entry in entries
        )
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    if _unlabeled_models(data_dir):
        Registry.label(_registry_path(data_dir), first)
    return done


def require_migrated(data_dir: Path, first: str) -> None:
    if left := pending(data_dir, first):
        raise NeedsMigration(
            f"{data_dir} holds data from before languages were config ({left[0]}, and "
            f"{len(left) - 1} more); run `flywheel migrate` first"
        )
