"""Pick rounds: a speaker picks the better of two translations, and may correct it.

Each row shows one English sentence with the live version's translation and a
rival's, one of the app's models, in an order set by a hash. The sentences are
public text drawn after the teacher's sample, so the live version never trained on
them. Hidden checks put a FLORES dev reference against the reference of another
sentence; picking the reference passes.

Finished picks become feedback events:
- a pick of A or B is a preference for that answer, with the other as rejected
- "both" is a preference for both, which gives SFT text but no DPO pair
- a translation the speaker wrote is a correction, chosen over both answers
- "neither" with nothing written is counted and dropped
Check rows never become events.
"""

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from flywheel.evals.rating import Pair
from flywheel.schema import (
    Candidate,
    Consent,
    CorrectionSignal,
    EventContext,
    FeedbackEvent,
    PreferenceSignal,
    SourceText,
    TranslationInput,
)
from flywheel.text import normalize_text

SOURCE = "raters-picks"
"""The events' source. The trigger counts it with the app's votes."""
SPEAKER = "speaker"
"""A speaker's own text is the candidate `speaker/<rater id>`."""
UI_VERSION = "raters-picks-1"


def round_name(code: str, number: int) -> str:
    return f"picks-{code}-{number}"


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


@dataclass(frozen=True)
class Round:
    items: list[dict[str, Any]]
    """As the rater app stores them, with no model names."""
    key: dict[str, dict[str, Any]]
    """Row id to the sentence, each side's model and text, and the check."""
    dropped: Counter[str]


def build(
    name: str,
    sentences: Sequence[SourceText],
    outputs: Mapping[tuple[str, str], str],
    live: str,
    rival: str,
    good: Sequence[Pair],
    checks: int,
) -> Round:
    """A pick round from each sentence's two translations, with `checks` hidden checks.

    `outputs` maps (model id, sentence id) to a translation. A sentence missing
    either translation, or whose two translations are the same, is left out.
    """
    key: dict[str, dict[str, Any]] = {}
    dropped: Counter[str] = Counter()

    def add(
        row_of: str,
        source: str,
        segment: str,
        first: tuple[str | None, str],
        second: tuple[str | None, str],
        check: str | None,
    ) -> None:
        row = _digest(name, row_of)[:10]
        key[row] = {
            "segment_id": segment,
            "source": source,
            "a": first[0],
            "a_text": first[1],
            "b": second[0],
            "b_text": second[1],
            "check": check,
        }

    for sentence in sentences:
        mine, theirs = outputs.get((live, sentence.id)), outputs.get((rival, sentence.id))
        if not mine or not theirs:
            dropped["missing_translation"] += 1
            continue
        if normalize_text(mine) == normalize_text(theirs):
            dropped["same_translation"] += 1
            continue
        sides = [(live, mine), (rival, theirs)]
        if int(_digest(name, "side", sentence.id), 16) % 2:
            sides.reverse()
        add(sentence.id, sentence.text, sentence.id, sides[0], sides[1], None)

    ranked = sorted(good, key=lambda pair: _digest(name, "check", pair.id))
    for index, pair in enumerate(ranked[:checks]):
        other = ranked[(index + 1) % len(ranked)]
        if other.id == pair.id:
            break
        right: tuple[str | None, str] = (None, pair.translation)
        wrong: tuple[str | None, str] = (None, other.translation)
        if int(_digest(name, "side", pair.id), 16) % 2:
            add(f"check:{pair.id}", pair.source, pair.id, wrong, right, "b")
        else:
            add(f"check:{pair.id}", pair.source, pair.id, right, wrong, "a")

    order = sorted(key, key=lambda row: _digest(name, "order", row))
    items = [
        {
            "row": row,
            "source": key[row]["source"],
            "translation": key[row]["a_text"],
            "alternative": key[row]["b_text"],
            "check": key[row]["check"],
        }
        for row in order
    ]
    return Round(items, {row: key[row] for row in order}, dropped)


@dataclass(frozen=True)
class Converted:
    events: list[FeedbackEvent]
    counts: Counter[str]


def to_events(
    picks: Iterable[Mapping[str, Any]],
    key: Mapping[str, Mapping[str, Any]],
    name: str,
    source_language: str,
    target_language: str,
) -> Converted:
    """Each finished pick as a feedback event, cleared for training under the terms."""
    events: list[FeedbackEvent] = []
    counts: Counter[str] = Counter()
    for pick in picks:
        entry = key.get(pick["row"])
        if entry is None:
            raise ValueError(f"{name}: row {pick['row']} is not in the key")
        if entry["check"] is not None:
            counts["checks"] += 1
            continue
        rater = str(pick["rater_id"])
        sides = {"a": (entry["a"], entry["a_text"]), "b": (entry["b"], entry["b_text"])}
        candidates = [
            Candidate(label="A", model_id=entry["a"], output=entry["a_text"]),
            Candidate(label="B", model_id=entry["b"], output=entry["b_text"]),
        ]
        written = (pick.get("correction") or "").strip()
        same = [
            side
            for side, (_, text) in sides.items()
            if written and normalize_text(text) == normalize_text(written)
        ]
        choice = same[0] if same else pick["choice"]
        signal: PreferenceSignal | CorrectionSignal
        if written and not same:
            speaker = f"{SPEAKER}/{rater}"
            candidates.append(Candidate(label="correction", model_id=speaker, output=written))
            signal = CorrectionSignal(chosen=[speaker])
            counts["corrections"] += 1
        elif choice in sides:
            signal = PreferenceSignal(chosen=[sides[choice][0]])
            counts["picks"] += 1
        elif choice == "both":
            signal = PreferenceSignal(chosen=[entry["a"], entry["b"]])
            counts["both"] += 1
        else:
            counts["neither_without_text"] += 1
            continue
        events.append(
            FeedbackEvent(
                id=f"{name}:{pick['row']}:{rater}",
                source=SOURCE,
                origin="human",
                created_at=datetime.fromisoformat(str(pick["at"])),
                input=TranslationInput(
                    text=entry["source"], src_lang=source_language, tgt_lang=target_language
                ),
                candidates=candidates,
                signal=signal,
                context=EventContext(
                    blind=True, model_set=name, ui_version=UI_VERSION, rater_id=rater
                ),
                consent=Consent(training=True, publish=False),
            )
        )
    return Converted(events, counts)
