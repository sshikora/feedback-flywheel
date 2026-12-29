"""What the live endpoint serves: each language's live version, under the language's code.

With one language live, the endpoint serves that version's merged model, which answers
in about half the time an adapter does (`0022`). From the second language on, every
language is a LoRA adapter on the one shared base model, on the same GPU, so serving
another language adds no idle cost (`0022`, `0025`). Either way a request names the
language's code as its model. The app never learns which version is live or how it is
served, and the list it reads of which languages are live comes from the same deploy
as the weights, so the two can't disagree.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

Shape = Literal["merged", "adapters"]
SHAPES: tuple[Shape, ...] = ("merged", "adapters")
ADAPTERS_FROM = 2
"""Languages live at once before the endpoint switches to adapters."""
LEGACY_NAME = "flywheel"
"""What the app asked for before it read the list. Merged only: with adapters it would
reach the untrained base model, so it is refused instead."""
BASE_NAME = "base"
"""The base model's own name with adapters. The app never asks for it."""
GPU_ADAPTERS = 2
"""Adapters kept on the GPU at once. Two were tested on the L4 (`0022`); more are
swapped in from the container's memory, which vLLM supports but this project hasn't
measured."""


@dataclass(frozen=True)
class Served:
    """One live language on the endpoint."""

    target: str
    source: str
    target_name: str
    source_name: str
    run: str
    """The live version, whose weights and adapter are kept under this name."""


def shape_for(count: int, forced: Shape | None = None) -> Shape:
    if count < 1:
        raise ValueError("nothing is live to serve")
    if forced is not None:
        return forced
    return "adapters" if count >= ADAPTERS_FROM else "merged"


def encode(served: Sequence[Served]) -> str:
    """For the serving containers' environment. Sorted, so a deploy is repeatable."""
    rows = [asdict(s) for s in sorted(served, key=lambda s: s.target)]
    return json.dumps(rows, sort_keys=True, separators=(",", ":"))


def decode(text: str) -> list[Served]:
    return [Served(**row) for row in json.loads(text)]


def parse_shape(text: str | None) -> Shape | None:
    if not text:
        return None
    for shape in SHAPES:
        if text == shape:
            return shape
    raise ValueError(f"unknown shape {text!r}; use one of {', '.join(SHAPES)}")


def published(served: Sequence[Served]) -> list[dict[str, Any]]:
    """The list the app reads: the language pair, its names for the prompt, and the model.

    The names are the ones the model was trained with, so the app's prompt matches the
    training prompt. No version id: the app doesn't need one.
    """
    return [
        {
            "source": s.source,
            "target": s.target,
            "sourceName": s.source_name,
            "targetName": s.target_name,
            "model": s.target,
        }
        for s in sorted(served, key=lambda s: s.target)
    ]


def model_args(
    served: Sequence[Served], shape: Shape, weights: str, base_key: str, max_rank: int
) -> list[str]:
    """vLLM's model and naming arguments for what is served."""
    if shape == "merged":
        if len(served) != 1:
            raise ValueError(f"a merged model serves one language, not {len(served)}")
        only = served[0]
        return [f"{weights}/{only.run}", "--served-model-name", LEGACY_NAME, only.target]
    names = [s.target for s in served]
    if len(set(names)) != len(names) or BASE_NAME in names or LEGACY_NAME in names:
        raise ValueError(f"served names must be distinct language codes: {names}")
    return [
        f"{weights}/{base_key}",
        "--served-model-name",
        BASE_NAME,
        "--enable-lora",
        "--max-lora-rank",
        str(max_rank),
        "--max-loras",
        str(min(len(served), GPU_ADAPTERS)),
        "--max-cpu-loras",
        str(len(served)),
        "--lora-modules",
        *(f"{s.target}={adapter_key(weights, s.run)}" for s in served),
    ]


def adapter_key(weights: str, run: str) -> str:
    return f"{weights}/adapters/{run}"
