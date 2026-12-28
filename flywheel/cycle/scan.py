"""Read the app's voted comparisons into the live languages straight from DynamoDB.

The scheduled cycle runs this with an AWS key that may only scan the comparisons
table. The filter keeps unvoted comparisons and other languages out of the
result, so only votes the privacy page covers leave AWS. The raw scan is written
to the container's own disk and read once by the importer, which scrubs it
before anything is stored.
"""

import json
from pathlib import Path
from typing import Any, Protocol


class Paginator(Protocol):
    def paginate(self, **kwargs: Any) -> Any: ...


class DynamoClient(Protocol):
    def get_paginator(self, operation_name: str) -> Paginator: ...


def scan_votes(client: DynamoClient, table: str, targets: list[str]) -> list[dict[str, Any]]:
    """Every voted comparison into one of `targets`, as DynamoDB attribute values."""
    if not targets:
        return []
    names = {f":target{index}": {"S": code} for index, code in enumerate(sorted(targets))}
    pages = client.get_paginator("scan").paginate(
        TableName=table,
        FilterExpression=f"attribute_exists(#vote) AND #target IN ({', '.join(names)})",
        ExpressionAttributeNames={"#vote": "vote", "#target": "targetLanguage"},
        ExpressionAttributeValues=names,
    )
    return [item for page in pages for item in page.get("Items", [])]


def write_scan(path: Path, items: list[dict[str, Any]]) -> None:
    """In the shape `aws dynamodb scan` prints, which the importer reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600)
    path.write_text(json.dumps({"Items": items}), encoding="utf-8")
