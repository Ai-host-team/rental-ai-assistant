"""Loaders for the refined concierge corpus and the fixed triage splits."""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from ml.contracts import PRIORITIES, GuestRequest, GuestStage, PropertyType

REFINED_SHA256 = "4652cddb0c233a095c5d7e7a496a2056ce5c29bfb8d18ea92e76c363f4b8363f"
REFINED_CSV = Path("data/samples/data_ai_assistant_v2.csv")

COLUMNS: tuple[str, ...] = (
    "request_id",
    "instruction",
    "intent",
    "category",
    "property_type",
    "property_id",
    "guest_stage",
    "previous_dialogue",
    "policy_context",
    "has_typos",
    "needs_escalation",
    "priority",
    "triage_action",
    "language",
)

# Available at inference when the booking state already knows them.
CONTEXT_FIELDS: tuple[str, ...] = (
    "instruction",
    "previous_dialogue",
    "policy_context",
    "property_type",
    "guest_stage",
)

# Identifiers, labels, and post-decision fields. Not model inputs.
FORBIDDEN_FEATURES: tuple[str, ...] = (
    "request_id",
    "property_id",
    "intent",
    "category",
    "has_typos",
    "needs_escalation",
    "priority",
    "triage_action",
)

TRIAGE_SPLITS: dict[str, Path] = {
    "train": Path("data/processed/triage_curated_train.csv"),
    "validation": Path("data/processed/triage_validation.csv"),
    "test": Path("data/processed/triage_test.csv"),
}


class DatasetError(ValueError):
    """The CSV does not match the refined concierge schema."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        if reader.fieldnames is None:
            raise DatasetError(f"{path} has no header")
        fields = tuple(reader.fieldnames)
        if fields != COLUMNS:
            raise DatasetError(f"{path} columns {fields} do not match the refined schema")
        rows = list(reader)
    if not rows:
        raise DatasetError(f"{path} is empty")
    _validate_rows(rows, path)
    return rows


def load_refined(root: Path | None = None) -> list[dict[str, str]]:
    path = (root or Path()) / REFINED_CSV
    digest = file_sha256(path)
    if digest != REFINED_SHA256:
        raise DatasetError(
            f"{path} sha256 {digest} does not match the refined corpus {REFINED_SHA256}"
        )
    return load_csv(path)


def triage_splits_available(root: Path | None = None) -> bool:
    base = root or Path()
    return all((base / relative).is_file() for relative in TRIAGE_SPLITS.values())


def load_triage_splits(root: Path | None = None) -> dict[str, list[dict[str, str]]]:
    base = root or Path()
    missing = [str(path) for path in TRIAGE_SPLITS.values() if not (base / path).is_file()]
    if missing:
        joined = ", ".join(missing)
        raise DatasetError(
            "Official triage splits are not in the repository: "
            f"{joined}. They are required for grouped CV. "
            "A new random split of the master CSV is not a substitute."
        )
    return {name: load_csv(base / path) for name, path in TRIAGE_SPLITS.items()}


def assert_disjoint_ids(*groups: Iterable[str]) -> None:
    seen: set[str] = set()
    for group in groups:
        ids = set(group)
        overlap = seen & ids
        if overlap:
            sample = ", ".join(sorted(overlap)[:5])
            raise DatasetError(f"split groups overlap, for example: {sample}")
        seen.update(ids)


def intent_category_map(rows: Sequence[Mapping[str, str]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for row in rows:
        intent = row["intent"]
        category = row["category"]
        previous = mapping.get(intent)
        if previous is not None and previous != category:
            raise DatasetError(f"intent {intent} maps to both {previous} and {category}")
        mapping[intent] = category
    return mapping


def guest_request_from_row(row: Mapping[str, str]) -> GuestRequest:
    """Build a request from known fields. Missing context stays empty."""
    return GuestRequest(
        instruction=row["instruction"],
        previous_dialogue=row.get("previous_dialogue") or "",
        policy_context=row.get("policy_context") or "",
        property_type=_optional_literal(row.get("property_type"), "property_type"),
        guest_stage=_optional_literal(row.get("guest_stage"), "guest_stage"),
        property_id=row.get("property_id") or None,
        language=row.get("language") or "ru",
    )


def _optional_literal(value: str | None, field: str) -> PropertyType | GuestStage | None:
    if value is None or value == "":
        return None
    if field == "property_type":
        return value  # type: ignore[return-value]
    if field == "guest_stage":
        return value  # type: ignore[return-value]
    raise DatasetError(f"unknown optional field: {field}")


def _validate_rows(rows: Sequence[Mapping[str, str]], path: Path) -> None:
    request_ids: set[str] = set()
    for index, row in enumerate(rows, start=2):
        request_id = row["request_id"]
        if not request_id or request_id in request_ids:
            raise DatasetError(f"{path}:{index} has a missing or duplicate request_id")
        request_ids.add(request_id)
        if not row["instruction"].strip():
            raise DatasetError(f"{path}:{index} has an empty instruction")
        if row["priority"] not in PRIORITIES:
            raise DatasetError(f"{path}:{index} has priority {row['priority']!r}")
        if row["needs_escalation"] not in {"0", "1"}:
            raise DatasetError(f"{path}:{index} has needs_escalation {row['needs_escalation']!r}")
        if row["language"] != "ru":
            raise DatasetError(f"{path}:{index} has unsupported language {row['language']!r}")
