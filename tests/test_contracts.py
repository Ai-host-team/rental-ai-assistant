from pathlib import Path

import pytest

from ml.contracts import ContractError, GuestRequest, Prediction
from ml.datasets import (
    FORBIDDEN_FEATURES,
    DatasetError,
    guest_request_from_row,
    load_refined,
    load_triage_splits,
)
from ml.preprocessing import normalize_text

ROOT = Path(__file__).resolve().parents[1]


def test_guest_request_accepts_missing_context() -> None:
    request = GuestRequest(instruction="Где пароль от Wi-Fi?")
    assert request.previous_dialogue == ""
    assert request.policy_context == ""
    assert request.property_type is None
    assert request.language == "ru"


def test_empty_instruction_is_rejected() -> None:
    with pytest.raises(ContractError):
        GuestRequest(instruction="   ")


def test_non_string_instruction_is_rejected() -> None:
    with pytest.raises(ContractError):
        GuestRequest(instruction=None)  # type: ignore[arg-type]


def test_unsupported_language_is_rejected() -> None:
    with pytest.raises(ContractError):
        GuestRequest(instruction="Where is the key?", language="en")


def test_unsupported_property_type_is_rejected() -> None:
    with pytest.raises(ContractError):
        GuestRequest(instruction="Нет света", property_type="hostel")  # type: ignore[arg-type]


def test_score_requires_a_kind() -> None:
    with pytest.raises(ContractError):
        Prediction(label="low", model_version="0.1.0", score=0.2)


def test_normalization_keeps_negation_and_urgency() -> None:
    text = normalize_text("  Не   работает\u00a0свет, СРОЧНО  ", lowercase=True)
    assert text == "не работает свет, срочно"


def test_refined_corpus_matches_the_checkpoint_hash() -> None:
    rows = load_refined(ROOT)
    assert len(rows) == 21972
    assert {row["priority"] for row in rows} == {"low", "medium", "high", "critical"}


def test_label_columns_are_not_model_inputs() -> None:
    assert "priority" in FORBIDDEN_FEATURES
    assert "needs_escalation" in FORBIDDEN_FEATURES
    assert "triage_action" in FORBIDDEN_FEATURES
    assert "intent" in FORBIDDEN_FEATURES


def test_missing_triage_splits_are_reported(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="Official triage splits"):
        load_triage_splits(tmp_path)


def test_row_becomes_a_request_without_using_labels() -> None:
    row = load_refined(ROOT)[0]
    request = guest_request_from_row(row)
    assert request.instruction == row["instruction"]
    assert request.property_id == row["property_id"]
    assert not hasattr(request, "priority")
    assert not hasattr(request, "intent")
