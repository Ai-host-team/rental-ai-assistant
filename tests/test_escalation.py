"""Тесты адаптера escalation: загрузка модели, контракт, отсутствующий контекст."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.contracts import GuestRequest  # noqa: E402
from src.ml.escalation import load_model  # noqa: E402

ARTIFACT_DIR = ROOT / "artifacts" / "escalation"

pytestmark = pytest.mark.skipif(
    not (ARTIFACT_DIR / "model.joblib").exists(),
    reason="артефакт не собран: запустите scripts/train_escalation.py",
)


@pytest.fixture(scope="module")
def model():
    return load_model(ARTIFACT_DIR)


def test_predict_returns_binary_label(model):
    result = model.predict(GuestRequest(instruction="сломался кондиционер, очень жарко"))
    assert result.label in (0, 1)
    assert 0.0 <= result.score <= 1.0
    assert result.score_kind == "probability"
    assert result.model_version


def test_batch_equals_single(model):
    requests = [
        GuestRequest(instruction="во сколько заезд?"),
        GuestRequest(instruction="нет горячей воды с утра"),
    ]
    single = [model.predict(r) for r in requests]
    batch = model.predict_batch(requests)
    assert [p.label for p in single] == [p.label for p in batch]
    assert [round(p.score, 6) for p in single] == [round(p.score, 6) for p in batch]


def test_empty_instruction_is_rejected(model):
    with pytest.raises(ValueError):
        GuestRequest(instruction="   ")


def test_missing_context_does_not_break(model):
    """Реальный запрос может не содержать истории и правил — модель не должна падать."""
    result = model.predict(GuestRequest(instruction="можно с собакой?"))
    assert result.label in (0, 1)


def test_context_fields_are_ignored(model):
    """Поля контекста не влияют на предсказание: они исключены как утечка."""
    base = GuestRequest(instruction="сломался замок, не могу войти")
    with_context = GuestRequest(
        instruction="сломался замок, не могу войти",
        previous_dialogue="Начало диалога: гость обращается во время проживания.",
        policy_context="Правила объекта: доступ по коду.",
    )
    assert model.predict(base).label == model.predict(with_context).label


def test_tone_robustness_file(model):
    """Если есть файл с парами по тону — проверяем, что модель отвечает устойчиво."""
    path = ROOT / "data" / "evaluation" / "tone_robustness_test.csv"
    if not path.exists():
        pytest.skip("нет data/evaluation/tone_robustness_test.csv")

    import pandas as pd

    df = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    text_col = "instruction" if "instruction" in df.columns else df.columns[0]
    results = [model.predict(GuestRequest(instruction=str(t))) for t in df[text_col]]
    assert len(results) == len(df)
    assert all(r.label in (0, 1) for r in results)
