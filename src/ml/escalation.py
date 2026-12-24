"""Адаптер инференса для задачи escalation (бинарная классификация).

Соответствует контракту src/ml/contracts.py: метод predict(request) -> Prediction.
Модель использует только текст сообщения (instruction); поля контекста
игнорируются осознанно — их добавление даёт утечку разметки (см. ноутбук, раздел 6).
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import joblib

from .contracts import GuestRequest, Prediction

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "escalation"
THRESHOLD = 0.5


class EscalationClassifier:
    """Бинарный классификатор: 1 — требуется участие сотрудника."""

    def __init__(self, model, model_version: str = "1.0.0", threshold: float = THRESHOLD):
        self._model = model
        self._version = model_version
        self._threshold = threshold

    def predict(self, request: GuestRequest) -> Prediction:
        return self.predict_batch([request])[0]

    def predict_batch(self, requests: Sequence[GuestRequest]) -> list[Prediction]:
        texts = [r.instruction for r in requests]
        probabilities = self._model.predict_proba(texts)[:, 1]
        out = []
        for proba in probabilities:
            label = int(proba >= self._threshold)
            out.append(
                Prediction(
                    label=label,
                    model_version=self._version,
                    score=float(proba),
                    score_kind="probability",
                )
            )
        return out


def load_model(artifact_dir: str | Path | None = None) -> EscalationClassifier:
    """Загружает модель и манифест без обучения."""
    directory = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT_DIR
    model = joblib.load(directory / "model.joblib")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    return EscalationClassifier(
        model,
        model_version=manifest.get("model_version", "unknown"),
        threshold=float(manifest.get("threshold", THRESHOLD)),
    )
