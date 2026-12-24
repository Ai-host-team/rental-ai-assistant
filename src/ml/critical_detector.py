"""Двухэтапный приоритет: детектор critical, затем классификатор low/medium/high.

Порог применяется к decision score класса critical, а не к вероятности.
Оценка LinearSVC не калибруется и не смешивается с вероятностью второго этапа.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .contracts import GuestRequest, Prediction, ScoreKind
from .priority import PRIORITY_LABELS, compose_request, predicted_scores


def critical_decision_scores(pipeline, texts) -> np.ndarray:
    """Возвращает decision score класса critical, положительный в его сторону."""
    decision = np.asarray(pipeline.decision_function(texts), dtype=float)
    classes = [str(label) for label in pipeline.classes_]
    if 'critical' not in classes:
        raise ValueError('В детекторе нет класса critical')
    if decision.ndim == 1:
        return decision if classes[1] == 'critical' else -decision
    return decision[:, classes.index('critical')]


class TwoStagePriorityClassifier:
    """Сначала отделяет critical, иначе вызывает классификатор остальных классов."""

    def __init__(self, detector, rest, threshold: float, fields: Sequence[str], model_version: str):
        self.detector = detector
        self.rest = rest
        self.threshold = float(threshold)
        self.fields = tuple(fields)
        self.model_version = model_version

    def predict(self, request: GuestRequest) -> Prediction:
        return self.predict_batch([request])[0]

    def predict_batch(self, requests: Sequence[GuestRequest]) -> list[Prediction]:
        requests = list(requests)
        if any(not isinstance(request, GuestRequest) for request in requests):
            raise TypeError('Ожидаются объекты GuestRequest')
        if not requests:
            return []
        texts = [compose_request(request, self.fields) for request in requests]
        critical_scores = critical_decision_scores(self.detector, texts)
        rest_labels = [str(label) for label in self.rest.predict(texts)]
        if any(label == 'critical' for label in rest_labels):
            raise ValueError('Второй этап не должен предсказывать critical')
        labels = [
            'critical' if score >= self.threshold else rest_label
            for score, rest_label in zip(critical_scores, rest_labels)
        ]
        if any(label not in PRIORITY_LABELS for label in labels):
            raise ValueError('Модель вернула метку вне low/medium/high/critical')
        rest_scores, rest_kind = predicted_scores(self.rest, texts, rest_labels)
        predictions = []
        for label, critical_score, rest_score in zip(labels, critical_scores, rest_scores):
            score_kind: ScoreKind | None
            if label == 'critical':
                score, score_kind = float(critical_score), 'decision_function'
            elif rest_score is None:
                score, score_kind = None, None
            else:
                score, score_kind = float(rest_score), rest_kind
            predictions.append(Prediction(label, self.model_version, score, score_kind))
        return predictions
