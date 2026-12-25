"""Проверки контракта, предсказаний и сериализации классической модели."""
import json
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.ml.contracts import Classifier, GuestRequest
from src.ml.intent_classical import (
    ClassicalIntentClassifier,
    interactive_predict,
    load_model,
    normalize_scores,
)


@pytest.fixture(scope='module')
def model():
    # Малый искусственный набор проверяет механику, а не качество на Refined.
    texts = ['не работает интернет', 'интернет не подключается', 'сбой интернета',
             'нужны новые полотенца', 'принесите полотенца', 'дайте полотенца',
             'где парковка', 'как найти парковку', 'есть парковка']
    labels = ['wifi_problem'] * 3 + ['additional_towels'] * 3 + ['parking_information'] * 3
    return ClassicalIntentClassifier(word_mode='minimal').fit(texts, labels)


def test_contract_and_top_k(model):
    assert isinstance(model, Classifier)
    request = GuestRequest(instruction='не работает интернет')
    top = model.top_k(request)
    assert len(top) == 3
    assert top[0] == model.predict(request)
    assert all(p.score_kind == 'decision_function' for p in top)
    assert all(a.score >= b.score for a, b in pairwise(top))
    assert len({p.label for p in top}) == 3


def test_batch_and_empty(model):
    requests = [GuestRequest(instruction=t) for t in ['где парковка', 'принесите полотенца']]
    batch = model.predict_batch(requests)
    single = [model.predict(r) for r in requests]
    assert [p.label for p in batch] == [p.label for p in single]
    np.testing.assert_allclose([p.score for p in batch], [p.score for p in single])
    assert model.predict_batch([]) == []


def test_invalid_input(model):
    with pytest.raises(TypeError):
        model.predict('текст')
    with pytest.raises(ValueError):
        GuestRequest(instruction='  ')
    with pytest.raises(ValueError):
        model.top_k(GuestRequest(instruction='интернет'), k=0)
    with pytest.raises(TypeError):
        model.decision_function('текст')


def test_normalization_constant_scores():
    values = normalize_scores(np.ones((2, 3)))
    np.testing.assert_array_equal(values, np.zeros((2, 3)))


def test_reload_in_fresh_process(model, tmp_path):
    path = tmp_path / 'model.joblib'
    joblib.dump(model, path)
    texts = ['не работает интернет', 'где парковка']
    expected = model.predict_labels(texts).tolist()
    loaded = load_model(path)
    assert loaded.predict_labels(texts).tolist() == expected
    np.testing.assert_allclose(loaded.decision_function(texts), model.decision_function(texts))
    root = Path(__file__).resolve().parents[1]
    code = ('import json, sys; from src.ml.intent_classical import load_model; '
            'print(json.dumps(load_model(sys.argv[1]).predict_labels(json.loads(input())).tolist()))')
    process = subprocess.run([sys.executable, '-c', code, str(path)], cwd=root,
                             input=json.dumps(texts), text=True, capture_output=True, check=True)
    assert json.loads(process.stdout.strip()) == expected


def test_manual_input(model, monkeypatch, capsys):
    answers = iter(['', 'не работает интернет', 'выход'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    interactive_predict(model)
    output = capsys.readouterr().out
    assert 'Введите непустое обращение' in output
    assert 'Предсказание:' in output
    assert 'wifi_problem' in output
    assert 'не являются вероятностями' in output
