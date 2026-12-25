import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.ml.preprocessing import (
    archive_normalize,
    lemmatize_text,
    normalize_text,
    preprocess_batch,
    preprocess_text,
    remove_stopwords,
)


def test_minimal():
    text = '  Ｗｉ－Ｆｉ\u00a0  НЕ\tработает!!!\nСрочно!  '
    assert normalize_text(text) == 'Wi-Fi НЕ работает!!! Срочно!'
    assert normalize_text(text,lowercase=True) == 'wi-fi не работает!!! срочно!'
    assert normalize_text(normalize_text(text)) == normalize_text(text)
    assert preprocess_text(text,'raw') == text


def test_negation_and_urgency():
    assert remove_stopwords('Я НЕ могу, мне срочно нужно! Уже снова нет воды.') == 'не могу, срочно нужно! уже снова нет воды.'
    assert remove_stopwords('не работает', ['не','работает']) == 'не'
    assert normalize_text('Работает') != normalize_text('Не работает')


def test_archive():
    assert archive_normalize('Блин! Не работает Wi-Fi. Нужна ваша помощь.') == 'Не работает Wi-Fi.'
    assert archive_normalize('Нужна ваша помощь.') == ''  # historical behavior


def test_lemmatize():
    pytest.importorskip('pymorphy3')
    assert lemmatize_text('Квартиры, номерами, не работают! Wi-Fi 12') == 'квартира, номер, не работать! wi-fi 12'


@pytest.mark.parametrize('value',[None,123,[]])
def test_type(value):
    with pytest.raises(TypeError):
        normalize_text(value)


def test_batch_and_mode():
    raw = ['  СРОЧНО!   ', 'НЕ работает']
    assert preprocess_batch(raw) == ['СРОЧНО!', 'НЕ работает']
    assert raw[0] == '  СРОЧНО!   '
    with pytest.raises(ValueError):
        preprocess_text('x','bad')
    with pytest.raises(TypeError):
        preprocess_batch('text')


def test_pipeline_roundtrip(tmp_path):
    # Tiny synthetic fixture only: verifies serialization, not model quality.
    texts = ['  не работает интернет', 'интернет сломан', 'где парковка', 'есть парковка']
    pipe = Pipeline([('pre',FunctionTransformer(preprocess_batch,validate=False,kw_args={'mode':'minimal'})),('tfidf',TfidfVectorizer()),('model',LogisticRegression())])
    pipe.fit(texts,['wifi_problem','wifi_problem','parking_information','parking_information'])
    path = tmp_path/'model.joblib'; joblib.dump(pipe,path)
    assert joblib.load(path).predict(texts).tolist() == pipe.predict(texts).tolist()


def test_archive_equivalence():
    import importlib.util
    import os
    from pathlib import Path

    from src.ml.datasets import ROOT, load_splits
    root=Path(os.environ.get('REFINED_ROOT',ROOT))
    source=root/'scripts/text_normalization.py'
    if not source.exists():
        pytest.skip('Historical normalization script not present')
    spec=importlib.util.spec_from_file_location('refined_archive_normalization',source)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    for df in load_splits('intent',root).values():
        assert all(archive_normalize(t)==mod.clean(t) for t in df.instruction)
