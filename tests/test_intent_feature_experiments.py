"""Leakage and feature geometry checks for validation-only follow-up."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.ml.embeddings import EmbeddingConfig, sha256
from src.ml.intent_feature_experiments import (
    combine_features,
    make_char_vectorizer,
    recorded_embeddings,
)
from src.ml.preprocessing import preprocess_batch


def test_char_vectorizer_fits_only_training_texts():
    vectorizer = make_char_vectorizer()
    train = ["пароль от вайфая", "пароль от вайфая", "дверь закрыта", "дверь закрыта"]
    vectorizer.fit(train)
    original = vectorizer.vocabulary_.copy()
    validation = vectorizer.transform(["zzzz уникальный-валидационный-токен"])
    assert vectorizer.vocabulary_ == original
    assert "zzz" not in vectorizer.vocabulary_
    assert validation.shape[1] == len(original)


def test_hybrid_block_weight_and_normalization():
    e = np.array([[3.0, 4.0], [1.0, 0.0]])
    c = sparse.csr_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    values = combine_features(e, c, 2).toarray()
    assert np.allclose(np.linalg.norm(values, axis=1), 1.0)
    assert np.allclose(
        np.linalg.norm(values[:, 2:], axis=1) / np.linalg.norm(values[:, :2], axis=1),
        2.0,
    )
    zero = combine_features(e, c, 0).toarray()
    assert np.allclose(zero[:, :2], e / np.linalg.norm(e, axis=1, keepdims=True))
    with pytest.raises(ValueError):
        combine_features(e, c[:1], 1)


def test_reference_cache_requires_exact_rows_and_checksum(tmp_path):
    cfg = EmbeddingConfig("test", "fixed")
    frame = pd.DataFrame({"request_id": ["a", "b"]})
    folder = tmp_path / "cache"
    folder.mkdir()
    array = folder / "embeddings.npy"
    np.save(array, np.eye(2))
    meta = {"config": asdict(cfg), "request_ids": ["a", "b"], "sha256": sha256(array)}
    (folder / "metadata.json").write_text(json.dumps(meta))
    actual, _ = recorded_embeddings(tmp_path, cfg, frame)
    assert np.array_equal(actual, np.eye(2))
    with pytest.raises(FileNotFoundError):
        recorded_embeddings(tmp_path, cfg, frame.iloc[::-1])
    array.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Corrupted"):
        recorded_embeddings(tmp_path, cfg, frame)


def test_archive_changes_only_feature_texts():
    texts = [
        "Блин, не работает Wi-Fi! Подскажите, пожалуйста.",
        "Ключ у меня, но дверь не открывается.",
    ]
    before = texts.copy()
    result = preprocess_batch(texts, "archive")
    assert texts == before
    assert result[0] == "не работает Wi-Fi!"
    assert "не открывается" in result[1]
