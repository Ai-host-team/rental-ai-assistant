"""Semantic pipeline tests require no downloaded weights."""

import json
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.ml.contracts import GuestRequest
from src.ml.embeddings import (
    EmbeddingConfig,
    SemanticEncoder,
    validate_embeddings,
)
from src.ml.intent_semantic import SemanticIntentClassifier, export_model, load_model
from src.ml.semantic_experiments import fit_candidate, make_pipeline


class FakeEncoder(SemanticEncoder):
    def __init__(self):
        self.config = EmbeddingConfig("fake", "0123456789")
        self.dimension = 3
        self.pooling = {"mean": True}
        self.calls = 0
        self.device = "cpu"

    def encode(self, texts):
        self.calls += 1
        return np.array(
            [[len(t), t.count("а") + 1, 1] for t in texts], dtype=np.float32
        )

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "config.json").write_text("{}")


def test_cache_identity_and_invalidation(tmp_path):
    encoder = FakeEncoder()
    x = encoder.encode_cached(["аб", "ввв"], ["a", "b"], "train", tmp_path)
    assert encoder.calls == 1
    assert np.array_equal(
        x, encoder.encode_cached(["аб", "ввв"], ["a", "b"], "train", tmp_path)
    )
    assert encoder.calls == 1
    swapped = encoder.encode_cached(["ввв", "аб"], ["b", "a"], "train", tmp_path)
    assert np.array_equal(swapped, x[::-1])
    encoder.encode_cached(["абв", "ввв"], ["a", "b"], "train", tmp_path)
    encoder.config = replace(encoder.config, revision="another-commit")
    encoder.encode_cached(["абв", "ввв"], ["a", "b"], "train", tmp_path)
    assert encoder.calls == 4
    encoder.encode_cached(["абв", "ввв"], ["a", "b"], "test", tmp_path)
    assert encoder.calls == 5


def test_corrupt_cache(tmp_path):
    encoder = FakeEncoder()
    encoder.encode_cached(["аб"], ["a"], "train", tmp_path)
    next(tmp_path.rglob("embeddings.npy")).write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        encoder.encode_cached(["аб"], ["a"], "train", tmp_path)


@pytest.mark.parametrize(
    "values,count",
    [(np.array([[np.nan]]), 1), (np.zeros((2, 3)), 2), (np.ones((2, 3)), 3)],
)
def test_invalid_vectors(values, count):
    with pytest.raises(ValueError):
        validate_embeddings(values, count)


def test_single_batch_and_roundtrip(tmp_path):
    encoder = FakeEncoder()
    texts = ["а", "аа", "без интернета", "нет вайфая"]
    labels = ["lost_key", "lost_key", "wifi_problem", "wifi_problem"]
    pipeline = make_pipeline("logistic", {"C": 1})
    pipeline.fit(encoder.encode(texts), labels)
    adapter = SemanticIntentClassifier(encoder, pipeline, labels)
    requests = [GuestRequest("Совсем новое сообщение"), GuestRequest("ааа")]
    assert adapter.predict(requests[0]) == adapter.predict_batch(requests)[0]
    assert adapter.predict_batch([]) == []
    joblib.dump(pipeline, tmp_path / "pipeline.joblib")
    other = SemanticIntentClassifier(
        encoder, joblib.load(tmp_path / "pipeline.joblib"), labels
    )
    assert other.predict_batch(requests) == adapter.predict_batch(requests)
    with pytest.raises(TypeError):
        adapter.predict("raw string")


def test_pca_train_only():
    x = np.arange(60).reshape(20, 3).astype(float)
    y = np.array(["lost_key", "wifi_problem"] * 10)
    cfg = {
        "algorithm": "logistic",
        "parameters": {"C": 1},
        "normalize": False,
        "pca": 2,
    }
    pipeline, row = fit_candidate(cfg, x, y, x[:4] + 1000, y[:4])
    assert np.allclose(pipeline["pca"].mean_, x.mean(axis=0))
    assert np.isfinite(row["macro_f1"])


def test_load_rejects_contract_and_corruption(tmp_path):
    pipeline = make_pipeline("logistic", {"C": 1})
    pipeline.fit([[1, 2, 3], [3, 2, 1]], ["lost_key", "wifi_problem"])
    export_model(tmp_path, FakeEncoder(), pipeline, {}, {})
    (tmp_path / "model.joblib").write_bytes(b"broken")
    with pytest.raises(ValueError, match="corrupted"):
        load_model(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["contract_version"] = "999"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="contract"):
        load_model(tmp_path)


def test_oom_reduces_batch_without_losing_rows():
    encoder = FakeEncoder()
    encoder.config = replace(encoder.config, batch_size=4)

    class Model:
        def __init__(self):
            self.calls = []

        def encode(self, texts, batch_size, **kwargs):
            self.calls.append(batch_size)
            if batch_size > 1:
                raise RuntimeError("MPS backend out of memory")
            return np.array([[len(t), 1, 1] for t in texts], dtype=np.float32)

    encoder.model = Model()
    values = SemanticEncoder.encode(encoder, ["а", "аа", "ааа"])
    assert values[:, 0].tolist() == [1, 2, 3]
    assert encoder.model.calls[:3] == [4, 2, 1]


def test_unknown_runtime_error_is_not_swallowed():
    encoder = FakeEncoder()

    class Model:
        def encode(self, *args, **kwargs):
            raise RuntimeError("Unsupported operator on MPS")

    encoder.model = Model()
    with pytest.raises(RuntimeError, match="Unsupported"):
        SemanticEncoder.encode(encoder, ["текст"])


def test_real_notebook_schema_and_syntax():
    import ast

    import nbformat

    root = Path(__file__).resolve().parents[1]
    nb = nbformat.read(root / "notebooks/02_semantic_ml.ipynb", as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)


def test_export_preserves_explicit_release_version(tmp_path):
    encoder = FakeEncoder()
    pipeline = make_pipeline("logistic", {"C": 8})
    pipeline.fit([[1, 2, 3], [3, 2, 1]], ["lost_key", "wifi_problem"])
    export_model(tmp_path, encoder, pipeline, {}, {}, model_version="1.1.0")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["model_version"] == "1.1.0"
    assert manifest["contract_version"] == "1"
    for name, expected in manifest["artifact_files"].items():
        from src.ml.embeddings import sha256

        assert sha256(tmp_path / name) == expected
