"""Offline semantic Intent adapter implementing the shared Classifier contract."""

import json
from dataclasses import asdict
from pathlib import Path

import joblib

from .contracts import GuestRequest, Prediction
from .datasets import INTENTS
from .embeddings import EmbeddingConfig, SemanticEncoder, sha256


class SemanticIntentClassifier:
    def __init__(self, encoder, pipeline, labels, model_version="1.0.0"):
        self.encoder, self.pipeline = encoder, pipeline
        self.labels, self.model_version = set(labels), model_version
        if self.labels != set(pipeline.classes_) or not self.labels <= INTENTS:
            raise ValueError("Model classes do not match allowed labels")

    def predict(self, request: GuestRequest) -> Prediction:
        return self.predict_batch([request])[0]

    def predict_batch(self, requests):
        requests = list(requests)
        if not all(isinstance(r, GuestRequest) for r in requests):
            raise TypeError("Expected GuestRequest objects")
        if not requests:
            return []
        labels = self.pipeline.predict(
            self.encoder.encode([r.instruction for r in requests])
        )
        if not set(labels) <= self.labels:
            raise ValueError("Unexpected output label")
        return [Prediction(str(label), self.model_version) for label in labels]


def export_model(
    folder, encoder, pipeline, metrics, provenance, *, model_version="1.0.0"
):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    encoder.save(folder / "encoder")
    joblib.dump(pipeline, folder / "model.joblib")
    (folder / "labels.json").write_text(json.dumps(sorted(map(str, pipeline.classes_))))
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))
    files = {
        str(p.relative_to(folder)): sha256(p)
        for p in folder.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {
        **provenance,
        "contract_version": "1",
        "model_version": model_version,
        "task": "intent",
        "experimental_only": True,
        "encoder": asdict(encoder.config),
        "pooling": encoder.pooling,
        "artifact_files": files,
    }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )
    return folder


def load_model(folder, device="auto"):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("contract_version") != "1" or manifest.get("task") != "intent":
        raise ValueError("Incompatible model contract")
    for name, expected in manifest["artifact_files"].items():
        path = (folder / name).resolve()
        if (
            not path.is_relative_to(folder.resolve())
            or not path.is_file()
            or sha256(path) != expected
        ):
            raise ValueError(f"Missing or corrupted artifact: {name}")
    labels = json.loads((folder / "labels.json").read_text())
    if set(labels) != INTENTS:
        raise ValueError("Expected all 61 intent labels")
    encoder = SemanticEncoder(
        EmbeddingConfig(**manifest["encoder"]), device, local_path=folder / "encoder"
    )
    return SemanticIntentClassifier(
        encoder, joblib.load(folder / "model.joblib"), labels, manifest["model_version"]
    )
