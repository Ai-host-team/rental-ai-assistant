"""Compare archive and E5+Char TF-IDF on frozen train/validation only."""

import argparse
import importlib.metadata
import json
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from src.ml.datasets import INTENTS, groups_for, read_csv, validate_frame
from src.ml.embeddings import EmbeddingConfig, SemanticEncoder, sha256
from src.ml.intent_feature_experiments import (
    combine_features,
    make_char_vectorizer,
    recorded_embeddings,
)
from src.ml.preprocessing import PREPROCESSING_VERSION, preprocess_batch
from src.ml.semantic_experiments import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    base = ROOT / "experiments/intent_semantic"
    out = base / "validation_followup"
    artifacts = ROOT / "artifacts/intent_semantic/validation_followup"
    out.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    # Guard all dataset/QA files and prior result selection against accidental writes.
    guarded = [p for d in ("data", "qa") for p in (ROOT / d).rglob("*") if p.is_file()]
    guarded += [
        base / "selected_configs.json",
        base / "test_results.csv",
        ROOT / "artifacts/intent_semantic/model/manifest.json",
        ROOT / "artifacts/intent_semantic/model/model.joblib",
    ]
    before = {str(p.relative_to(ROOT)): sha256(p) for p in guarded}
    selection = json.loads((base / "selected_configs.json").read_text())
    reference = next(r for r in selection["finalists"] if r["stem"] == "e5_logistic")
    frames = {}
    for split in ("train", "validation"):
        path = ROOT / f"data/processed/intent_{split}.csv"
        if sha256(path) != selection["split_sha256"][split]:
            raise ValueError("Frozen input hash mismatch")
        frames[split] = read_csv(path)
        validate_frame(frames[split], "intent")
    if set(frames["train"].intent) != INTENTS:
        raise ValueError("Incomplete training labels")
    if set(frames["train"].request_id) & set(frames["validation"].request_id):
        raise ValueError("ID leakage")
    if set(groups_for(frames["train"], "intent")) & set(
        groups_for(frames["validation"], "intent")
    ):
        raise ValueError("Group leakage")
    # The test file is hashed for integrity only. Its rows/labels are never loaded.
    y, val_y = frames["train"].intent, frames["validation"].intent
    config = EmbeddingConfig(**reference["encoder_config"])
    manifest = json.loads(
        (ROOT / "artifacts/intent_semantic/model/manifest.json").read_text()
    )
    if manifest["preprocessing_version"] != PREPROCESSING_VERSION:
        raise ValueError("Preprocessing changed since baseline")
    minimal = {}
    cache_sources = {}
    for split, frame in frames.items():
        minimal[split], cache_sources[split] = recorded_embeddings(
            ROOT / "artifacts/intent_semantic/cache/e5", config, frame
        )
    baseline = joblib.load(ROOT / "artifacts/intent_semantic/e5_logistic.joblib")
    baseline_pred = baseline.predict(minimal["validation"])
    baseline_metrics = metrics(val_y, baseline_pred)
    if abs(baseline_metrics["macro_f1"] - reference["macro_f1"]) > 1e-12:
        raise ValueError("Could not reproduce frozen validation baseline")
    print("Reproduced baseline", baseline_metrics, flush=True)
    archive_config = replace(config, preprocessing="archive")
    encoder = SemanticEncoder(
        archive_config,
        args.device,
        local_path=ROOT / "artifacts/intent_semantic/encoders/e5",
    )
    archive = {}
    changed = []
    text_examples = []
    for split, frame in frames.items():
        texts = frame.instruction.tolist()
        minimal_texts = preprocess_batch(texts, "minimal")
        archive_texts = preprocess_batch(texts, "archive")
        differences = [a != b for a, b in zip(minimal_texts, archive_texts)]
        changed.append(
            {
                "split": split,
                "count": len(texts),
                "changed_count": sum(differences),
                "empty_after_archive": sum(not t.strip() for t in archive_texts),
            }
        )
        text_examples.extend(
            {"split": split, "request_id": rid, "original": a, "archive": b}
            for rid, a, b in zip(frame.request_id, texts, archive_texts)
            if a != b
        )
        if any(not t.strip() for t in archive_texts):
            raise ValueError(
                "Archive produced empty texts; define a fallback before training"
            )
        archive[split] = encoder.encode_cached(
            texts, frame.request_id.tolist(), split, artifacts / "archive_cache"
        )
    pd.DataFrame(changed).to_csv(out / "archive_changes.csv", index=False)
    pd.DataFrame(text_examples).to_csv(out / "archive_examples.csv", index=False)
    vectorizer = make_char_vectorizer()
    chars_train = vectorizer.fit_transform(
        preprocess_batch(frames["train"].instruction, "minimal")
    )
    chars_val = vectorizer.transform(
        preprocess_batch(frames["validation"].instruction, "minimal")
    )
    joblib.dump(vectorizer, artifacts / "char_vectorizer.joblib")
    rows = []
    predictions = {}
    best_by_family = {}

    def evaluate(family, train_x, val_x, c, weight=None):
        model = LogisticRegression(
            C=c, class_weight=None, random_state=42, max_iter=5000
        )
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(train_x, y)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        predicted = model.predict(val_x)
        predict_seconds = time.perf_counter() - start
        name = f"{family}_C{c:g}" + (f"_w{weight:g}" if weight is not None else "")
        row = {
            "model": name,
            "family": family,
            "C": c,
            "char_weight": weight,
            "feature_count": train_x.shape[1],
            **metrics(val_y, predicted),
            "training_seconds": fit_seconds,
            "classifier_predict_seconds": predict_seconds,
            "warnings": [str(w.message) for w in caught],
        }
        row["delta_macro_f1_pp"] = 100 * (row["macro_f1"] - reference["macro_f1"])
        rows.append(row)
        predictions[name] = predicted
        if (
            family not in best_by_family
            or row["macro_f1"] > best_by_family[family]["macro_f1"]
        ):
            best_by_family[family] = row
            joblib.dump(
                {
                    "classifier": model,
                    "encoder_config": (
                        archive_config if family == "archive" else config
                    ).__dict__,
                    "char_weight": weight,
                    "vectorizer": vectorizer if family == "hybrid" else None,
                    "feature_recipe": "block_l2_then_weight_then_concat_l2"
                    if family == "hybrid"
                    else "l2",
                    "experimental_only": True,
                },
                artifacts / f"{family}_best.joblib",
            )
        pd.DataFrame(rows).to_csv(out / "validation_results.csv", index=False)
        print(
            name,
            round(row["macro_f1"], 6),
            "delta pp",
            round(row["delta_macro_f1_pp"], 3),
            flush=True,
        )

    for family, vectors in [("minimal", minimal), ("archive", archive)]:
        for c in (1.0, 4.0, 8.0):
            evaluate(
                family, normalize(vectors["train"]), normalize(vectors["validation"]), c
            )
    for weight in (0.5, 1.0, 2.0):
        tx = combine_features(minimal["train"], chars_train, weight)
        vx = combine_features(minimal["validation"], chars_val, weight)
        for c in (1.0, 4.0, 8.0):
            evaluate("hybrid", tx, vx, c, weight)
    prediction_table = frames["validation"][
        ["request_id", "instruction", "intent"]
    ].copy()
    prediction_table["baseline_prediction"] = baseline_pred
    for family, row in best_by_family.items():
        prediction_table[f"{family}_prediction"] = predictions[row["model"]]
    prediction_table.to_csv(out / "validation_predictions.csv", index=False)
    pd.DataFrame(best_by_family.values()).to_csv(
        out / "best_by_family.csv", index=False
    )
    after = {str(p.relative_to(ROOT)): sha256(p) for p in guarded}
    if before != after:
        raise AssertionError("Guarded inputs or existing model changed")
    (out / "integrity.json").write_text(
        json.dumps(
            {
                "before": before,
                "after": after,
                "unchanged": True,
                "test_evaluated": False,
            },
            indent=2,
        )
    )
    protocol = {
        "baseline": reference,
        "baseline_reproduced": baseline_metrics,
        "split_sha256": {s: selection["split_sha256"][s] for s in frames},
        "encoder_config": config.__dict__,
        "device": encoder.device,
        "char_parameters": {
            k: v for k, v in vectorizer.get_params().items() if k != "dtype"
        },
        "vocabulary_size": len(vectorizer.vocabulary_),
        "seed": 42,
        "C_grid": [1, 4, 8],
        "char_weight_grid": [0.5, 1, 2],
        "test_evaluated": False,
        "primary_model_replaced": False,
        "cache_sources": cache_sources,
        "preprocessing_version": PREPROCESSING_VERSION,
        "dependencies": {
            p: importlib.metadata.version(p)
            for p in (
                "scikit-learn",
                "sentence-transformers",
                "torch",
                "numpy",
                "scipy",
            )
        },
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2, default=str))


if __name__ == "__main__":
    main()
