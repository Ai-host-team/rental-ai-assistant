"""Reproducible validation-only search and reporting for frozen encoders."""

import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

from .datasets import INTENTS

LABELS = sorted(INTENTS)
BASELINES = {
    "knn": {"n_neighbors": 7, "weights": "distance", "metric": "cosine"},
    "logistic": {"C": 1.0, "class_weight": None},
    "svc": {"C": 1.0, "class_weight": None},
}
GRIDS = {
    "knn": {
        "n_neighbors": [3, 7, 15, 25],
        "weights": ["uniform", "distance"],
        "metric": ["cosine", "euclidean"],
    },
    "logistic": {"C": [0.1, 0.25, 1.0, 4.0], "class_weight": [None, "balanced"]},
    "svc": {"C": [0.1, 0.25, 1.0, 4.0], "class_weight": [None, "balanced"]},
}


def make_pipeline(algorithm, parameters, normalize=True, pca=None):
    constructors = {
        "knn": KNeighborsClassifier,
        "logistic": LogisticRegression,
        "svc": LinearSVC,
        "dummy": DummyClassifier,
    }
    kwargs = dict(parameters)
    if algorithm in ("logistic", "svc"):
        kwargs.update(random_state=42, max_iter=5000)
    steps = []
    if normalize:
        steps.append(("normalize", Normalizer()))
    if pca:
        steps.append(("pca", PCA(n_components=pca, random_state=42)))
    steps.append(("classifier", constructors[algorithm](**kwargs)))
    return Pipeline(steps)


def metrics(y, predicted):
    return {
        "macro_f1": f1_score(
            y, predicted, labels=LABELS, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(y, predicted, average="weighted", zero_division=0),
        "accuracy": accuracy_score(y, predicted),
    }


def fit_candidate(config, train_x, train_y, val_x, val_y):
    pipeline = make_pipeline(
        config["algorithm"],
        config["parameters"],
        config.get("normalize", True),
        config.get("pca"),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.perf_counter()
        pipeline.fit(train_x, train_y)
        training = time.perf_counter() - start
        start = time.perf_counter()
        predicted = pipeline.predict(val_x)
        inference = time.perf_counter() - start
    row = {
        **config,
        **metrics(val_y, predicted),
        "training_seconds": training,
        "validation_predict_seconds": inference,
        "warnings": [str(w.message) for w in caught],
    }
    return pipeline, row


def search(encoder_name, variants, train_y, val_y, folder):
    """One-factor ablations followed by parameter search on the best feature variant."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows, selected = [], []
    for algorithm, defaults in BASELINES.items():
        candidates = []
        specs = [
            ("minimal", True, None),
            ("raw", True, None),
            ("minimal", False, None),
            ("minimal", True, 64),
            ("minimal", True, 128),
        ]
        for mode, norm, pca in specs:
            x, v = variants[mode]
            if pca and pca > min(x.shape):
                continue
            config = {
                "encoder": encoder_name,
                "algorithm": algorithm,
                "preprocessing": mode,
                "normalize": norm,
                "pca": pca,
                "parameters": defaults,
                "phase": "ablation",
            }
            pipeline, row = fit_candidate(config, x, train_y, v, val_y)
            rows.append(row)
            candidates.append((pipeline, row))
        feature = max(candidates, key=lambda item: item[1]["macro_f1"])[1]
        x, v = variants[feature["preprocessing"]]
        for params in ParameterGrid(GRIDS[algorithm]):
            config = {
                k: feature[k]
                for k in ("encoder", "algorithm", "preprocessing", "normalize", "pca")
            }
            config.update(parameters=params, phase="tuning")
            pipeline, row = fit_candidate(config, x, train_y, v, val_y)
            rows.append(row)
            candidates.append((pipeline, row))
        best_pipeline, best_row = max(candidates, key=lambda item: item[1]["macro_f1"])
        selected.append((best_pipeline, best_row))
        pd.DataFrame(rows).to_csv(folder / "validation_results.csv", index=False)
        print(
            encoder_name,
            algorithm,
            "validation Macro F1",
            best_row["macro_f1"],
            flush=True,
        )
    return selected, rows


def report_predictions(frame, predicted, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    report = classification_report(
        frame.intent, predicted, labels=LABELS, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).T.to_csv(folder / "class_metrics.csv")
    pd.DataFrame(
        confusion_matrix(frame.intent, predicted, labels=LABELS),
        index=LABELS,
        columns=LABELS,
    ).to_csv(folder / "confusion_matrix.csv")
    result = frame.copy()
    result["predicted_intent"] = predicted
    result["correct"] = result.intent.eq(result.predicted_intent)
    result.to_csv(folder / "predictions.csv", index=False)
    result[~result.correct].to_csv(folder / "errors.csv", index=False)
    slices = []
    for field in ("has_typos", "property_type"):
        for value, part in result.groupby(field):
            slices.append(
                {
                    "field": field,
                    "value": str(value),
                    "count": len(part),
                    "present_classes": part.intent.nunique(),
                    **metrics(part.intent, part.predicted_intent),
                }
            )
    pd.DataFrame(slices).to_csv(folder / "slice_metrics.csv", index=False)
    return metrics(frame.intent, predicted)
