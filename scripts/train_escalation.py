"""Обучение финальной модели escalation и сохранение артефакта.

Запуск из корня репозитория:
    python scripts/train_escalation.py

Создаёт:
    artifacts/escalation/{model.joblib, manifest.json, metrics.json, labels.json}
    experiments/escalation/{cv_results.csv, predictions.csv, errors.csv}

Итоговая конфигурация зафиксирована по результатам ноутбука
notebooks/03_escalation_ml.ipynb: TF-IDF (униграммы, min_df=2) + LogReg,
C=0.1, class_weight="balanced".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    f1_score,
    fbeta_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (  # noqa: E402
    GroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import make_pipeline  # noqa: E402

DATA_PATH = ROOT / "data" / "processed" / "escalation_curated_train.csv"
ARTIFACT_DIR = ROOT / "artifacts" / "escalation"
EXPERIMENT_DIR = ROOT / "experiments" / "escalation"

MODEL_VERSION = "1.0.0"
CONTRACT_VERSION = "1"
RANDOM_SEED = 42
N_SPLITS = 5
THRESHOLD = 0.5
REG_C = 0.1
LABELS = {"0": "escalation_not_needed", "1": "escalation_needed"}


def read_train(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"не найден файл: {path}")
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for required in ("instruction", "needs_escalation"):
        if required not in df.columns:
            raise SystemExit(f"нет обязательной колонки: {required}")
    return df


def make_cv(df: pd.DataFrame, y: pd.Series):
    """Групповая CV, если доступен QA-манифест; иначе стратифицированная."""
    try:
        from src.ml.datasets import groups_for

        groups = groups_for(df, "escalation")
        if len(groups) != len(df):
            raise ValueError("длина групп не совпадает с числом строк")
        cv = list(GroupKFold(n_splits=N_SPLITS).split(df, y, groups))
        return cv, f"GroupKFold({N_SPLITS}, groups={groups.nunique()})"
    except Exception as exc:  # noqa: BLE001
        print(f"группы недоступны ({type(exc).__name__}: {exc}) -> StratifiedKFold")
        cv = list(
            StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED).split(df, y)
        )
        return cv, f"StratifiedKFold({N_SPLITS})"


def build_model() -> object:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 1), min_df=2),
        LogisticRegression(
            C=REG_C,
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_SEED,
        ),
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    args = parser.parse_args()

    df = read_train(args.data)
    y = df["needs_escalation"].astype(int)
    texts = df["instruction"]

    cv, cv_name = make_cv(df, y)
    print(f"строк: {len(df)} | схема CV: {cv_name}")

    scoring = {
        "macro_f1": make_scorer(f1_score, average="macro"),
        "fbeta_2": make_scorer(fbeta_score, beta=2),
        "recall_1": make_scorer(recall_score, pos_label=1, zero_division=0),
        "precision_1": make_scorer(precision_score, pos_label=1, zero_division=0),
    }

    model = build_model()
    cv_res = cross_validate(model, texts, y, cv=cv, scoring=scoring, n_jobs=-1)

    metrics = {
        "cv_scheme": cv_name,
        "n_rows": int(len(df)),
        "n_folds": N_SPLITS,
        "macro_f1_mean": float(cv_res["test_macro_f1"].mean()),
        "macro_f1_std": float(cv_res["test_macro_f1"].std()),
        "fbeta_2_mean": float(cv_res["test_fbeta_2"].mean()),
        "recall_1_mean": float(cv_res["test_recall_1"].mean()),
        "precision_1_mean": float(cv_res["test_precision_1"].mean()),
        "per_fold_macro_f1": [float(x) for x in cv_res["test_macro_f1"]],
    }
    print(
        f"macro_f1 = {metrics['macro_f1_mean']:.4f} ± {metrics['macro_f1_std']:.4f} | "
        f"F2 = {metrics['fbeta_2_mean']:.4f} | recall_1 = {metrics['recall_1_mean']:.4f} | "
        f"precision_1 = {metrics['precision_1_mean']:.4f}"
    )

    # out-of-fold предсказания для разбора ошибок
    oof_proba = cross_val_predict(
        build_model(), texts, y, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    oof_pred = (oof_proba >= THRESHOLD).astype(int)

    predictions = pd.DataFrame(
        {
            "request_id": df.get("request_id", pd.Series(range(len(df)))),
            "instruction": texts,
            "true_label": y,
            "predicted_label": oof_pred,
            "probability_1": oof_proba.round(6),
        }
    )
    errors = predictions[predictions["true_label"] != predictions["predicted_label"]].copy()
    errors["error_type"] = np.where(
        errors["true_label"] == 1, "missed_escalation", "false_alarm"
    )

    # финальное обучение на всех данных
    final_model = build_model()
    final_model.fit(texts, y)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(final_model, ARTIFACT_DIR / "model.joblib")

    manifest = {
        "task": "escalation",
        "model_version": MODEL_VERSION,
        "contract_version": CONTRACT_VERSION,
        "dataset": str(args.data.relative_to(ROOT)),
        "dataset_sha256": sha256(args.data),
        "algorithm": "TfidfVectorizer(1,1)+LogisticRegression",
        "hyperparameters": {"C": REG_C, "class_weight": "balanced", "min_df": 2},
        "input_fields": ["instruction"],
        "ignored_fields": ["previous_dialogue", "policy_context"],
        "selection_metric": "macro_f1",
        "selection_protocol": "group_cv",
        "random_seed": RANDOM_SEED,
        "threshold": THRESHOLD,
        "labels": LABELS,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "artifact_files": ["model.joblib", "manifest.json", "metrics.json", "labels.json"],
        "experimental_only": True,
    }

    (ARTIFACT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ARTIFACT_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ARTIFACT_DIR / "labels.json").write_text(
        json.dumps(LABELS, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    predictions.to_csv(EXPERIMENT_DIR / "predictions.csv", index=False)
    errors.to_csv(EXPERIMENT_DIR / "errors.csv", index=False)
    pd.DataFrame(
        {
            "fold": range(1, N_SPLITS + 1),
            "macro_f1": cv_res["test_macro_f1"],
            "fbeta_2": cv_res["test_fbeta_2"],
            "recall_1": cv_res["test_recall_1"],
            "precision_1": cv_res["test_precision_1"],
        }
    ).to_csv(EXPERIMENT_DIR / "cv_results.csv", index=False)

    print(f"\nартефакт: {ARTIFACT_DIR}")
    print(f"эксперименты: {EXPERIMENT_DIR}")
    print(f"ошибок: {len(errors)} из {len(predictions)}")


if __name__ == "__main__":
    main()
