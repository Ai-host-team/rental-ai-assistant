"""Prepare missing checkpoint 4 model artifacts from the frozen selections."""

import inspect
import json
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from scripts import train_intent_classical, train_priority
from src.ml.datasets import load_splits
from src.ml.priority import PriorityClassifier, load_model, save_bundle
from src.ml.service import MLService


def restore_priority(target: Path) -> None:
    report = ROOT / "experiments/priority/selection.json"
    recorded = json.loads(report.read_text(encoding="utf-8"))
    selected = recorded["selected"]
    if (
        selected["algorithm"] != "logreg"
        or selected["stage"] == "two_stage"
        or selected["oversample"]
    ):
        raise ValueError("Нужен сохранённый четырёхклассовый Logistic Regression без oversampling")

    fields = tuple(selected["fields"])
    train = train_priority.load_frames()[selected["dataset"]]
    labels = train.priority.to_numpy()
    c = float(selected["C"])
    # The locked sklearn uses C, while the original experiment used alpha = 1/C.
    regularization = (
        {"alpha": 1.0 / c}
        if "alpha" in inspect.signature(LogisticRegression).parameters
        else {"C": c}
    )
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer=selected["analyzer"],
                    ngram_range=tuple(selected["ngram"]),
                    min_df=selected["min_df"],
                    sublinear_tf=selected["sublinear_tf"],
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    **regularization,
                    class_weight=train_priority.class_weight_of(selected["class_weight"], labels),
                    max_iter=2000,
                    random_state=train_priority.RANDOM_SEED,
                ),
            ),
        ]
    )
    pipeline.fit(train_priority.texts_for(train, fields), labels)
    # Compare against the recorded validation predictions by ID, without running a new search.
    validation = load_splits("priority", view="original")["validation"]
    reference = pd.read_csv(report.with_name("original_validation_predictions.csv"))
    model_version = f"{train_priority.MODEL_VERSION}+local"
    model = PriorityClassifier(pipeline, fields, model_version)
    predictions = model.predict_batch(train_priority.requests_from_frame(validation))
    actual = pd.Series([item.label for item in predictions], index=validation.request_id)
    expected = reference.set_index("request_id").predicted
    if not actual.sort_index().equals(expected.sort_index()):
        raise RuntimeError("Предсказания восстановленной Priority-модели отличаются на validation")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "priority"
        save_bundle(
            staged,
            {"kind": "four_class", "pipeline": pipeline, "fields": list(fields)},
            {
                "task": "priority",
                "contract_version": "1",
                "model_version": model_version,
                "selected_configuration": selected,
                "regularization": regularization,
                "scikit_learn": version("scikit-learn"),
            },
            {"validation_predictions_match": True, "validation_rows": len(validation)},
        )
        load_model(staged)
        staged.rename(target)


def main() -> None:
    if not (train_intent_classical.ART / "model.joblib").is_file():
        train_intent_classical.train_and_export(for_api=True)
    priority = ROOT / "artifacts/priority"
    if not priority.exists():
        restore_priority(priority)
    MLService.load()
    print("Все три активные модели загружаются.")


if __name__ == "__main__":
    main()
