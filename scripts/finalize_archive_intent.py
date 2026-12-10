"""Freeze the validation-selected archive/C=8 model, evaluate test, and release locally."""

import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from src.ml.datasets import INTENTS, groups_for, read_csv, validate_frame
from src.ml.embeddings import EmbeddingConfig, SemanticEncoder, sha256
from src.ml.intent_feature_experiments import recorded_embeddings
from src.ml.intent_semantic import export_model
from src.ml.semantic_experiments import metrics, report_predictions

VERSION = "1.1.0"
STEM = "e5_archive_logistic"


def main():
    out = ROOT / "experiments/intent_semantic"
    store = ROOT / "artifacts/intent_semantic"
    release = out / "archive_release"
    release.mkdir(exist_ok=True)
    history = release / "previous_v1.0.0"
    history.mkdir(exist_ok=True)
    if (release / "test_metrics.json").exists():
        raise RuntimeError(
            "Release already evaluated; use its recorded results rather than overwrite history"
        )
    guarded = [p for d in ("data", "qa") for p in (ROOT / d).rglob("*") if p.is_file()]
    before = {str(p.relative_to(ROOT)): sha256(p) for p in guarded}
    selection = json.loads((out / "selected_configs.json").read_text())
    for name in (
        "selected_configs.json",
        "test_results.csv",
        "RESULTS.md",
        "INTERPRETATION.md",
        "performance_cpu.json",
        "performance_mps.json",
        "archive_verification.json",
        "README.md",
    ):
        p = out / name
        if p.exists():
            shutil.copy2(p, history / name)
    bundle_path = store / "validation_followup/archive_best.joblib"
    bundle = joblib.load(bundle_path)
    config = EmbeddingConfig(**bundle["encoder_config"])
    classifier = bundle["classifier"]
    assert config.preprocessing == "archive" and config.prefix == "query: "
    assert config.revision == selection["finalists"][3]["encoder_config"]["revision"]
    assert classifier.C == 8 and classifier.class_weight is None
    assert set(classifier.classes_) == INTENTS
    frames = {}
    for split in ("train", "validation"):
        path = ROOT / f"data/processed/intent_{split}.csv"
        if sha256(path) != selection["split_sha256"][split]:
            raise ValueError(f"Changed {split} data")
        frames[split] = read_csv(path)
        validate_frame(frames[split], "intent")
    cache = store / "validation_followup/archive_cache"
    train_x, _ = recorded_embeddings(cache, config, frames["train"])
    val_x, _ = recorded_embeddings(cache, config, frames["validation"])
    pipeline = Pipeline(
        [("normalize", Normalizer().fit(train_x)), ("classifier", classifier)]
    )
    val_prediction = pipeline.predict(val_x)
    validation = metrics(frames["validation"].intent, val_prediction)
    expected = (
        pd.read_csv(out / "validation_followup/best_by_family.csv")
        .query("family == 'archive'")
        .iloc[0]
    )
    if abs(validation["macro_f1"] - expected.macro_f1) > 1e-12:
        raise ValueError("Validation result cannot be reproduced")
    model_file = store / f"{STEM}.joblib"
    joblib.dump(pipeline, model_file)
    frozen = {
        "model": STEM,
        "model_version": VERSION,
        "encoder_config": config.__dict__,
        "algorithm": "LogisticRegression",
        "C": 8,
        "class_weight": None,
        "normalize": True,
        "pca": None,
        "training_split": "intent_train.csv",
        "validation": validation,
        "pipeline_sha256": sha256(model_file),
        "training_bundle_sha256": sha256(bundle_path),
        "split_sha256": selection["split_sha256"],
        "selection_reason": "User confirmed archive/C=8 after validation-only follow-up",
        "test_status_at_freeze": "not_evaluated_for_this_configuration",
        "prior_test_exposure": True,
        "evaluation_limitation": "The same test was previously evaluated for other configurations; this is reused test diagnostics.",
    }
    # Persist the fixed configuration and model hash BEFORE parsing any test rows.
    (release / "frozen_config.json").write_text(json.dumps(frozen, indent=2))
    print("Frozen archive C=8 before test evaluation", validation, flush=True)
    test_path = ROOT / "data/processed/intent_test.csv"
    if sha256(test_path) != frozen["split_sha256"]["test"]:
        raise ValueError("Changed test data")
    test = read_csv(test_path)
    validate_frame(test, "intent")
    if set(groups_for(test, "intent")) & set(groups_for(frames["train"], "intent")):
        raise ValueError("Test/train group overlap")
    if sha256(model_file) != frozen["pipeline_sha256"]:
        raise ValueError("Classifier changed after freeze")
    encoder = SemanticEncoder(config, "cpu", local_path=store / "encoders/e5")
    x = encoder.encode_cached(
        test.instruction.tolist(), test.request_id.tolist(), "test", cache
    )
    predicted = pipeline.predict(x)
    test_metrics = report_predictions(test, predicted, out / STEM)
    (release / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    print("Test results", test_metrics, flush=True)
    old_test = pd.read_csv(out / "test_results.csv")
    baseline_test = old_test[old_test.model.eq("e5_logistic")].iloc[0]
    comparison = pd.DataFrame(
        [
            {
                "model": "e5_logistic_C4_minimal",
                "split": "validation",
                **json.loads((out / "validation_followup/protocol.json").read_text())[
                    "baseline_reproduced"
                ],
            },
            {"model": STEM, "split": "validation", **validation},
            {
                "model": "e5_logistic_C4_minimal",
                "split": "test",
                **{
                    k: baseline_test[k] for k in ("macro_f1", "weighted_f1", "accuracy")
                },
            },
            {"model": STEM, "split": "test", **test_metrics},
        ]
    )
    comparison.to_csv(release / "comparison.csv", index=False)
    provenance = {
        "selection_protocol": "validation_followup_user_confirmed_before_test",
        "prior_test_exposure": True,
        "evaluation_limitation": frozen["evaluation_limitation"],
        "random_seed": 42,
        "split_sha256": frozen["split_sha256"],
        "preprocessing_version": __import__(
            "src.ml.preprocessing", fromlist=["PREPROCESSING_VERSION"]
        ).PREPROCESSING_VERSION,
        "dataset_version": "Refined",
        "dataset_sha256": sha256(ROOT / "data/samples/data_ai_assistant.csv"),
        "input_fields": ["instruction"],
        "algorithm": "LogisticRegression",
        "parameters": {"C": 8, "class_weight": None},
        "python": platform.python_version(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT, text=True
            ).strip()
        ),
        "dependencies": {
            p: importlib.metadata.version(p)
            for p in (
                "torch",
                "transformers",
                "sentence-transformers",
                "scikit-learn",
                "numpy",
                "joblib",
            )
        },
    }
    staging = store / f"model_v{VERSION}"
    export_model(
        staging,
        encoder,
        pipeline,
        {"validation": validation, "test": test_metrics},
        provenance,
        model_version=VERSION,
    )
    archive = store / f"intent_semantic_v{VERSION}.zip"
    temp = archive.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(
            temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
        ) as z:
            for p in staging.rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(staging))
        temp.replace(archive)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    archive.with_suffix(".zip.sha256").write_text(
        f"{sha256(archive)}  {archive.name}\n"
    )
    # Verify a real unpacked release in a fresh process with outbound sockets blocked.
    with tempfile.TemporaryDirectory(prefix="archive-intent-release-") as tmp:
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            z.extractall(tmp)
        result = subprocess.run(
            [
                sys.executable,
                "scripts/verify_intent_semantic.py",
                "--model",
                tmp,
                "--device",
                "cpu",
                "--benchmark",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        verification = json.loads(result.stdout)
        assert verification["model_version"] == VERSION
        verification.update(
            archive_sha256=sha256(archive),
            verified_from_unpacked_archive=True,
            model=STEM,
        )
        (release / "archive_verification.json").write_text(
            json.dumps(verification, indent=2)
        )
    previous_model = store / "history/model_v1.0.0"
    previous_model.parent.mkdir(exist_ok=True)
    if (store / "model").exists():
        if previous_model.exists():
            raise RuntimeError(
                "Previous release backup already exists; refusing to overwrite it"
            )
        (store / "model").rename(previous_model)
    staging.rename(store / "model")
    best = {
        "encoder": "e5",
        "stem": STEM,
        "algorithm": "logistic",
        "preprocessing": "archive",
        "normalize": True,
        "pca": None,
        "parameters": {"C": 8.0, "class_weight": None},
        "phase": "validation_followup_frozen",
        **validation,
        "encoder_config": config.__dict__,
        "cpu_latency_p95_ms": verification["single_p95_ms"],
        "artifact_bytes": sum(
            p.stat().st_size for p in (store / "model").rglob("*") if p.is_file()
        ),
    }
    selection.update(
        winner=STEM,
        model_version=VERSION,
        selection_metric="validation_macro_f1_user_confirmed",
        prior_test_exposure=True,
    )
    selection["finalists"] = [
        r for r in selection["finalists"] if r["stem"] != STEM
    ] + [best]
    (out / "selected_configs.json").write_text(json.dumps(selection, indent=2))
    pd.concat(
        [
            old_test[old_test.model.ne(STEM)],
            pd.DataFrame([{"model": STEM, **test_metrics}]),
        ],
        ignore_index=True,
    ).to_csv(out / "test_results.csv", index=False)
    performance = pd.read_csv(out / "performance_cpu.csv")
    pd.concat(
        [
            performance[performance.model.ne(STEM)],
            pd.DataFrame([{"model": STEM, **verification}]),
        ],
        ignore_index=True,
    ).to_csv(out / "performance_cpu.csv", index=False)
    shutil.copy2(
        release / "archive_verification.json", out / "archive_verification.json"
    )
    if (out / "performance_mps.json").exists():
        (
            out / "performance_mps.json"
        ).unlink()  # Original retained under previous_v1.0.0.
    after = {str(p.relative_to(ROOT)): sha256(p) for p in guarded}
    assert before == after, "Dataset/QA content changed"
    (release / "integrity.json").write_text(
        json.dumps({"unchanged": True, "before": before, "after": after}, indent=2)
    )
    print("Activated local version", VERSION, "archive", archive, flush=True)


if __name__ == "__main__":
    main()
