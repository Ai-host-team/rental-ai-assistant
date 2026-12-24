"""Train frozen semantic intent models. Test is an explicit, post-selection stage."""

import argparse
import gc
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from huggingface_hub import HfApi

from src.ml.datasets import load_splits
from src.ml.embeddings import (
    ENCODERS,
    EmbeddingConfig,
    SemanticEncoder,
    sha256,
    synchronize,
)
from src.ml.intent_semantic import export_model
from src.ml.semantic_experiments import (
    fit_candidate,
    metrics,
    report_predictions,
    search,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["train", "test", "export"], default="train")
    parser.add_argument(
        "--encoders", nargs="+", choices=list(ENCODERS), default=list(ENCODERS)
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    data = load_splits("intent")
    out = ROOT / "experiments/intent_semantic"
    store = ROOT / "artifacts/intent_semantic"
    out.mkdir(parents=True, exist_ok=True)
    store.mkdir(parents=True, exist_ok=True)
    selection_file = out / "selected_configs.json"
    if args.stage == "train":
        if selection_file.exists():
            import datetime

            history = (
                store
                / "history"
                / datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
            )
            history.mkdir(parents=True, exist_ok=True)
            for previous in (
                selection_file,
                out / "test_results.csv",
                out / "validation_results.csv",
                out / "baseline_results.csv",
            ):
                if previous.exists():
                    shutil.move(previous, history / previous.name)
        finalists, results = [], []
        for name in args.encoders:
            model_id = ENCODERS[name]
            revisions_file = out / "encoder_revisions.json"
            revisions = (
                json.loads(revisions_file.read_text())
                if revisions_file.exists()
                else {}
            )
            revision = revisions.get(name)
            if revision is None:
                revision = HfApi().model_info(model_id, timeout=30).sha
                revisions[name] = revision
                revisions_file.write_text(json.dumps(revisions, indent=2))
            config = EmbeddingConfig(
                model_id,
                revision,
                prefix="query: " if name == "e5" else "",
                batch_size=args.batch_size,
            )
            local = store / "encoders" / name
            local_config_path = local / "embedding_config.json"
            local_config = (
                json.loads(local_config_path.read_text())
                if local_config_path.exists()
                else {}
            )
            reuse_local = (
                local_config.get("revision") == revision
                and local_config.get("model_id") == model_id
            )
            encoder = SemanticEncoder(
                config, args.device, local_path=local if reuse_local else None
            )
            variants, enc_metadata = {}, {}
            for mode in ("minimal", "raw"):
                encoder.config = replace(config, preprocessing=mode)
                values = []
                for split in ("train", "validation"):
                    frame = data[split]
                    synchronize(encoder.device)
                    start = time.perf_counter()
                    values.append(
                        encoder.encode_cached(
                            frame.instruction.tolist(),
                            frame.request_id.tolist(),
                            split,
                            store / "cache" / name,
                        )
                    )
                    synchronize(encoder.device)
                    enc_metadata[f"{mode}_{split}"] = {
                        "encoding_or_cache_seconds": time.perf_counter() - start,
                        "truncation_rate": encoder.truncation_rate(
                            frame.instruction.tolist()
                        ),
                    }
                variants[mode] = tuple(values)
            selected, rows = search(
                name,
                variants,
                data["train"].intent,
                data["validation"].intent,
                out / name,
            )
            results.extend(rows)
            for pipeline, row in selected:
                stem = f"{name}_{row['algorithm']}"
                joblib.dump(pipeline, store / f"{stem}.joblib")
                row["encoder_config"] = {
                    **config.__dict__,
                    "preprocessing": row["preprocessing"],
                }
                row["stem"] = stem
                finalists.append(row)
            (out / f"{name}_encoding.json").write_text(
                json.dumps(
                    {
                        "dimension": encoder.dimension,
                        "pooling": encoder.pooling,
                        "device": encoder.device,
                        "measurements": enc_metadata,
                    },
                    indent=2,
                )
            )
            encoder.save(store / "encoders" / name)
            del encoder, variants
            gc.collect()
        dummy, dummy_row = fit_candidate(
            {
                "encoder": "none",
                "algorithm": "dummy",
                "parameters": {"strategy": "most_frequent"},
                "normalize": False,
            },
            np.zeros((len(data["train"]), 1)),
            data["train"].intent,
            np.zeros((len(data["validation"]), 1)),
            data["validation"].intent,
        )
        joblib.dump(dummy, store / "dummy.joblib")
        results.append(dummy_row)
        pd.DataFrame(results).to_csv(out / "validation_results.csv", index=False)
        pd.DataFrame(
            [
                r
                for r in results
                if r.get("phase") == "ablation"
                and r.get("preprocessing") == "minimal"
                and r.get("normalize")
                and r.get("pca") is None
            ]
            + [dummy_row]
        ).to_csv(out / "baseline_results.csv", index=False)
        # Tie-break measurements use validation only, with the full encoder path.
        from src.ml.semantic_benchmark import benchmark

        for row in finalists:
            from src.ml.intent_semantic import SemanticIntentClassifier

            config = EmbeddingConfig(**row["encoder_config"])
            encoder = SemanticEncoder(
                config, "cpu", local_path=store / "encoders" / row["encoder"]
            )
            pipeline = joblib.load(store / f"{row['stem']}.joblib")
            perf = benchmark(
                SemanticIntentClassifier(encoder, pipeline, pipeline.classes_),
                data["validation"],
            )
            row["cpu_latency_p95_ms"] = perf["single_p95_ms"]
            row["artifact_bytes"] = (
                sum(
                    p.stat().st_size
                    for p in (store / "encoders" / row["encoder"]).rglob("*")
                    if p.is_file()
                )
                + (store / f"{row['stem']}.joblib").stat().st_size
            )
            del encoder
            gc.collect()
        best = min(
            finalists,
            key=lambda r: (
                -r["macro_f1"],
                r["cpu_latency_p95_ms"],
                r["artifact_bytes"],
            ),
        )
        frozen = {
            "winner": best["stem"],
            "finalists": finalists,
            "split_sha256": {
                s: sha256(ROOT / f"data/processed/intent_{s}.csv") for s in data
            },
            "seed": 42,
            "selection_metric": "validation_macro_f1",
        }
        selection_file.write_text(json.dumps(frozen, indent=2))
        print("Frozen selection:", best["stem"], flush=True)
        return
    frozen = json.loads(selection_file.read_text())
    for split, expected in frozen["split_sha256"].items():
        if sha256(ROOT / f"data/processed/intent_{split}.csv") != expected:
            raise ValueError("Frozen data changed. Retrain before evaluation.")
    if args.stage == "test":
        rows = []
        for row in frozen["finalists"]:
            encoder = SemanticEncoder(
                EmbeddingConfig(**row["encoder_config"]),
                args.device,
                local_path=store / "encoders" / row["encoder"],
            )
            frame = data["test"]
            x = encoder.encode_cached(
                frame.instruction.tolist(),
                frame.request_id.tolist(),
                "test",
                store / "cache" / row["encoder"],
            )
            model = joblib.load(store / f"{row['stem']}.joblib")
            rows.append(
                {
                    "model": row["stem"],
                    **report_predictions(frame, model.predict(x), out / row["stem"]),
                }
            )
            del encoder, x
            gc.collect()
        dummy = joblib.load(store / "dummy.joblib")
        rows.append(
            {
                "model": "dummy",
                **metrics(
                    data["test"].intent, dummy.predict(np.zeros((len(data["test"]), 1)))
                ),
            }
        )
        pd.DataFrame(rows).to_csv(out / "test_results.csv", index=False)
        return
    winner = next(r for r in frozen["finalists"] if r["stem"] == frozen["winner"])
    encoder = SemanticEncoder(
        EmbeddingConfig(**winner["encoder_config"]),
        args.device,
        local_path=store / "encoders" / winner["encoder"],
    )
    test_path = out / "test_results.csv"
    measured = {
        "validation": winner,
        "test": pd.read_csv(test_path).to_dict("records")
        if test_path.exists()
        else None,
    }
    provenance = {
        "selection_protocol": "validation",
        "random_seed": 42,
        "split_sha256": frozen["split_sha256"],
        "input_fields": ["instruction"],
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT, text=True
            ).strip()
        ),
        "python": platform.python_version(),
        "preprocessing_version": __import__(
            "src.ml.preprocessing", fromlist=["PREPROCESSING_VERSION"]
        ).PREPROCESSING_VERSION,
        "dataset_version": "Refined",
        "dataset_sha256": sha256(ROOT / "data/samples/data_ai_assistant.csv"),
        "dependencies": {
            p: importlib.metadata.version(p)
            for p in (
                "torch",
                "sentence-transformers",
                "transformers",
                "scikit-learn",
                "numpy",
                "joblib",
            )
        },
    }
    model_dir = store / "model"
    if model_dir.exists():
        shutil.rmtree(model_dir)
    export_model(
        model_dir,
        encoder,
        joblib.load(store / f"{winner['stem']}.joblib"),
        measured,
        provenance,
        model_version=frozen.get("model_version", "1.0.0"),
    )
    (model_dir / "README.md").write_text(
        "Load with src.ml.intent_semantic.load_model(path). Install the repository dependencies using uv sync --dev --frozen. Offline inference uses bundled encoder weights. Only load trusted joblib files.\n"
    )
    # Include the README in the integrity inventory.
    manifest_path = model_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifact_files"]["README.md"] = sha256(model_dir / "README.md")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    archive = store / f"intent_semantic_v{frozen.get('model_version', '1.0.0')}.zip"
    required = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file())
    if shutil.disk_usage(store).free < required + 64 * 1024**2:
        raise OSError(
            "Not enough disk space for the model archive. The exported model is preserved."
        )
    temporary_archive = archive.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(
            temporary_archive, "w", compression=zipfile.ZIP_DEFLATED
        ) as z:
            for p in model_dir.rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(model_dir))
        temporary_archive.replace(archive)
    except BaseException:
        temporary_archive.unlink(missing_ok=True)
        raise
    archive.with_suffix(".zip.sha256").write_text(
        f"{sha256(archive)}  {archive.name}\n"
    )
    print("Exported", archive)


if __name__ == "__main__":
    main()
