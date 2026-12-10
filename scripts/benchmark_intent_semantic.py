"""Benchmark each frozen finalist in its own CPU process, without test selection."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import pandas as pd

from src.ml.datasets import ROOT, load_splits
from src.ml.embeddings import EmbeddingConfig, SemanticEncoder
from src.ml.intent_semantic import SemanticIntentClassifier
from src.ml.semantic_benchmark import benchmark


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--finalist")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    out = ROOT / "experiments/intent_semantic"
    store = ROOT / "artifacts/intent_semantic"
    frozen = json.loads((out / "selected_configs.json").read_text())
    if args.finalist:
        row = next(r for r in frozen["finalists"] if r["stem"] == args.finalist)
        start = time.perf_counter()
        encoder = SemanticEncoder(
            EmbeddingConfig(**row["encoder_config"]),
            args.device,
            local_path=store / "encoders" / row["encoder"],
        )
        pipeline = joblib.load(store / f"{row['stem']}.joblib")
        cold = time.perf_counter() - start
        model = SemanticIntentClassifier(encoder, pipeline, pipeline.classes_)
        result = {
            "model": row["stem"],
            "cold_load_seconds": cold,
            **benchmark(model, load_splits("intent")["validation"]),
        }
        (out / f"{row['stem']}_performance_{args.device}.json").write_text(
            json.dumps(result, indent=2)
        )
        return
    results = []
    for row in frozen["finalists"]:
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--finalist",
                row["stem"],
                "--device",
                args.device,
            ],
            check=True,
            cwd=ROOT,
        )
        results.append(
            json.loads(
                (out / f"{row['stem']}_performance_{args.device}.json").read_text()
            )
        )
    pd.DataFrame(results).to_csv(out / f"performance_{args.device}.csv", index=False)


if __name__ == "__main__":
    main()
