"""Compare saved encoder outputs to pre-export cached vectors on train controls."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np

from src.ml.datasets import ROOT, load_splits
from src.ml.embeddings import EmbeddingConfig, SemanticEncoder, sha256


def main():
    out = ROOT / "experiments/intent_semantic"
    store = ROOT / "artifacts/intent_semantic"
    frozen = json.loads((out / "selected_configs.json").read_text())
    train = load_splits("intent")["train"]
    results = []
    for row in frozen["finalists"]:
        config = row["encoder_config"]
        matches = []
        for path in (store / "cache" / row["encoder"]).glob("*/metadata.json"):
            meta = json.loads(path.read_text())
            if meta["split"] == "train" and meta["config"] == config:
                matches.append((path, meta))
        if not matches:
            raise ValueError("Missing pre-export control embeddings")
        path, meta = matches[0]
        if meta["request_ids"] != train.request_id.tolist():
            raise ValueError("Control IDs mismatch")
        array = path.parent / "embeddings.npy"
        if sha256(array) != meta["sha256"]:
            raise ValueError("Control checksum mismatch")
        reference = np.load(array, mmap_mode="r", allow_pickle=False)[:128]
        encoder = SemanticEncoder(
            EmbeddingConfig(**config),
            "cpu",
            local_path=store / "encoders" / row["encoder"],
        )
        actual = encoder.encode(train.instruction.head(128).tolist())
        pipeline = joblib.load(store / f"{row['stem']}.joblib")
        difference = float(np.max(np.abs(reference - actual)))
        np.testing.assert_allclose(actual, reference, atol=2e-4, rtol=2e-4)
        assert np.array_equal(pipeline.predict(actual), pipeline.predict(reference)), (
            "Predictions changed after encoder save"
        )
        results.append(
            {
                "model": row["stem"],
                "max_abs_difference": difference,
                "predictions_identical": True,
                "control_count": 128,
            }
        )
    (out / "roundtrip_verification.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
