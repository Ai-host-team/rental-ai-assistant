"""Verify a real export in a new offline process, optionally benchmark it."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ml.contracts import GuestRequest
from src.ml.datasets import ROOT, load_splits
from src.ml.intent_semantic import load_model
from src.ml.semantic_benchmark import benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=str(ROOT / "artifacts/intent_semantic/model")
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    # Reject every outbound socket even if a library ignores offline flags.
    import socket

    def no_network(*args, **kwargs):
        raise AssertionError("Network access during offline inference")

    socket.socket.connect = no_network
    start = time.perf_counter()
    model = load_model(args.model, args.device)
    cold = time.perf_counter() - start
    requests = [
        GuestRequest("Совсем не получается открыть дверь новым кодом 9876"),
        GuestRequest("Скажите, можно оставить чемодан после выезда?"),
    ]
    single = [model.predict(r) for r in requests]
    assert single == model.predict_batch(requests)
    result = {
        "model_version": model.model_version,
        "cold_load_seconds": cold,
        "predictions": [p.label for p in single],
        "offline_verified": True,
        "single_batch_match": True,
    }
    if args.benchmark:
        result.update(benchmark(model, load_splits("intent")["validation"]))
        path = ROOT / "experiments/intent_semantic" / f"performance_{args.device}.json"
        path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
