"""Frozen sentence encoders with verified, ordered caches and offline loading."""

import gc
import hashlib
import importlib.metadata
import inspect
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .preprocessing import PREPROCESSING_VERSION, preprocess_batch

ENCODERS = {
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "e5": "intfloat/multilingual-e5-small",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class EmbeddingConfig:
    model_id: str
    revision: str
    preprocessing: str = "minimal"
    max_length: int = 128
    prefix: str = ""
    batch_size: int = 16

    def __post_init__(self):
        if not self.revision or self.revision in ("main", "master"):
            raise ValueError("Specify an immutable encoder commit revision")
        if self.max_length < 1 or self.batch_size < 1:
            raise ValueError("Lengths and batch size must be positive")


def select_device(preferred="auto"):
    import torch

    available = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    if preferred == "auto":
        return next(d for d in ("cuda", "mps", "cpu") if available[d])
    if preferred not in available or not available[preferred]:
        raise ValueError(f"Unavailable device: {preferred}")
    return preferred


def synchronize(device):
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def validate_embeddings(vectors, count):
    if vectors.ndim != 2 or vectors.shape[0] != count or vectors.shape[1] < 1:
        raise ValueError("Embedding shape does not match rows")
    if (
        not np.isfinite(vectors).all()
        or (np.linalg.norm(vectors, axis=1) < 1e-10).any()
    ):
        raise ValueError("Nonfinite or zero embeddings")


class SemanticEncoder:
    def __init__(self, config, device="auto", local_path=None):
        from sentence_transformers import SentenceTransformer

        self.config = config
        self.device = select_device(device)
        tokenizer_arg = (
            "processor_kwargs"
            if "processor_kwargs" in inspect.signature(SentenceTransformer).parameters
            else "tokenizer_kwargs"
        )
        tokenizer_options = (
            {tokenizer_arg: {"fix_mistral_regex": False}}
            if config.model_id in ENCODERS.values()
            else {}
        )
        self.model = SentenceTransformer(
            str(local_path or config.model_id),
            revision=None if local_path else config.revision,
            local_files_only=local_path is not None,
            device=self.device,
            trust_remote_code=False,
            # Transformers 4.57.6 misidentifies locally saved BERT configs as
            # Mistral. Explicit False preserves the original tokenizer unchanged.
            **tokenizer_options,
        )
        self.model.max_seq_length = config.max_length
        self.model.eval()
        dimension_fn = getattr(self.model, "get_embedding_dimension", None)
        self.dimension = (
            dimension_fn()
            if dimension_fn
            else self.model.get_sentence_embedding_dimension()
        )
        self.pooling = {
            name: module.get_config_dict()
            for name, module in self.model._modules.items()
            if hasattr(module, "get_config_dict")
        }

    def prepare(self, texts):
        return [
            self.config.prefix + t
            for t in preprocess_batch(texts, mode=self.config.preprocessing)
        ]

    def encode(self, texts):
        import torch

        prepared = self.prepare(texts)
        if not prepared:
            return np.empty((0, self.dimension), dtype=np.float32)
        result, offset, batch = [], 0, self.config.batch_size
        while offset < len(prepared):
            try:
                with torch.inference_mode():
                    values = self.model.encode(
                        prepared[offset : offset + batch],
                        batch_size=batch,
                        normalize_embeddings=False,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                result.append(np.asarray(values, dtype=np.float32))
                offset += len(values)
            except RuntimeError as error:
                if "out of memory" not in str(error).lower():
                    raise
                if batch == 1:
                    raise RuntimeError(
                        "Encoder out of memory at batch size 1"
                    ) from error
                batch = max(1, batch // 2)
                gc.collect()
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                elif self.device == "mps":
                    torch.mps.empty_cache()
        vectors = np.concatenate(result)
        validate_embeddings(vectors, len(texts))
        return vectors

    def encode_cached(self, texts, ids, split, cache_root):
        if len(texts) != len(ids) or len(set(ids)) != len(ids):
            raise ValueError("IDs must be unique and aligned with texts")
        payload = {
            "config": asdict(self.config),
            "preprocessing_version": PREPROCESSING_VERSION,
            "split": split,
            "ids": list(ids),
            "texts": list(texts),
            "pooling": self.pooling,
            "versions": {
                p: importlib.metadata.version(p)
                for p in ("torch", "transformers", "sentence-transformers", "numpy")
            },
        }
        key = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        folder = Path(cache_root) / key
        array, meta = folder / "embeddings.npy", folder / "metadata.json"
        if meta.exists() and array.exists():
            stored = json.loads(meta.read_text())
            if stored["key"] != key or stored["sha256"] != sha256(array):
                raise ValueError("Embedding cache checksum mismatch")
            if stored["request_ids"] != list(ids):
                raise ValueError("Embedding cache row mismatch")
            vectors = np.load(array, allow_pickle=False)
        else:
            vectors = self.encode(texts)
            folder.mkdir(parents=True, exist_ok=True)
            temporary = folder / "embeddings.tmp.npy"
            np.save(temporary, vectors, allow_pickle=False)
            temporary.replace(array)
            meta.write_text(
                json.dumps(
                    {
                        "key": key,
                        "request_ids": list(ids),
                        "split": split,
                        "config": asdict(self.config),
                        "pooling": self.pooling,
                        "sha256": sha256(array),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        validate_embeddings(vectors, len(texts))
        if vectors.shape[1] != self.dimension:
            raise ValueError("Cached embedding dimension mismatch")
        return vectors

    def truncation_rate(self, texts):
        prepared = self.prepare(texts)
        lengths = []
        for start in range(0, len(prepared), 256):
            encoded = self.model.tokenizer(
                prepared[start : start + 256], truncation=False
            )
            lengths.extend(map(len, encoded["input_ids"]))
        return (
            float(np.mean(np.asarray(lengths) > self.config.max_length))
            if lengths
            else 0.0
        )

    def save(self, path):
        self.model.save(str(path))
        (Path(path) / "embedding_config.json").write_text(
            json.dumps(asdict(self.config), indent=2)
        )
