"""Validation-only ablations for the frozen E5 intent encoder."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .embeddings import sha256, validate_embeddings


def recorded_embeddings(folder, config, frame):
    """Reuse a checksummed original cache after the caller verifies split hashes."""
    for path in sorted(Path(folder).glob("*/metadata.json")):
        meta = json.loads(path.read_text())
        if (
            meta["config"] != asdict(config)
            or meta["request_ids"] != frame.request_id.tolist()
        ):
            continue
        array = path.parent / "embeddings.npy"
        if sha256(array) != meta["sha256"]:
            raise ValueError(f"Corrupted reference cache: {array}")
        vectors = np.load(array, allow_pickle=False)
        validate_embeddings(vectors, len(frame))
        return vectors, str(array)
    raise FileNotFoundError("Original matching E5 cache not found")


def make_char_vectorizer():
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=50_000,
        sublinear_tf=True,
        lowercase=True,
        norm="l2",
        dtype=np.float32,
    )


def combine_features(embeddings, characters, char_weight):
    """Unit-normalize each block, weight characters, then normalize the concatenation."""
    if char_weight < 0 or embeddings.shape[0] != characters.shape[0]:
        raise ValueError("Invalid feature weight or mismatched rows")
    semantic = sparse.csr_matrix(normalize(embeddings, norm="l2"))
    chars = normalize(characters, norm="l2") * char_weight
    return normalize(sparse.hstack([semantic, chars], format="csr"), norm="l2")
