"""Text normalization applied by each pipeline. The raw guest text stays intact."""

import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str, *, lowercase: bool = False) -> str:
    """Normalize Unicode and whitespace. Negations and urgency words are kept."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text).replace("\u00a0", " ")
    normalized = _WHITESPACE.sub(" ", normalized).strip()
    if lowercase:
        normalized = normalized.casefold()
    return normalized
