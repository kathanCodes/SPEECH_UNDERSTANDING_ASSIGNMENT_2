"""Dictionary-based English to Santhali technical-term translation (pipeline cell 7).

The bundled corpus (``data/corpus_santhali.json``) is the 226-entry dictionary the
pipeline exported. Entries are romanised and were compiled for the assignment;
they have not been validated by Santali speakers (see docs/REPORT.md §8).
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

_STRIP = ".,!?;:()[]\"'"


def load_corpus(path: str | Path | None = None) -> dict[str, str]:
    if path is None:
        text = resources.files("speech_pipeline").joinpath("data/corpus_santhali.json").read_text("utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    corpus = json.loads(text)
    if not isinstance(corpus, dict):
        raise ValueError("corpus must be a JSON object mapping English to Santhali")
    return {str(k): str(v) for k, v in corpus.items()}


def translate_to_santhali(text: str, corpus: dict[str, str]) -> tuple[str, list[str]]:
    """Word-by-word lookup. Returns ``(translation, out_of_vocabulary_tokens)``.

    Tokens are lower-cased and stripped of surrounding punctuation; OOV tokens are
    passed through unchanged (as in the pipeline).
    """
    translated, oov = [], []
    for word in text.lower().split():
        token = word.strip(_STRIP)
        if token in corpus:
            translated.append(corpus[token])
        else:
            translated.append(token)
            oov.append(token)
    return " ".join(translated), oov


def coverage(text: str, corpus: dict[str, str]) -> float:
    """Share of word tokens (not types) found in the corpus."""
    tokens = [w.strip(_STRIP) for w in text.lower().split()]
    if not tokens:
        return 0.0
    return sum(t in corpus for t in tokens) / len(tokens)
