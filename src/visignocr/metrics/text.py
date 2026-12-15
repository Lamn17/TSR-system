from __future__ import annotations

from visignocr.text.normalization import normalize_text


def edit_distance(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def corpus_metrics(predictions: list[str], references: list[str]) -> dict[str, float | int]:
    if len(predictions) != len(references):
        raise ValueError("predictions and references length mismatch")
    pairs = [(normalize_text(p), normalize_text(r)) for p, r in zip(predictions, references)]
    edits = sum(edit_distance(p, r) for p, r in pairs)
    chars = sum(len(r) for _, r in pairs)
    total_words = sum(len(r.split()) for _, r in pairs)
    word_edits = sum(edit_distance(p.split(), r.split()) for p, r in pairs)
    return {"cer": edits / max(chars, 1), "wer": word_edits / max(total_words, 1),
            "exact_match": sum(p == r for p, r in pairs) / max(len(pairs), 1),
            "samples": len(pairs), "char_edits": edits}
