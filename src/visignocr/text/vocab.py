from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .normalization import normalize_text

_VI_VOWELS = "aăâeêioôơuưy"
_TONE_MARKS = ("", "\u0300", "\u0301", "\u0303", "\u0309", "\u0323")
_VOWEL_FORMS = set("aăâeêioôơuưy")


def _make_vietnamese_letters() -> set[str]:
    forms: set[str] = set()
    for vowel in _VI_VOWELS:
        for tone in _TONE_MARKS:
            forms.add(normalize_text(vowel + tone))
            forms.add(normalize_text(vowel.upper() + tone))
    forms.update("abcdefghijklmnopqrstuvwxyzđABCDEFGHIJKLMNOPQRSTUVWXYZĐ")
    return forms


VOCAB_VERSION = 2
DEFAULT_SYMBOLS = tuple(sorted(_make_vietnamese_letters() | set("0123456789 .,;:!?%()+-/–'\"") | set("≥≤><")))


class Vocabulary:
    def __init__(self, symbols: Iterable[str] = DEFAULT_SYMBOLS):
        cleaned = tuple(sorted({normalize_text(s) for s in symbols if s}))
        if any(len(s) != 1 for s in cleaned):
            raise ValueError("Vocabulary symbols must each be one NFC code point")
        self.symbols = ("<blank>",) + cleaned
        self.char_to_id = {s: i for i, s in enumerate(self.symbols) if i > 0}

    def __len__(self) -> int:
        return len(self.symbols)

    def encode(self, text: str) -> list[int]:
        text = normalize_text(text)
        unsupported = sorted(set(text) - self.char_to_id.keys())
        if unsupported:
            raise ValueError(f"Unsupported character(s): {unsupported!r}")
        return [self.char_to_id[c] for c in text]

    def decode(self, ids: Iterable[int]) -> str:
        chars = []
        for index in ids:
            if index == 0:
                continue
            if index < 0 or index >= len(self.symbols):
                raise ValueError(f"Invalid vocabulary ID: {index}")
            chars.append(self.symbols[index])
        return normalize_text("".join(chars))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"version": VOCAB_VERSION, "blank_id": 0,
                                          "symbols": list(self.symbols[1:])},
                                         ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("blank_id") != 0:
            raise ValueError("Vocabulary blank_id must be 0")
        return cls(payload["symbols"])
