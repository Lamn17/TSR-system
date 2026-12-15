from __future__ import annotations

import unicodedata


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def validate_nfc(text: str, *, field: str = "text") -> None:
    if normalize_text(text) != text:
        raise ValueError(f"{field} must be Unicode NFC")
