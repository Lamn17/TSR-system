from __future__ import annotations

import unicodedata

MARKS = {"̆": "breve", "̂": "circumflex", "̛": "horn"}
TONES = {"̀": "grave", "́": "acute", "̉": "hook", "̃": "tilde", "̣": "dot"}


def decompose(symbol: str) -> tuple[str, str, str]:
    if len(symbol) != 1:
        return symbol, "", ""
    if symbol in "đĐ":
        return ("d" if symbol == "đ" else "D"), "stroke", ""
    parts = unicodedata.normalize("NFD", symbol)
    base, mark, tone = parts[0], "", ""
    for ch in parts[1:]:
        if ch in MARKS: mark = MARKS[ch]
        elif ch in TONES: tone = TONES[ch]
        else: return symbol, "", ""
    return base, mark, tone
