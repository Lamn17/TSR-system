from __future__ import annotations

import argparse, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(data, src, name):
    for l in (data / src / name).read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l); r["crop_path"] = f"../{src}/{r['crop_path']}"; yield r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data")); ap.add_argument("--out", default="supp_synth")
    ap.add_argument("--real", default="supp_lines"); ap.add_argument("--synth", nargs="+", default=["synth_v1", "synth_v2"])
    a = ap.parse_args(); data = Path(a.data); out = data / a.out; out.mkdir(parents=True, exist_ok=True)
    parts = {"train.jsonl": [(a.real, "train.jsonl")] + [(s, "train.jsonl") for s in a.synth],
             "val.jsonl": [(a.real, "val.jsonl")], "test.jsonl": [(a.real, "test.jsonl")]}
    for name, srcs in parts.items():
        rs = [r for s in srcs for r in rows(data, *s)]
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8"); print(name, len(rs))
    if (data / a.real / "vocab.json").exists(): shutil.copy(data / a.real / "vocab.json", out / "vocab.json")


if __name__ == "__main__":
    main()
