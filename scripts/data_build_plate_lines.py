#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from visignocr.data.cropper import rectify_quad

from visignocr.text.normalization import normalize_text
from visignocr.text.vocab import Vocabulary

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_clean_detection import Source

STATUSES = {"text", "no_text", "illegible", "bad_box"}


def is_axis_rect(quad) -> bool:
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = quad
    return y0 == y1 and y2 == y3 and x0 == x3 and x1 == x2


def has_diacritic(text: str) -> bool:
    nfd = unicodedata.normalize("NFD", text)
    return any(unicodedata.combining(c) for c in nfd) or "đ" in text.lower()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", required=True)
    p.add_argument("--pool", default="data/supp_pool/pool.jsonl")
    p.add_argument("--source", required=True, help="original dataset zip or folder")
    p.add_argument("--out", default="data/supp_lines")
    p.add_argument("--margin-y", type=float, default=0.15, help="vertical pad, fraction of line height")
    p.add_argument("--margin-x", type=float, default=0.05, help="horizontal pad, fraction of line height")
    p.add_argument("--height", type=int, default=48); p.add_argument("--max-width", type=int, default=320)
    p.add_argument("--skip-oov", action="store_true")
    a = p.parse_args()

    pool = {r["crop_id"]: r for r in map(json.loads, Path(a.pool).read_text(encoding="utf-8").splitlines()) if r}
    source = Source(a.source)
    labels = [json.loads(l) for l in Path(a.labels).read_text(encoding="utf-8").splitlines() if l.strip()]
    vocab = Vocabulary()
    out = Path(a.out); (out / "crops").mkdir(parents=True, exist_ok=True)

    stats, oov, rows = Counter(), Counter(), []
    for lab in labels:
        cid, status = lab.get("crop_id"), lab.get("status")
        if cid not in pool:
            raise SystemExit(f"Label for unknown crop_id {cid!r}")
        if status not in STATUSES:
            raise SystemExit(f"{cid}: invalid status {status!r}")
        stats[f"sign_{status}"] += 1
        if "edited" in lab:
            stats["signs_prelabel_" + ("edited" if lab["edited"] else "accepted_unchanged")] += 1
        if status != "text":
            continue
        src = pool[cid]
        lines = lab.get("lines", [])
        if len(lines) > 1 and any(l.get("box") is None for l in lines):
            raise SystemExit(f"{cid}: multi-line plate needs a box per line")
        sx0, sy0, sx1, sy1 = src["box_xyxy"]
        with Image.open(io.BytesIO(source.read(src["member"]))) as im:
            image = im.convert("RGB")
        ordered = sorted(lines, key=lambda l: l["box"][1] if l.get("box") else 0)
        for order, line in enumerate(ordered):
            if line.get("illegible"):
                stats["line_illegible"] += 1; continue
            text = normalize_text((line.get("text") or "").strip())
            if not text:
                stats["line_empty"] += 1; continue
            bad = sorted(set(text) - vocab.char_to_id.keys())
            if bad:
                oov.update(bad)
                if a.skip_oov:
                    stats["line_oov_skipped"] += 1; continue
                raise SystemExit(f"{cid} line {order}: characters outside vocabulary {bad!r} "
                                 "(extend vocab deliberately or pass --skip-oov)")
            matrix = None
            if line.get("quad") and not is_axis_rect(line["quad"]):
                quad = [[sx0 + x, sy0 + y] for x, y in line["quad"]]
                warped, matrix = rectify_quad(np.asarray(image)[:, :, ::-1], quad, a.margin_y)
                crop = Image.fromarray(np.ascontiguousarray(warped[:, :, ::-1]))

                quad_original = quad
            else:
                if line.get("box"):
                    bx0, by0, bx1, by1 = line["box"]
                    x0, y0, x1, y1 = sx0 + bx0, sy0 + by0, sx0 + bx1, sy0 + by1
                else:
                    x0, y0, x1, y1 = sx0, sy0, sx1, sy1
                lh = max(1, y1 - y0)
                px, py = round(lh * a.margin_x), round(lh * a.margin_y)
                x0, y0 = max(0, x0 - px), max(0, y0 - py)
                x1, y1 = min(image.width, x1 + px), min(image.height, y1 + py)
                crop = image.crop((x0, y0, x1, y1))
                quad_original = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            if crop.height > 1.5 * crop.width and len(text.replace(" ", "")) >= 3:
                crop = crop.transpose(Image.Transpose.ROTATE_90)
                stats["line_rotated_vertical"] += 1
            line_id = f"{cid}_l{order}"
            crop.save(out / "crops" / f"{line_id}.png")
            scaled_w = round(crop.width * a.height / crop.height)
            rows.append({
                "crop_id": line_id, "image_id": src["uid"], "sign_id": cid, "line_id": f"l{order}",
                "crop_path": f"crops/{line_id}.png", "transcription_nfc": text, "role": "supplementary",
                "capture_group": src["capture_group"], "split": src["split"], "source_type": "external_yolo",
                "condition_tags": [lab.get("legibility", "clear"), src["class_name"]],
                "crop_quad_original": quad_original,
                "rectification_matrix": matrix.tolist() if matrix is not None else None,
                "line_height_px": crop.height,
                "reading_order": order, "has_diacritic": has_diacritic(text),
                "width_overflow": scaled_w > a.max_width, "annotator": lab.get("annotator"),
                "prelabel_model": (lab.get("prelabel") or {}).get("model"), "prelabel_edited": lab.get("edited"),
            })
            stats["line_ok"] += 1

    by_split = {"train": [], "valid": [], "test": []}
    for r in rows:
        by_split[r["split"]].append(r)
    for name, part in by_split.items():
        fname = {"valid": "val"}.get(name, name)
        (out / f"{fname}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    vocab.save(out / "vocab.json")
    report = {
        "labels": len(labels), **dict(stats), "oov_chars": dict(oov),
        "splits": {k: {"lines": len(v), "groups": len({r["capture_group"] for r in v}),
                       "with_diacritic": sum(r["has_diacritic"] for r in v),
                       "width_overflow": sum(r["width_overflow"] for r in v)} for k, v in by_split.items()},
        "group_leak_check": "ok" if all(len({r["split"] for r in rows if r["capture_group"] == g}) == 1
                                        for g in {r["capture_group"] for r in rows}) else "LEAK",
        "note": "Split inherited from data_clean_detection.py groups; freeze only after manual review.",
    }
    (out / "import_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
