#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_clean_detection import Source

DEFAULT_CLASSES = ("supp_distance", "supp_expet", "supp_text", "supp_time", "supp_vehicle")
_SRC: Source | None = None
_CFG: dict = {}


def _init(source, cfg):
    global _SRC, _CFG
    _SRC, _CFG = Source(source), cfg


def _expand(x0, y0, x1, y1, fx, fy, min_pad, w, h):
    bw, bh = x1 - x0, y1 - y0
    px, py = max(bw * fx, min_pad), max(bh * fy, min_pad)
    return (max(0, int(np.floor(x0 - px))), max(0, int(np.floor(y0 - py))),
            min(w, int(np.ceil(x1 + px))), min(h, int(np.ceil(y1 + py))))


def _job(row):
    cfg, out = _CFG, Path(_CFG["out"])
    with Image.open(io.BytesIO(_SRC.read(row["member"]))) as im:
        image = im.convert("RGB")
    w, h = image.size
    results = []
    for k, (cls, cx, cy, bw, bh) in enumerate(row["labels"]):
        if cls not in cfg["wanted"]:
            continue
        x0, y0, x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
        box_w, box_h = round(x1 - x0), round(y1 - y0)
        if min(box_w, box_h) < cfg["min_size"]:
            results.append({"skipped": "too_small"}); continue
        crop_box = _expand(x0, y0, x1, y1, cfg["margin"], cfg["margin"], 0, w, h)
        ctx_box = _expand(x0, y0, x1, y1, 1.5, 1.5, 80, w, h)
        crop_id = f"{row['uid']}_{k:02d}"
        image.crop(crop_box).save(out / "crops" / f"{crop_id}.png")
        ctx = image.crop(ctx_box)
        s = min(1.0, cfg["context_max"] / max(ctx.size))
        if s < 1:
            ctx = ctx.resize((max(1, round(ctx.width * s)), max(1, round(ctx.height * s))), Image.Resampling.LANCZOS)
        ctx.save(out / "context" / f"{crop_id}.jpg", quality=85)
        results.append({
            "crop_id": crop_id, "crop_path": f"crops/{crop_id}.png", "context_path": f"context/{crop_id}.jpg",
            "class_name": cfg["names"][cls], "uid": row["uid"], "member": row["member"],
            "split": row["split"], "capture_group": row["capture_group"], "image_size": [w, h],
            "box_xyxy": list(crop_box), "box_wh_unpadded": [box_w, box_h],
            "context_rect": [round((x0 - ctx_box[0]) * s), round((y0 - ctx_box[1]) * s),
                             round((x1 - ctx_box[0]) * s), round((y1 - ctx_box[1]) * s)],
        })
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", default="data/clean/images.jsonl")
    p.add_argument("--data-yaml", default=None, help="defaults to data.yaml next to --images")
    p.add_argument("--source", required=True, help="original dataset zip or folder")
    p.add_argument("--out", default="data/supp_pool")
    p.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    p.add_argument("--margin", type=float, default=0.10)
    p.add_argument("--min-size", type=int, default=4)
    p.add_argument("--context-max", type=int, default=480)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args()

    images_path = Path(a.images)
    meta = yaml.safe_load(Path(a.data_yaml or images_path.parent / "data.yaml").read_text(encoding="utf-8"))
    names = {int(k): v for k, v in meta["names"].items()} if isinstance(meta["names"], dict) else dict(enumerate(meta["names"]))
    wanted = {i for i, n in names.items() if n in set(a.classes)}
    if len(wanted) != len(set(a.classes)):
        raise SystemExit(f"Unknown classes: {sorted(set(a.classes) - set(names.values()))}")
    rows = [r for r in map(json.loads, images_path.read_text(encoding="utf-8").splitlines())
            if any(b[0] in wanted for b in r["labels"])]
    out = Path(a.out)
    for d in ("crops", "context"):
        (out / d).mkdir(parents=True, exist_ok=True)
    cfg = {"out": str(out), "wanted": wanted, "names": names, "margin": a.margin,
           "min_size": a.min_size, "context_max": a.context_max}

    pool, skipped = [], Counter()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.source, cfg)) as ex:
        for n, results in enumerate(ex.map(_job, rows, chunksize=8)):
            for r in results:
                if "skipped" in r:
                    skipped[r["skipped"]] += 1
                else:
                    pool.append(r)
            if n % 1000 == 0:
                print(f"  {n}/{len(rows)} images", flush=True)
    pool.sort(key=lambda r: r["crop_id"])
    (out / "pool.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pool), encoding="utf-8")

    hts = np.array([r["box_wh_unpadded"][1] for r in pool] or [0])
    bins = [0, 16, 24, 32, 48, 64, 96, 10**9]
    summary = {
        "images": a.images, "source": a.source, "classes": sorted(a.classes), "margin": a.margin,
        "crops": len(pool), "source_images": len({r["uid"] for r in pool}), "skipped": dict(skipped),
        "by_class": dict(Counter(r["class_name"] for r in pool)),
        "by_split": dict(Counter(r["split"] for r in pool)),
        "by_class_and_height>=32": dict(Counter(f"{r['class_name']}" for r in pool if r["box_wh_unpadded"][1] >= 32)),
        "image_sizes": dict(Counter("x".join(map(str, r["image_size"])) for r in pool)),
        "box_height_px": {"p10": float(np.percentile(hts, 10)), "median": float(np.median(hts)),
                          "p90": float(np.percentile(hts, 90)), "max": float(hts.max())},
        "box_height_histogram": {f"{lo}-{hi if hi < 10**9 else 'inf'}": int(((hts >= lo) & (hts < hi)).sum())
                                 for lo, hi in zip(bins, bins[1:])},
        "note": "Box height is the whole plate (all lines) before padding; per-line text is smaller.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
