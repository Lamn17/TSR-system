from __future__ import annotations

import argparse, io, json, random, zipfile
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

MARGIN = 0.25


def expand(x0, y0, x1, y1, f, w, h):
    px, py = (x1 - x0) * f, (y1 - y0) * f
    return max(0, int(x0 - px)), max(0, int(y0 - py)), min(w, int(x1 + px + 0.999)), min(h, int(y1 + py + 0.999))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True); ap.add_argument("--out", default="data/system")
    ap.add_argument("--max-side", type=int, default=1280); ap.add_argument("--test-negatives", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    names = yaml.safe_load((root / "data/clean/data.yaml").read_text(encoding="utf-8"))["names"]
    supp = {int(i) for i, n in names.items() if str(n).startswith("supp")}
    images = [json.loads(l) for l in (root / "data/clean/images.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pool = {r["crop_id"]: r for r in map(json.loads, (root / "data/supp_pool/pool.jsonl").read_text(encoding="utf-8").splitlines()) if r}
    labels = {r["crop_id"]: r for r in map(json.loads, (root / "data/supp_pool/final_labels.jsonl").read_text(encoding="utf-8").splitlines()) if r}
    rng = random.Random(a.seed)
    out = Path(a.out); z = zipfile.ZipFile(a.source)
    split_name = {"train": "train", "valid": "val", "test": "test"}

    chosen = []
    for sp in ("train", "valid", "test"):
        rows = [r for r in images if r["split"] == sp]
        pos = [r for r in rows if any(l[0] in supp for l in r["labels"])]
        neg = [r for r in rows if not any(l[0] in supp for l in r["labels"])]
        n_neg = a.test_negatives if sp == "test" else len(pos)
        chosen += [(r, split_name[sp]) for r in pos + rng.sample(neg, min(n_neg, len(neg)))]
    stats, e2e = Counter(), []
    for d in ("det", "lines"):
        for sp in ("train", "val", "test"):
            (out / d / "images" / sp).mkdir(parents=True, exist_ok=True); (out / d / "labels" / sp).mkdir(parents=True, exist_ok=True)
    for n, (r, sp) in enumerate(chosen):
        with Image.open(io.BytesIO(z.read(r["member"]))) as im:
            image = im.convert("RGB")
        W, H = image.size
        s = min(1.0, a.max_side / max(W, H))
        small = image.resize((round(W * s), round(H * s)), Image.Resampling.LANCZOS) if s < 1 else image
        small.save(out / "det/images" / sp / f"{r['uid']}.jpg", quality=92)
        boxes = [l for l in r["labels"] if l[0] in supp]
        (out / "det/labels" / sp / f"{r['uid']}.txt").write_text(
            "".join(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for _, cx, cy, bw, bh in boxes))
        stats[f"det_{sp}_{'pos' if boxes else 'neg'}"] += 1
        plates = []
        for k, (cls, cx, cy, bw, bh) in enumerate(r["labels"]):
            if cls not in supp: continue
            x0, y0, x1, y1 = (cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H
            cid = f"{r['uid']}_{k:02d}"; lab = labels.get(cid)
            plate = {"crop_id": cid, "box": [x0 * s, y0 * s, x1 * s, y1 * s], "status": lab["status"] if lab else "unlabelled"}
            if lab and lab["status"] == "text" and cid in pool and lab.get("lines"):
                sx0, sy0, _, _ = pool[cid]["box_xyxy"]
                lines = []
                for line in sorted(lab["lines"], key=lambda l: (l.get("box") or [0, 0])[1]):
                    if line.get("quad"): q = line["quad"]
                    elif line.get("box"): bx0, by0, bx1, by1 = line["box"]; q = [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]]
                    else: continue
                    lines.append({"text": None if line.get("illegible") else line.get("text"), "illegible": bool(line.get("illegible")),
                                  "quad_orig": [[sx0 + x, sy0 + y] for x, y in q]})
                plate["lines"] = [{**l, "quad": [[x * s, y * s] for x, y in l["quad_orig"]]} for l in lines]
                cx0, cy0, cx1, cy1 = expand(x0, y0, x1, y1, MARGIN, W, H)
                crop = image.crop((cx0, cy0, cx1, cy1)); cw, ch = crop.size
                rows_txt = []
                for l in lines:
                    pts = [((x - cx0) / cw, (y - cy0) / ch) for x, y in l["quad_orig"]]
                    pts = [(min(max(px, 0.0), 1.0), min(max(py, 0.0), 1.0)) for px, py in pts]
                    rows_txt.append("0 " + " ".join(f"{px:.6f} {py:.6f}" for px, py in pts) + "\n")
                if rows_txt:
                    crop.save(out / "lines/images" / sp / f"{cid}.jpg", quality=95)
                    (out / "lines/labels" / sp / f"{cid}.txt").write_text("".join(rows_txt))
                    stats[f"lines_{sp}_plates"] += 1; stats[f"lines_{sp}_lines"] += len(rows_txt)
            plates.append(plate)
        if sp == "test":
            e2e.append({"uid": r["uid"], "image": f"det/images/test/{r['uid']}.jpg", "scale": s, "orig_size": [W, H],
                        "capture_group": r["capture_group"], "plates": plates})
        if n % 500 == 0: print(n, len(chosen), dict(stats), flush=True)
    for d, names_ in (("det", {0: "supp"}), ("lines", {0: "text_line"})):
        (out / d / "data.yaml").write_text(yaml.safe_dump({"path": ".", "train": "images/train", "val": "images/val",
                                                            "test": "images/test", "names": names_}), encoding="utf-8")
    (out / "e2e_test.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in e2e), encoding="utf-8")
    report = {"stats": dict(stats), "max_side": a.max_side, "margin": MARGIN, "seed": a.seed,
              "e2e_test_images": len(e2e), "e2e_text_plates": sum(1 for x in e2e for p in x["plates"] if p.get("lines"))}
    (out / "report.json").write_text(json.dumps(report, indent=1)); print(json.dumps(report))


if __name__ == "__main__":
    main()
