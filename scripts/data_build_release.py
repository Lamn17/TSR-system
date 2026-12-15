from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from data_anonymize import Anonymizer

SPLIT = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--zip", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    import zipfile
    z = zipfile.ZipFile(a.zip); out = Path(a.out)
    excl = set(json.loads((ROOT / "data/clean/excluded_sources.json").read_text(encoding="utf-8"))["uids"])
    fix = {}
    for c in json.loads((ROOT / "data/system/label_corrections.json").read_text(encoding="utf-8")):
        fix[(Path(c["file"]).stem, c["from_class"])] = c["to_class"]
    rows = [json.loads(l) for l in (ROOT / "data/clean/images.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for sp in ("train", "valid", "test"):
        (out / "images" / sp).mkdir(parents=True, exist_ok=True); (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    removed = 0
    for r in rows:
        if r["uid"] in excl:
            name = r["uid"].split("/")[-1]; sp = SPLIT[r["split"]]
            for p in (out / "images" / sp / f"{name}.jpg", out / "labels" / sp / f"{name}.txt"):
                if p.exists(): p.unlink(); removed += 1
    rows = [r for r in rows if r["uid"] not in excl]
    if a.limit: rows = rows[:a.limit]
    an = Anonymizer(device=a.device)
    log = open(out / "anon_log.jsonl", "a", encoding="utf-8"); done = skipped = 0; t0 = time.time()
    for r in rows:
        name = r["uid"].split("/")[-1]; sp = SPLIT[r["split"]]; ip = out / "images" / sp / f"{name}.jpg"
        if ip.exists(): skipped += 1; continue
        im = cv2.imdecode(np.frombuffer(z.read(r["member"]), np.uint8), cv2.IMREAD_COLOR); H, W = im.shape[:2]
        labs = [[fix.get((name, int(l[0])), int(l[0]))] + list(l[1:5]) for l in r["labels"]]
        signs = [((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H) for _, x, y, w, h in labs]
        rec, _ = an(im, signs)
        (out / "labels" / sp / f"{name}.txt").write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labs))
        tmp = ip.with_suffix(".tmp.jpg"); cv2.imwrite(str(tmp), im, [cv2.IMWRITE_JPEG_QUALITY, 95]); tmp.replace(ip)
        log.write(json.dumps({"image": name, "split": sp, "blurred": rec}) + "\n"); done += 1
        if done % 200 == 0:
            log.flush(); el = time.time() - t0
            print(f"{done + skipped}/{len(rows)} ({el / done:.2f} s/img, eta {(len(rows) - done - skipped) * el / done / 3600:.1f} h)", flush=True)
    names = (ROOT / "data/clean/data.yaml").read_text(encoding="utf-8").split("names:", 1)[1]
    (out / "data.yaml").write_text(f"path: .\ntrain: images/train\nval: images/valid\ntest: images/test\nnc: 107\nnames:{names}", encoding="utf-8")
    with open(out / "meta.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps({"name": r["uid"].split("/")[-1], "split": SPLIT[r["split"]], "capture_group": r["capture_group"], "size": [r["width"], r["height"]]}) + "\n")
    print(f"done {done}, skipped {skipped}, removed {removed}, total {len(rows)}")


if __name__ == "__main__":
    main()
