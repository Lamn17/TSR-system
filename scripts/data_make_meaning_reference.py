from __future__ import annotations

import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from visignocr.semantics import associate_chain, parse_supplement, sentence

SUPP = {102, 103, 104, 105, 106}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "data/system/meaning_test.jsonl")); a = ap.parse_args()
    names = {}
    for l in (ROOT / "data/clean/data.yaml").read_text(encoding="utf-8").splitlines():
        if ":" in l and l.strip()[0].isdigit(): k, v = l.split(":", 1); names[int(k)] = v.strip()
    excl = set(Path(u).name for u in json.loads((ROOT / "data/clean/excluded_sources.json").read_text(encoding="utf-8"))["uids"])
    ov = json.loads((ROOT / "data/system/meaning_overrides.json").read_text(encoding="utf-8"))
    rows, review, n_img = [], [], 0
    for l in (ROOT / "data/system/e2e_test.jsonl").read_text(encoding="utf-8").splitlines():
        if not l.strip(): continue
        r = json.loads(l)
        if r["uid"] in excl: continue
        n_img += 1
        if not r.get("plates"): continue
        lab = ROOT / "data/system/det_all/labels/test" / (Path(r["image"]).stem + ".txt")
        W, H = (s * r["scale"] for s in r["orig_size"])
        mains = []
        for t in (lab.read_text().split("\n") if lab.exists() else []):
            if not t.strip(): continue
            c, x, y, w, h = t.split()[:5]; c = int(c); x, y, w, h = (float(v) for v in (x, y, w, h))
            if c not in SUPP: mains.append((names[c], ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)))
        boxes = [p["box"] for p in r["plates"]]
        att = associate_chain([b for _, b in mains], boxes)
        for p, ai in zip(r["plates"], att):
            if p.get("status") != "text": continue
            lines = ov["by_crop"].get(p["crop_id"], {}).get("lines") or [ln["text"] or "" for ln in p["lines"]]
            bad = [ln for ln in p["lines"] if ln.get("illegible") or "?" in (ln["text"] or "")]
            m = parse_supplement([t for t in lines if t and "?" not in t])
            main = mains[ai][0] if ai is not None else None
            if r["uid"] in ov["by_image"]: main = ov["by_image"][r["uid"]]["main"]
            rev = []
            if main is None: rev.append("no_main_attached" if mains else "no_main_in_image")
            if bad and p["crop_id"] not in ov["by_crop"]: rev.append("illegible_or_?_line")
            if m["note"]: rev.append("unparsed:" + m["note"])
            row = {"uid": r["uid"], "crop_id": p["crop_id"], "capture_group": r["capture_group"], "main": main, "lines": lines,
                   "meaning": m, "sentence": sentence(main, m), "review": rev}
            rows.append(row)
            if rev: review.append(row)
    out = Path(a.out); out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    (out.with_suffix(".review.json")).write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8")
    import collections
    c = collections.Counter(k.split(":")[0] for x in review for k in x["review"])
    print(f"images {n_img}, text plates {len(rows)}, need review {len(review)}: {dict(c)}")


if __name__ == "__main__":
    main()
