from __future__ import annotations

import argparse, json, random, statistics, sys, unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from visignocr.metrics.text import edit_distance
from visignocr.pipeline.system import SignReader, iou
from visignocr.semantics import parse_supplement


def visignformer_recogniser(run_dir, device, bs=64, kv_cache=True):
    from visignocr.data.lines import collate, to_tensor, CLEAN_T
    from visignocr.models.visignformer import ViSignFormer
    from visignocr.text.vocab import Vocabulary
    ck = torch.load(Path(run_dir) / "best.pt", map_location="cpu")
    model = ViSignFormer(list(Vocabulary.load(ROOT / "data/supp_lines/vocab.json").symbols), **ck["cfg"]).to(device).eval()
    model.load_state_dict(ck["model"])
    def rec(crops):
        xs = [to_tensor(im.convert("RGB")) for im in crops]; out = [None] * len(xs); groups = {}
        for i, x in enumerate(xs): groups.setdefault(x.shape[2], []).append(i)
        with torch.no_grad():
            for idx in groups.values():
                for j in range(0, len(idx), bs):
                    ch = idx[j:j + bs]
                    x, w, _, _ = collate([(xs[i], [1], CLEAN_T) for i in ch])
                    for i, p in zip(ch, model.greedy(x.to(device), w.to(device), kv_cache=kv_cache)): out[i] = unicodedata.normalize("NFC", p)
        return out
    return rec


def strhub_recogniser(ckpt, device, parseq_root=None, bs=64):
    sys.path.insert(0, str(parseq_root or ROOT.parent / "tools/parseq"))
    from strhub.data.module import SceneTextDataModule
    from strhub.models.utils import load_from_checkpoint
    model = load_from_checkpoint(ckpt, weights_only=False).eval().to(device)
    tf = SceneTextDataModule.get_transform(model.hparams.img_size)
    def rec(crops):
        out = []
        with torch.inference_mode():
            for i in range(0, len(crops), bs):
                x = torch.stack([tf(im.convert("RGB")) for im in crops[i:i + bs]]).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                    p = model(x).float().softmax(-1)
                out += [unicodedata.normalize("NFC", s) for s in model.tokenizer.decode(p)[0]]
        return out
    return rec


def make_recogniser(kind, weights, device):
    if kind == "visignformer": return visignformer_recogniser(weights, device)
    return strhub_recogniser(weights, device)


def yolo_plate_detector(weights, conf, imgsz, device):
    from ultralytics import YOLO
    m = YOLO(weights)
    def det(img):
        r = m.predict(img[:, :, ::-1], imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        return [(*b.tolist(), float(c)) for b, c in zip(r.boxes.xyxy.cpu(), r.boxes.conf.cpu())]
    return det


def yolo_line_detector(weights, conf, imgsz, device):
    from ultralytics import YOLO
    m = YOLO(weights)
    def det(crop):
        r = m.predict(np.ascontiguousarray(crop[:, :, ::-1]), imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        if r.obb is None or len(r.obb) == 0: return []
        return [(q.numpy(), float(c)) for q, c in zip(r.obb.xyxyxyxy.cpu(), r.obb.conf.cpu())]
    return det


def cached_plate_detector(cache_file, conf, nms):
    import torchvision
    cache = json.loads(Path(cache_file).read_text())["dets"]; current = [None]
    def det(img):
        d = [b for b in cache[current[0]] if b[4] >= conf]
        if not d: return []
        bx = torch.tensor([b[:4] for b in d], dtype=torch.float32); sc = torch.tensor([b[4] for b in d])
        keep = torchvision.ops.nms(bx, sc, nms).tolist()
        return [tuple(d[k][:5]) for k in keep]
    det.current = current
    return det


def plate_gt_text(p):
    return "\n".join(l["text"] for l in p["lines"])


def meaning_key(meaning, note=True):
    return json.dumps({k: v for k, v in meaning.items() if note or k != "note"}, sort_keys=True, ensure_ascii=False)


def meaning_accuracy(rows, reference, mode="full"):
    ref = {r["crop_id"]: r["meaning"] for r in map(json.loads, Path(reference).read_text(encoding="utf-8").splitlines()) if r}
    rows = [r for r in rows if r["crop_id"] in ref]
    ok = sum(meaning_key(parse_supplement([t for t in r[mode].split("\n") if t.strip()])) == meaning_key(ref[r["crop_id"]]) for r in rows)
    return {"plates": len(rows), "meaning_acc": ok / max(len(rows), 1), "exact_acc": sum(r[mode] == r["ref"] for r in rows) / max(len(rows), 1)}


def summarize(dirs, reference, mode):
    groups = defaultdict(list)
    for d in map(Path, dirs):
        rows = [json.loads(l) for l in (d / "plates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        groups[d.name.rsplit("_s", 1)[0]].append(meaning_accuracy(rows, reference, mode))
    out = {g: {k: {"mean": 100 * statistics.mean(r[k] for r in rs), "std": 100 * statistics.stdev(r[k] for r in rs) if len(rs) > 1 else 0.0}
               for k in ("meaning_acc", "exact_acc")} | {"seeds": len(rs), "plates": rs[0]["plates"]} for g, rs in groups.items()}
    print(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default=str(ROOT / "data/system")); ap.add_argument("--out")
    ap.add_argument("--meaning-reference", default=str(ROOT / "data/system/meaning_test.jsonl"))
    ap.add_argument("--summarize", nargs="+", metavar="RUN", help="mean and std of meaning and exact accuracy over finished runs")
    ap.add_argument("--summarize-mode", default="full", choices=["full", "oracle_plate", "oracle_lines"])
    ap.add_argument("--plate-det", default=""); ap.add_argument("--det-cache", default=""); ap.add_argument("--nms", type=float, default=0.5)
    ap.add_argument("--line-det"); ap.add_argument("--rec-weights")
    ap.add_argument("--rec-kind", default="visignformer", choices=["visignformer", "strhub"])
    ap.add_argument("--plate-conf", type=float, default=0.25); ap.add_argument("--line-conf", type=float, default=0.25)
    ap.add_argument("--plate-imgsz", type=int, default=1280); ap.add_argument("--line-imgsz", type=int, default=384)
    ap.add_argument("--iou", type=float, default=0.5); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.summarize: return summarize(a.summarize, a.meaning_reference, a.summarize_mode)
    if not (a.out and a.line_det and a.rec_weights): ap.error("--out, --line-det and --rec-weights are required")
    if bool(a.plate_det) == bool(a.det_cache): ap.error("give exactly one of --plate-det and --det-cache")
    sysdir = Path(a.system)
    if a.det_cache: plate_det = cached_plate_detector(a.det_cache, a.plate_conf, a.nms)
    else: plate_det = yolo_plate_detector(a.plate_det, a.plate_conf, a.plate_imgsz, a.device)
    reader = SignReader(plate_det, yolo_line_detector(a.line_det, a.line_conf, a.line_imgsz, a.device), make_recogniser(a.rec_kind, a.rec_weights, a.device))
    items = [json.loads(l) for l in (sysdir / "e2e_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    per_plate = []
    det = {"tp": 0, "fp": 0, "fn": 0, "ignored": 0}
    excluded = 0
    for it in items:
        img = np.asarray(Image.open(sysdir / it["image"]).convert("RGB"))
        if a.det_cache: plate_det.current[0] = it["uid"]
        gts = it["plates"]
        scored = [p for p in gts if p.get("lines") and all(not l["illegible"] and l["text"] for l in p["lines"])]
        excluded += sum(1 for p in gts if p.get("lines")) - len(scored)
        preds = reader(img)
        used, matched = set(), {}
        for pi, pr in sorted(enumerate(preds), key=lambda x: -x[1].score):
            best, bj = 0.0, None
            for j, g in enumerate(gts):
                if j in used: continue
                v = iou(pr.box, g["box"])
                if v > best: best, bj = v, j
            if bj is not None and best >= a.iou:
                used.add(bj); matched[bj] = pr
                if gts[bj] in scored: det["tp"] += 1
                else: det["ignored"] += 1
            else:
                det["fp"] += 1
        for j, g in enumerate(gts):
            if g not in scored: continue
            ref = plate_gt_text(g)
            full = matched[j].text if j in matched else ""
            if j not in matched: det["fn"] += 1
            orc_p = reader.read_plate(img, g["box"]).text
            orc_l = reader.read_plate(img, g["box"], line_quads=[l["quad"] for l in g["lines"]]).text
            per_plate.append({"uid": it["uid"], "crop_id": g["crop_id"], "capture_group": it["capture_group"], "ref": ref,
                              "full": full, "oracle_plate": orc_p, "oracle_lines": orc_l, "detected": j in matched})
    def score(mode, rows):
        e = sum(edit_distance(r[mode], r["ref"]) for r in rows); n = sum(len(r["ref"]) for r in rows)
        return {"cer": e / max(n, 1), "plate_exact": sum(r[mode] == r["ref"] for r in rows) / max(len(rows), 1), "plates": len(rows)}
    groups = defaultdict(list)
    for i, r in enumerate(per_plate): groups[r["capture_group"]].append(i)
    G, rng = list(groups), random.Random(0)
    def boot(mode):
        vals = []
        for _ in range(2000):
            rows = [per_plate[i] for g in (rng.choice(G) for _ in G) for i in groups[g]]
            vals.append(score(mode, rows)["cer"])
        vals.sort(); return [vals[50], vals[1949]]
    res = {"settings": vars(a), "excluded_plates_with_illegible_lines": excluded,
           "detection": {**det, "recall": det["tp"] / max(det["tp"] + det["fn"], 1),
                         "precision": det["tp"] / max(det["tp"] + det["fp"], 1)},
           **{m: {**score(m, per_plate), "cer_ci95": boot(m)} for m in ("full", "oracle_plate", "oracle_lines")}}
    if Path(a.meaning_reference).exists():
        res["meaning"] = {m: meaning_accuracy(per_plate, a.meaning_reference, m) for m in ("full", "oracle_lines")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "plates.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in per_plate), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "settings"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
