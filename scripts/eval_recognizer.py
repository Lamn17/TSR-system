from __future__ import annotations

import argparse, json, re, sys, unicodedata
from pathlib import Path

import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from visignocr.data.lines import collate_images
from visignocr.metrics.text import edit_distance

PUN = re.compile(r"[!?.:,*\"()·\[\]/]")
NFC = lambda s: unicodedata.normalize("NFC", s)


def clean(t):
    t = NFC(t).replace("'s", "").replace("'S", "").strip().strip("-")
    t = PUN.sub(" ", t).strip()
    return None if (not t or " " in t) else t


def read_rows(manifest):
    base = Path(manifest).parent
    rows = [json.loads(l) for l in Path(manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows: r["_path"] = base / r["crop_path"]
    return rows


def visignformer_predictor(run, device, bs):
    from visignocr.models.visignformer import ViSignFormer
    from visignocr.text.vocab import Vocabulary
    ck = torch.load(Path(run) / "best.pt", map_location="cpu")
    model = ViSignFormer(list(Vocabulary.load(ROOT / "data/supp_lines/vocab.json").symbols), **ck["cfg"]).to(device).eval()
    model.load_state_dict(ck["model"])

    @torch.no_grad()
    def predict(rows):
        out = []
        for i in range(0, len(rows), bs):
            x, w = collate_images([Image.open(r["_path"]).convert("RGB") for r in rows[i:i + bs]])
            out += [NFC(p) for p in model.greedy(x.to(device), w.to(device))]
        return out
    return predict


def strhub_predictor(ckpt, parseq_root, device, bs=256):
    sys.path.insert(0, parseq_root)
    from strhub.data.module import SceneTextDataModule
    from strhub.models.utils import load_from_checkpoint
    model = load_from_checkpoint(ckpt, weights_only=False).eval().to(device)
    tf = SceneTextDataModule.get_transform(model.hparams.img_size)

    @torch.inference_mode()
    def predict(rows):
        out = []
        for i in range(0, len(rows), bs):
            x = torch.stack([tf(Image.open(r["_path"]).convert("RGB")) for r in rows[i:i + bs]]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                p = model(x).float().softmax(-1)
            out += [NFC(s) for s in model.tokenizer.decode(p)[0]]
        return out
    return predict


def predictions(rows, file, predict):
    if predict is None:
        got = {r["crop_id"]: NFC(r["pred"]) for r in map(json.loads, file.read_text(encoding="utf-8").splitlines()) if r}
        return [got.get(r["crop_id"], "") for r in rows]
    preds = predict(rows)
    file.write_text("".join(json.dumps({"crop_id": r["crop_id"], "pred": p, "ref": r["transcription_nfc"]}, ensure_ascii=False) + "\n"
                            for r, p in zip(rows, preds)), encoding="utf-8")
    return preds


def word_scores(pairs):
    ok = sum(p.upper() == g.upper() for g, p in pairs); ed = sum(edit_distance(p.upper(), g.upper()) for g, p in pairs)
    return {"word_acc": ok / len(pairs), "cer": ed / sum(len(g) for g, _ in pairs)}


def eval_vintext(ev, run, split, predict):
    lo, hi = ev["ranges"][split]
    crops = {r["crop_id"]: r for r in read_rows(Path(ev["data"]) / f"{split}.jsonl")}
    care = []
    for n in range(lo, hi + 1):
        gp = Path(ev["labels"]) / f"gt_{n}.txt"
        if not gp.exists(): continue
        for k, line in enumerate(gp.read_text(encoding="utf-8-sig").splitlines()):
            p = line.strip().split(",", 8)
            if len(p) < 9 or p[8].strip() == "###": continue
            g = clean(p[8])
            if g is not None and len(g) >= 3: care.append((f"vt{n:04d}_{k:03d}", g))
    have = [crops[c] for c, _ in care if c in crops]
    preds = dict(zip((r["crop_id"] for r in have), predictions(have, run / f"preds_{split}.jsonl", predict)))
    res = {"run": run.name, "split": split, "care_words": len(care), "with_crop": len(have),
           "no_dict": word_scores([(g, clean(preds.get(c, "")) or "") for c, g in care])}
    return res, f"vintext_{split}.json"


def eval_signboardtext(ev, run, predict):
    rows = read_rows(ev["manifest"]); preds = predictions(rows, run / "preds_sb_test.jsonl", predict)
    care = [(clean(r["transcription_nfc"]), clean(p) or "") for r, p in zip(rows, preds)]
    care = [(g, p) for g, p in care if g is not None and len(g) >= 3]
    allw = sum(p.upper() == NFC(r["transcription_nfc"]).upper() for r, p in zip(rows, preds))
    res = {"run": run.name, "care_words": len(care), **word_scores(care), "all_words": len(rows), "all_word_acc": allw / len(rows)}
    return res, "sb_test.json"


def eval_english(ev, run, predict):
    norm = lambda s: re.sub(r"[^0-9a-z]", "", s.lower())
    res, tot = {}, [0, 0, 0, 0]
    for b in ev["benchmarks"]:
        rows = read_rows(Path(ev["manifest_dir"]) / f"test_{b}.jsonl"); preds = predictions(rows, run / f"preds_{b}.jsonl", predict)
        pairs = [(norm(p), norm(r["transcription_nfc"])) for r, p in zip(rows, preds)]; pairs = [(p, g) for p, g in pairs if g]
        ok = sum(p == g for p, g in pairs); ed = sum(edit_distance(p, g) for p, g in pairs); ln = sum(len(g) for _, g in pairs)
        res[b] = {"n": len(pairs), "word_acc": ok / len(pairs), "cer": ed / ln}
        tot = [tot[0] + len(pairs), tot[1] + ok, tot[2] + ed, tot[3] + ln]
    res["avg"] = {"n": tot[0], "word_acc": tot[1] / tot[0], "cer": tot[2] / tot[3]}
    return res, "en_test.json"


def eval_plate_lines(ev, run, predict):
    rows = read_rows(ev["manifest"]); preds = predictions(rows, run / "preds_supp_test.jsonl", predict)
    refs = [r["transcription_nfc"] for r in rows]
    e = sum(edit_distance(p, r) for p, r in zip(preds, refs)); n = sum(len(r) for r in refs)
    return {"n": len(rows), "line_exact": sum(p == r for p, r in zip(preds, refs)) / max(len(rows), 1), "cer": e / max(n, 1)}, "supp_test.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(p.stem for p in (ROOT / "configs/dataset").glob("*.yaml")))
    ap.add_argument("--run", required=True, help="run dir: ViSignFormer best.pt, and where predictions and scores are written")
    ap.add_argument("--strhub-ckpt", help="evaluate this PARSeq-code-base checkpoint instead of RUN/best.pt")
    ap.add_argument("--from-preds", action="store_true", help="score the prediction files already in RUN")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--parseq-root", default=str(ROOT.parent / "tools/parseq"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(); run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
    ev = yaml.safe_load((ROOT / f"configs/dataset/{a.dataset}.yaml").read_text(encoding="utf-8"))["evaluation"]
    if a.from_preds: predict = None
    elif a.strhub_ckpt: predict = strhub_predictor(a.strhub_ckpt, a.parseq_root, a.device)
    else: predict = visignformer_predictor(run, a.device, ev.get("batch_size", 64))
    metric = ev["metric"]
    if metric == "vintext": res, name = eval_vintext(ev, run, a.split, predict)
    elif metric == "signboardtext": res, name = eval_signboardtext(ev, run, predict)
    elif metric == "english": res, name = eval_english(ev, run, predict)
    else: res, name = eval_plate_lines(ev, run, predict)
    (run / name).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8"); print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
