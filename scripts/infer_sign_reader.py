from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from eval_system import make_recogniser, yolo_line_detector
from visignocr.pipeline.system import SignReader
from visignocr.semantics import associate_chain, parse_supplement, sentence


def multi_detector(weights, conf, imgsz, device):
    from ultralytics import YOLO
    m = YOLO(weights)
    def det(img):
        r = m.predict(img[:, :, ::-1], imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        names = r.names
        return [(names[int(c)], *b.tolist(), float(s)) for b, c, s in zip(r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu())]
    return det


def read_image(img, detector, reader):
    dets = detector(img)
    mains = [d for d in dets if not d[0].startswith("supp")]
    supps = [d for d in dets if d[0].startswith("supp")]
    links = associate_chain([d[1:5] for d in mains], [d[1:5] for d in supps])
    signs, used = [], set()
    for s, mi in zip(supps, links):
        plate = reader.read_plate(img, s[1:5], s[5])
        lines = [l["text"] for l in plate.lines]
        meaning = parse_supplement(lines)
        main = mains[mi] if mi is not None else None
        if mi is not None: used.add(mi)
        signs.append({"main": main[0] if main else None, "main_box": [round(v, 1) for v in main[1:5]] if main else None,
                      "supp_class": s[0], "supp_box": [round(v, 1) for v in s[1:5]], "supp_lines": lines,
                      "meaning": meaning, "sentence": sentence(main[0] if main else None, meaning)})
    for i, m in enumerate(mains):
        if i not in used:
            signs.append({"main": m[0], "main_box": [round(v, 1) for v in m[1:5]], "supp_class": None, "supp_box": None,
                          "supp_lines": [], "meaning": None, "sentence": sentence(m[0], None)})
    return signs


def draw(img, signs, path):
    im = Image.fromarray(img).convert("RGB"); d = ImageDraw.Draw(im)
    try: font = ImageFont.truetype(str(ROOT / "data/external/fonts/BeVietnamPro-Medium.ttf"), max(14, im.height // 45))
    except OSError: font = ImageFont.load_default()
    y = 5
    for k, s in enumerate(signs):
        if s["main_box"]: d.rectangle(s["main_box"], outline=(255, 60, 60), width=3)
        if s["supp_box"]: d.rectangle(s["supp_box"], outline=(60, 200, 255), width=3)
        if s["main_box"] and s["supp_box"]:
            d.line([((s["main_box"][0] + s["main_box"][2]) / 2, s["main_box"][3]), ((s["supp_box"][0] + s["supp_box"][2]) / 2, s["supp_box"][1])], fill=(255, 255, 0), width=2)
        d.text((8, y), f"{k + 1}. {s['sentence']}", fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0)); y += font.size + 6
    im.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True); ap.add_argument("--line-det", required=True)
    ap.add_argument("--rec-weights", required=True)
    ap.add_argument("--rec-kind", default="visignformer", choices=["visignformer", "strhub"])
    ap.add_argument("--images", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.3); ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--draw", action="store_true")
    a = ap.parse_args()
    detector = multi_detector(a.det, a.conf, a.imgsz, a.device)
    reader = SignReader(None, yolo_line_detector(a.line_det, 0.25, 384, a.device), make_recogniser(a.rec_kind, a.rec_weights, a.device))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with (out / "results.jsonl").open("w", encoding="utf-8") as f:
        for p in a.images:
            img = np.asarray(Image.open(p).convert("RGB"))
            signs = read_image(img, detector, reader)
            f.write(json.dumps({"image": str(p), "signs": signs}, ensure_ascii=False) + "\n")
            if a.draw: draw(img, signs, out / (Path(p).stem + "_read.jpg"))
            print(Path(p).name, "|", " || ".join(s["sentence"] for s in signs), flush=True)


if __name__ == "__main__":
    main()
