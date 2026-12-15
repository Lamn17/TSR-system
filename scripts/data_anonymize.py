from __future__ import annotations

import argparse, json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def sign_boxes(label_path: Path, W: int, H: int):
    out = []
    if label_path.exists():
        for t in label_path.read_text().split("\n"):
            p = t.split()
            if len(p) >= 5:
                x, y, w, h = map(float, p[1:5]); out.append(((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
    return out


def overlap_frac(b, s):
    iw = max(0.0, min(b[2], s[2]) - max(b[0], s[0])); ih = max(0.0, min(b[3], s[3]) - max(b[1], s[1]))
    return iw * ih / max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))


class Anonymizer:

    def __init__(self, face_thr=0.6, plate_thr=0.35, min_side=1280, device="cpu"):
        from ultralytics import YOLO
        self.lp = YOLO(str(ROOT / "tools/anon/lp_yolo11s.pt")); self.plate_thr, self.min_side, self.device = plate_thr, min_side, device
        self.fd = cv2.FaceDetectorYN.create(str(ROOT / "tools/anon/face_yunet.onnx"), "", (320, 320), face_thr, 0.3, 5000)

    def __call__(self, im, signs, preview=False):
        H, W = im.shape[:2]; s = max(1.0, self.min_side / max(H, W))
        big = cv2.resize(im, (int(W * s), int(H * s)), interpolation=cv2.INTER_CUBIC) if s > 1 else im
        dets = []
        self.fd.setInputSize((big.shape[1], big.shape[0])); _, faces = self.fd.detect(big)
        for f in (faces if faces is not None else []):
            x, y, w, h = f[:4] / s; dets.append(("face", float(f[-1]), (x, y, x + w, y + h)))
        for b in self.lp.predict(big, conf=self.plate_thr, verbose=False, device=self.device)[0].boxes:
            x0, y0, x1, y1 = (b.xyxy[0].cpu().numpy() / s).tolist(); dets.append(("plate", float(b.conf), (x0, y0, x1, y1)))
        rec, kept = [], 0
        for kind, conf, bx in dets:
            if any(overlap_frac(bx, sb) > 0.3 for sb in signs): kept += 1; continue
            x0, y0, x1, y1 = bx; mw, mh = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
            x0, y0, x1, y1 = int(max(0, x0 - mw)), int(max(0, y0 - mh)), int(min(W, x1 + mw + 1)), int(min(H, y1 + mh + 1))
            if x1 - x0 < 2 or y1 - y0 < 2: continue
            if preview: cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 255) if kind == "plate" else (255, 0, 0), 2)
            else:
                k = max(3, (max(x1 - x0, y1 - y0) // 2) | 1); im[y0:y1, x0:x1] = cv2.GaussianBlur(im[y0:y1, x0:x1], (k, k), 0)
            rec.append({"kind": kind, "conf": round(conf, 3), "box": [x0, y0, x1, y1]})
        return rec, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--log", default="anon_log.jsonl"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--face-thr", type=float, default=0.6); ap.add_argument("--plate-thr", type=float, default=0.35)
    ap.add_argument("--min-side", type=int, default=1280, help="upscale so the long side is at least this for detection")
    ap.add_argument("--preview", action="store_true"); ap.add_argument("--device", default="cpu"); a = ap.parse_args()
    an = Anonymizer(a.face_thr, a.plate_thr, a.min_side, a.device)
    imgs = sorted(p for p in Path(a.images).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if a.limit: imgs = imgs[:a.limit]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); log = open(a.log, "w", encoding="utf-8"); tot = {"face": 0, "plate": 0, "kept_sign": 0}
    for ip in imgs:
        im = cv2.imread(str(ip)); H, W = im.shape[:2]
        rec, kept = an(im, sign_boxes(Path(a.labels) / (ip.stem + ".txt"), W, H), a.preview)
        tot["kept_sign"] += kept
        for r in rec: tot[r["kind"]] += 1
        cv2.imwrite(str(out / ip.name), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        log.write(json.dumps({"image": ip.name, "blurred": rec}) + "\n")
    print(len(imgs), "images", tot)


if __name__ == "__main__":
    main()
