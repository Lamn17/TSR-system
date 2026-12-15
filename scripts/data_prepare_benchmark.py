from __future__ import annotations

import argparse, ast, collections, hashlib, io, json, os, re, sys, unicodedata
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from visignocr.text.vocab import Vocabulary

VOCAB = ROOT / "data/supp_lines/vocab.json"


SPLITS = {"train": ("train_images", 1, 1200), "val": ("test_image", 1201, 1500), "test": ("unseen_test_images", 1501, 2000)}


def order_quad(q):
    q = np.asarray(q, np.float32); s = q.sum(1); d = np.diff(q, axis=1)[:, 0]
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]], np.float32)


def rectify(img, quad, pad=0.06):
    q = order_quad(quad)
    w = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))))
    h = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
    if w < 2 or h < 2: return None, w, h
    c = q.mean(0); q = c + (q - c) * (1 + pad)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), w, h


def group_lines(words):
    info = []
    for i, (q, t) in enumerate(words):
        ang = np.degrees(np.arctan2(q[1][1] - q[0][1], q[1][0] - q[0][0]))
        h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        if abs(ang) < 12 and h >= 6: info.append((q[:, 0].min(), q[:, 0].max(), q[:, 1].mean(), h, i))
    info.sort(); chains = []
    for x0, x1, cy, h, i in info:
        best = None
        for c in chains:
            lx0, lx1, lcy, lh, _ = c[-1]
            if abs(cy - lcy) < 0.4 * min(h, lh) and max(h, lh) / min(h, lh) < 1.5 and -0.2 * min(h, lh) <= x0 - lx1 <= 1.2 * min(h, lh):
                if best is None or x0 - lx1 < best[0]: best = (x0 - lx1, c)
        (best[1].append((x0, x1, cy, h, i)) if best else chains.append([(x0, x1, cy, h, i)]))
    return [[e[4] for e in c] for c in chains if len(c) >= 2]


def write_lines(src, out, split, folder, lo, hi):
    rows, st = [], collections.Counter(); (out / "crops_lines").mkdir(exist_ok=True)
    for n in range(lo, hi + 1):
        ip, gp = src / folder / f"im{n:04d}.jpg", src / "labels" / f"gt_{n}.txt"
        if not ip.exists() or not gp.exists(): continue
        img = cv2.imdecode(np.fromfile(str(ip), np.uint8), cv2.IMREAD_COLOR); words = []
        for line in gp.read_text(encoding="utf-8-sig").splitlines():
            p = line.strip().split(",", 8)
            if len(p) < 9: continue
            words.append((order_quad(np.array(list(map(float, p[:8]))).reshape(4, 2)), unicodedata.normalize("NFC", p[8].strip())))
        for k, ch in enumerate(group_lines(words)):
            texts = [words[i][1] for i in ch]
            if any(not t or t == "###" for t in texts): st["dropped_dontcare"] += 1; continue
            if len(" ".join(texts)) > 60: st["too_long"] += 1; continue
            q0, q1 = words[ch[0]][0], words[ch[-1]][0]
            crop, w, h = rectify(img, np.array([q0[0], q1[1], q1[2], q0[3]]), pad=0.04)
            if crop is None or h < 8: st["too_small"] += 1; continue
            cid = f"vtl{n:04d}_{k:03d}"; rel = f"crops_lines/{cid}.png"; cv2.imencode(".png", crop)[1].tofile(str(out / rel))
            rows.append({"crop_id": cid, "image_id": f"im{n:04d}", "crop_path": rel, "transcription_nfc": " ".join(texts),
                         "split": split, "source_type": "vintext_line", "n_words": len(ch), "crop_hw": [h, w]}); st["kept"] += 1
            st[f"words_{min(len(ch), 5)}"] += 1
    (out / f"{split}_lines.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return dict(st)


def prepare_vintext(a):
    src, out = Path(a.src), Path(a.out); (out / "crops").mkdir(parents=True, exist_ok=True)
    stats = {}
    if not a.lines_only:
        for split, (folder, lo, hi) in SPLITS.items():
            rows, st = [], collections.Counter()
            for n in range(lo, hi + 1):
                ip, gp = src / folder / f"im{n:04d}.jpg", src / "labels" / f"gt_{n}.txt"
                if not ip.exists() or not gp.exists(): st["missing_image_or_label"] += 1; continue
                img = cv2.imdecode(np.fromfile(str(ip), np.uint8), cv2.IMREAD_COLOR)
                for k, line in enumerate(gp.read_text(encoding="utf-8-sig").splitlines()):
                    p = line.strip().split(",", 8)
                    if len(p) < 9: st["malformed"] += 1; continue
                    text = unicodedata.normalize("NFC", p[8].strip())
                    if not text or text == "###": st["dont_care"] += 1; continue
                    crop, w, h = rectify(img, np.array(list(map(float, p[:8]))).reshape(4, 2))
                    if crop is None or h < 6: st["too_small"] += 1; continue
                    if h > 1.5 * w and len(text) >= 2: st["vertical"] += 1; continue
                    cid = f"vt{n:04d}_{k:03d}"; rel = f"crops/{cid}.png"
                    cv2.imencode(".png", crop)[1].tofile(str(out / rel))
                    rows.append({"crop_id": cid, "image_id": f"im{n:04d}", "crop_path": rel, "transcription_nfc": text,
                                 "split": split, "source_type": "vintext", "crop_hw": [h, w]}); st["kept"] += 1
            (out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            stats[split] = dict(st)
        (out / "stats.json").write_text(json.dumps(stats, indent=1)); print(json.dumps(stats))
    if a.lines or a.lines_only:
        ls = {sp: write_lines(src, out, sp, *v) for sp, v in SPLITS.items()}
        (out / "stats_lines.json").write_text(json.dumps(ls, indent=1)); print(json.dumps(ls))
        (out / "train_wl.jsonl").write_text((out / "train.jsonl").read_text(encoding="utf-8") + (out / "train_lines.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

def split_of(names):
    by_cat = collections.defaultdict(list)
    for n in names: by_cat[re.sub(r"[-_]?\d+$", "", Path(n).stem)].append(n)
    key = lambda n: (int(m.group()) if (m := re.search(r"\d+$", Path(n).stem)) else 0, n)
    out = {}
    for cat, ns in by_cat.items():
        for i, n in enumerate(sorted(ns, key=key)): out[n] = "test" if i % 10 == 0 else "val" if i % 10 == 5 else "train"
    return out


def quad(seg):
    pts = np.array(seg, dtype=np.float32).reshape(-1, 2)
    if len(pts) == 4: return pts
    r = cv2.minAreaRect(pts); return cv2.boxPoints(r).astype(np.float32)


def prepare_signboardtext(a):
    src, out = Path(a.src), Path(a.out); (out / "crops").mkdir(parents=True, exist_ok=True)
    words = json.load(open(src / "annotations.json", encoding="utf-8")); lines = json.load(open(src / "annotations_line.json", encoding="utf-8"))
    imgs = {im["id"]: im for im in words["images"] if im["id"].startswith("vietsignboard/")}
    sp = split_of(list(imgs)); rows = collections.defaultdict(list); skip = collections.Counter()
    anns = [(a_, "w") for a_ in words["annotations"]] + [(a_, "l") for a_ in lines["annotations"]]
    by_img = collections.defaultdict(list)
    for a_, kind in anns:
        if a_["image_id"] in imgs: by_img[a_["image_id"]].append((a_, kind))
    for iid in sorted(by_img):
        img = cv2.imread(str(src / "SignboardText/images" / iid))
        if img is None: skip["unreadable_image"] += 1; continue
        s = sp[iid]
        for a_, kind in by_img[iid]:
            t = unicodedata.normalize("NFC", (a_.get("transcription") or "").strip())
            if not t or t == "###": skip["dont_care"] += 1; continue
            if kind == "l" and s == "test": continue
            crop, w, h = rectify(img, quad(a_["segmentation"]))
            if crop is None or crop.size == 0 or w < 2 or h < 6: skip["too_small"] += 1; continue
            if kind == "w" and h > 1.5 * w and len(t) >= 2: skip["vertical"] += 1; continue
            cid = f"sb_{kind}{a_['id']:06d}"; cv2.imwrite(str(out / "crops" / f"{cid}.png"), crop)
            rows[s if kind == "w" else s + "_lines"].append({"crop_id": cid, "image_id": iid, "crop_path": f"crops/{cid}.png",
                "transcription_nfc": t, "split": s, "source_type": "signboard_" + ("word" if kind == "w" else "line"), "crop_hw": [h, w]})
    wr = lambda name, rs: open(out / name, "w", encoding="utf-8", newline="\n").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    wr("train_wl.jsonl", rows["train"] + rows["train_lines"]); wr("val_wl.jsonl", rows["val"] + rows["val_lines"]); wr("test.jsonl", rows["test"])
    n_img = collections.Counter(sp.values())
    print(json.dumps({"images": dict(n_img), **{k: len(v) for k, v in rows.items()}, "skipped": dict(skip)}, ensure_ascii=False))


TRAIN = ["1.SVT", "2.IIIT", "3.IC13", "4.IC15"]
BENCH = ["IIIT5k_3000", "SVT", "IC13_1015", "IC15_2077", "SVTP", "CUTE80"]


def read_lmdb(path):
    import lmdb
    env = lmdb.open(str(path), readonly=True, lock=False, readahead=False, meminit=False)
    with env.begin() as txn:
        n = int(txn.get(b"num-samples"))
        for i in range(1, n + 1):
            lab = txn.get(f"label-{i:09d}".encode()); img = txn.get(f"image-{i:09d}".encode())
            if lab is not None and img is not None: yield unicodedata.normalize("NFC", lab.decode("utf-8")), img
    env.close()


def lmdb_dirs(root):
    return sorted(p.parent for p in Path(root).rglob("data.mdb"))


def dump(dirs, tag, out, charset=None):
    rows, n_drop = [], 0
    for d in dirs:
        name = d.name
        for k, (t, img) in enumerate(read_lmdb(d)):
            if charset is not None and (not t or len(t) > 60 or not all(c in charset for c in t)): n_drop += 1; continue
            try: w, h = Image.open(io.BytesIO(img)).size
            except Exception: n_drop += 1; continue
            ext = "png" if img[:4] == b"\x89PNG" else "jpg"; cid = f"{tag}_{name}_{k:06d}".replace(".", "")
            (out / "crops" / f"{cid}.{ext}").write_bytes(img)
            rows.append({"crop_id": cid, "crop_path": f"crops/{cid}.{ext}", "transcription_nfc": t, "split": tag,
                         "source_type": name, "crop_hw": [h, w]})
    return rows, n_drop


def _lit(s):
    s = s.strip()
    try: return str(ast.literal_eval(s))
    except (SyntaxError, ValueError):
        s = s[1:] if s[:1] in "uU" else s
        return s[1:-1] if len(s) >= 2 and s[0] in "'\"" else s


def totaltext(root, split, out, charset=None, keep=lambda stem: True):
    rows, n_drop = [], 0
    for img_p in sorted((root / "Images" / split).iterdir(), key=lambda p: int(re.sub(r"\D", "", p.stem))):
        stem = img_p.stem
        if not keep(stem): continue
        gt = (root / split / f"poly_gt_{stem}.txt").read_text(encoding="utf-8", errors="replace")
        im = Image.open(img_p).convert("RGB"); W, H = im.size
        for k, ent in enumerate(re.split(r"(?=x: \[\[)", gt)):
            m = re.search(r"x: \[\[(.*?)\]\],\s*y: \[\[(.*?)\]\],\s*ornt: \[(.*?)\],\s*transcriptions: \[(.*)\]", ent, re.S)
            if not m: continue
            xs, ys = [int(float(v)) for v in m.group(1).split()], [int(float(v)) for v in m.group(2).split()]
            ornt = _lit(m.group(3)); text = unicodedata.normalize("NFC", _lit(m.group(4)))
            if ornt == "#" or text == "#" or not text.strip(): continue
            if charset is not None and (len(text) > 60 or not all(c in charset for c in text)): n_drop += 1; continue
            x0, y0, x1, y1 = max(min(xs), 0), max(min(ys), 0), min(max(xs), W), min(max(ys), H)
            if x1 - x0 < 2 or y1 - y0 < 2: n_drop += 1; continue
            cid = f"tt{split[:2].lower()}_{stem}_{k:03d}"; im.crop((x0, y0, x1, y1)).save(out / "crops" / f"{cid}.png")
            rows.append({"crop_id": cid, "crop_path": f"crops/{cid}.png", "transcription_nfc": text, "split": split.lower(),
                         "source_type": "totaltext", "crop_hw": [y1 - y0, x1 - x0]})
    return rows, n_drop


def write_manifest(rows, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_lmdb(rows, base, out):
    import lmdb
    out.mkdir(parents=True, exist_ok=True); env = lmdb.open(str(out), map_size=1 << 36)
    with env.begin(write=True) as txn:
        for n, r in enumerate(rows, 1):
            txn.put(f"image-{n:09d}".encode(), (base / r["crop_path"]).read_bytes()); txn.put(f"label-{n:09d}".encode(), r["transcription_nfc"].encode())
        txn.put(b"num-samples", str(len(rows)).encode())
    env.close()


def prepare_english(a):
    src, out = Path(a.src), Path(a.out); (out / "crops").mkdir(parents=True, exist_ok=True)
    charset = set(s for s in Vocabulary.load(VOCAB).symbols if len(s) == 1)
    stats = {}
    for split, sub in [("train", "training/label/real"), ("val", "validation")]:
        dirs = [d for t in TRAIN for d in lmdb_dirs(src / sub / t)]
        assert dirs, f"no LMDB under {src / sub}"
        rows, dropped = dump(dirs, split, out, charset)
        if a.totaltext:
            held = lambda st: int(re.sub(r"\D", "", st)) % 10 == 0
            tr, d2 = totaltext(Path(a.totaltext), "Train", out, charset, keep=(lambda st: not held(st)) if split == "train" else held)
            rows += tr; dropped += d2; stats[f"{split}_totaltext"] = len(tr)
        write_manifest(rows, out / f"{split}.jsonl")
        write_lmdb(rows, out, Path(str(out) + "_lmdb") / split / "en"); stats[split] = {"rows": len(rows), "dropped": dropped}
    for b in BENCH:
        dirs = lmdb_dirs(src / "evaluation/benchmark" / b); assert dirs, f"missing benchmark {b}"
        rows, _ = dump(dirs, "test", out); [r.update(crop_id=f"{b}_{i:05d}") for i, r in enumerate(rows)]
        write_manifest(rows, out / f"test_{b}.jsonl"); stats[b] = len(rows)
    if a.totaltext:
        rows, _ = totaltext(Path(a.totaltext), "Test", out); write_manifest(rows, out / "test_TotalText.jsonl"); stats["TotalText"] = len(rows)
    print(json.dumps(stats))


def prepare_english_real(a):
    R = Path(a.real_dir).absolute()
    sys.path.insert(0, a.parseq_root)
    from strhub.data.dataset import LmdbDataset
    cs = yaml.safe_load(open(Path(a.parseq_root) / "configs/charset/vietnamese.yaml"))["model"]["charset_train"]
    voc = set(Vocabulary.load(VOCAB).symbols)
    print("charset chars not in ViSignFormer vocab:", [c for c in cs if c not in voc])
    L = Path(a.lmdb_out).absolute(); (L / "train/real").mkdir(parents=True, exist_ok=True)
    SUB = ["COCOv2.0", "LSVT", "MLT19", "RCTW17", "ReCTS", "Uber"]
    for s in SUB:
        if not (L / "train/real" / s).exists(): os.symlink(R / "train/real" / s, L / "train/real" / s)
    if not (L / "val").exists(): os.symlink(R / "val", L / "val")
    O = Path(a.out).absolute(); (O / "crops").mkdir(parents=True, exist_ok=True)
    def export(split, roots):
        rows, raw = [], 0
        for name, root in roots:
            ds = LmdbDataset(str(root), cs, 60, remove_whitespace=False, normalize_unicode=False)
            with ds.env.begin() as t: raw += int(t.get(b"num-samples"))
            d = O / "crops" / name.replace("/", "_"); d.mkdir(parents=True, exist_ok=True)
            with ds.env.begin() as txn:
                for i, (lab, idx) in enumerate(zip(ds.labels, ds.filtered_index_list)):
                    buf = txn.get(f"image-{idx:09d}".encode()); ext = ".png" if buf[:4] == b"\x89PNG" else ".jpg"
                    p = d / f"{idx:09d}{ext}"
                    if not p.exists(): p.write_bytes(buf)
                    rows.append({"crop_id": f"{name}:{idx}", "crop_path": str(p.relative_to(O)), "transcription_nfc": lab, "split": split, "source_type": name})
            print(split, name, len(ds), flush=True)
        m = O / f"{split}.jsonl"; m.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(split, "raw", raw, "kept", len(rows), "sha", hashlib.sha256(m.read_bytes()).hexdigest()[:16])
    tr = [(f"{s}/{p.parent.name}", p.parent) for s in SUB for p in sorted((R / "train/real" / s).glob("*/data.mdb"))]
    export("train", tr)
    export("val", [(p.parent.name, p.parent) for p in sorted((R / "val").glob("*/data.mdb"))])


def write_filtered_lmdb(rows, base, out, charset):
    import lmdb
    out.mkdir(parents=True, exist_ok=True); env = lmdb.open(str(out), map_size=1 << 36); n = 0
    with env.begin(write=True) as txn:
        for r in rows:
            t = r["transcription_nfc"]
            if not t or not all(c in charset for c in t): continue
            n += 1; txn.put(f"image-{n:09d}".encode(), (base / r["crop_path"]).read_bytes()); txn.put(f"label-{n:09d}".encode(), t.encode())
        txn.put(b"num-samples", str(n).encode())
    env.close(); return n


def make_lmdb(a):
    out = Path(a.out)
    charset = "".join(s for s in Vocabulary.load(VOCAB).symbols if len(s) == 1)
    out.mkdir(parents=True, exist_ok=True); (out / "charset.txt").write_text(charset, encoding="utf-8")
    base = Path(a.data); load = lambda f: [json.loads(l) for l in (base / f).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps({"charset": len(charset), "train": write_filtered_lmdb(load(a.train_file), base, out / "train" / a.name, set(charset)),
                      "val": write_filtered_lmdb(load(a.val_file), base, out / "val" / a.name, set(charset))}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="dataset", required=True)
    p = sub.add_parser("vintext"); p.add_argument("--src", default=str(ROOT / "data/external/vintext_raw/vietnamese"))
    p.add_argument("--out", default=str(ROOT / "data/vintext")); p.add_argument("--lines", action="store_true"); p.add_argument("--lines-only", action="store_true")
    p = sub.add_parser("signboardtext"); p.add_argument("--src", required=True); p.add_argument("--out", default=str(ROOT / "data/signboard"))
    p = sub.add_parser("english"); p.add_argument("--src", required=True); p.add_argument("--out", default=str(ROOT / "data/en_small"))
    p.add_argument("--totaltext")
    p = sub.add_parser("english_real"); p.add_argument("--real-dir", required=True); p.add_argument("--out", default=str(ROOT / "data/en_real"))
    p.add_argument("--lmdb-out", default=str(ROOT / "data/en_real_lmdb")); p.add_argument("--parseq-root", default=str(ROOT.parent / "tools/parseq"))
    p = sub.add_parser("lmdb"); p.add_argument("--data", default=str(ROOT / "data/vintext")); p.add_argument("--out", default=str(ROOT / "data/vintext_lmdb"))
    p.add_argument("--name", default="vintext"); p.add_argument("--train-file", default="train_wl.jsonl"); p.add_argument("--val-file", default="val_wl.jsonl")
    a = ap.parse_args()
    {"vintext": prepare_vintext, "signboardtext": prepare_signboardtext, "english": prepare_english,
     "english_real": prepare_english_real, "lmdb": make_lmdb}[a.dataset](a)


if __name__ == "__main__":
    main()
