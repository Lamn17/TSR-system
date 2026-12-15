#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

SPLITS = ("train", "valid", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class Source:

    def __init__(self, path: str):
        self.path = path
        self.zip = zipfile.ZipFile(path) if zipfile.is_zipfile(path) else None

    def members(self):
        if self.zip:
            for i in self.zip.infolist():
                if not i.is_dir():
                    yield i.filename, i.file_size, i.CRC
        else:
            root = Path(self.path)
            for p in root.rglob("*"):
                if p.is_file():
                    yield p.relative_to(root).as_posix(), p.stat().st_size, None

    def read(self, rel: str) -> bytes:
        return self.zip.read(rel) if self.zip else (Path(self.path) / rel).read_bytes()


_SRC: Source | None = None


def _init_worker(path):
    global _SRC
    _SRC = Source(path)


def dhash64_bytes(data: bytes) -> tuple[int, int, int]:
    with Image.open(io.BytesIO(data)) as im:
        w, h = im.size
        im.draft("L", (max(9, w // 8), max(8, h // 8)))
        small = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2), w, h


def _hash_job(rel):
    data = _SRC.read(rel)
    import zlib
    return rel, zlib.crc32(data), len(data), *dhash64_bytes(data)


def parse_label(text: str):
    boxes, dropped = [], 0
    for row in text.splitlines():
        parts = row.split()
        if not parts:
            continue
        try:
            c, x, y, w, h = int(parts[0]), *map(float, parts[1:5])
        except (ValueError, IndexError):
            dropped += 1; continue
        if len(parts) != 5 or w <= 0 or h <= 0 or not (0 <= x <= 1 and 0 <= y <= 1):
            dropped += 1; continue
        x0, y0, x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2), min(1.0, x + w / 2), min(1.0, y + h / 2)
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            dropped += 1; continue
        boxes.append([c, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
    return boxes, dropped


def iou(a, b):
    ax0, ay0, ax1, ay1 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx0, by0, bx1, by1 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a[3] * a[4] + b[3] * b[4] - inter + 1e-12)


def merge_versions(versions: list[list], thr: float):
    versions = sorted(versions, key=len, reverse=True)
    merged = [list(b) for b in versions[0]]
    added = 0
    for other in versions[1:]:
        for b in other:
            if not any(m[0] == b[0] and iou(m, b) >= thr for m in merged):
                merged.append(list(b)); added += 1
    distinct = len({json.dumps(sorted(map(tuple, v))) for v in versions})
    return merged, added, distinct > 1


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def popcount64(x: np.ndarray) -> np.ndarray:
    return np.bitwise_count(x)


def stratified_group_split(rows, ratios, seed):
    rng = np.random.default_rng(seed)
    g_boxes, g_imgs = defaultdict(Counter), Counter()
    for r in rows:
        g_imgs[r["capture_group"]] += 1
        g_boxes[r["capture_group"]].update(b[0] for b in r["labels"])
    total_c = Counter()
    for c in g_boxes.values():
        total_c.update(c)
    total_imgs = sum(g_imgs.values())
    groups = list(g_imgs)
    rng.shuffle(groups)
    rarity = {g: min((total_c[c] for c in g_boxes[g]), default=10**9) for g in groups}
    groups.sort(key=lambda g: (rarity[g], -g_imgs[g]))
    ratio = dict(zip(SPLITS, ratios))
    have_c = {s: Counter() for s in SPLITS}
    have_i = dict.fromkeys(SPLITS, 0)
    out = {}
    groups_per_class = Counter(c for g in groups for c in g_boxes[g])
    single = {c for c, n in groups_per_class.items() if n == 1}
    for g in groups:
        if single & set(g_boxes[g]):
            out[g] = "train"; have_i["train"] += g_imgs[g]; have_c["train"].update(g_boxes[g])
    for g in groups:
        if g in out:
            continue
        nb = sum(g_boxes[g].values())
        def score(s):
            img_def = (ratio[s] * total_imgs - have_i[s]) / max(ratio[s] * total_imgs, 1)
            if not nb:
                return img_def
            cls_def = sum(n * (ratio[s] * total_c[c] - have_c[s][c]) / max(ratio[s] * total_c[c], 1)
                          for c, n in g_boxes[g].items()) / nb
            return cls_def + img_def
        s = max(SPLITS, key=score) if ratio else SPLITS[0]
        out[g] = s; have_i[s] += g_imgs[g]; have_c[s].update(g_boxes[g])
    for c in sorted(total_c):
        if not have_c["train"][c]:
            g = max((g for g in groups if c in g_boxes[g]), key=lambda g: g_boxes[g][c])
            have_c[out[g]].subtract(g_boxes[g]); have_i[out[g]] -= g_imgs[g]
            out[g] = "train"; have_c["train"].update(g_boxes[g]); have_i["train"] += g_imgs[g]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="YOLO dataset zip or folder (train/valid/test)")
    p.add_argument("--out", default="data/clean")
    p.add_argument("--merge-iou", type=float, default=0.3)
    p.add_argument("--hash-thr", type=int, default=2)
    p.add_argument("--stem-window", type=int, default=10)
    p.add_argument("--adjacent-hash-thr", type=int, default=20)
    p.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--extra-links", default=None, help="TSV of uid pairs that must share a group")
    p.add_argument("--from-index", default=None, help="existing images.jsonl: redo grouping/split only")
    p.add_argument("--export-yolo", default=None, help="optional output folder for a clean YOLO copy")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src = Source(a.source)
    meta = yaml.safe_load(src.read("data.yaml"))
    names = meta["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if a.from_index:
        uniques = [json.loads(l) for l in Path(a.from_index).read_text(encoding="utf-8").splitlines() if l.strip()]
        prev = json.loads((Path(a.from_index).parent / "report.json").read_text(encoding="utf-8"))
        stage = {k: prev[k] for k in ("source_counts", "unpaired_images", "unpaired_labels", "unique_images",
                                      "duplicate_copies_removed", "duplicate_sets_by_source_splits", "labels",
                                      "boxes_total", "resolutions")}
        print(f"reloaded {len(uniques)} unique images from {a.from_index}", flush=True)
    else:
        uniques, stage = index_and_merge(src, a)
    group_and_split(uniques, a, names, stage, out, src)


def index_and_merge(src, a):
    images, labels, root_files = {}, {}, {}
    for rel, size, crc in src.members():
        parts = rel.split("/")
        if len(parts) == 1:
            root_files[rel] = size; continue
        if len(parts) != 3 or parts[0] not in SPLITS:
            continue
        split, kind, name = parts
        stem, ext = os.path.splitext(name)
        if kind == "images" and ext.lower() in IMAGE_SUFFIXES:
            images[(split, stem)] = rel
        elif kind == "labels" and ext == ".txt":
            labels[(split, stem)] = rel
    unpaired_images = sorted(set(images) - set(labels))
    unpaired_labels = sorted(set(labels) - set(images))
    print(f"indexed {len(images)} images, {len(labels)} labels", flush=True)

    keys = sorted(images)
    info = {}
    with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(a.source,)) as ex:
        for n, (rel, crc, nbytes, dh, w, h) in enumerate(ex.map(_hash_job, [images[k] for k in keys], chunksize=64)):
            info[rel] = (crc, nbytes, dh, w, h)
            if n % 5000 == 0:
                print(f"  hashed {n}/{len(keys)}", flush=True)

    by_content = defaultdict(list)
    for k in keys:
        crc, nbytes, *_ = info[images[k]]
        by_content[(crc, nbytes)].append(k)

    uniques, label_stats = [], Counter()
    split_pairs = Counter()
    for (crc, nbytes), copies in by_content.items():
        copies.sort(key=lambda k: (SPLITS.index(k[0]), k[1]))
        versions = []
        for k in copies:
            if k in labels:
                boxes, dropped = parse_label(src.read(labels[k]).decode("utf-8", "replace"))
                label_stats["invalid_boxes_dropped"] += dropped
                versions.append(boxes)
        merged, added, conflict = merge_versions(versions, a.merge_iou) if versions else ([], 0, False)
        label_stats["boxes_added_by_merge"] += added
        label_stats["images_with_label_conflict"] += conflict
        if len(copies) > 1:
            split_pairs["+".join(sorted({k[0] for k in copies}))] += 1
        _, _, dh, w, h = info[images[copies[0]]]
        uniques.append({"copies": [f"{s}/{st}" for s, st in copies], "member": images[copies[0]],
                        "crc32": f"{crc:08x}", "bytes": nbytes, "width": w, "height": h,
                        "dhash": f"{dh:016x}", "labels": merged, "label_conflict": conflict})
    uniques.sort(key=lambda r: r["member"])
    stems = Counter(Path(r["member"]).stem for r in uniques)
    for r in uniques:
        stem = Path(r["member"]).stem
        r["uid"] = stem if stems[stem] == 1 else f"{stem}_{r['crc32']}"
    print(f"unique images: {len(uniques)}", flush=True)
    stage = {
        "source_counts": {s: {"images": sum(k[0] == s for k in images), "labels": sum(k[0] == s for k in labels)} for s in SPLITS},
        "unpaired_images": len(unpaired_images), "unpaired_labels": len(unpaired_labels),
        "unique_images": len(uniques), "duplicate_copies_removed": len(images) - len(uniques),
        "duplicate_sets_by_source_splits": dict(split_pairs),
        "labels": dict(label_stats), "boxes_total": sum(len(r["labels"]) for r in uniques),
        "resolutions": dict(Counter(f"{r['width']}x{r['height']}" for r in uniques).most_common()),
    }
    return uniques, stage


def group_and_split(uniques, a, names, stage, out, src):
    n = len(uniques)
    hashes = np.array([int(r["dhash"], 16) for r in uniques], dtype=np.uint64)
    uf = UnionFind(n)
    near_pairs = 0
    for i in range(n - 1):
        d = popcount64(hashes[i + 1:] ^ hashes[i])
        for j in np.nonzero(d <= a.hash_thr)[0]:
            uf.union(i, i + 1 + int(j)); near_pairs += 1
    temporal_links = 0
    if a.stem_window > 0:
        by_res = defaultdict(list)
        for i, r in enumerate(uniques):
            m = re.match(r"^(.*?)(\d+)$", Path(r["member"]).stem)
            if m:
                by_res[(m.group(1), r["width"], r["height"])].append((int(m.group(2)), i))
        for items in by_res.values():
            items.sort()
            for (sa, ia), (sb, ib) in zip(items, items[1:]):
                if sb - sa <= a.stem_window and int(popcount64(hashes[ia] ^ hashes[ib])) <= a.adjacent_hash_thr:
                    uf.union(ia, ib); temporal_links += 1
    extra_links = 0
    if a.extra_links:
        index = {r["uid"]: i for i, r in enumerate(uniques)}
        for line in Path(a.extra_links).read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) == 2 and parts[0] in index and parts[1] in index:
                uf.union(index[parts[0]], index[parts[1]]); extra_links += 1
    roots = {}
    for i, r in enumerate(uniques):
        r["capture_group"] = roots.setdefault(uf.find(i), f"g{len(roots):05d}")
    group_sizes = Counter(r["capture_group"] for r in uniques)

    assignment = stratified_group_split(uniques, a.ratios, a.seed)
    for r in uniques:
        r["split"] = assignment[r["capture_group"]]

    with (out / "images.jsonl").open("w", encoding="utf-8") as f:
        for r in uniques:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    class_groups = defaultdict(set)
    for r in uniques:
        for box in r["labels"]:
            class_groups[box[0]].add(r["capture_group"])
    cls_split = {s: Counter() for s in SPLITS}
    for r in uniques:
        for b in r["labels"]:
            cls_split[r["split"]][b[0]] += 1
    size_hist = Counter(group_sizes.values())
    report = {
        "source": a.source, "params": {k: v for k, v in vars(a).items() if k not in {"source", "out"}},
        **stage,
        "grouping": {"near_duplicate_pairs": near_pairs, "temporal_links": temporal_links, "extra_links": extra_links, "groups": len(group_sizes),
                     "singletons": size_hist.get(1, 0), "largest_groups": group_sizes.most_common(10),
                     "size_histogram": {str(k): v for k, v in sorted(size_hist.items())}},
        "new_split": {s: {"images": sum(r["split"] == s for r in uniques),
                          "groups": sum(v == s for v in assignment.values()),
                          "boxes": sum(cls_split[s].values())} for s in SPLITS},
        "classes_missing_per_split": {s: [names[c] for c in names if cls_split[s][c] == 0] for s in SPLITS},
        "classes_in_single_group_forced_train": sorted(names[c] for c, gs in class_groups.items() if len(gs) == 1),
        "supp_boxes_per_split": {names[c]: {s: cls_split[s][c] for s in SPLITS} for c in names if names[c].startswith("supp_")},
        "note": "Groups are heuristic (dHash + frame adjacency); spot-check before freezing the split.",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "data.yaml").write_text(yaml.safe_dump({"nc": len(names), "names": names}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "classes_missing_per_split"}, indent=2, ensure_ascii=False))

    if a.export_yolo:
        dest = Path(a.export_yolo)
        for r in uniques:
            ext = Path(r["member"]).suffix
            (dest / r["split"] / "images").mkdir(parents=True, exist_ok=True)
            (dest / r["split"] / "labels").mkdir(parents=True, exist_ok=True)
            (dest / r["split"] / "images" / f"{r['uid']}{ext}").write_bytes(src.read(r["member"]))
            (dest / r["split"] / "labels" / f"{r['uid']}.txt").write_text(
                "".join(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n" for b in r["labels"]), encoding="utf-8")
        (dest / "data.yaml").write_text(yaml.safe_dump({"path": ".", "train": "train/images", "val": "valid/images",
                                                        "test": "test/images", "nc": len(names), "names": names},
                                                       allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"exported clean YOLO copy to {dest}")


if __name__ == "__main__":
    main()
