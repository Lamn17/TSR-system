from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from visignocr.data.weather import N_PHYS, PHYS_CLEAN, TYPES

H, WMAX = 48, 512
N_COND = len(TYPES) + N_PHYS
CLEAN_T = np.concatenate([np.zeros(len(TYPES), np.float32), PHYS_CLEAN])


def to_tensor(im):
    w = max(8, min(WMAX, int(round(im.width * H / max(im.height, 1) / 4)) * 4))
    im = im.convert("RGB").resize((w, H), Image.Resampling.BILINEAR)
    return np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0


def collate(batch):
    Wm = max(b[0].shape[2] for b in batch); B = len(batch)
    x = torch.zeros(B, 3, H, Wm); widths = torch.tensor([b[0].shape[2] for b in batch])
    for i, b in enumerate(batch): x[i, :, :, :b[0].shape[2]] = torch.from_numpy(b[0])
    L = max(len(b[1]) for b in batch); tgt = torch.zeros(B, L, dtype=torch.long)
    for i, b in enumerate(batch): tgt[i, :len(b[1])] = torch.tensor(b[1])
    return x, widths, tgt, torch.from_numpy(np.stack([b[2] for b in batch]))


def collate_images(ims):
    x, widths, _, _ = collate([(to_tensor(im), [1], CLEAN_T) for im in ims])
    return x, widths


def read_manifest(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        r["_path"] = str(Path(path).parent / r["crop_path"])
    return rows


class LineDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, vocab, train, aug=None):
        rows = read_manifest(manifest)
        self.rows = [r for r in rows if not train or all(c in vocab.c2i for c in r["transcription_nfc"])]
        self.vocab, self.train, self.aug = vocab, train, aug

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]; im = Image.open(r["_path"]).convert("RGB")
        if self.train and self.aug is not None:
            im = self.aug(im)
        return to_tensor(im), self.vocab.encode(r["transcription_nfc"]), CLEAN_T.copy()
