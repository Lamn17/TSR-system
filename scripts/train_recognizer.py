from __future__ import annotations

import argparse, difflib, json, math, random, sys, time, unicodedata
from pathlib import Path

import numpy as np, torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from visignocr.data.lines import LineDataset, collate, collate_images, read_manifest
from visignocr.data.weather import TYPES
from visignocr.metrics.text import corpus_metrics
from visignocr.models.visignformer import ViSignFormer
from visignocr.text.vocab import Vocabulary

AMP_DTYPE = torch.bfloat16


def base(c): return "".join(x for x in unicodedata.normalize("NFD", c.replace("đ", "d").replace("Đ", "D")) if not unicodedata.combining(x))


def der(preds, refs):
    tot = err = 0
    for p, r in zip(preds, refs):
        sm = difflib.SequenceMatcher(None, [base(c).lower() for c in p], [base(c).lower() for c in r], autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for a, b in zip(p[i1:i2], r[j1:j2]):
                    if base(b) != b: tot += 1; err += a.lower() != b.lower()
    return err / max(tot, 1)


@torch.no_grad()
def evaluate(model, rows, dev, ctc=False):
    model.eval(); preds = []
    for i in range(0, len(rows), 64):
        x, widths = collate_images([Image.open(r["_path"]).convert("RGB") for r in rows[i:i + 64]])
        x, widths = x.to(dev), widths.to(dev)
        preds += model.greedy_ctc(x, widths) if ctc else model.greedy(x, widths)
    model.train()
    return [unicodedata.normalize("NFC", p) for p in preds]


def slice_report(test, refs, preds):
    out = {"real_slices": {}, "by_height": {}}
    for r in test:
        g = np.asarray(Image.open(r["_path"]).convert("L"), np.float32)
        lap = np.abs(g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]).mean() if min(g.shape) > 2 else 0
        r["_cond"] = {"dark": g.mean() < 80, "low_contrast": g.std() < 35, "blurry": lap < 6}
    hts = [Image.open(r["_path"]).size[1] for r in test]
    for lo, hi in ((0, 16), (16, 24), (24, 32), (32, 10**6)):
        ii = [i for i, h in enumerate(hts) if lo <= h < hi]
        if ii: out["by_height"][f"{lo}-{hi if hi < 10**6 else 'inf'}"] = {"n": len(ii), "cer": corpus_metrics([preds[i] for i in ii], [refs[i] for i in ii])["cer"]}
    for k in ("dark", "low_contrast", "blurry"):
        ii = [i for i, r in enumerate(test) if r["_cond"][k]]
        if ii: out["real_slices"][k] = {"n": len(ii), "cer": corpus_metrics([preds[i] for i in ii], [refs[i] for i in ii])["cer"]}
    return out


def parse_args():
    pre = argparse.ArgumentParser(add_help=False); pre.add_argument("--config", nargs="*", default=[])
    known, _ = pre.parse_known_args()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*", default=[])
    ap.add_argument("--out", required=True); ap.add_argument("--init"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-manifest"); ap.add_argument("--val-manifest"); ap.add_argument("--test-manifest")
    ap.add_argument("--vocab", default=str(ROOT / "data/supp_lines/vocab.json"))
    ap.add_argument("--epochs", type=int, default=45); ap.add_argument("--val-epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--zone-mode", default="adaptive", choices=["fixed", "soft", "adaptive", "colattn"])
    ap.add_argument("--zone-pool", default="lse", choices=["lse", "max"]); ap.add_argument("--no-zones", action="store_true")
    ap.add_argument("--no-adaptive", action="store_true"); ap.add_argument("--degrade", action="store_true")
    ap.add_argument("--deg-init", default="zero", choices=["zero", "theory"])
    ap.add_argument("--aux-w", type=float, default=1.0); ap.add_argument("--ctc-w", type=float, default=0.5)
    ap.add_argument("--cond-w", type=float, default=0.0); ap.add_argument("--deg-w", type=float, default=0.5)
    ap.add_argument("--parseq-root", default=str(ROOT.parent / "tools/parseq"))
    defaults = {}
    for f in known.config:
        defaults.update({k.replace("-", "_"): v for k, v in (yaml.safe_load(Path(f).read_text(encoding="utf-8")) or {}).items()})
    unknown = set(defaults) - {a.dest for a in ap._actions}
    if unknown: ap.error(f"unknown config keys: {sorted(unknown)}")
    ap.set_defaults(**defaults)
    a = ap.parse_args()
    for k in ("train_manifest", "val_manifest", "test_manifest"):
        if not getattr(a, k): ap.error(f"--{k.replace('_', '-')} is required (command line or config)")
    return a


def main():
    a = parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); dev = a.device
    global AMP_DTYPE
    AMP_DTYPE = torch.bfloat16 if dev.startswith("cuda") and torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    cfg = {"zones": not a.no_zones, "adaptive": not a.no_adaptive, "zone_mode": a.zone_mode, "zone_pool": a.zone_pool, "degrade": a.degrade, "deg_init": a.deg_init}
    if a.init:
        ck = torch.load(a.init, map_location="cpu"); cfg = ck.get("cfg", cfg)
    model = ViSignFormer(list(Vocabulary.load(a.vocab).symbols), **cfg).to(dev); vocab = model.vocab
    if a.init: model.load_state_dict(ck["model"])
    print(json.dumps({"args": vars(a), "cfg": cfg, "params": sum(p.numel() for p in model.parameters())}), flush=True)

    sys.path.insert(0, a.parseq_root)
    from strhub.data.augment import rand_augment_transform
    ds = LineDataset(a.train_manifest, vocab, True, aug=rand_augment_transform())
    spe = math.ceil(len(ds) / a.bs); iters = a.epochs * spe; val_every = a.val_epochs * spe
    print(json.dumps({"train_rows": len(ds), "steps_per_epoch": spe, "iters": iters}), flush=True)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=10**9)
    loader = iter(torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=sampler, collate_fn=collate,
                                              num_workers=0 if a.smoke else a.workers, persistent_workers=not a.smoke))
    val, test = read_manifest(a.val_manifest), read_manifest(a.test_manifest)
    if a.smoke: val, test = val[:a.smoke], test[:a.smoke]

    lr_eff = a.lr * a.bs / 256.0
    opt = torch.optim.AdamW(model.parameters(), lr=lr_eff, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr_eff, total_steps=iters, pct_start=0.075, cycle_momentum=False)
    swa_start_it = int(a.epochs * 0.75) * spe

    def _cos(start, end, pct): return end + (start - end) / 2.0 * (math.cos(math.pi * pct) + 1)
    st_, et_, sn_ = int(1000 * 0.075) - 1, 999, int(1000 * 0.75) - 1
    swa_lr = a.lr * _cos(1, 1 / (25 * 1e4), (sn_ - st_) / (et_ - st_))
    swa_sched = None

    scaler = torch.amp.GradScaler("cuda", enabled=dev.startswith("cuda"))
    ce = torch.nn.CrossEntropyLoss(ignore_index=vocab.pad, label_smoothing=0.1); ctc = torch.nn.CTCLoss(blank=vocab.pad, zero_infinity=True)
    best, t0, run, log = float("inf"), time.time(), np.zeros(5), []
    for it in range(1, iters + 1):
        x, widths, tgt, cond = (t.to(dev, non_blocking=True) for t in next(loader))
        tin, tout = tgt[:, :-1], tgt[:, 1:]
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=dev.startswith("cuda")):
            o = model(x, tin, widths)
        l_ar = ce(o["logits"].float().reshape(-1, len(vocab)), tout.reshape(-1))
        lp = o["ctc"].float().log_softmax(-1).transpose(0, 1); T = lp.shape[0]
        in_len = torch.clamp((widths + 3) // 4, max=T); tg = tgt[:, 1:]; t_len = (tg != vocab.pad).sum(1) - 1
        flat = torch.cat([tg[i, :t_len[i]] for i in range(len(tg))])
        l_ctc = ctc(lp, flat, in_len, t_len); l_aux = model.aux.loss(o["states"].float(), tout, vocab.pad)
        l_cond = torch.nn.functional.binary_cross_entropy_with_logits(o["cond"].float(), cond[:, :len(TYPES)])
        l_phys = torch.nn.functional.smooth_l1_loss(o["phys"].float(), cond[:, len(TYPES):]) if o["phys"] is not None else torch.zeros((), device=dev)
        loss = l_ar + a.ctc_w * l_ctc + a.aux_w * l_aux + a.cond_w * l_cond + a.deg_w * l_phys
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0); scaler.step(opt); scaler.update()
        if swa_sched is not None:
            if it % spe == 0: swa_sched.step()
        elif it == swa_start_it:
            from torch.optim.swa_utils import SWALR
            swa_sched = SWALR(opt, swa_lr=swa_lr, anneal_epochs=10, anneal_strategy="cos", last_epoch=a.epochs)
        else:
            sched.step()
        run += [l_ar.item(), l_ctc.item(), l_aux.item(), l_cond.item(), l_phys.item()]
        if it % val_every == 0 or it == iters:
            p = evaluate(model, val, dev); m = corpus_metrics(p, [r["transcription_nfc"] for r in val])
            row = {"it": it, "loss_ar": run[0] / val_every, "loss_ctc": run[1] / val_every, "loss_aux": run[2] / val_every,
                   "loss_cond": run[3] / val_every, "loss_phys": run[4] / val_every, "val_cer": m["cer"], "val_em": m["exact_match"],
                   "sec": round(time.time() - t0), "lr": opt.param_groups[0]["lr"]}
            log.append(row); run[:] = 0; print(json.dumps(row), flush=True); (out / "log.json").write_text(json.dumps(log, indent=1))
            if -m["exact_match"] < best:
                best = -m["exact_match"]
                torch.save({"model": model.state_dict(), "cfg": cfg, "it": it, "val_cer": m["cer"], "val_em": m["exact_match"]}, out / "best.pt")
    if iters == 0: torch.save({"model": model.state_dict(), "cfg": cfg}, out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev)["model"])
    refs = [r["transcription_nfc"] for r in test]; p_ar = evaluate(model, test, dev); p_ctc = evaluate(model, test, dev, ctc=True)
    res = {"best_val_em": -best, "test_ar": corpus_metrics(p_ar, refs), "test_ctc": corpus_metrics(p_ctc, refs), "test_der": der(p_ar, refs)}
    res.update(slice_report(test, refs, p_ar))
    (out / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False)); print(json.dumps(res, ensure_ascii=False), flush=True)
    (out / "test_predictions.jsonl").write_text("".join(json.dumps({"ref": r, "ar": x, "ctc": y}, ensure_ascii=False) + "\n"
                                                        for r, x, y in zip(refs, p_ar, p_ctc)), encoding="utf-8")


if __name__ == "__main__":
    main()
