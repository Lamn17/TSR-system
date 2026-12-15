from __future__ import annotations

import argparse, json, statistics, sys, time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))


def sync(dev):
    if dev == "cuda": torch.cuda.synchronize()


def timeit(fn, batches, dev, warm=10):
    for b in batches[:warm]: fn(b)
    sync(dev); per = []
    for b in batches:
        t = time.perf_counter(); fn(b); sync(dev); per.append((time.perf_counter() - t) * 1000 / b[2])
    return per


def summarise(lat1, thr_ms):
    q = statistics.quantiles(lat1, n=10)
    return {"lat_ms_mean": statistics.mean(lat1), "lat_ms_p50": statistics.median(lat1), "lat_ms_p90": q[8],
            "fps_bs1": 1000 / statistics.mean(lat1), "throughput_crops_s": 1000 / statistics.mean(thr_ms)}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--vsf"); ap.add_argument("--strhub", nargs="*", default=[])
    ap.add_argument("--manifest", default=str(ROOT / "data/vintext/test.jsonl")); ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--device", default="cuda"); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--fp16", action="store_true"); ap.add_argument("--parseq-root", default=str(ROOT.parent / "tools/parseq"))
    ap.add_argument("--out", default="speed.json"); a = ap.parse_args(); dev = a.device
    torch.set_num_threads(a.threads)
    rows = [json.loads(l) for l in Path(a.manifest).read_text(encoding="utf-8").splitlines() if l.strip()][:a.n]
    pil = [Image.open(Path(a.manifest).parent / r["crop_path"]).convert("RGB") for r in rows]
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if (a.fp16 and dev == "cuda") else (lambda: torch.autocast("cpu", enabled=False))
    res = {"device": dev if dev == "cpu" else torch.cuda.get_device_name(0), "threads": a.threads, "n": len(rows), "fp16": a.fp16, "models": {}}

    if a.vsf:
        from visignocr.data.lines import collate, to_tensor, CLEAN_T
        from visignocr.models.visignformer import ViSignFormer
        from visignocr.text.vocab import Vocabulary
        ck = torch.load(Path(a.vsf) / "best.pt", map_location="cpu")
        m = ViSignFormer(list(Vocabulary.load(ROOT / "data/supp_lines/vocab.json").symbols), **ck["cfg"]).to(dev).eval(); m.load_state_dict(ck["model"])
        ims = [to_tensor(p) for p in pil]
        mk = lambda chunk: (lambda x, w: (x.to(dev), w.to(dev), len(chunk)))(*collate([(im, [1], CLEAN_T) for im in chunk])[:2])
        b1 = [mk([im]) for im in ims]; bB = [mk(ims[i:i + a.batch]) for i in range(0, len(ims), a.batch)]
        for name, kv in (("ViSignFormer", False), ("ViSignFormer+KV", True)):
            def run(b, kv=kv):
                with amp(): m.greedy(b[0], b[1], kv_cache=kv)
            res["models"][name] = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6, **summarise(timeit(run, b1, dev), timeit(run, bB, dev, warm=2))}
            print(json.dumps({name: res["models"][name]}))
        del m

    if a.strhub:
        sys.path.insert(0, a.parseq_root)
        from strhub.data.module import SceneTextDataModule
        from strhub.models.utils import load_from_checkpoint
        for spec in a.strhub:
            name, ckpt = spec.split("=", 1)
            m = load_from_checkpoint(ckpt, weights_only=False).eval().to(dev)
            tf = SceneTextDataModule.get_transform(m.hparams.img_size); xs = [tf(p) for p in pil]
            b1 = [(xs[i].unsqueeze(0).to(dev), None, 1) for i in range(len(xs))]
            bB = [(torch.stack(xs[i:i + a.batch]).to(dev), None, len(xs[i:i + a.batch])) for i in range(0, len(xs), a.batch)]
            def run(b, m=m):
                with amp(): p = m(b[0]).float().softmax(-1)
                m.tokenizer.decode(p)
            res["models"][name] = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6, **summarise(timeit(run, b1, dev), timeit(run, bB, dev, warm=2))}
            print(json.dumps({name: res["models"][name]})); del m
    Path(a.out).write_text(json.dumps(res, indent=1)); print("wrote", a.out)


if __name__ == "__main__":
    main()
