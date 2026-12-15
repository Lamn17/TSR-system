from __future__ import annotations

import argparse, re, shutil, subprocess, sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"
S = ROOT / "scripts"
DONE = {"vintext": "vintext_test.json", "signboardtext": "sb_test.json", "english": "en_test.json", "plate_lines": "supp_test.json"}


def load(p):
    return yaml.safe_load(Path(p).read_text(encoding="utf-8"))


def run_name(model, lr, seed, variant=None):
    if variant: return f"{variant}_s{seed}"
    return f"{model}-lr{lr:.2e}_s{seed}" if lr else f"{model}_s{seed}"


def pick_lr(model, ds, override):
    if override is not None: return override
    lr = (ds.get("lr") or {}).get(model)
    if lr is None and model == "visignformer": sys.exit(f"no learning rate for visignformer in configs/dataset/{ds['name']}.yaml")
    return float(lr) if lr is not None else None


class Runner:
    def __init__(self, a):
        self.a, self.py = a, a.python

    def sh(self, cmd, cwd=ROOT, log=None):
        print(" ".join(map(str, cmd)), flush=True)
        if self.a.dry_run: return 0
        with open(log, "a", encoding="utf-8") if log else open(Path.devnull, "w") as f:
            return subprocess.run(list(map(str, cmd)), cwd=cwd, stdout=f if log else None, stderr=subprocess.STDOUT if log else None).returncode

    def evaluate(self, ds, run, extra, log):
        ev = ds["evaluation"]
        for sp in ev.get("splits", ["test"]):
            self.sh([self.py, S / "eval_recognizer.py", "--dataset", ds["name"], "--run", run, "--split", sp,
                     "--parseq-root", self.a.parseq_root, *extra], log=log)

    def visignformer(self, ds, run, lr, seed, init, log):
        m, sc = ds["manifests"], ds["schedule"]
        cfgs = [CFG / "recognizer/visignformer.yaml"] + ([CFG / f"recognizer/{self.a.variant}.yaml"] if self.a.variant else [])
        cmd = [self.py, S / "train_recognizer.py", "--config", *cfgs, "--train-manifest", m["train"], "--val-manifest", m["val"],
               "--test-manifest", m["test"], "--epochs", sc["epochs"], "--val-epochs", sc["val_epochs"], "--lr", lr, "--seed", seed,
               "--parseq-root", self.a.parseq_root, "--out", run]
        if init: cmd += ["--init", Path(init) / "best.pt"]
        self.sh(cmd, log=log)
        if not self.a.dry_run and not (run / "best.pt").exists(): return False
        self.evaluate(ds, run, [], log)
        return True

    def strhub(self, ds, run, model, lr, seed, init, log):
        sc, d, base = ds["schedule"], ds["strhub_data"], load(CFG / "baseline/strhub.yaml")
        cmd = [self.py, "train.py", f"+experiment={model}"] + [f"{k}={v}" for k, v in base["overrides"].items()]
        if lr: cmd.append(f"model.lr={lr}")
        cmd += [f"+seed={seed}", f"data.root_dir={(ROOT / d['root_dir']).resolve()}", f"data.train_dir={d['train_dir']}",
                f"trainer.max_epochs={sc['epochs']}", f"+trainer.check_val_every_n_epoch={sc['val_epochs']}", f"hydra.run.dir={run.resolve()}"]
        if init: cmd.append(f"+init_ckpt='{(Path(init) / 'best_ckpt.txt').read_text().strip() if not self.a.dry_run else Path(init) / '<best>.ckpt'}'")
        self.sh(cmd, cwd=self.a.parseq_root, log=log)
        if self.a.dry_run: ck = run / "checkpoints/<best>.ckpt"
        else:
            cks = list((run / "checkpoints").glob("*val_accuracy=*.ckpt"))
            if not cks: return False
            ck = max(cks, key=lambda p: float(re.search(r"val_accuracy=([0-9.]+)", p.name).group(1).rstrip(".")))
            (run / "best_ckpt.txt").write_text(str(ck))
            for p in (run / "checkpoints").glob("*.ckpt"):
                if p != ck: p.unlink()
        self.evaluate(ds, run, ["--strhub-ckpt", ck], log)
        return True

    def __call__(self):
        a = self.a; ds = load(CFG / f"dataset/{a.dataset}.yaml")
        if a.variant and a.model != "visignformer": sys.exit("--variant is a ViSignFormer ablation")
        lr = pick_lr(a.model, ds, a.lr)
        out = Path(a.out or ROOT / "out" / (f"{a.dataset}_ablation" if a.variant else a.dataset))
        src = load(CFG / f"dataset/{ds['init_from']}.yaml") if ds.get("init_from") else None
        for seed in a.seeds:
            run = out / run_name(a.model, lr, seed, a.variant)
            if (run / DONE[ds["evaluation"]["metric"]]).exists(): print("done", run.name); continue
            init = None
            if src:
                init = Path(a.init_root or ROOT / "out" / src["name"]) / run_name(a.model, pick_lr(a.model, src, None), seed)
            if not a.dry_run:
                shutil.rmtree(run, ignore_errors=True); run.parent.mkdir(parents=True, exist_ok=True)
            log = None if a.dry_run else out / f"{run.name}.log"
            ok = (self.visignformer(ds, run, lr, seed, init, log) if a.model == "visignformer"
                  else self.strhub(ds, run, a.model, lr, seed, init, log))
            print(("finished " if ok else "FAILED ") + run.name, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(p.stem for p in (CFG / "dataset").glob("*.yaml")))
    ap.add_argument("--model", default="visignformer", choices=["visignformer", "crnn", "trba", "vitstr", "abinet", "parseq"])
    ap.add_argument("--variant", choices=sorted(p.stem for p in (CFG / "recognizer").glob("ablation_*.yaml")))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2]); ap.add_argument("--lr", type=float)
    ap.add_argument("--out"); ap.add_argument("--init-root")
    ap.add_argument("--parseq-root", default=str(ROOT.parent / "tools/parseq")); ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--dry-run", action="store_true")
    Runner(ap.parse_args())()


if __name__ == "__main__":
    main()
