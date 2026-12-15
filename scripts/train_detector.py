from __future__ import annotations

import argparse, json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--project", default=str(ROOT / "out/detectors")); ap.add_argument("--model", help="override the config's initial weights")
    a = ap.parse_args()
    from ultralytics import YOLO
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    weights = a.model or cfg.pop("model"); cfg.pop("model", None)
    data = str((ROOT / cfg.pop("data")).resolve())
    YOLO(weights).train(data=data, project=a.project, name=a.name, exist_ok=True, **cfg)
    best = Path(a.project) / a.name / "weights/best.pt"
    r = YOLO(best).val(data=data, imgsz=cfg["imgsz"], split="test", batch=cfg["batch"], project=a.project, name=a.name + "_test", exist_ok=True)
    res = {"map50": float(r.box.map50), "map": float(r.box.map)}
    (Path(a.project) / a.name / "test_result.json").write_text(json.dumps(res)); print(json.dumps(res))


if __name__ == "__main__":
    main()
