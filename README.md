# TSR-system

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/YOLO11-Ultralytics-purple.svg)](https://github.com/ultralytics/ultralytics)
[![TensorRT](https://img.shields.io/badge/TensorRT-Jetson%20Xavier%20NX-76b900.svg)](https://developer.nvidia.com/tensorrt)

Real-time Vietnamese traffic-sign reading. The system detects signs and supplementary plates with YOLO11s, finds the
text lines on each plate with YOLO11s-OBB, reads every line with the ViSignFormer recognizer (DAZT zone tokenizer and
diacritic heads), and parses the plate text into a structured restriction. The repository includes training and
evaluation pipelines for ViSignFormer, the CRNN, TRBA, ViTSTR, ABINet and PARSeq baselines, the two detectors, and the
Jetson deployment. The dataset is ViTSD (Vietnamese Traffic Sign Dataset),
[available on Google Drive](https://drive.google.com/file/d/1__EuRMpw9dL9OExovkCyz-Kl_au4NUgm/view?usp=sharing).

## Installation

```bash
git clone https://github.com/Lamn17/TSR-system.git
cd TSR-system
pip install -e ".[train,onnx]"
```

The baselines and the RandAugment policy come from the [PARSeq](https://github.com/baudm/parseq) code base, expected at
`../tools/parseq` (change it with `--parseq-root`).

## Dataset Preparation

### VinText

1. Download [VinText](https://github.com/VinAIResearch/dict-guided).
2. Extract it under `data/external/vintext_raw/vietnamese/`:

```text
data/external/vintext_raw/vietnamese/
├── labels/              # gt_1.txt ... gt_2000.txt
├── train_images/
├── test_image/
└── unseen_test_images/
```

3. Crop the words and lines and write the manifests to `data/vintext/`:

```bash
python scripts/data_prepare_benchmark.py vintext --lines
```

### SignboardText and English benchmarks

```bash
python scripts/data_prepare_benchmark.py signboardtext --src SIGNBOARDTEXT_DIR
python scripts/data_prepare_benchmark.py english --src PARSEQ_TEST_DIR --totaltext TOTALTEXT_DIR
python scripts/data_prepare_benchmark.py english_real --real-dir PARSEQ_REAL_DIR
```

### ViTSD

**Download:** [ViTSD.zip on Google Drive](https://drive.google.com/file/d/1__EuRMpw9dL9OExovkCyz-Kl_au4NUgm/view?usp=sharing) (5.1 GB)

| Part | Train | Valid | Test | Total |
|------|------:|------:|-----:|------:|
| Images | 25,094 | 5,388 | 5,432 | 35,914 |
| Sign and plate boxes | 47,656 | 9,637 | 10,442 | 67,735 |
| Plate text lines | 2,246 | 252 | 368 | 2,866 |

91 classes: 86 sign classes from QCVN 41:2019/BGTVT and 5 supplementary plate classes (distance, exception, text,
time, vehicle). Speed limit signs (P.127) form one class, and their values are in `speed_values.jsonl`. The splits
follow capture groups, so frames of one scene stay in one split. Faces and vehicle licence plates are blurred.
`ViTSD/README.md` inside the archive lists every class with its box counts and describes all fields.

```text
ViTSD/
├── README.md
├── detection/
│   ├── data.yaml            # YOLO dataset file, 91 classes
│   ├── images/{train,valid,test}/
│   ├── labels/{train,valid,test}/
│   ├── speed_values.jsonl   # value of each speed limit sign
│   └── meta.jsonl           # split, capture group and size of each image
└── plate_lines/
    ├── crops/               # rectified text-line crops
    ├── {train,val,test}.jsonl
    └── vocab.json
```

Put the two parts where the configs look for them:

```bash
unzip ViTSD.zip -d data/
mkdir -p data/system
mv data/ViTSD/detection data/system/det91      # sign detector: configs/detector/vitsd_signs_yolo11s.yaml
mv data/ViTSD/plate_lines data/supp_lines      # line recognizer: configs/dataset/vitsd_lines*.yaml
```

Ultralytics reads the relative `path: .` in `data.yaml` from the current directory, so set it to the absolute path
of `data/system/det91` before training. The line detector set (`data/system/lines/`) is built by
`data_build_system_sets.py`, and `data_synth_lines.py` with `data_merge_synth_lines.py` add the synthetic plate lines.

## Usage

### Recognizer training

`run_experiment.py` trains one model on one dataset for several seeds and evaluates every run:

```bash
# ViSignFormer
python scripts/run_experiment.py --dataset vintext --seeds 42 1 2 3 4
python scripts/run_experiment.py --dataset signboardtext
python scripts/run_experiment.py --dataset english_real

# ViTSD plate lines (initialised from the SignboardText run of the same model and seed)
python scripts/run_experiment.py --dataset vitsd_lines
python scripts/run_experiment.py --dataset vitsd_lines_synth

# Baselines
python scripts/run_experiment.py --dataset vintext --model parseq --lr 7e-4
python scripts/run_experiment.py --dataset signboardtext --model crnn
```

`--dry-run` prints the commands without running them. A single ViSignFormer run without the runner:

```bash
python scripts/train_recognizer.py --config configs/recognizer/visignformer.yaml \
    --train-manifest data/vintext/train_wl.jsonl --val-manifest data/vintext/val_wl.jsonl \
    --test-manifest data/supp_lines/test.jsonl --epochs 45 --val-epochs 3 --lr 5e-4 --out out/vintext/run
```

### DAZT ablation

```bash
for v in ablation_no_zones ablation_fixed_zones_max ablation_column_attention \
         ablation_adaptive_zones ablation_no_diacritic_heads; do
    python scripts/run_experiment.py --dataset vintext --variant $v --seeds 42 1 2
done
```

### Recognizer evaluation

One script for every dataset. It reads the `evaluation` block of the dataset config:

```bash
python scripts/eval_recognizer.py --dataset vintext --run out/vintext/RUN --split test
python scripts/eval_recognizer.py --dataset signboardtext --run out/signboardtext/RUN --strhub-ckpt CKPT
```

### Detectors and full system

```bash
python scripts/train_detector.py --config configs/detector/vitsd_signs_yolo11s.yaml --name signs_yolo11s
python scripts/train_detector.py --config configs/detector/plate_lines_yolo11s_obb.yaml --name lines_yolo11s_obb

python scripts/eval_system.py --plate-det out/detectors/signs_yolo11s/weights/best.pt \
    --line-det out/detectors/lines_yolo11s_obb/weights/best.pt \
    --rec-weights out/vitsd_lines_synth/RUN --out out/system/RUN

# exact-match and meaning accuracy over seeds
python scripts/eval_system.py --summarize out/system/visignformer-*_s42 out/system/visignformer-*_s1 out/system/visignformer-*_s2
```

### Real-time deployment (Jetson Xavier NX)

```bash
python scripts/deploy_realtime.py export RUN_DIR --out EDGE_DIR/models      # ONNX export
VISIGN_EDGE_DIR=EDGE_DIR python3 scripts/deploy_realtime.py build            # TensorRT engines
VISIGN_EDGE_DIR=EDGE_DIR python3 scripts/deploy_realtime.py video clip.mp4 out.jsonl
python scripts/deploy_realtime.py render clip.mp4 out.jsonl demo.mp4         # demo video
```

The detectors and the decoder step run in FP16, the ViSignFormer encoder in FP32.

## Project Structure

```text
TSR-system/
├── configs/
│   ├── recognizer/
│   │   ├── visignformer.yaml          # ViSignFormer with DAZT
│   │   └── ablation_*.yaml            # five ablation variants
│   ├── dataset/
│   │   ├── vintext.yaml               # manifests, schedule, learning rates, evaluation
│   │   ├── signboardtext.yaml
│   │   ├── english_real.yaml
│   │   ├── vitsd_lines.yaml
│   │   └── vitsd_lines_synth.yaml
│   ├── baseline/
│   │   └── strhub.yaml                # shared PARSeq-code-base overrides
│   └── detector/
│       ├── vitsd_signs_yolo11s.yaml   # sign and plate detector
│       └── plate_lines_yolo11s_obb.yaml
├── scripts/
│   ├── data_prepare_benchmark.py      # VinText, SignboardText, English, LMDB
│   ├── data_*.py                      # ViTSD building, plate crops, synthetic lines
│   ├── train_recognizer.py            # ViSignFormer training
│   ├── train_detector.py              # YOLO training
│   ├── run_experiment.py              # multi-seed runs and evaluation
│   ├── eval_recognizer.py             # recognizer evaluation
│   ├── eval_system.py                 # full-system evaluation
│   ├── bench_recognizer_speed.py      # recognizer speed
│   ├── infer_sign_reader.py           # full sign reader on images
│   └── deploy_realtime.py             # ONNX, TensorRT, real-time system, demo rendering
├── src/visignocr/
│   ├── models/visignformer.py         # ViSignFormer and DAZT
│   ├── data/                          # line batching, degradation model, perspective crops
│   ├── text/                          # vocabulary, NFC normalization, diacritics
│   ├── metrics/text.py                # CER, WER, exact match
│   ├── pipeline/system.py             # detector -> line detector -> recognizer
│   └── semantics.py                   # plate parsing and sign association
└── pyproject.toml
```

## Supported Models

| Model | Config | Description |
|-------|--------|-------------|
| **ViSignFormer** | `recognizer/visignformer.yaml` | Line recognizer with the DAZT zone tokenizer and diacritic heads |
| **CRNN** | `baseline/strhub.yaml` | CNN + BiLSTM with CTC |
| **TRBA** | `baseline/strhub.yaml` | TPS + ResNet + BiLSTM + attention |
| **ViTSTR** | `baseline/strhub.yaml` | Vision Transformer scene text recognizer |
| **ABINet** | `baseline/strhub.yaml` | Vision model with an iterative language model |
| **PARSeq** | `baseline/strhub.yaml` | Permuted autoregressive sequence model |
| **YOLO11s** | `detector/vitsd_signs_yolo11s.yaml` | Sign and supplementary-plate detector |
| **YOLO11s-OBB** | `detector/plate_lines_yolo11s_obb.yaml` | Oriented text-line detector on plates |

## Data License

ViTSD is released for non-commercial research and education. If you use it, please cite the ViSignFormer paper.
VinText, Total-Text and SignboardText are used for research only and are not redistributed here.
