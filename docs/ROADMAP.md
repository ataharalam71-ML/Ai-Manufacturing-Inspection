# Roadmap

The phased plan this repo implements, and what's left as a manual step on
your own machine (mainly: training on a GPU, and swapping in the real NEU
dataset -- see docs/DATASET.md).

| Phase | What | Status in this repo |
|---|---|---|
| 1 | Dataset + preprocessing | Done -- synthetic generator (`ml/data/synthetic_generator.py`) produces train/val/test splits, augmentation is wired into `classifier.py`/`segmentation.py`'s dataset classes |
| 2 | Baseline classifier (ResNet/EfficientNet) | Code complete (`ml/models/classifier.py`); classical-CV fallback (`ml/models/classical_fallback.py`) stands in and gets 93% accuracy on the synthetic set today |
| 3 | YOLO detection | Code complete (`ml/models/detection.py`); synthetic generator already emits YOLO-format labels + `data.yaml` so training can start immediately |
| 4 | Segmentation + severity estimation | Segmentation: U-Net from scratch (`ml/models/segmentation.py`). Severity estimation: fully working today, no training required (`ml/models/severity.py`) -- area %, crack length/width/branching, corrosion coverage, pore count/size distribution |
| 5 | FastAPI backend | Done and tested (`backend/`) -- `/inspect`, `/history`, `/analytics/summary`, `/analytics/trend` |
| 6 | React dashboard | Done and tested (`frontend/`) -- upload, bbox overlay, Grad-CAM/region-highlight view, history table, analytics charts |
| 7 | Explainability + analytics + Docker + deployment | Grad-CAM implemented from scratch (`ml/models/gradcam.py`); classical-CV region-highlight fallback when no deep model is trained; analytics dashboard done; Docker + docker-compose done (see below) |

## What you still need to do, and why

This sandbox has no GPU and can't install the full PyTorch/CUDA stack
(pulling plain `torch` from PyPI here drags in several GB of CUDA
dependencies even for CPU-only use) or reach the hosts the NEU dataset is
distributed from. So the deep-learning training runs themselves are the one
piece left for you to execute:

```bash
pip install -r ml/requirements-ml.txt
python ml/data/synthetic_generator.py --out ./dataset --n-per-class 240   # or your real dataset, see docs/DATASET.md
python -m ml.models.classifier --data ./dataset --backbone resnet18 --epochs 15
python -m ml.models.segmentation --data ./dataset --epochs 25
python -m ml.models.detection train --data ./dataset/data.yaml --epochs 60
```

Drop the resulting `classifier_best.pt`, `segmentation_best.pt`, and
`yolo_defect_detection/weights/best.pt` into `ml/checkpoints/` (or mount
that path in `docker-compose.yml`, already wired up) and the backend
switches from the classical-CV fallback to the trained deep models
automatically on next startup -- no code changes, see
`ml/inference.py::InspectionEngine._try_load_deep_models`.

## Advanced features (beyond the original brief) already included

- **Recall-priority evaluation** (`ml/evaluation.py::defect_recall_priority_score`):
  reports false-negative rate on defective parts specifically and a
  configurable miss-penalty weighting, because in a real line, letting a
  cracked component through costs more than an extra manual recheck.
- **Model-backend transparency**: every API response and every dashboard
  card states which engine produced it (`classical_cv_fallback` vs
  `deep_learning`) -- an inspection system should never quietly hide what's
  actually running underneath a result.
- **Multi-camera hook**: `Inspection.camera_id` and `component_id` let you
  tag which physical part and which camera/station captured an image, so
  several `Inspection` rows sharing a `component_id` from different
  `camera_id`s can be combined into one multi-angle verdict later.
- **Defect history + production monitoring**: `/history` (filterable by
  status/type/severity/component) and `/analytics/trend` (daily defect rate
  over time) are both implemented, not just described.
- **Physical-unit hook**: `PIXELS_PER_MM` in `backend/app/config.py` is
  wired into `ml/models/severity.py`'s docstring/measurements so crack
  length/width can be reported in mm once you calibrate your camera, instead
  of only in pixels.

## Suggested resume framing

> **AI-Based Automated Manufacturing Quality Inspection System**
> Built an end-to-end computer vision system for automated detection,
> localization, and segmentation of surface defects in steel components;
> implemented defect severity estimation grounded in materials-science
> measurements (crack length/width/branching, corrosion coverage, pore size
> distribution), Grad-CAM explainability, a FastAPI inference/analytics
> backend, and a React inspection dashboard. Evaluated with a recall-priority
> metric reflecting the asymmetric cost of missed defects vs. false alarms.
