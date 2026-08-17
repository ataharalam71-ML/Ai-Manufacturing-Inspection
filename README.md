# AI Manufacturing Quality Inspection System

An end-to-end computer vision system that looks at a photo of a
manufactured steel/metal component and answers:

> **Is this component defective? If yes, what type of defect, where is it,
> and how severe is it?**

```text
Input: component.jpg
  ↓
Result: DEFECTIVE
Defect: Crack | Confidence: 94.7% | Severity: High
Location: x=324, y=178, width=145, height=82
```

Built around the full pipeline described in the project brief --
classification → detection → segmentation → severity estimation →
explainability → analytics -- rather than a single "defective / not
defective" classifier. See `docs/ROADMAP.md` for how each phase maps to
code, and what's an extra feature beyond the original brief.

## Why it runs today without a GPU

Full PyTorch pulls several GB of CUDA dependencies even for CPU-only use,
and the reference dataset (NEU Surface Defects) lives behind hosts not
every environment can reach. So this repo ships two things side by side:

1. **A classical computer-vision detector** (`ml/models/classical_fallback.py`)
   -- OpenCV + scikit-image only, no PyTorch required. Gets 93% accuracy on the
   synthetic test set but only **46% defect detection on real NEU steel**, which
   is exactly why the trained models exist. It remains the zero-dependency
   fallback whenever no checkpoint is present.
2. **Trained deep models** -- a ResNet18 classifier fine-tuned on NEU-DET
   reaching **100% accuracy on 180 held-out test images**, plus a from-scratch
   U-Net segmenter, a YOLO detection wrapper, and a from-scratch Grad-CAM
   implementation. Drop a checkpoint into `ml/checkpoints/` and the backend
   detects and switches to it automatically, no code changes
   (`ml/inference.py`).

Localization without a trained segmenter: Grad-CAM says *where* the model
looked, and a median/MAD pixel-outlier filter says *which pixels* actually
deviate from the surface. Their intersection is the defect mask -- see
`InspectionEngine._cam_gated_mask`. Thresholding the CAM alone would cover a
third of the image and grade every part "high" severity.

Two details that matter more than they sound:

- **Grad-CAM hooks `layer3`, not `layer4`.** On a 200px input a ResNet's last
  conv block emits a 7x7 grid, so each CAM cell covers a 28x28 pixel block and
  a hairline inclusion gets drawn as a rounded rectangle across a third of the
  part. `layer3` emits 13x13 -- about 4x the detail, still class-discriminative.
  Verified side by side on NEU test images (`ml/models/gradcam.default_target_layer`).
- **The overlay shows the measured region, not just the heatmap.** The yellow
  contour is exactly the pixel set the area percentage and severity are computed
  from; the colour tint underneath is the attention map. A heatmap alone reads
  as "the defect is somewhere in here", which is not what an inspection result
  should say.

Every API response and every dashboard card states which of the two
produced it (`model_backend: "classical_cv_fallback" | "deep_learning"`) --
this system doesn't quietly hide what's actually running.

## Architecture

```text
                 ┌──────────────┐
                 │  Component   │
                 │    Image     │
                 └──────┬───────┘
                        ↓
                Image Preprocessing
                        ↓
              ┌─────────┴─────────┐
              ↓                   ↓
       Classification          Detection (YOLO)
      (ResNet/EfficientNet      bounding box
       or classical-CV              ↓
        fallback)              Segmentation (U-Net)
              └─────────┬─────────┘
                        ↓
              Severity Estimation
        (crack length/width/branching,
         corrosion coverage, pore stats)
                        ↓
              Explainability
        (Grad-CAM / classical region highlight)
                        ↓
                  ┌─────┴─────┐
                  ↓           ↓
             SQL Database   FastAPI
             (Inspection,      ↓
              Defect)    React Dashboard
                       (Inspect / History / Analytics)
```

## Tech stack

| Layer | Choice |
|---|---|
| ML/CV | PyTorch, torchvision, OpenCV, YOLO (ultralytics), U-Net (from scratch), scikit-image, Albumentations |
| Backend | FastAPI, SQLAlchemy, SQLite (dev) / PostgreSQL (production) |
| Frontend | React, Vite, Tailwind CSS, Recharts |
| Explainability | Grad-CAM (from scratch, `ml/models/gradcam.py`) |
| Experiment tracking | MLflow (optional hook in `ml/models/classifier.py`) |
| Deployment | Docker, docker-compose |

## Quickstart

### Option A -- Docker (full stack, Postgres)

```bash
docker compose up --build
```
Frontend: http://localhost:8080 · Backend docs: http://localhost:8000/docs

### Option B -- run locally (SQLite, no Docker)

```bash
# 1. Backend -- one command, opens the upload page in your browser when ready
pip install -r backend/requirements.txt
python run.py
# -> Upload page at http://localhost:8000/  -- drop an image, get the verdict.
#    Served straight from FastAPI as one dependency-free HTML file, so you can
#    use the system without installing Node (see backend/app/static/index.html).
# -> Swagger UI at http://localhost:8000/docs
# -> Starts with the classical-CV fallback automatically; no dataset or GPU needed.
# -> python run.py --help for --port / --no-reload / --no-browser

# ...or start it by hand if you prefer:
#   cd backend && uvicorn app.main:app --reload --port 8000

# 2. Generate the synthetic dataset -- only needed for training/evaluation,
#    not for running the app (stand-in for NEU, see docs/DATASET.md)
python ml/data/synthetic_generator.py --out ./dataset --n-per-class 240

# 3. Full React dashboard -- optional, adds History + Analytics tabs
#    (separate terminal, needs Node 20+)
cd frontend
npm install
npm run dev
# -> http://localhost:5173
```

### Training the real deep-learning models (optional, needs a GPU ideally)

```bash
pip install -r ml/requirements-ml.txt
python -m ml.models.classifier --data ./dataset --backbone resnet18 --epochs 15
python -m ml.models.segmentation --data ./dataset --epochs 25
python -m ml.models.detection train --data ./dataset/data.yaml --epochs 60
```
Outputs land in `ml/checkpoints/`; restart the backend and it picks them up
automatically (`GET /health` reports `model_backend: "deep_learning"` once
at least the classifier checkpoint is present).

## API reference

| Endpoint | Description |
|---|---|
| `POST /inspect` | Upload an image (+ optional `component_id`, `camera_id`) → runs the full pipeline, persists, returns the structured result |
| `GET /inspect/{id}` | Fetch a stored inspection by id |
| `GET /history` | Paginated inspection history, filterable by `status`, `defect_type`, `severity`, `component_id` |
| `GET /analytics/summary` | Total/defective counts, defect-rate %, breakdown by type/severity |
| `GET /analytics/trend` | Daily defect-rate trend for production monitoring |
| `GET /health` | Liveness + which model backend is active |

Example response from `POST /inspect`:

```json
{
  "status": "DEFECTIVE",
  "defects": [
    {
      "type": "crack",
      "confidence": 0.947,
      "severity": "high",
      "area_percentage": 8.4,
      "location": { "x": 324, "y": 178, "width": 145, "height": 82 },
      "measurements": {
        "length_px": 210.0,
        "mean_width_px": 3.1,
        "orientation_deg": 42.5,
        "branch_points": 3
      }
    }
  ],
  "model_backend": "classical_cv_fallback",
  "processing_time_ms": 51.2,
  "explainability": { "method": "classical-CV region highlight", "description": "..." }
}
```

## Evaluation

### Trained models on real NEU-DET data

Three backbones fine-tuned on 1,440 NEU-DET images, evaluated on **180
held-out test images** that were never trained on and never used to select a
checkpoint. Split integrity was verified by MD5 — zero overlap between train,
val and test.

```bash
python ml/data/prepare_neu.py --src ./NEU-DET --out ./neu_dataset
python -m ml.models.classifier --data ./neu_dataset --backbone resnet18 \
    --epochs 10 --img-size 200 --out ./ml/checkpoints
python -m ml.evaluation --data ./neu_dataset \
    --checkpoint ml/checkpoints/classifier_best.pt --baseline
```

| Model | Test acc | Macro F1 | ECE | Size | Latency | Train time |
|---|---|---|---|---|---|---|
| **ResNet18** (shipped) | **100%** | 1.000 | 0.0014 | 42.7 MB | 37.6 ms | 24.3 min |
| ResNet34 | 100% | 1.000 | 0.0004 | 81.3 MB | 69.6 ms | 34.0 min |
| EfficientNet-B0 | 100% | 1.000 | 0.0009 | 15.6 MB | 36.4 ms | 22.7 min |
| Classical CV (baseline) | 46.1%¹ | — | — | 0 | ~70 ms | none |

¹ The classical engine predicts a different 5-class scheme, so this is its
*defect detection rate* — the fraction of known-defective images it flags at
all. Per class: scratches 100%, inclusion 96.7%, pitted_surface 53.3%,
crazing 10.0%, rolled-in_scale 10.0%, patches 6.7%.

### The clean test set is saturated — so robustness is the real tiebreaker

All three backbones score 100% on clean images, which tells you nothing about
which to ship. Re-running the same test set under four degradations does:

| Model | clean | noise | blur | dark | jpeg q15 | mean degraded |
|---|---|---|---|---|---|---|
| **ResNet18** | 100% | 38.9% | 51.1% | 100% | 82.2% | **68.1%** |
| ResNet34 | 100% | 40.6% | 61.7% | 96.1% | 68.9% | 66.8% |
| EfficientNet-B0 | 100% | 15.0% | 47.8% | 97.2% | 72.2% | 58.1% |

**ResNet18 ships**: equal accuracy, best mean robustness, half the size and
latency of ResNet34.

**Known weakness — localization is weakly supervised.** NEU-DET ships no
segmentation masks, so the defect mask is inferred rather than predicted. It is
tight and reliable for high-contrast geometry (scratches, inclusions), but
under-reports low-contrast area defects: fine crazing and diffuse patches
register only where they cross the pixel-outlier threshold, so their area
percentages read lower than the true affected area. Training the U-Net in
`ml/models/segmentation.py` on hand-annotated masks is the fix.

**Known weakness — all three collapse under sensor noise** (15–41%). The
training augmentation includes flips, affine jitter and brightness/contrast
but *no additive noise*, so the models never learned to ignore it. On a real
production line with a noisier camera than NEU's, accuracy would fall well
short of 100%. Adding Gaussian-noise augmentation is the obvious next step.

### Classical engine on synthetic data

The classical detector still has its own report, useful as a no-training
baseline (`python -m ml.evaluation --data ./dataset`, synthetic test set n=45):

```text
              precision  recall   f1
normal        0.82       1.00     0.90
crack         0.90       1.00     0.95
scratch       1.00       0.67     0.80
corrosion     1.00       1.00     1.00
porosity      1.00       1.00     1.00
accuracy=0.933  macro_f1=0.929
defect_recall=0.944  false_negative_rate=0.056
```

Note the gap between 93.3% on synthetic data and 46.1% on real steel — a
direct measurement of how optimistic synthetic benchmarks are.

The system is deliberately evaluated on **recall for defective parts**, not
just accuracy -- missing a real crack is a different failure mode than an
extra manual recheck, and `ml/evaluation.py::defect_recall_priority_score`
makes that cost asymmetry an explicit, tunable part of the evaluation
rather than an afterthought.

## Project layout

```text
ml/
  data/synthetic_generator.py    # stand-in dataset (see docs/DATASET.md for swapping in real NEU data)
  models/
    classifier.py                # ResNet/EfficientNet training + inference
    segmentation.py               # U-Net (from scratch) training + inference
    detection.py                  # YOLO wrapper (ultralytics)
    gradcam.py                    # Grad-CAM (from scratch)
    severity.py                   # crack/corrosion/porosity measurements -- runs with no training
    classical_fallback.py         # dependency-light detector, powers the live demo
  inference.py                    # unified pipeline, auto-selects deep vs. classical
  evaluation.py                   # precision/recall/F1, IoU/Dice, recall-priority scoring
backend/
  app/                            # FastAPI app: routers, models, schemas, inference service
frontend/
  src/                            # React + Tailwind dashboard (Inspect / History / Analytics)
docs/
  DATASET.md                      # swapping in the real NEU dataset
  ROADMAP.md                      # phase-by-phase build plan + status
  DESIGN.md                       # dashboard visual-design rationale
docker-compose.yml                 # full stack: Postgres + backend + frontend
```

## Suggested resume framing

> **AI-Based Automated Manufacturing Quality Inspection System** --
> Developed an end-to-end computer vision system for automated detection,
> localization, and segmentation of surface defects in steel components
> using YOLO and deep learning; implemented defect severity estimation
> grounded in materials-science measurements, Grad-CAM explainability,
> FastAPI inference APIs, and a React-based inspection dashboard.
