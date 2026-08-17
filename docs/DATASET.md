# Dataset

## Two datasets, one directory contract

This project trains and evaluates against either of two datasets, and every
script in `ml/` reads the same layout so nothing downstream changes:

| Dataset | Classes | Size | Prepared by |
|---|---|---|---|
| **NEU-DET** (real steel surfaces) | 6: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches | 1,800 | `ml/data/prepare_neu.py` |
| **Synthetic** (procedural) | 5: normal, crack, scratch, corrosion, porosity | `--n-per-class` × 5 | `ml/data/synthetic_generator.py` |

### Preparing the real NEU-DET data

```bash
python ml/data/prepare_neu.py --src ./NEU-DET --out ./neu_dataset
```

NEU-DET ships as `train/images/<class>/*.jpg` plus a `validation/` split.
The script flattens it to `<split>/images/<class>_####.jpg`, keeps NEU's own
train split for training, and **halves NEU's validation split into `val` and
`test`** — so model selection and final reporting never share images. The
split is deterministic for a given `--seed`.

```
class                  train     val    test
crazing                  240      30      30
inclusion                240      30      30
patches                  240      30      30
pitted_surface           240      30      30
rolled-in_scale          240      30      30
scratches                240      30      30
TOTAL                   1440     180     180
```

Then train and evaluate:

```bash
python -m ml.models.classifier --data ./neu_dataset --backbone resnet18 \
    --epochs 10 --img-size 200 --out ./ml/checkpoints
python -m ml.evaluation --data ./neu_dataset \
    --checkpoint ml/checkpoints/classifier_best.pt --baseline
```

### The missing `normal` class

NEU-DET contains **no defect-free images** — all six classes are defects. A
classifier trained on it can never predict "pass", so pass/fail cannot come
from the class label alone. `ml/inference.py` handles this with
`defect_confidence_threshold` (default 0.5): a prediction below it is reported
as OK rather than inventing a verdict the model can't support. The synthetic
dataset does have a `normal` class, and there the label decides directly.

Properly solving this needs defect-free surface images from the same camera and
lighting — which is what a real deployment would capture on day one.

## Why this repo also ships a synthetic data generator

The synthetic generator predates the NEU download and still earns its place
for three reasons the real dataset can't cover:

1. **It has a `normal` class.** NEU-DET doesn't, so it's the only dataset here
   that can train an honest pass/fail decision from labels alone.
2. **It ships pixel-level masks.** NEU-DET has none, so it's the only way to
   train `ml/models/segmentation.py` (the U-Net) at all.
3. **It ships YOLO-format boxes**, so `ml/models/detection.py` has something
   to train against.

It procedurally generates a drop-in-compatible dataset: same directory layout,
same label formats (classification filenames, YOLO-format `.txt` boxes, binary
PNG segmentation masks). That's what lets the whole pipeline -- classifier,
detector, segmenter, severity estimator, backend, dashboard -- be built and
tested end to end without waiting on annotation work.

**Swap it for the real thing with zero code changes elsewhere.** Everything
downstream (`classifier.py`, `segmentation.py`, `detection.py`,
`evaluation.py`, the FastAPI backend) reads from the directory layout below,
not from the generator itself.

## Directory layout every training script expects

```text
<dataset_root>/
  data.yaml                 # YOLO-format class list + split paths
  manifest.json             # per-image metadata (label, bbox, severity, ...)
  train/
    images/<label>_####.png
    masks/<label>_####.png       # binary defect mask, same filename as image
    labels_yolo/<label>_####.txt # "<class_id> x_center y_center w h" (normalized), empty for 'normal'
  val/
    images/ masks/ labels_yolo/   # same structure
  test/
    images/ masks/ labels_yolo/   # same structure
```

## Getting the real NEU dataset

1. Download **NEU-CLS** (classification, 6 classes: crazing, inclusion,
   patches, pitted_surface, rolled-in_scale, scratches) or **NEU-DET**
   (detection, with XML bounding-box annotations) from a public mirror --
   search "NEU surface defect database Song Yang" or check Kaggle /
   Roboflow, both of which host mirrors with permissive re-use terms.
2. Re-bucket the 6 NEU classes into this project's 5-class scheme (or
   extend `CLASSES` in `ml/data/synthetic_generator.py`,
   `ml/models/classifier.py`, and `ml/models/classical_fallback.py` to use
   all 6 directly -- the rest of the pipeline is class-list-agnostic).
3. Convert NEU-DET's XML (Pascal VOC style) bounding boxes to the YOLO
   `.txt` format shown above. A short conversion script:

   ```python
   import xml.etree.ElementTree as ET

   def voc_to_yolo(xml_path, img_w, img_h, class_to_id):
       root = ET.parse(xml_path).getroot()
       lines = []
       for obj in root.findall("object"):
           cls_id = class_to_id[obj.find("name").text]
           box = obj.find("bndbox")
           xmin, ymin = int(box.find("xmin").text), int(box.find("ymin").text)
           xmax, ymax = int(box.find("xmax").text), int(box.find("ymax").text)
           xc, yc = (xmin + xmax) / 2 / img_w, (ymin + ymax) / 2 / img_h
           w, h = (xmax - xmin) / img_w, (ymax - ymin) / img_h
           lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
       return lines
   ```

4. NEU-CLS/DET don't ship pixel-level segmentation masks. Either:
   - Generate weak masks from the bounding boxes (rectangle-fill -- coarse
     but workable for severity estimation), or
   - Hand-annotate a subset with a tool like CVAT/Labelme for a proper
     segmentation training set (this is genuinely how industrial teams
     bootstrap segmentation data -- annotate a few hundred, train a first
     U-Net, then use it to speed-assist annotating the rest).

5. Once your images sit in the layout above, every script in `ml/` works
   unchanged:

   ```bash
   python ml/models/classifier.py --data ./real_dataset --backbone resnet18 --epochs 20
   python ml/models/segmentation.py --data ./real_dataset --epochs 30
   python ml/models/detection.py train --data ./real_dataset/data.yaml --epochs 80
   ```

## Expanding beyond steel

The brief also mentions casting defects, weld defects, and corrosion/crack
datasets beyond NEU. The same directory contract applies to any of them:
convert labels to the format above and everything else -- training,
inference, severity estimation, the backend, the dashboard -- keeps
working. `ml/models/severity.py`'s crack/corrosion/porosity analyzers are
generic image-processing (skeletonization, connected components) and aren't
NEU-specific.

## Regenerating the synthetic set

```bash
python ml/data/synthetic_generator.py --out ./dataset --n-per-class 240
```

`--n-per-class` controls dataset size (240 -> 1,200 images across 5 classes,
70/15/15 train/val/test split). Increase it for more stable training curves;
the classical-CV fallback and the backend don't need this at all since they
run without any trained checkpoints.
