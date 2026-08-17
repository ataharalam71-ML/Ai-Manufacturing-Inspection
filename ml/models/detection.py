"""
detection.py
------------
Stage 3 of the pipeline (docs/ROADMAP.md): YOLO-based defect detection --
given an image, produce bounding boxes + class + confidence for each defect
found, e.g.:

    Crack      96%   bbox=(324,178,145,82)
    Scratch    91%   bbox=(50,60,200,12)

Thin wrapper around Ultralytics YOLO so the rest of the codebase (inference
pipeline, backend, dashboard) has one stable call surface regardless of the
exact YOLO version/config. `ml/data/synthetic_generator.py` already emits
YOLO-format labels (data.yaml + labels_yolo/*.txt) so training can start
immediately:

    python -m ml.models.detection train --data ../dataset/data.yaml --epochs 60

Requires: ultralytics (`pip install ultralytics`), which itself depends on
torch. Not run inside the authoring sandbox (see docs/DATASET.md for why);
the classical-CV fallback (ml/models/classical_fallback.py) additionally
returns a bounding box today so the backend works without this being trained
yet.
"""
from __future__ import annotations

import argparse

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False


DEFAULT_MODEL_SIZE = "yolov8n.pt"  # nano: fastest to train/iterate on; step up to s/m for accuracy


def train(data_yaml: str, epochs: int = 60, img_size: int = 224, out_dir: str = "../checkpoints",
          model_size: str = DEFAULT_MODEL_SIZE):
    if not ULTRALYTICS_AVAILABLE:
        raise RuntimeError("ultralytics is required. pip install ultralytics")
    model = YOLO(model_size)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        project=out_dir,
        name="yolo_defect_detection",
        patience=15,
    )
    # Ultralytics writes best.pt under <out_dir>/yolo_defect_detection/weights/best.pt
    return results


def evaluate(weights_path: str, data_yaml: str):
    """Returns mAP@50, mAP@50:95 and per-class metrics -- see docs/ROADMAP.md
    item 10 (object-detection evaluation)."""
    if not ULTRALYTICS_AVAILABLE:
        raise RuntimeError("ultralytics is required. pip install ultralytics")
    model = YOLO(weights_path)
    metrics = model.val(data=data_yaml)
    return {
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "per_class_map50": {name: float(v) for name, v in zip(metrics.names.values(), metrics.box.ap50)},
    }


class YOLODetector:
    """Loaded-once inference wrapper used by ml/inference.py."""

    def __init__(self, weights_path: str, conf_threshold: float = 0.35):
        if not ULTRALYTICS_AVAILABLE:
            raise RuntimeError("ultralytics is required. pip install ultralytics")
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold

    def predict(self, image_bgr):
        """Returns a list of dicts: {label, confidence, bbox_xywh (pixel space)}."""
        results = self.model.predict(image_bgr, conf=self.conf_threshold, verbose=False)[0]
        detections = []
        names = results.names
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "label": names[int(box.cls[0].item())],
                "confidence": float(box.conf[0].item()),
                "bbox_xywh": (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
            })
        return detections


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--data", required=True, help="path to data.yaml")
    p_train.add_argument("--epochs", type=int, default=60)
    p_train.add_argument("--imgsz", type=int, default=224)
    p_train.add_argument("--out", default="../checkpoints")
    p_train.add_argument("--model-size", default=DEFAULT_MODEL_SIZE)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--weights", required=True)
    p_eval.add_argument("--data", required=True)

    args = parser.parse_args()
    if args.command == "train":
        train(args.data, args.epochs, args.imgsz, args.out, args.model_size)
    elif args.command == "evaluate":
        print(evaluate(args.weights, args.data))
