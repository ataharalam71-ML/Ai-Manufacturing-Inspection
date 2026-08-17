"""
evaluation.py
-------------
Metrics beyond bare accuracy (docs/ROADMAP.md item 10):

  classification : precision, recall, F1 (per-class + macro), confusion matrix
  detection      : IoU, and a hook for mAP@50 / mAP@50:95 (via ultralytics'
                   own `.val()` -- see ml/models/detection.evaluate)
  segmentation   : IoU, Dice coefficient

Also computes a recall-weighted score that treats missed defects (false
negatives) as worse than false alarms -- in industrial inspection, letting a
cracked component through the line is a materially different failure mode
than an extra manual recheck. This is a deliberate evaluation choice, not
just an accuracy number (see docs/ROADMAP.md item 10 and the README).

Run against the classical-CV fallback + synthetic test set as a smoke test:
    python -m ml.evaluation --data ./dataset
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np


def confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> np.ndarray:
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    return cm


def classification_report(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels)
    report = {}
    for i, label in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        report[label] = {"precision": round(precision, 4), "recall": round(recall, 4),
                          "f1": round(f1, 4), "support": int(cm[i, :].sum())}

    accuracy = float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0
    macro_precision = float(np.mean([v["precision"] for v in report.values()]))
    macro_recall = float(np.mean([v["recall"] for v in report.values()]))
    macro_f1 = float(np.mean([v["f1"] for v in report.values()]))

    return {
        "per_class": report,
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }


def defect_recall_priority_score(y_true: list[str], y_pred: list[str], normal_label: str = "normal",
                                  miss_penalty: float = 3.0) -> dict:
    """A missed defect (true=defective, pred=normal) is penalized `miss_penalty`x
    harder than a false alarm (true=normal, pred=defective), reflecting that
    a crack reaching the field is worse than an extra manual recheck.
    Returns the false-negative rate on defective parts specifically, since
    that's the number that matters most for line safety."""
    defective_true = [(t, p) for t, p in zip(y_true, y_pred) if t != normal_label]
    if not defective_true:
        return {"defect_recall": None, "false_negative_rate": None, "n_defective": 0}
    missed = sum(1 for t, p in defective_true if p == normal_label)
    n = len(defective_true)
    fn_rate = missed / n
    weighted_cost = missed * miss_penalty
    return {
        "defect_recall": round(1 - fn_rate, 4),
        "false_negative_rate": round(fn_rate, 4),
        "n_defective": n,
        "n_missed": missed,
        "weighted_miss_cost": weighted_cost,
        "note": f"Missed defects weighted {miss_penalty}x a false alarm -- "
                "tune miss_penalty to your line's actual cost of escape vs. recheck.",
    }


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a, b = mask_a > 0, mask_b > 0
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(intersection / union) if union > 0 else (1.0 if intersection == 0 else 0.0)


def dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a, b = mask_a > 0, mask_b > 0
    intersection = np.logical_and(a, b).sum()
    denom = a.sum() + b.sum()
    return float(2 * intersection / denom) if denom > 0 else 1.0


def expected_calibration_error(confidences: list[float], correct: list[bool], n_bins: int = 10) -> dict:
    """Is a stated confidence of 0.9 actually right 90% of the time?

    Accuracy alone says nothing about whether the confidence number can be
    trusted, and this system *shows that number to an operator* -- so it has to
    be evaluated too. Predictions are bucketed by confidence; within each bucket
    the gap between mean confidence and actual accuracy is the calibration
    error. ECE is the sample-weighted mean of those gaps: 0 is perfect, and a
    large positive gap means the model is overconfident.
    """
    confidences, correct = np.asarray(confidences, float), np.asarray(correct, bool)
    if len(confidences) == 0:
        return {"ece": None, "bins": []}

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidences > lo) & (confidences <= hi)
        if not in_bin.any():
            continue
        weight = in_bin.mean()
        avg_conf = float(confidences[in_bin].mean())
        accuracy = float(correct[in_bin].mean())
        ece += weight * abs(avg_conf - accuracy)
        bins.append({"range": f"{lo:.1f}-{hi:.1f}", "n": int(in_bin.sum()),
                     "avg_confidence": round(avg_conf, 4), "accuracy": round(accuracy, 4),
                     "gap": round(avg_conf - accuracy, 4)})

    return {
        "ece": round(float(ece), 4),
        "mean_confidence_when_correct": round(float(confidences[correct].mean()), 4) if correct.any() else None,
        "mean_confidence_when_wrong": round(float(confidences[~correct].mean()), 4) if (~correct).any() else None,
        "bins": bins,
    }


def model_complexity(model, checkpoint_path: str | None = None) -> dict:
    """Parameter counts and on-disk size.

    Belongs in an evaluation report because accuracy alone can't justify a model
    choice: two networks at identical accuracy are not equivalent if one is
    twice the parameters and twice the latency. On an edge device beside a
    production line, size and speed are the deciding constraints.
    """
    import os
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buffers = sum(b.numel() for b in model.buffers())
    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "buffer_elements": int(buffers),
        "parameters_millions": round(total / 1e6, 2),
        # fp32 weights held in memory, distinct from the checkpoint on disk
        "weights_memory_mb": round(total * 4 / 1024 / 1024, 2),
        "checkpoint_mb": (round(os.path.getsize(checkpoint_path) / 1024 / 1024, 2)
                          if checkpoint_path and os.path.exists(checkpoint_path) else None),
    }


def measure_latency(model, img_size: int, device: str = "cpu",
                    runs: int = 40, warmup: int = 5) -> dict:
    """Per-image forward-pass latency, reported as a distribution.

    A mean alone hides the tail, and a line running at fixed takt time is sized
    by its worst case, not its average -- so p50/p95/max are reported too. The
    warm-up runs are discarded: the first passes through a freshly loaded model
    pay allocator and kernel-selection costs that never recur.
    """
    import time
    import torch

    x = torch.randn(1, 3, img_size, img_size, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        samples = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            samples.append((time.perf_counter() - t0) * 1000)

    samples.sort()
    return {
        "mean_ms": round(float(np.mean(samples)), 2),
        "p50_ms": round(samples[len(samples) // 2], 2),
        "p95_ms": round(samples[int(len(samples) * 0.95) - 1], 2),
        "min_ms": round(samples[0], 2),
        "max_ms": round(samples[-1], 2),
        "throughput_img_per_s": round(1000 / float(np.mean(samples)), 1),
        "device": device,
        "batch_size": 1,
    }


def evaluate_classifier(data_dir: str, checkpoint_path: str, split: str = "test",
                        device: str = "cpu") -> dict:
    """Full report for a trained classifier on a held-out split."""
    import time
    import torch
    from torchvision import transforms
    from PIL import Image
    from pathlib import Path
    from ml.models.classifier import load_classifier, IMAGENET_MEAN, IMAGENET_STD, IMAGE_SUFFIXES

    model, classes, backbone = load_classifier(checkpoint_path, device)
    img_size = int(torch.load(checkpoint_path, map_location="cpu",
                              weights_only=False).get("img_size", 224))
    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    directory = Path(data_dir) / split / "images"
    files = sorted(p for pattern in IMAGE_SUFFIXES for p in directory.glob(pattern))
    if not files:
        raise SystemExit(f"No images under {directory}")

    y_true, y_pred, confidences = [], [], []
    end_to_end = []
    with torch.no_grad():
        for path in files:
            t0 = time.perf_counter()
            tensor = tfm(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            probs = torch.softmax(model(tensor), dim=1)[0]
            end_to_end.append((time.perf_counter() - t0) * 1000)
            index = int(probs.argmax())
            y_true.append(path.stem.rsplit("_", 1)[0])
            y_pred.append(classes[index])
            confidences.append(float(probs[index]))

    report = classification_report(y_true, y_pred, classes)
    correct = [t == p for t, p in zip(y_true, y_pred)]
    report["calibration"] = expected_calibration_error(confidences, correct)
    report["complexity"] = model_complexity(model, checkpoint_path)
    report["latency"] = measure_latency(model, img_size, device)
    # Forward-pass latency is the model's cost; this is what a caller actually
    # waits for, decode and resize included.
    report["latency"]["end_to_end_mean_ms"] = round(float(np.mean(end_to_end)), 2)
    report["backbone"] = backbone
    report["input_size"] = img_size
    report["n_images"] = len(files)
    report["split"] = split
    return report


def classical_detection_rate(data_dir: str, split: str = "test") -> dict:
    """How often the classical engine flags a known-defective image as defective.

    Every NEU image contains a defect, so the label space doesn't line up with
    the classical engine's own four classes -- but the question that matters
    still does: does it catch the defect at all? This is the number the
    screenshots exposed, and the honest baseline to beat.
    """
    import cv2
    from pathlib import Path
    from ml.inference import InspectionEngine

    engine = InspectionEngine(checkpoint_dir="/nonexistent")  # force classical
    directory = Path(data_dir) / split / "images"
    files = sorted(p for p in directory.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})

    per_class, flagged_total = defaultdict(lambda: [0, 0]), 0
    for path in files:
        label = path.stem.rsplit("_", 1)[0]
        result = engine.run(cv2.imread(str(path)))
        flagged = result.status == "DEFECTIVE"
        per_class[label][0] += int(flagged)
        per_class[label][1] += 1
        flagged_total += int(flagged)

    return {
        "engine": engine.mode,
        "detection_rate": round(flagged_total / len(files), 4),
        "n_images": len(files),
        "per_class": {k: {"flagged": v[0], "total": v[1], "rate": round(v[0] / v[1], 4)}
                      for k, v in sorted(per_class.items())},
    }


def _print_report(title: str, report: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"  {'class':<18}{'precision':>11}{'recall':>9}{'f1':>8}{'n':>6}")
    for label, m in report["per_class"].items():
        print(f"  {label:<18}{m['precision']:>11.3f}{m['recall']:>9.3f}{m['f1']:>8.3f}{m['support']:>6}")
    print(f"  {'-' * 52}")
    print(f"  accuracy={report['accuracy']:.4f}   macro_f1={report['macro_f1']:.4f}"
          f"   macro_precision={report['macro_precision']:.4f}   macro_recall={report['macro_recall']:.4f}")

    cal = report.get("calibration")
    if cal and cal.get("ece") is not None:
        print(f"\n  Confidence calibration:")
        print(f"    ECE = {cal['ece']:.4f}   (0 = perfectly calibrated)")
        print(f"    mean confidence when correct = {cal['mean_confidence_when_correct']}")
        print(f"    mean confidence when wrong   = {cal['mean_confidence_when_wrong']}")

    cx = report.get("complexity")
    if cx:
        print(f"\n  Model complexity:")
        print(f"    backbone            = {report.get('backbone')} @ {report.get('input_size')}px")
        print(f"    total parameters    = {cx['total_parameters']:,}  ({cx['parameters_millions']} M)")
        print(f"    trainable           = {cx['trainable_parameters']:,}")
        print(f"    fp32 weights in RAM = {cx['weights_memory_mb']} MB")
        print(f"    checkpoint on disk  = {cx['checkpoint_mb']} MB")

    lat = report.get("latency")
    if lat:
        print(f"\n  Inference time ({lat['device']}, batch {lat['batch_size']}):")
        print(f"    forward pass  mean={lat['mean_ms']} ms  p50={lat['p50_ms']}  "
              f"p95={lat['p95_ms']}  min={lat['min_ms']}  max={lat['max_ms']}")
        print(f"    end-to-end    mean={lat['end_to_end_mean_ms']} ms  (decode + resize + forward)")
        print(f"    throughput    {lat['throughput_img_per_s']} images/sec")

    print(f"\n  Confusion matrix (rows = truth, cols = predicted):")
    labels = report["labels"]
    print("    " + "".join(f"{l[:7]:>9}" for l in labels))
    for label, row in zip(labels, report["confusion_matrix"]):
        print(f"  {label[:16]:<16}" + "".join(f"{v:>9}" for v in row))


def _smoke_test(data_dir: str):
    """Runs the classical-CV fallback classifier against the synthetic test
    split and prints a full report -- useful to sanity check the pipeline
    without needing trained deep-learning weights."""
    import cv2
    from pathlib import Path
    from ml.models.classical_fallback import classify_and_localize
    from ml.models import severity as severity_mod

    labels = ["normal", "crack", "scratch", "corrosion", "porosity"]
    y_true, y_pred = [], []
    seg_ious = []
    for label in labels:
        files = sorted((Path(data_dir) / "test" / "images").glob(f"{label}_*.png"))
        for f in files:
            img = cv2.imread(str(f))
            cand = classify_and_localize(img)
            y_true.append(label)
            y_pred.append(cand.label)
            if label != "normal":
                gt_mask = cv2.imread(str(Path(data_dir) / "test" / "masks" / f.name), cv2.IMREAD_GRAYSCALE)
                pred_mask = cv2.resize(cand.mask, (gt_mask.shape[1], gt_mask.shape[0]))
                seg_ious.append(iou(gt_mask, pred_mask))

    report = classification_report(y_true, y_pred, labels)
    priority = defect_recall_priority_score(y_true, y_pred)
    print("=== Classification report (classical-CV fallback) ===")
    for label, m in report["per_class"].items():
        print(f"  {label:10s} precision={m['precision']:.2f} recall={m['recall']:.2f} f1={m['f1']:.2f} n={m['support']}")
    print(f"  accuracy={report['accuracy']:.3f}  macro_f1={report['macro_f1']:.3f}")
    print("=== Recall-priority (cost of missing a real defect) ===")
    print(f"  defect_recall={priority['defect_recall']}  false_negative_rate={priority['false_negative_rate']}"
          f"  missed={priority['n_missed']}/{priority['n_defective']}")
    if seg_ious:
        print(f"=== Segmentation IoU (fallback mask vs. synthetic ground truth) ===")
        print(f"  mean IoU={np.mean(seg_ious):.3f}")
    return report, priority


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="./dataset", help="dataset root")
    parser.add_argument("--checkpoint", default=None,
                        help="trained classifier .pt -- evaluates the deep model instead of the smoke test")
    parser.add_argument("--split", default="test")
    parser.add_argument("--baseline", action="store_true",
                        help="also measure the classical engine's defect detection rate on the same split")
    args = parser.parse_args()
    import sys
    sys.path.insert(0, ".")

    if args.checkpoint:
        report = evaluate_classifier(args.data, args.checkpoint, args.split)
        _print_report(f"Deep classifier -- {args.data} [{args.split}] n={report['n_images']}", report)

        if args.baseline:
            baseline = classical_detection_rate(args.data, args.split)
            print(f"\n=== Baseline: classical engine on the same {baseline['n_images']} images ===")
            print(f"  Every image is defective, so this is pure defect recall.")
            print(f"  {'class':<18}{'flagged':>9}{'total':>7}{'rate':>8}")
            for label, m in baseline["per_class"].items():
                print(f"  {label:<18}{m['flagged']:>9}{m['total']:>7}{m['rate']:>8.3f}")
            print(f"  {'-' * 42}")
            print(f"  overall detection rate = {baseline['detection_rate']:.4f}")
            print(f"\n  Deep classifier accuracy on the same images = {report['accuracy']:.4f}")
    else:
        _smoke_test(args.data)
