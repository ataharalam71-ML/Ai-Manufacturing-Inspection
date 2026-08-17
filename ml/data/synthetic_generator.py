"""
synthetic_generator.py
-----------------------
Procedurally generates synthetic steel/metal surface images with realistic-looking
defects (crack, scratch, corrosion, porosity) plus matching:
  - classification label
  - YOLO-format detection bounding box(es)
  - binary segmentation mask

Why this exists
----------------
The reference project is built around the NEU Surface Defect Dataset (steel
crazing / inclusion / patches / pitted surface / rolled-in scale / scratches).
That dataset lives behind hosts this environment cannot reach. This generator
produces a drop-in-compatible dataset (same directory layout, same label
format) so the full pipeline -- classifier, detector, segmenter, severity
estimator, backend, dashboard -- can be built, run, and demoed end-to-end
right now. Swap it for the real NEU images later with zero code changes
elsewhere (see docs/DATASET.md).

Classes
-------
0: normal
1: crack
2: scratch
3: corrosion
4: porosity

Usage
-----
    python synthetic_generator.py --out ./dataset --n-per-class 240
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["normal", "crack", "scratch", "corrosion", "porosity"]
IMG_SIZE = 224


@dataclass
class DefectRecord:
    file_name: str
    label: str
    label_id: int
    bbox_xywh_norm: list  # [x_center, y_center, w, h] normalized, YOLO format
    area_fraction: float  # fraction of image area covered by the defect
    severity: str
    extra: dict


def _base_metal_surface(size: int, seed: int) -> np.ndarray:
    """Generate a plausible brushed-metal / rolled-steel background texture."""
    rng = np.random.default_rng(seed)
    base_gray = rng.integers(120, 160)
    img = np.full((size, size), base_gray, dtype=np.float32)

    # Directional brushed-metal streaks
    noise = rng.normal(0, 1, (size, size)).astype(np.float32)
    streaks = cv2.GaussianBlur(noise, (0, 0), sigmaX=6, sigmaY=0.6)
    streaks = (streaks - streaks.min()) / (streaks.max() - streaks.min() + 1e-6)
    img += (streaks - 0.5) * 22

    # Fine sensor-like grain
    grain = rng.normal(0, 4.0, (size, size))
    img += grain

    # Subtle low-frequency shading (uneven illumination, vignette)
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = rng.uniform(0.3, 0.7) * size, rng.uniform(0.3, 0.7) * size
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size * 0.9)
    img -= dist * rng.uniform(10, 25)

    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _draw_crack(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    size = img.shape[0]
    x, y = rng.integers(size * 0.15, size * 0.6), rng.integers(size * 0.15, size * 0.6)
    angle = rng.uniform(0, 2 * math.pi)
    length = rng.integers(int(size * 0.35), int(size * 0.85))
    n_segments = rng.integers(10, 22)
    thickness = rng.integers(1, 3)
    pts = [(x, y)]
    branches = []
    for i in range(n_segments):
        angle += rng.normal(0, 0.35)
        step = length / n_segments
        x = np.clip(x + step * math.cos(angle), 2, size - 3)
        y = np.clip(y + step * math.sin(angle), 2, size - 3)
        pts.append((x, y))
        if rng.random() < 0.18 and i > 3:
            branches.append((i, angle))
    pts = np.array(pts, dtype=np.int32)
    dark = int(rng.integers(20, 55))
    color = (dark, dark, dark)
    for i in range(len(pts) - 1):
        cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]), color, thickness, cv2.LINE_AA)
        cv2.line(mask, tuple(pts[i]), tuple(pts[i + 1]), 255, thickness + 1, cv2.LINE_AA)
    # branching sub-cracks (crack density / branching -> metallurgy signal)
    for idx, ang in branches:
        bx, by = pts[idx]
        blen = rng.integers(int(length * 0.1), int(length * 0.3))
        bx2 = np.clip(bx + blen * math.cos(ang + rng.uniform(-1, 1)), 2, size - 3)
        by2 = np.clip(by + blen * math.sin(ang + rng.uniform(-1, 1)), 2, size - 3)
        cv2.line(img, (int(bx), int(by)), (int(bx2), int(by2)), color, 1, cv2.LINE_AA)
        cv2.line(mask, (int(bx), int(by)), (int(bx2), int(by2)), 255, 2, cv2.LINE_AA)

    xs, ys = np.where(mask > 0)[1], np.where(mask > 0)[0]
    extra = {"n_branches": len(branches), "path_points": int(len(pts))}
    return xs, ys, extra


def _draw_scratch(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    size = img.shape[0]
    x1 = rng.integers(0, size)
    y1 = rng.integers(0, size)
    angle = rng.uniform(0, 2 * math.pi)
    length = rng.integers(int(size * 0.4), int(size * 0.95))
    x2 = int(np.clip(x1 + length * math.cos(angle), 0, size - 1))
    y2 = int(np.clip(y1 + length * math.sin(angle), 0, size - 1))
    thickness = rng.integers(1, 3)
    bright = int(rng.integers(190, 230))
    n_lines = rng.integers(1, 4)
    for i in range(n_lines):
        off = i * 2
        cv2.line(img, (x1 + off, y1), (x2 + off, y2), (bright, bright, bright), thickness, cv2.LINE_AA)
        cv2.line(mask, (x1 + off, y1), (x2 + off, y2), 255, thickness + 1, cv2.LINE_AA)
    xs, ys = np.where(mask > 0)[1], np.where(mask > 0)[0]
    return xs, ys, {"n_lines": int(n_lines)}


def _draw_corrosion(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    size = img.shape[0]
    cx, cy = rng.integers(size * 0.25, size * 0.75, size=2)
    n_blobs = rng.integers(6, 16)
    for _ in range(n_blobs):
        bx = int(np.clip(cx + rng.normal(0, size * 0.12), 5, size - 6))
        by = int(np.clip(cy + rng.normal(0, size * 0.12), 5, size - 6))
        r = int(rng.integers(4, int(size * 0.09)))
        overlay = img.copy()
        rust = (int(rng.integers(30, 70)), int(rng.integers(70, 120)), int(rng.integers(120, 175)))  # BGR rust tone
        cv2.circle(overlay, (bx, by), r, rust, -1, cv2.LINE_AA)
        alpha = rng.uniform(0.55, 0.85)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
        cv2.circle(mask, (bx, by), r, 255, -1, cv2.LINE_AA)
    # pitting texture inside corroded region
    pit_noise = rng.integers(0, 255, (size, size), dtype=np.uint8)
    pit_mask = (pit_noise > 245) & (mask > 0)
    img[pit_mask] = (img[pit_mask] * 0.6).astype(np.uint8)
    xs, ys = np.where(mask > 0)[1], np.where(mask > 0)[0]
    return xs, ys, {"n_blobs": int(n_blobs)}


def _draw_porosity(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    size = img.shape[0]
    region_x0, region_y0 = rng.integers(0, int(size * 0.4), size=2)
    region_size = rng.integers(int(size * 0.4), int(size * 0.75))
    n_pores = rng.integers(15, 45)
    pore_radii = []
    for _ in range(n_pores):
        px = int(np.clip(region_x0 + rng.uniform(0, region_size), 3, size - 4))
        py = int(np.clip(region_y0 + rng.uniform(0, region_size), 3, size - 4))
        r = int(rng.integers(1, 5))
        pore_radii.append(r)
        dark = int(rng.integers(15, 45))
        cv2.circle(img, (px, py), r, (dark, dark, dark), -1, cv2.LINE_AA)
        cv2.circle(mask, (px, py), r, 255, -1, cv2.LINE_AA)
    xs, ys = np.where(mask > 0)[1], np.where(mask > 0)[0]
    extra = {
        "n_pores": int(n_pores),
        "avg_pore_radius_px": float(np.mean(pore_radii)) if pore_radii else 0.0,
    }
    return xs, ys, extra


_DRAW_FNS = {
    "crack": _draw_crack,
    "scratch": _draw_scratch,
    "corrosion": _draw_corrosion,
    "porosity": _draw_porosity,
}


def _severity_from_fraction(frac: float) -> str:
    if frac <= 0.02:
        return "low"
    if frac <= 0.10:
        return "medium"
    return "high"


def generate_one(label: str, seed: int) -> tuple[np.ndarray, np.ndarray, DefectRecord]:
    rng = np.random.default_rng(seed)
    img = _base_metal_surface(IMG_SIZE, seed)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    extra = {}
    bbox = [0.5, 0.5, 0.0, 0.0]
    area_fraction = 0.0

    if label != "normal":
        xs, ys, extra = _DRAW_FNS[label](img, mask, rng)
        if len(xs) > 0:
            x0, x1_ = xs.min(), xs.max()
            y0, y1_ = ys.min(), ys.max()
            pad = 4
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1_, y1_ = min(IMG_SIZE - 1, x1_ + pad), min(IMG_SIZE - 1, y1_ + pad)
            bw, bh = (x1_ - x0), (y1_ - y0)
            bbox = [
                (x0 + bw / 2) / IMG_SIZE,
                (y0 + bh / 2) / IMG_SIZE,
                bw / IMG_SIZE,
                bh / IMG_SIZE,
            ]
            area_fraction = float((mask > 0).sum() / (IMG_SIZE * IMG_SIZE))

    # mild global JPEG-like/sensor noise for realism + augmentation robustness
    jpeg_noise = rng.normal(0, 2.5, img.shape)
    img = np.clip(img.astype(np.float32) + jpeg_noise, 0, 255).astype(np.uint8)

    rec = DefectRecord(
        file_name="",
        label=label,
        label_id=CLASSES.index(label),
        bbox_xywh_norm=[float(v) for v in bbox],
        area_fraction=area_fraction,
        severity=_severity_from_fraction(area_fraction),
        extra=extra,
    )
    return img, mask, rec


def build_dataset(out_dir: str, n_per_class: int, seed: int = 42):
    out = Path(out_dir)
    for split, frac in (("train", 0.7), ("val", 0.15), ("test", 0.15)):
        for sub in ("images", "masks", "labels_yolo"):
            (out / split / sub).mkdir(parents=True, exist_ok=True)

    manifest = []
    rng = random.Random(seed)
    counter = 0
    for label in CLASSES:
        indices = list(range(n_per_class))
        rng.shuffle(indices)
        n_train = int(n_per_class * 0.7)
        n_val = int(n_per_class * 0.15)
        for i, idx in enumerate(indices):
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            img, mask, rec = generate_one(label, seed=seed * 1000 + counter)
            fname = f"{label}_{idx:04d}.png"
            rec.file_name = fname
            cv2.imwrite(str(out / split / "images" / fname), img)
            cv2.imwrite(str(out / split / "masks" / fname), mask)

            # YOLO label file (class x_center y_center w h), empty file for 'normal'
            label_path = out / split / "labels_yolo" / (Path(fname).stem + ".txt")
            with open(label_path, "w") as f:
                if label != "normal":
                    # YOLO classes for detection exclude 'normal' -> shift ids by -1
                    det_class_id = CLASSES.index(label) - 1
                    x, y, w, h = rec.bbox_xywh_norm
                    f.write(f"{det_class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

            manifest.append({"split": split, **asdict(rec)})
            counter += 1

    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    # data.yaml for YOLO training (ultralytics format)
    det_classes = [c for c in CLASSES if c != "normal"]
    yaml_content = (
        f"path: {out.resolve()}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"test: test/images\n"
        f"names:\n" + "\n".join(f"  {i}: {c}" for i, c in enumerate(det_classes)) + "\n"
    )
    with open(out / "data.yaml", "w") as f:
        f.write(yaml_content)

    print(f"Generated {counter} images across {len(CLASSES)} classes at {out.resolve()}")
    return out / "manifest.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="./dataset", help="output directory")
    parser.add_argument("--n-per-class", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_dataset(args.out, args.n_per_class, args.seed)
