"""
classical_fallback.py
----------------------
A dependency-light (OpenCV + scikit-image + NumPy only, no PyTorch required)
defect detector. It exists for two reasons:

1. It lets the *entire system* -- backend API, database, dashboard, history,
   analytics -- run and be demoed today, without requiring a GPU or a
   multi-hour training run first.
2. It documents, in code, the classical-image-processing intuition
   (thresholding, morphology, connected components, Hough lines) that the
   deep models in classifier.py / detection.py / segmentation.py are
   ultimately learning a more robust, generalizable version of.

`inference.py` prefers trained deep-learning checkpoints when present
(see ml/checkpoints/) and transparently falls back to this module when they
are not -- so switching to the trained models later requires no changes to
the backend or frontend.

Detection strategy (per class)
-------------------------------
crack:      dark, thin, branching structures -> adaptive threshold + Canny,
            keep thin high-eccentricity dark components, confirm via
            skeleton branch count
scratch:    bright, thin, straight structures -> Hough line transform on
            bright residual after background flattening
corrosion:  hue in the rust/brown range (HSV) with material-like blob shape
porosity:   many small dark near-circular blobs clustered together
normal:     none of the above pass their confidence threshold
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize
from skimage.measure import label as cc_label, regionprops

CLASSES = ["normal", "crack", "scratch", "corrosion", "porosity"]


@dataclass
class DetectionCandidate:
    label: str
    confidence: float
    mask: np.ndarray
    bbox_xywh: tuple  # pixel-space (x, y, w, h) of the bounding box


def _flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """Remove smooth shading/vignette so defects stand out from lighting."""
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=15)
    flat = cv2.subtract(gray.astype(np.int16), background.astype(np.int16))
    return flat


def _robust_threshold_mask(flat: np.ndarray, direction: str, k: float = 5.0) -> np.ndarray:
    """Flag pixels that are statistically significant outliers in `flat`,
    using a median/MAD-based robust estimate of background noise instead of
    Otsu -- Otsu always finds *some* split even on pure noise (defect-free
    surfaces), which produces false positives on normal components.

    direction: 'dark' flags pixels significantly below background,
               'bright' flags pixels significantly above background.
    """
    med = np.median(flat)
    mad = np.median(np.abs(flat - med)) + 1e-6
    robust_std = 1.4826 * mad
    threshold = k * robust_std
    if direction == "dark":
        return ((med - flat) > threshold).astype(np.uint8) * 255
    return ((flat - med) > threshold).astype(np.uint8) * 255


def _bbox_from_mask(mask: np.ndarray) -> tuple:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def _detect_crack(gray: np.ndarray) -> DetectionCandidate:
    flat = _flatten_illumination(gray)
    th = _robust_threshold_mask(flat, direction="dark", k=4.2)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    labeled = cc_label(th > 0)
    # merge all qualifying thin/elongated components into one mask (a crack
    # is often several skeleton-broken segments, not one blob)
    combined = np.zeros_like(th)
    total_elongated_area = 0
    for r in regionprops(labeled):
        if r.area < 15:
            continue
        elongation = r.axis_major_length / max(r.axis_minor_length, 1e-3)
        if r.eccentricity > 0.85 and elongation > 2.5:
            combined[labeled == r.label] = 255
            total_elongated_area += r.area
    if total_elongated_area < 20:
        return DetectionCandidate("crack", 0.0, np.zeros_like(gray), (0, 0, 0, 0))

    skel = skeletonize(combined > 0)
    skel_len = int(skel.sum())
    branches = _count_branches(skel)
    # confidence grows with skeleton length (longer thin dark path = more
    # crack-like, less likely to be a couple of noise pixels) and branching
    length_term = min(0.35, skel_len / 150 * 0.35)
    branch_term = min(0.12, branches * 0.03)
    conf = float(min(0.97, 0.45 + length_term + branch_term))
    return DetectionCandidate("crack", conf, combined, _bbox_from_mask(combined))


def _count_branches(skel: np.ndarray) -> int:
    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
    nb = cv2.filter2D(skel.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    return int(np.sum((nb >= 13) & skel))


def _detect_scratch(gray: np.ndarray) -> DetectionCandidate:
    flat = _flatten_illumination(gray)
    th = _robust_threshold_mask(flat, direction="bright", k=4.2)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    if th.sum() == 0:
        return DetectionCandidate("scratch", 0.0, np.zeros_like(gray), (0, 0, 0, 0))

    lines = cv2.HoughLinesP(th, 1, np.pi / 180, threshold=20,
                             minLineLength=int(gray.shape[0] * 0.3), maxLineGap=4)
    mask = np.zeros_like(gray)
    if lines is None:
        return DetectionCandidate("scratch", 0.0, mask, (0, 0, 0, 0))

    # OpenCV 4 returns (N, 1, 4) here and OpenCV 5 returns (N, 4); flattening to
    # (N, 4) unpacks correctly under both.
    lines = np.asarray(lines).reshape(-1, 4)

    lengths = []
    for x1, y1, x2, y2 in lines:
        cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 3, cv2.LINE_AA)
        lengths.append(np.hypot(float(x2 - x1), float(y2 - y1)))

    mask = cv2.bitwise_and(mask, mask, mask=th)  # keep only where actually bright
    if mask.sum() == 0:
        return DetectionCandidate("scratch", 0.0, np.zeros_like(gray), (0, 0, 0, 0))

    max_len = max(lengths)
    conf = float(min(0.96, 0.5 + (max_len / gray.shape[0]) * 0.45))
    return DetectionCandidate("scratch", conf, mask, _bbox_from_mask(mask))


def _detect_corrosion(bgr: np.ndarray) -> DetectionCandidate:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # rust/brown/orange hue band
    lower = np.array([5, 60, 60])
    upper = np.array([25, 255, 220])
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    area = int((mask > 0).sum())
    if area < 40:
        return DetectionCandidate("corrosion", 0.0, np.zeros(bgr.shape[:2], np.uint8), (0, 0, 0, 0))

    coverage = area / (bgr.shape[0] * bgr.shape[1])
    conf = float(min(0.95, 0.55 + coverage * 4))
    return DetectionCandidate("corrosion", conf, mask, _bbox_from_mask(mask))


def _detect_porosity(gray: np.ndarray) -> DetectionCandidate:
    flat = _flatten_illumination(gray)
    th = _robust_threshold_mask(flat, direction="dark", k=4.2)
    labeled = cc_label(th > 0)
    mask = np.zeros_like(th)
    n_small_round = 0
    for r in regionprops(labeled):
        # small + round distinguishes pores from thin elongated cracks
        elongation = r.axis_major_length / max(r.axis_minor_length, 1e-3)
        if 3 <= r.area <= 100 and r.eccentricity < 0.8 and elongation < 2.5:
            mask[labeled == r.label] = 255
            n_small_round += 1

    # porosity is defined by *many* small pores clustered together, not one
    if n_small_round < 10:
        return DetectionCandidate("porosity", 0.0, np.zeros_like(gray), (0, 0, 0, 0))

    conf = float(min(0.95, 0.55 + min(n_small_round, 40) / 40 * 0.4))
    return DetectionCandidate("porosity", conf, mask, _bbox_from_mask(mask))


def salient_pixel_mask(gray: np.ndarray, k: float = 3.0) -> np.ndarray:
    """Pixels that deviate from the local background in *either* direction,
    with no opinion about which defect class they belong to.

    Used by the deep-learning path in ml/inference.py. Grad-CAM knows *where*
    a defect is but only at feature-map resolution, so thresholding it alone
    produces a blob covering a third of the image -- which would grade every
    part 'high' severity. This supplies the missing half: precise pixel
    evidence, which the CAM then gates by location. Lower k than the
    classifying detectors use (3.0 vs 4.2) because the CAM is already
    restricting *where* these pixels count.
    """
    flat = _flatten_illumination(gray)
    dark = _robust_threshold_mask(flat, direction="dark", k=k)
    bright = _robust_threshold_mask(flat, direction="bright", k=k)
    mask = cv2.bitwise_or(dark, bright)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def classify_and_localize(image_bgr: np.ndarray) -> DetectionCandidate:
    """Run all detectors and return the highest-confidence candidate, or a
    'normal' verdict if nothing crosses threshold."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (224, 224)) if gray.shape[:2] != (224, 224) else gray
    bgr = cv2.resize(image_bgr, (224, 224)) if image_bgr.shape[:2] != (224, 224) else image_bgr

    candidates = [
        _detect_crack(gray),
        _detect_scratch(gray),
        _detect_corrosion(bgr),
        _detect_porosity(gray),
    ]
    best = max(candidates, key=lambda c: c.confidence)

    CONF_THRESHOLD = 0.5
    if best.confidence < CONF_THRESHOLD:
        return DetectionCandidate("normal", float(1.0 - max(c.confidence for c in candidates)),
                                   np.zeros_like(gray), (0, 0, 0, 0))
    return best
