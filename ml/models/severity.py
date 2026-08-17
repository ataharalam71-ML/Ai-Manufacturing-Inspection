"""
severity.py
-----------
Turns a binary defect segmentation mask into the kind of quantitative,
metallurgy-informed measurements a real inspection report would contain,
instead of a bare "defect detected" flag.

General measure (all defect types):
    area_fraction   -> % of the component surface affected
    severity_bucket -> low / medium / high, derived from area_fraction

Defect-specific measures:
    crack:      length_px, mean_width_px, orientation_deg, branch_points,
                branch_density
    corrosion:  coverage_percentage, n_regions, largest_region_px
    porosity:   pore_count, avg_pore_diameter_px, pore_density_per_mm2,
                size_std_px (distribution spread)
    scratch:    length_px, mean_width_px, orientation_deg

These are computed with classical image processing (skimage/opencv) so they
run on top of *any* upstream segmentation source -- a trained U-Net/YOLO-seg
mask, or (for local demo purposes) the classical-CV fallback detector in
ml/models/classical_fallback.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.morphology import skeletonize
from skimage.measure import label as cc_label, regionprops


SEVERITY_THRESHOLDS = {
    "low": 0.02,     # <= 2%
    "medium": 0.10,  # <= 10%
    # > 10% -> high
}


def severity_bucket(area_fraction: float) -> str:
    if area_fraction <= SEVERITY_THRESHOLDS["low"]:
        return "low"
    if area_fraction <= SEVERITY_THRESHOLDS["medium"]:
        return "medium"
    return "high"


@dataclass
class SeverityReport:
    defect_type: str
    area_fraction: float
    area_percentage: float
    severity: str
    measurements: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "defect_type": self.defect_type,
            "area_percentage": round(self.area_percentage, 2),
            "severity": self.severity,
            "measurements": self.measurements,
        }


def _skeleton_length_and_width(mask: np.ndarray) -> tuple[float, float, float, int]:
    """Estimate a thin defect's centerline length, mean width, and branch count.

    Approach: skeletonize the mask (thins it to a 1px-wide centerline), then
    - length ~= number of skeleton pixels (path length approximation)
    - width  ~= area / length  (area = original mask pixel count)
    - branch points: skeleton pixels with 3+ neighbours (where cracks fork)
    - orientation: PCA principal axis angle of the mask's foreground pixels
    """
    if mask.sum() == 0:
        return 0.0, 0.0, 0.0, 0

    skel = skeletonize(mask > 0)
    length_px = float(skel.sum())
    area_px = float((mask > 0).sum())
    width_px = area_px / length_px if length_px > 0 else 0.0

    # Branch point detection: count skeleton pixels with >=3 skeleton neighbours
    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
    neighbour_count = cv2.filter2D(skel.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    branch_points = int(np.sum((neighbour_count >= 13) & skel))  # 10 (self) + >=3 neighbours

    ys, xs = np.where(mask > 0)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    orientation_deg = 0.0
    if len(pts) >= 2:
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, np.argmax(eigvals)]
        orientation_deg = float(math.degrees(math.atan2(principal[1], principal[0])) % 180)

    return length_px, width_px, orientation_deg, branch_points


def analyze_crack(mask: np.ndarray) -> dict:
    length_px, width_px, orientation_deg, branches = _skeleton_length_and_width(mask)
    length_mm_hint = "set PIXELS_PER_MM in config for physical units"
    return {
        "length_px": round(length_px, 1),
        "mean_width_px": round(width_px, 2),
        "orientation_deg": round(orientation_deg, 1),
        "branch_points": branches,
        "branch_density_per_100px": round(branches / max(length_px, 1) * 100, 3),
        "note": length_mm_hint,
    }


def analyze_scratch(mask: np.ndarray) -> dict:
    length_px, width_px, orientation_deg, _ = _skeleton_length_and_width(mask)
    return {
        "length_px": round(length_px, 1),
        "mean_width_px": round(width_px, 2),
        "orientation_deg": round(orientation_deg, 1),
    }


def analyze_corrosion(mask: np.ndarray) -> dict:
    labeled = cc_label(mask > 0)
    regions = regionprops(labeled)
    region_areas = sorted([r.area for r in regions], reverse=True)
    total_area = float((mask > 0).sum())
    return {
        "n_regions": len(regions),
        "largest_region_px": int(region_areas[0]) if region_areas else 0,
        "mean_region_px": round(float(np.mean(region_areas)), 1) if region_areas else 0.0,
        "coverage_percentage": round(total_area / mask.size * 100, 2),
    }


def analyze_porosity(mask: np.ndarray) -> dict:
    labeled = cc_label(mask > 0)
    regions = regionprops(labeled)
    diameters = [2 * math.sqrt(r.area / math.pi) for r in regions]
    return {
        "pore_count": len(regions),
        "avg_pore_diameter_px": round(float(np.mean(diameters)), 2) if diameters else 0.0,
        "diameter_std_px": round(float(np.std(diameters)), 2) if diameters else 0.0,
        "pore_density_per_1k_px2": round(len(regions) / mask.size * 1000, 4),
    }


_ANALYZERS = {
    "crack": analyze_crack,
    "scratch": analyze_scratch,
    "corrosion": analyze_corrosion,
    "porosity": analyze_porosity,
}

# The four analyzers above are named for the synthetic class scheme, but what
# they actually measure is defect *morphology*: a thin branching path, a thin
# straight path, a set of blobs, or a population of small round voids. Mapping
# the six NEU-DET classes onto that morphology is what lets the same
# measurement code serve either dataset.
#
#   crazing         -> fine branching crack network        -> crack analyzer
#   scratches       -> long thin surface line              -> scratch analyzer
#   pitted_surface  -> population of small round pits       -> porosity analyzer
#   inclusion       -> embedded foreign-material patches    -> region analyzer
#   patches         -> irregular surface patches            -> region analyzer
#   rolled-in_scale -> scale pressed in during rolling      -> region analyzer
_ANALYZER_ALIASES = {
    "crazing": "crack",
    "scratches": "scratch",
    "pitted_surface": "porosity",
    "inclusion": "corrosion",
    "patches": "corrosion",
    "rolled-in_scale": "corrosion",
}


def resolve_analyzer(defect_type: str):
    """Return the measurement function for a defect type, following aliases."""
    key = _ANALYZER_ALIASES.get(defect_type, defect_type)
    return _ANALYZERS.get(key)


def estimate_severity(defect_type: str, mask: np.ndarray) -> SeverityReport:
    """Main entry point: mask is a 2D binary/grayscale array, same size as the
    input image, where non-zero pixels belong to the defect."""
    mask_bin = (mask > 0).astype(np.uint8)
    area_fraction = float(mask_bin.sum() / mask_bin.size) if mask_bin.size else 0.0
    measurements = {}
    analyzer = resolve_analyzer(defect_type)
    if analyzer is not None and mask_bin.sum() > 0:
        measurements = analyzer(mask_bin)

    return SeverityReport(
        defect_type=defect_type,
        area_fraction=area_fraction,
        area_percentage=area_fraction * 100,
        severity=severity_bucket(area_fraction),
        measurements=measurements,
    )
