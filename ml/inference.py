"""
inference.py
------------
The single entry point the backend calls: `run_inspection(image_bgr)`.

Wires together every stage of the pipeline described in docs/ROADMAP.md:

    image
      -> classification (defect type)
      -> detection (bounding box)          } skipped in fallback mode --
      -> segmentation (pixel mask)         } classical CV produces its own
      -> severity estimation (ml/models/severity.py, always runs)
      -> explainability (Grad-CAM if deep models loaded)

Model backend selection is automatic and transparent:
  - If trained checkpoints exist under ml/checkpoints/ *and* torch is
    installed, the real deep-learning models are loaded and used.
  - Otherwise, ml/models/classical_fallback.py is used so the system is
    fully functional out of the box.

Every result reports which backend produced it (`model_backend` field) --
an inspection system should never quietly hide what's actually running.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ml.models import severity as severity_mod
from ml.models import classical_fallback

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"
CLASSES = ["normal", "crack", "scratch", "corrosion", "porosity"]

# Class names that mean "this part is fine". The synthetic dataset has one;
# NEU-DET has none, which is why _is_defect() also consults confidence.
NON_DEFECT_CLASSES = {"normal", "ok", "good", "defect_free", "no_defect"}

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def _drop_speckle(mask: np.ndarray, min_area_frac: float = 2e-4) -> np.ndarray:
    """Remove connected components too small to be a real defect.

    Single stray pixels scattered across the frame barely change the area
    percentage, but they wreck the bounding box: the box is the extent of the
    mask, so two specks in opposite corners produce a box covering the whole
    part. Dropping sub-threshold components keeps the box honest.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        return mask
    min_area = max(4, int(min_area_frac * mask.size))
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255
    return keep if keep.sum() else mask


@dataclass
class DefectResult:
    type: str
    confidence: float
    severity: str
    area_percentage: float
    bbox: dict  # {x, y, width, height} pixel space
    measurements: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "type": self.type,
            "confidence": round(self.confidence, 4),
            "severity": self.severity,
            "area_percentage": round(self.area_percentage, 2),
            "location": self.bbox,
            "measurements": self.measurements,
        }


@dataclass
class InspectionResult:
    status: str  # "DEFECTIVE" | "OK"
    defects: list
    model_backend: str
    processing_time_ms: float
    explainability: dict | None = None

    def to_dict(self):
        return {
            "status": self.status,
            "defects": [d.to_dict() for d in self.defects],
            "model_backend": self.model_backend,
            "processing_time_ms": round(self.processing_time_ms, 1),
            "explainability": self.explainability,
        }


class InspectionEngine:
    """Loaded once at backend startup (see backend/app/inference_service.py)."""

    def __init__(self, checkpoint_dir: str | Path = CHECKPOINT_DIR, device: str = "cpu",
                 defect_confidence_threshold: float = 0.5, cam_threshold: float = 0.45):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device
        self.defect_confidence_threshold = defect_confidence_threshold
        self.cam_threshold = cam_threshold
        self.mode = "classical_cv_fallback"
        # Human-readable identity of whatever is actually deciding. "deep_learning"
        # alone doesn't say *which* network -- and if you can't tell resnet18 from
        # efficientnet_b0 from the outside, you can't trust a comparison of results
        # taken a week apart.
        self.architecture = "opencv rule-based detectors"
        self.img_size = 224
        self.classifier = None
        self.classifier_classes = None
        self.classifier_backbone = None
        self.segmentation_model = None
        self.detector = None
        self._cam = None  # Grad-CAM instance, built once (it installs model hooks)
        self.checkpoint_file = None
        self._try_load_deep_models()

    def describe(self) -> dict:
        """Everything needed to identify what is actually running, for /health
        and the dashboard header."""
        from pathlib import Path as _Path
        components = ["classifier"] if self.classifier is not None else []
        if self.segmentation_model is not None:
            components.append("segmentation (U-Net)")
        if self.detector is not None:
            components.append("detection (YOLO)")
        return {
            "model_backend": self.mode,
            "architecture": self.architecture,
            "classes": list(self.classifier_classes) if self.classifier_classes else list(CLASSES),
            "input_size": self.img_size if self.mode == "deep_learning" else 224,
            "checkpoint": _Path(self.checkpoint_file).name if self.checkpoint_file else None,
            "localization": ("U-Net segmentation" if self.segmentation_model is not None
                             else "Grad-CAM gated pixel outliers" if self.mode == "deep_learning"
                             else "classical detector mask"),
            "loaded_components": components or ["classical detectors"],
            "torch_available": TORCH_AVAILABLE,
        }

    def _try_load_deep_models(self):
        if not TORCH_AVAILABLE:
            return
        cls_ckpt = self.checkpoint_dir / "classifier_best.pt"
        seg_ckpt = self.checkpoint_dir / "segmentation_best.pt"
        yolo_ckpt = self.checkpoint_dir / "yolo_defect_detection" / "weights" / "best.pt"

        if cls_ckpt.exists():
            from ml.models.classifier import load_classifier
            self.classifier, self.classifier_classes, self.classifier_backbone = load_classifier(
                str(cls_ckpt), self.device
            )
            # Match the resolution the model was trained at -- feeding a
            # 224-trained net 200px input (or vice versa) quietly costs accuracy.
            ckpt_meta = torch.load(cls_ckpt, map_location="cpu", weights_only=False)
            self.img_size = int(ckpt_meta.get("img_size", 224))
            self.mode = "deep_learning"
            self.architecture = self.classifier_backbone
            self.checkpoint_file = str(cls_ckpt)

        if seg_ckpt.exists():
            from ml.models.segmentation import load_segmentation_model
            self.segmentation_model = load_segmentation_model(str(seg_ckpt), self.device)

        if yolo_ckpt.exists():
            try:
                from ml.models.detection import YOLODetector
                self.detector = YOLODetector(str(yolo_ckpt))
            except RuntimeError:
                pass  # ultralytics not installed; still fine, classifier+segmentation cover a lot

    # -- deep-learning path -------------------------------------------------
    def _run_deep(self, image_bgr: np.ndarray) -> tuple[str, float, np.ndarray, dict | None]:
        from torchvision import transforms
        from ml.models.classifier import IMAGENET_MEAN, IMAGENET_STD
        from ml.models.gradcam import (GradCAM, default_target_layer,
                                        overlay_mask_and_heatmap)

        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        size = self.img_size
        tfm = transforms.Compose([
            transforms.ToPILImage(), transforms.Resize((size, size)),
            transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        tensor = tfm(img_rgb).unsqueeze(0).to(self.device)

        # Built once and reused: GradCAM registers forward/backward hooks on the
        # model, so constructing it per request would pile up duplicate hooks.
        if self._cam is None:
            self._cam = GradCAM(
                self.classifier, default_target_layer(self.classifier, self.classifier_backbone)
            )
        heatmap, class_idx, confidence = self._cam(tensor)
        label = self.classifier_classes[class_idx]

        mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
        explainability = None
        if self._is_defect(label, confidence):
            if self.segmentation_model is not None:
                seg_tensor = torch.from_numpy(
                    cv2.resize(img_rgb, (size, size)).astype(np.float32) / 255.0
                ).permute(2, 0, 1).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    logits = self.segmentation_model(seg_tensor)
                    probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
                mask = (probs > 0.5).astype(np.uint8) * 255
                mask = cv2.resize(mask, (image_bgr.shape[1], image_bgr.shape[0]))
            else:
                mask = self._cam_gated_mask(image_bgr, heatmap)

            # Mask first, then the overlay -- the picture shown to the operator
            # outlines the pixels that were actually measured, with the heatmap
            # only as faint context. Rendered at the source image's own
            # resolution so the dashboard can toggle without the frame resizing.
            overlay = overlay_mask_and_heatmap(image_bgr, heatmap, mask)
            ok, buf = cv2.imencode(".png", overlay)
            import base64
            explainability = {
                "method": "Grad-CAM + measured region",
                "description": "Outlined in yellow: the pixels measured for area and severity. "
                               "The blue-to-red tint underneath is the Grad-CAM attention map "
                               "showing where the model looked.",
                "overlay_png_base64": base64.b64encode(buf).decode() if ok else None,
            }

        return label, confidence, mask, explainability

    def _cam_gated_mask(self, image_bgr: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
        """Turn a coarse Grad-CAM heatmap into a pixel-precise defect mask.

        With no trained segmenter, the obvious move is to threshold the CAM --
        but layer4 of a ResNet produces a 7x7 map, so upsampled it covers a
        third of the image and every part grades 'high' severity.

        So the two signals are combined instead. The CAM says *where* the model
        looked (semantic, coarse); a median/MAD outlier threshold says *which
        pixels* actually deviate from the surface (precise, class-blind). Their
        intersection is a mask that is both in the right place and tight to the
        real defect. If the intersection comes back empty -- a defect the
        low-level filter can't see -- fall back to the CAM region alone rather
        than reporting nothing.
        """
        height, width = image_bgr.shape[:2]
        cam_full = cv2.resize(heatmap.astype(np.float32), (width, height))
        cam_region = (cam_full > self.cam_threshold).astype(np.uint8) * 255

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gated = cv2.bitwise_and(classical_fallback.salient_pixel_mask(gray), cam_region)

        # Low-contrast textures (crazing especially) barely register against the
        # background, so the default sensitivity returns almost nothing and the
        # reported area collapses toward zero. When the mask covers an
        # implausibly small slice of the region the model is pointing at, retry
        # more sensitively rather than under-reporting the defect.
        region_area = max(int((cam_region > 0).sum()), 1)
        for k in (2.4, 1.8):
            if gated.sum() // 255 >= 0.02 * region_area:
                break
            retry = classical_fallback.salient_pixel_mask(gray, k=k)
            gated = cv2.bitwise_and(retry, cam_region)

        gated = _drop_speckle(gated)
        if gated.sum() == 0:
            return cam_region
        return gated

    def _is_defect(self, label: str, confidence: float) -> bool:
        """Pass/fail decision.

        Datasets that carry an explicit defect-free class (the synthetic set has
        'normal') decide this by label. NEU-DET does not -- every one of its six
        classes is a defect, so a model trained on it can never predict 'pass'.
        For those, an uncertain prediction is treated as a pass: below
        `defect_confidence_threshold` the system declines to call the part
        defective rather than inventing a verdict it can't support.
        """
        if label in NON_DEFECT_CLASSES:
            return False
        return confidence >= self.defect_confidence_threshold

    # -- classical fallback path --------------------------------------------
    def _run_classical(self, image_bgr: np.ndarray) -> tuple[str, float, np.ndarray, dict | None]:
        candidate = classical_fallback.classify_and_localize(image_bgr)
        mask_full = cv2.resize(candidate.mask, (image_bgr.shape[1], image_bgr.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
        explainability = None
        if candidate.label != "normal":
            overlay = image_bgr.copy()
            colored = np.zeros_like(overlay)
            colored[:, :, 2] = mask_full  # highlight in red channel
            overlay = cv2.addWeighted(overlay, 0.7, colored, 0.6, 0)
            ok, buf = cv2.imencode(".png", overlay)
            import base64
            explainability = {
                "method": "classical-CV region highlight",
                "description": "Highlights the pixels the classical detector flagged as defective "
                               "(train the deep models for true Grad-CAM attribution).",
                "overlay_png_base64": base64.b64encode(buf).decode() if ok else None,
            }
        return candidate.label, candidate.confidence, mask_full, explainability

    def run(self, image_bgr: np.ndarray) -> InspectionResult:
        t0 = time.time()
        if self.mode == "deep_learning" and self.classifier is not None:
            label, confidence, mask, explainability = self._run_deep(image_bgr)
        else:
            label, confidence, mask, explainability = self._run_classical(image_bgr)

        defects = []
        if self._is_defect(label, confidence):
            report = severity_mod.estimate_severity(label, mask)
            ys, xs = np.where(mask > 0)
            if len(xs) > 0:
                bbox = {"x": int(xs.min()), "y": int(ys.min()),
                        "width": int(xs.max() - xs.min() + 1), "height": int(ys.max() - ys.min() + 1)}
            else:
                bbox = {"x": 0, "y": 0, "width": 0, "height": 0}
            defects.append(DefectResult(
                type=label, confidence=confidence, severity=report.severity,
                area_percentage=report.area_percentage, bbox=bbox, measurements=report.measurements,
            ))

        status = "DEFECTIVE" if defects else "OK"
        return InspectionResult(
            status=status, defects=defects, model_backend=self.mode,
            processing_time_ms=(time.time() - t0) * 1000, explainability=explainability,
        )


_engine: InspectionEngine | None = None


def get_engine() -> InspectionEngine:
    global _engine
    if _engine is None:
        _engine = InspectionEngine()
    return _engine


def run_inspection(image_bgr: np.ndarray) -> InspectionResult:
    return get_engine().run(image_bgr)
