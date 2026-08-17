"""
inference_service.py
---------------------
Bridges the FastAPI layer to the ml/ package. Loads the InspectionEngine
once (lazy singleton -- model weights, if any, are read from disk a single
time at process startup, not per-request) and handles turning raw uploaded
bytes into stored files + a structured API response.
"""
import base64
import sys
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np

from app.config import REPO_ROOT, UPLOAD_DIR, CHECKPOINT_DIR

# Make the top-level `ml` package importable regardless of the working
# directory uvicorn was launched from.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.inference import InspectionEngine  # noqa: E402

_engine: InspectionEngine | None = None
_active_model_id: str | None = None
_swap_lock = threading.Lock()

# Every sibling directory of the configured checkpoint dir is a candidate model
# home, which is what `ml/cmp_resnet34/` and `ml/cmp_effnet/` are.
MODELS_ROOT = CHECKPOINT_DIR.parent
CLASSICAL_ID = "classical"


def discover_models() -> dict[str, Path]:
    """Map a short id -> the directory holding that model's classifier_best.pt.

    Ids are directory names, never paths supplied by a caller. Switching models
    means loading a pickle through torch.load, so accepting an arbitrary path
    over HTTP would be remote code execution; restricting the API to keys of
    this dict keeps the filesystem out of the request.
    """
    found: dict[str, Path] = {}
    if not MODELS_ROOT.is_dir():
        return found
    for directory in sorted(MODELS_ROOT.iterdir()):
        if directory.is_dir() and (directory / "classifier_best.pt").is_file():
            found[directory.name] = directory
    return found


_meta_cache: dict[str, dict] = {}


def model_metadata(model_id: str, directory: Path) -> dict:
    """Backbone/classes for the picker. Cached -- reading it means loading a
    40-80 MB checkpoint, which is far too slow to redo on every page load."""
    checkpoint = directory / "classifier_best.pt"
    key = f"{model_id}:{checkpoint.stat().st_mtime_ns}"
    if key not in _meta_cache:
        try:
            import torch
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
            _meta_cache[key] = {
                "architecture": ckpt.get("backbone", "unknown"),
                "classes": list(ckpt.get("classes", [])),
                "input_size": int(ckpt.get("img_size", 224)),
            }
        except Exception as exc:  # unreadable/corrupt checkpoint shouldn't 500 the list
            _meta_cache[key] = {"architecture": "unreadable", "classes": [],
                                "input_size": 0, "error": str(exc)}
    return _meta_cache[key]


def list_models() -> list[dict]:
    """Everything selectable, including the no-checkpoint classical engine."""
    active = get_active_model_id()
    entries = [{
        "id": CLASSICAL_ID,
        "label": "Classical CV (no training)",
        "architecture": "opencv rule-based detectors",
        "classes": ["normal", "crack", "scratch", "corrosion", "porosity"],
        "input_size": 224,
        "active": active == CLASSICAL_ID,
    }]
    for model_id, directory in discover_models().items():
        meta = model_metadata(model_id, directory)
        entries.append({
            "id": model_id,
            "label": f"{meta['architecture']}  ({model_id})",
            "architecture": meta["architecture"],
            "classes": meta["classes"],
            "input_size": meta["input_size"],
            "active": active == model_id,
        })
    return entries


def get_active_model_id() -> str | None:
    return _active_model_id


def _build(model_id: str) -> InspectionEngine:
    if model_id == CLASSICAL_ID:
        # A directory that cannot contain checkpoints forces the classical path
        # without deleting anything on disk.
        return InspectionEngine(checkpoint_dir=MODELS_ROOT / "__no_checkpoints__")
    directory = discover_models().get(model_id)
    if directory is None:
        raise KeyError(model_id)
    return InspectionEngine(checkpoint_dir=directory)


def get_engine() -> InspectionEngine:
    global _engine, _active_model_id
    if _engine is None:
        with _swap_lock:
            if _engine is None:
                # Default: whatever CHECKPOINT_DIR points at, so behaviour with
                # no explicit selection is unchanged.
                default_id = CHECKPOINT_DIR.name if (CHECKPOINT_DIR / "classifier_best.pt").is_file() else CLASSICAL_ID
                _engine = _build(default_id) if default_id != CLASSICAL_ID else InspectionEngine(checkpoint_dir=CHECKPOINT_DIR)
                _active_model_id = default_id
    return _engine


def set_active_model(model_id: str) -> InspectionEngine:
    """Swap the live engine. Raises KeyError for an unknown id."""
    global _engine, _active_model_id
    with _swap_lock:
        engine = _build(model_id)  # build first -- a failure leaves the old one serving
        _engine, _active_model_id = engine, model_id
    return engine


def decode_image(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Supported formats: JPG, PNG, BMP.")
    return img


def process_upload(file_bytes: bytes, original_filename: str) -> dict:
    """Runs inspection, persists the source image + overlay (if any) under
    UPLOAD_DIR, and returns a dict ready to store in the DB + return via API."""
    image = decode_image(file_bytes)
    engine = get_engine()
    result = engine.run(image).to_dict()

    inspection_id = str(uuid.uuid4())
    # Only re-encode into formats cv2.imwrite reliably supports. Trusting the
    # uploaded filename's extension means an upload like "part.webp" or
    # "part.heic" silently writes nothing and the dashboard shows a broken
    # image; anything unrecognised is stored as PNG instead.
    ext = Path(original_filename).suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".bmp"}:
        ext = ".png"
    image_rel_path = f"{inspection_id}{ext}"
    if not cv2.imwrite(str(UPLOAD_DIR / image_rel_path), image):
        raise ValueError("Could not save the uploaded image to disk.")

    overlay_rel_path = None
    if result.get("explainability") and result["explainability"].get("overlay_png_base64"):
        overlay_rel_path = f"{inspection_id}_overlay.png"
        overlay_bytes = base64.b64decode(result["explainability"]["overlay_png_base64"])
        with open(UPLOAD_DIR / overlay_rel_path, "wb") as f:
            f.write(overlay_bytes)
        # strip the base64 payload before returning/storing -- it's on disk now
        result["explainability"] = {
            "method": result["explainability"]["method"],
            "description": result["explainability"]["description"],
        }

    return {
        "id": inspection_id,
        "result": result,
        "image_rel_path": image_rel_path,
        "overlay_rel_path": overlay_rel_path,
    }
