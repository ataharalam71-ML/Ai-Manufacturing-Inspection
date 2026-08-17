"""
inspect.py
----------
POST /inspect          -- run inspection on an uploaded image, persist + return result
GET  /inspect/{id}      -- fetch a single stored inspection by id
"""
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends
from sqlalchemy.orm import Session

from app.config import MAX_UPLOAD_MB
from app.database import get_db
from app.inference_service import process_upload
from app import models
from app.schemas import InspectionResponse

router = APIRouter(tags=["inspect"])


def _to_response(inspection: models.Inspection) -> dict:
    return {
        "id": inspection.id,
        "status": inspection.status,
        "model_backend": inspection.model_backend,
        "processing_time_ms": inspection.processing_time_ms,
        "image_url": f"/static/uploads/{inspection.image_path}",
        "created_at": inspection.created_at,
        "explainability": (
            {
                "method": inspection.explainability_method,
                "description": "Highlights the regions that most influenced the prediction.",
                "overlay_image_url": f"/static/uploads/{inspection.overlay_image_path}"
                if inspection.overlay_image_path else None,
            }
            if inspection.explainability_method else None
        ),
        "defects": [
            {
                "type": d.type,
                "confidence": d.confidence,
                "severity": d.severity,
                "area_percentage": d.area_percentage,
                "location": {"x": d.bbox_x, "y": d.bbox_y, "width": d.bbox_width, "height": d.bbox_height},
                "measurements": d.measurements or {},
            }
            for d in inspection.defects
        ],
    }


@router.post("/inspect", response_model=InspectionResponse)
async def inspect_component(
    file: UploadFile = File(..., description="Component/surface image (JPG/PNG/BMP)"),
    component_id: str | None = Form(None, description="Optional part/serial ID for traceability"),
    camera_id: str | None = Form(None, description="Optional camera/station ID (multi-camera setups)"),
    db: Session = Depends(get_db),
):
    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise HTTPException(413, f"File too large ({size_mb:.1f} MB). Limit is {MAX_UPLOAD_MB} MB.")

    try:
        outcome = process_upload(contents, file.filename or "upload.png")
    except ValueError as e:
        raise HTTPException(400, str(e))

    result = outcome["result"]
    inspection = models.Inspection(
        id=outcome["id"],
        component_id=component_id,
        camera_id=camera_id or "camera-1",
        status=result["status"],
        model_backend=result["model_backend"],
        processing_time_ms=result["processing_time_ms"],
        image_path=outcome["image_rel_path"],
        overlay_image_path=outcome["overlay_rel_path"],
        explainability_method=result["explainability"]["method"] if result.get("explainability") else None,
    )
    for d in result["defects"]:
        inspection.defects.append(models.Defect(
            type=d["type"], confidence=d["confidence"], severity=d["severity"],
            area_percentage=d["area_percentage"],
            bbox_x=d["location"]["x"], bbox_y=d["location"]["y"],
            bbox_width=d["location"]["width"], bbox_height=d["location"]["height"],
            measurements=d["measurements"],
        ))

    db.add(inspection)
    db.commit()
    db.refresh(inspection)
    return _to_response(inspection)


@router.get("/inspect/{inspection_id}", response_model=InspectionResponse)
def get_inspection(inspection_id: str, db: Session = Depends(get_db)):
    inspection = db.query(models.Inspection).filter(models.Inspection.id == inspection_id).first()
    if not inspection:
        raise HTTPException(404, "Inspection not found")
    return _to_response(inspection)
