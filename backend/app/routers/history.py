"""
history.py
----------
GET /history -- paginated inspection history with filters, backing the
"Defect history" feature from docs/ROADMAP.md item 11:

    Component ID, Time, Defect, Confidence, Severity, Image
"""
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session, joinedload

from app.database import get_db
from app import models
from app.schemas import InspectionListItem

router = APIRouter(tags=["history"])


@router.get("/history", response_model=list[InspectionListItem])
def list_history(
    db: Session = Depends(get_db),
    status: Optional[str] = Query(None, description="Filter: DEFECTIVE or OK"),
    defect_type: Optional[str] = Query(None, description="Filter: crack | scratch | corrosion | porosity"),
    severity: Optional[str] = Query(None, description="Filter: low | medium | high"),
    component_id: Optional[str] = Query(None),
    limit: int = Query(50, le=200),
    offset: int = Query(0, ge=0),
):
    q = db.query(models.Inspection).options(joinedload(models.Inspection.defects))
    if status:
        q = q.filter(models.Inspection.status == status.upper())
    if component_id:
        q = q.filter(models.Inspection.component_id == component_id)
    # EXISTS-style filters rather than a JOIN: an inspection with several
    # matching defects would otherwise come back duplicated, and the duplicates
    # would eat into the LIMIT.
    if defect_type:
        q = q.filter(models.Inspection.defects.any(models.Defect.type == defect_type))
    if severity:
        q = q.filter(models.Inspection.defects.any(models.Defect.severity == severity))

    q = q.order_by(models.Inspection.created_at.desc()).offset(offset).limit(limit)
    inspections = q.all()

    items = []
    for insp in inspections:
        severities = [d.severity for d in insp.defects]
        order = {"high": 0, "medium": 1, "low": 2}
        top_severity = min(severities, key=lambda s: order.get(s, 99)) if severities else None
        items.append(InspectionListItem(
            id=insp.id, component_id=insp.component_id, camera_id=insp.camera_id,
            status=insp.status, model_backend=insp.model_backend, created_at=insp.created_at,
            image_url=f"/static/uploads/{insp.image_path}",
            defect_types=list({d.type for d in insp.defects}),
            top_severity=top_severity,
        ))
    return items
