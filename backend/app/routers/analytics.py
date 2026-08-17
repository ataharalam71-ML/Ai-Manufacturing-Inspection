"""
analytics.py
------------
GET /analytics/summary -- overall counts, defect-type/severity breakdown
                          (docs/ROADMAP.md item 11: "Daily defects: 137,
                          Cracks: 42, Corrosion: 31, ...")
GET /analytics/trend    -- daily defect-rate trend for production monitoring
                          (docs/ROADMAP.md item 11: "Defect rate 5.2% -> 4.1%
                          -> 3.7%" and whether defects are increasing over time)
"""
from collections import Counter, defaultdict
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database import get_db
from app import models
from app.schemas import AnalyticsSummary, TrendResponse, TrendPoint

router = APIRouter(tags=["analytics"])


@router.get("/analytics/summary", response_model=AnalyticsSummary)
def analytics_summary(db: Session = Depends(get_db), days: int | None = Query(None, ge=1)):
    q = db.query(models.Inspection)
    if days:
        since = datetime.utcnow() - timedelta(days=days)
        q = q.filter(models.Inspection.created_at >= since)
    inspections = q.all()

    total = len(inspections)
    defective = sum(1 for i in inspections if i.status == "DEFECTIVE")
    avg_time = (sum(i.processing_time_ms for i in inspections) / total) if total else 0.0

    by_type = Counter()
    by_severity = Counter()
    for insp in inspections:
        for d in insp.defects:
            by_type[d.type] += 1
            by_severity[d.severity] += 1

    return AnalyticsSummary(
        total_inspections=total,
        total_defective=defective,
        defect_rate_percentage=round(defective / total * 100, 2) if total else 0.0,
        defects_by_type=dict(by_type),
        defects_by_severity=dict(by_severity),
        avg_processing_time_ms=round(avg_time, 2),
    )


@router.get("/analytics/trend", response_model=TrendResponse)
def analytics_trend(db: Session = Depends(get_db), days: int = Query(14, ge=1, le=180)):
    """Grouped in Python rather than via a DB-specific date-truncation
    function, so the same code runs unchanged on SQLite (local/dev) and
    Postgres (production, see docker-compose.yml)."""
    since = datetime.utcnow() - timedelta(days=days)
    inspections = (
        db.query(models.Inspection.created_at, models.Inspection.status)
        .filter(models.Inspection.created_at >= since)
        .all()
    )

    by_day_total = defaultdict(int)
    by_day_defective = defaultdict(int)
    for created_at, status in inspections:
        day = created_at.date().isoformat()
        by_day_total[day] += 1
        if status == "DEFECTIVE":
            by_day_defective[day] += 1

    points = [
        TrendPoint(
            date=day,
            total_inspections=total,
            defective_count=by_day_defective.get(day, 0),
            defect_rate_percentage=round(by_day_defective.get(day, 0) / total * 100, 2) if total else 0.0,
        )
        for day, total in sorted(by_day_total.items())
    ]
    return TrendResponse(
        points=points,
        model_backend_note="Rates reflect whichever model backend produced each inspection "
                            "(see model_backend on each record) -- deep-learning and "
                            "classical-CV-fallback results are not guaranteed comparable.",
    )
