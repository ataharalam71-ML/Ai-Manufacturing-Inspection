from datetime import datetime, timezone
from typing import Optional, Any

from pydantic import BaseModel, ConfigDict, field_serializer


def _as_utc(value: datetime) -> str:
    """Timestamps are stored as naive UTC (models.py uses datetime.utcnow).
    Serialize them with an explicit UTC offset, otherwise the browser reads
    "2026-08-15T09:00:00" as *local* time and the History tab shows every
    inspection shifted by the viewer's timezone offset."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


class BBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class DefectOut(BaseModel):
    type: str
    confidence: float
    severity: str
    area_percentage: float
    location: BBox
    measurements: dict[str, Any] = {}


class ExplainabilityOut(BaseModel):
    method: str
    description: str
    overlay_image_url: Optional[str] = None


class InspectionResponse(BaseModel):
    id: str
    status: str
    model_backend: str
    processing_time_ms: float
    defects: list[DefectOut]
    explainability: Optional[ExplainabilityOut] = None
    image_url: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

    @field_serializer("created_at")
    def _serialize_created_at(self, value: datetime, _info) -> str:
        return _as_utc(value)


class InspectionListItem(BaseModel):
    id: str
    component_id: Optional[str]
    camera_id: Optional[str]
    status: str
    model_backend: str
    created_at: datetime
    image_url: str
    defect_types: list[str]
    top_severity: Optional[str]

    model_config = ConfigDict(from_attributes=True)

    @field_serializer("created_at")
    def _serialize_created_at(self, value: datetime, _info) -> str:
        return _as_utc(value)


class AnalyticsSummary(BaseModel):
    total_inspections: int
    total_defective: int
    defect_rate_percentage: float
    defects_by_type: dict[str, int]
    defects_by_severity: dict[str, int]
    avg_processing_time_ms: float


class TrendPoint(BaseModel):
    date: str
    total_inspections: int
    defective_count: int
    defect_rate_percentage: float


class TrendResponse(BaseModel):
    points: list[TrendPoint]
    model_backend_note: str
