"""
models.py
---------
Two tables:

  Inspection -- one row per image submitted to POST /inspect. Keeps enough
               to drive the analytics dashboard and defect history
               (docs/ROADMAP.md item 11: "Defect history" + "Production
               monitoring").
  Defect     -- one row per defect found in an inspection (an image can have
               zero, one, or more).

component_id / camera_id are optional free-text fields so a production line
can tag which physical part and which camera captured the image -- this is
the hook for the "multi-camera inspection" advanced feature: combine several
Inspection rows sharing the same component_id from different camera_ids.
"""
import uuid
from datetime import datetime

from sqlalchemy import Column, String, Float, Integer, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship

from app.database import Base


def _uuid():
    return str(uuid.uuid4())


class Inspection(Base):
    __tablename__ = "inspections"

    id = Column(String, primary_key=True, default=_uuid)
    component_id = Column(String, nullable=True, index=True)
    camera_id = Column(String, nullable=True, default="camera-1")
    status = Column(String, nullable=False)  # DEFECTIVE | OK
    model_backend = Column(String, nullable=False)  # deep_learning | classical_cv_fallback
    processing_time_ms = Column(Float, nullable=False)
    image_path = Column(String, nullable=False)       # relative to /static
    overlay_image_path = Column(String, nullable=True)
    explainability_method = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    defects = relationship("Defect", back_populates="inspection", cascade="all, delete-orphan")


class Defect(Base):
    __tablename__ = "defects"

    id = Column(Integer, primary_key=True, autoincrement=True)
    inspection_id = Column(String, ForeignKey("inspections.id"), nullable=False, index=True)
    type = Column(String, nullable=False, index=True)  # crack | scratch | corrosion | porosity
    confidence = Column(Float, nullable=False)
    severity = Column(String, nullable=False, index=True)  # low | medium | high
    area_percentage = Column(Float, nullable=False)
    bbox_x = Column(Integer, default=0)
    bbox_y = Column(Integer, default=0)
    bbox_width = Column(Integer, default=0)
    bbox_height = Column(Integer, default=0)
    measurements = Column(JSON, nullable=True)

    inspection = relationship("Inspection", back_populates="defects")
