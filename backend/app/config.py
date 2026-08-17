"""
config.py
---------
Central config, read from environment variables so the same image works
locally (SQLite, no env file needed) and in production (Postgres via
docker-compose / .env). See .env.example at the repo root.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # backend/
REPO_ROOT = BASE_DIR.parent  # repo root, so `ml` package is importable

# SQLite by default for zero-config local runs; point DATABASE_URL at Postgres
# in production (docker-compose.yml does this automatically).
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR}/app/data/inspections.db")

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", BASE_DIR / "app" / "static" / "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = Path(os.getenv("CHECKPOINT_DIR", REPO_ROOT / "ml" / "checkpoints"))

# Physical-unit calibration hint used by ml/models/severity.py measurements.
# Set this once you know your camera's pixels-per-millimetre so crack length/
# width can be reported in mm instead of px.
PIXELS_PER_MM = float(os.getenv("PIXELS_PER_MM", "0"))  # 0 = unset -> report px only

CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")

MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "15"))
