"""
main.py
-------
AI Manufacturing Quality Inspection System -- backend entrypoint.

    uvicorn app.main:app --reload --port 8000

Run from the backend/ directory (see backend/README section in the repo
root README.md). API docs at /docs (Swagger) once running.
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).resolve().parent / "static"

from app.config import CORS_ORIGINS, UPLOAD_DIR
from app.database import init_db
from app.routers import inspect, history, analytics, models


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # Warm the inference engine at startup rather than on the first request,
    # so the first real inspection isn't slowed down by model loading.
    from app.inference_service import get_engine
    engine = get_engine()
    print(f"[startup] Inspection engine ready. model_backend={engine.mode}")
    yield


app = FastAPI(
    title="AI Manufacturing Quality Inspection System",
    description="Automated detection, localization, segmentation, and severity "
                "estimation of surface defects (crack, scratch, corrosion, porosity) "
                "in manufactured steel/metal components.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")

app.include_router(inspect.router)
app.include_router(history.router)
app.include_router(analytics.router)
app.include_router(models.router)


@app.get("/", include_in_schema=False)
def root():
    """Serve the built-in upload page: drop an image, see the verdict. It's a
    single dependency-free HTML file so the system is usable straight from the
    backend, with no Node/npm build step. The richer React dashboard (history +
    analytics tabs) lives in frontend/ -- see README.md."""
    page = STATIC_DIR / "index.html"
    if page.exists():
        return FileResponse(page)
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    """Liveness plus the full identity of the active engine -- which backbone,
    which checkpoint, which classes it can predict. An inspection system should
    be able to answer "what decided this?" without anyone opening a checkpoint
    file by hand."""
    from app.inference_service import get_engine
    return {"status": "ok", **get_engine().describe()}
