"""
models.py
---------
GET  /models         -- every selectable inspection engine, and which is live
POST /models/active  -- switch the live engine

Lets the dashboard A/B the trained backbones against each other and against the
untrained classical detector without restarting the server, which is the only
practical way to show what training actually bought.

Selection is by **id**, never by path. Loading a model means unpickling a
checkpoint through torch.load, so a path accepted over HTTP would be a remote
code execution hole; ids are validated against the directories discovered on
disk (see inference_service.discover_models).
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.inference_service import get_engine, list_models, set_active_model

router = APIRouter(tags=["models"])


class ModelOption(BaseModel):
    id: str
    label: str
    architecture: str
    classes: list[str]
    input_size: int
    active: bool


class ModelSelection(BaseModel):
    id: str


@router.get("/models", response_model=list[ModelOption])
def available_models():
    return list_models()


@router.post("/models/active")
def activate_model(selection: ModelSelection):
    try:
        engine = set_active_model(selection.id)
    except KeyError:
        known = ", ".join(m["id"] for m in list_models())
        raise HTTPException(404, f"Unknown model '{selection.id}'. Available: {known}")
    except Exception as exc:
        # The previous engine is still serving -- set_active_model only swaps
        # after the new one loads cleanly.
        raise HTTPException(500, f"Could not load '{selection.id}': {exc}")
    return {"status": "ok", "active": selection.id, **engine.describe()}


@router.get("/models/active")
def active_model():
    return get_engine().describe()
