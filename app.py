"""DermaScan-AI web app: one page, one endpoint.

    pip install -r requirements.txt
    cp runs/resnet18/best.pt models/best.pt
    uvicorn app:app --reload --port 8000
    # open http://localhost:8000   (page)   http://localhost:8000/docs   (API)

POST /predict takes an image and returns the call, the score, one plain sentence
and the Grad-CAM overlay as a base64 PNG. The model code lives in src/; this file
only does HTTP.
"""
from __future__ import annotations

import base64
import io
import os
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src import __version__
from src.predict import DISCLAIMER, Predictor

CHECKPOINT = os.environ.get("DERMASCAN_CHECKPOINT", "models/best.pt")
STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"}

app = FastAPI(
    title="DermaScan-AI",
    version=__version__,
    description=("Skin lesion screening as one question: cancer or not cancer. "
                 "Educational project trained on HAM10000. Not a medical diagnosis."),
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_state: dict = {"predictor": None, "error": None, "loaded": False}
_lock = threading.Lock()


def _load_model():
    """Load the checkpoint once, on first use.

    Lazy so a missing model gives a clear 503 instead of killing the server.
    """
    if _state["loaded"]:
        return _state["predictor"]
    with _lock:
        if not _state["loaded"]:
            try:
                _state["predictor"] = Predictor(CHECKPOINT)
                _state["error"] = None
            except Exception as error:  # noqa: BLE001 - report, never crash
                _state["predictor"] = None
                _state["error"] = str(error)
            _state["loaded"] = True
    return _state["predictor"]


def _predictor() -> Predictor:
    predictor = _load_model()
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail=(f"Model not loaded ({_state['error']}). Put a checkpoint at {CHECKPOINT} "
                    "or set DERMASCAN_CHECKPOINT."),
        )
    return predictor


def _decode(raw: bytes, content_type: str | None) -> Image.Image:
    if not raw:
        raise HTTPException(status_code=400, detail="The upload was empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB.")
    if content_type and content_type.split(";")[0] not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {content_type}")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            return image.convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="That file is not a readable image.")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["ops"])
def health():
    predictor = _load_model()
    return {
        "status": "ok" if predictor else "degraded",
        "model_loaded": predictor is not None,
        "checkpoint": str(CHECKPOINT),
        "arch": predictor.arch if predictor else None,
        "threshold": predictor.threshold if predictor else None,
        "device": str(predictor.device) if predictor else None,
        "version": __version__,
        "detail": _state["error"],
    }


@app.post("/predict", tags=["inference"])
async def predict(file: UploadFile = File(..., description="Skin lesion photo (jpg, png, webp).")):
    """Classify one image as cancer / not cancer, with a heat map and one sentence."""
    predictor = _predictor()
    image = _decode(await file.read(), file.content_type)

    result = predictor.predict(image)
    heatmap = result.pop("heatmap", None)
    heatmap_png = None
    if heatmap is not None:
        buffer = io.BytesIO()
        heatmap.save(buffer, format="PNG")
        heatmap_png = base64.b64encode(buffer.getvalue()).decode("ascii")

    return {
        "request_id": f"req_{uuid.uuid4().hex[:12]}",
        "probability_cancer": result["probability_cancer"],
        "label": result["label"],
        "is_cancer": result["is_cancer"],
        "threshold": result["threshold"],
        "confidence": result["confidence"],
        "model": result["model"],
        "explanation": result["explanation"],
        "heatmap_png_base64": heatmap_png,
        "disclaimer": DISCLAIMER,
    }
