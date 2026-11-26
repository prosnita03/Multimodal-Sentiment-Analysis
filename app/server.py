"""FastAPI backend for the multimodal sentiment web app.

Serves the static frontend and exposes:
  GET  /api/checkpoints          -> list of trained checkpoints
  POST /api/predict              -> multipart: image?, text?, condition, checkpoint
  GET  /api/results              -> measured metrics for the dashboard
  GET  /api/health               -> liveness probe

Run:  uvicorn app.server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.predict import Predictor  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

log = get_logger("server")

app = FastAPI(title="MVSA Sentiment Lab", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CONFIG = load_config()
STATIC_DIR = Path(__file__).resolve().parent / "static"
CKPT_DIR = Path(CONFIG["paths"]["checkpoints_dir"])
METRICS_DIR = Path(CONFIG["paths"]["metrics_dir"])
FIGURES_DIR = Path(CONFIG["paths"]["figures_dir"])

CONDITIONS = {"full", "image_missing", "text_missing"}

# ---------------------------------------------------------------- predictors #
_predictors: dict[str, Predictor] = {}


def _get_predictor(name: str) -> Predictor:
    if name not in _predictors:
        path = CKPT_DIR / name
        if not path.exists() or path.suffix != ".pt":
            raise HTTPException(404, f"checkpoint not found: {name}")
        log.info("loading predictor for %s", name)
        _predictors[name] = Predictor(str(path), CONFIG)
    return _predictors[name]


# -------------------------------------------------------------------- routes #
@app.get("/api/health")
def health():
    ckpts = sorted(p.name for p in CKPT_DIR.glob("*_best.pt")) if CKPT_DIR.exists() else []
    return {"status": "ok", "checkpoints": ckpts}


@app.get("/api/checkpoints")
def checkpoints():
    if not CKPT_DIR.exists():
        return {"checkpoints": []}
    out = []
    for p in sorted(CKPT_DIR.glob("*_best.pt")):
        out.append({"name": p.name, "run": p.stem.replace("_best", "")})
    return {"checkpoints": out}


@app.post("/api/predict")
async def predict(
    checkpoint: str = Form(...),
    condition: str = Form("full"),
    text: str = Form(""),
    image: UploadFile | None = File(None),
):
    if condition not in CONDITIONS:
        raise HTTPException(400, f"condition must be one of {sorted(CONDITIONS)}")

    predictor = _get_predictor(checkpoint)

    pil_image = None
    if condition != "image_missing" and image is not None and image.filename:
        try:
            pil_image = Image.open(io.BytesIO(await image.read())).convert("RGB")
        except Exception as e:
            raise HTTPException(400, f"could not decode image: {e}")

    has_img = pil_image is not None
    has_txt = bool(text and text.strip())

    if condition == "full" and not (has_img and has_txt):
        raise HTTPException(400, "full condition requires both image and text")
    if condition == "image_missing" and not has_txt:
        raise HTTPException(400, "image_missing condition requires text")
    if condition == "text_missing" and not has_img:
        raise HTTPException(400, "text_missing condition requires an image")

    try:
        result = predictor.predict(
            image=pil_image if condition != "image_missing" else None,
            text=text if condition != "text_missing" else None,
        )
    except Exception as e:
        log.exception("prediction failed")
        raise HTTPException(500, f"prediction failed: {e}")

    result["checkpoint"] = checkpoint
    return JSONResponse(result)


@app.get("/api/results")
def results():
    """Serve measured metrics for every comparison_*.json + figures list."""
    payload = {"comparisons": {}, "figures": []}
    if METRICS_DIR.exists():
        for p in sorted(METRICS_DIR.glob("comparison_*.json")):
            payload["comparisons"][p.stem.replace("comparison_", "")] = json.loads(
                p.read_text()
            )
    if FIGURES_DIR.exists():
        payload["figures"] = sorted(p.name for p in FIGURES_DIR.glob("*.png"))
    return payload


@app.get("/api/history")
def history():
    """Per-epoch training history (train/val loss, acc, macro-F1)."""
    hist = METRICS_DIR.parent / "logs" / "training_history.jsonl"
    if not hist.exists():
        return {"runs": {}}
    runs: dict[str, list] = {}
    for line in hist.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        runs.setdefault(r["run"], []).append(r)
    return {"runs": runs}


# ------------------------------------------------------------- static files #
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=FIGURES_DIR), name="figures")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
