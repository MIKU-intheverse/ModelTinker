from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .datasets import DATASETS, describe
from .experiments import run_experiment
from .models import MODELS

STATIC = Path(__file__).parent.parent / "static"

app = FastAPI(title="ModelTinker")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Run(BaseModel):
    task: Literal["classification", "regression", "clustering"]
    dataset: str
    model: str
    params: dict = {}
    x: int = 0
    y: int = 1
    noise: float = Field(0.15, ge=0, le=1)
    test_size: float = Field(0.2, ge=0.1, le=0.5)
    scale: bool = True
    all_features: bool = False
    tune: Optional[Literal["grid", "random"]] = None
    folds: int = Field(5, ge=2, le=10)
    csv: Optional[str] = Field(None, max_length=1_000_000)


class Preview(BaseModel):
    task: Literal["classification", "regression", "clustering"]
    dataset: str
    noise: float = Field(0.15, ge=0, le=1)
    csv: Optional[str] = Field(None, max_length=1_000_000)


@app.post("/api/preview")
def preview(r: Preview):
    try:
        return describe(r.task, r.dataset, r.noise, r.csv)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))
    except OSError:
        raise HTTPException(503, "Could not download the dataset. Check your connection.")


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/catalog")
def catalog():
    return {
        t: {"datasets": DATASETS[t], "models": {n: m[2] for n, m in v.items()}}
        for t, v in MODELS.items()
    }


@app.post("/api/run")
def run(r: Run):
    try:
        return run_experiment(r)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))
    except OSError:
        raise HTTPException(503, "Could not download the dataset. Check your connection.")
