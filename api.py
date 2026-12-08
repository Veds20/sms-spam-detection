"""FastAPI dashboard and inference API for the assessed pipeline."""
import json
import logging
import sqlite3
from datetime import date

import history
from contextlib import asynccontextmanager
from time import monotonic
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

from dashboard_service import MAX_BYTES, ROOT, assessment, classify_csv, explain, metadata
from predict import MAX_LENGTH, load_model, recorded_prediction, validate_message

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    try:
        load_model()
    except FileNotFoundError:
        logger.error('{"event":"model_missing"}')
    if history.enabled():
        with history.database():
            pass
    yield


app = FastAPI(title="SMS Spam Detection", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")


@app.middleware("http")
async def record_request(request, call_next):
    start = monotonic()
    response = await call_next(request)
    route = request.scope.get("route")
    logger.info(json.dumps({"event": "request", "route": getattr(route, "path", "other"),
                            "status": response.status_code,
                            "duration_ms": round((monotonic() - start) * 1000, 1)}))
    if request.method == "POST" or request.url.path.startswith("/history"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    errors = [{"loc": list(e["loc"][:1]), "type": e["type"], "msg": e["msg"]}
              for e in exc.errors()]
    return JSONResponse({"detail": errors}, status_code=422)


@app.exception_handler(FileNotFoundError)
async def unavailable(request, exc):
    return JSONResponse({"detail": "Required service artifact is unavailable."}, status_code=503)


class SMS(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=MAX_LENGTH, strict=True)

    @field_validator("message")
    @classmethod
    def check_text(cls, value):
        return validate_message(value)


class Prediction(BaseModel):
    label: Literal["ham", "spam"]
    probabilities: dict[str, float]


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health():
    load_model()
    assessment()
    return {"status": "ready"}


@app.get("/model")
def model_metadata():
    return metadata()


@app.get("/analytics")
def analytics():
    return assessment()


@app.post("/predict", response_model=Prediction)
def classify(payload: SMS):
    return recorded_prediction(payload.message, "individual")


@app.post("/explain")
def explain_sms(payload: SMS):
    return explain(payload.message)


@app.post("/batch", response_class=Response, openapi_extra={
    "requestBody": {"required": True, "content": {"text/csv": {"schema": {"type": "string"}}}},
    "responses": {"200": {"content": {"text/csv": {}}}}
})
async def batch(request: Request):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "text/csv":
        raise HTTPException(415, "Send a CSV file with Content-Type text/csv.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "CSV exceeds the 1 MiB upload limit.")
        data.extend(chunk)
    try:
        result = await run_in_threadpool(classify_csv, data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return Response(result, media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="sms-results.csv"'})



@app.exception_handler(sqlite3.Error)
async def history_unavailable(request, exc):
    return JSONResponse({"detail": "Prediction history is unavailable."}, status_code=503)


def history_filters(q: str = Query("", max_length=200), label: Literal["ham", "spam"] | None = None,
                    start: date | None = None, end: date | None = None):
    if start and end and start > end:
        raise HTTPException(422, "Start date must be on or before end date.")
    return history.conditions(q, label, start, end)


@app.get("/history")
def prediction_history(filters=Depends(history_filters), page: int = Query(1, ge=1, le=1000000000),
                       size: int = Query(20, ge=1, le=100)):
    return history.listing(filters, page, size)


@app.get("/history/export")
def history_export(filters=Depends(history_filters)):
    return StreamingResponse(history.export_rows(filters), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="prediction-history.csv"'})


class ClearHistory(BaseModel):
    confirm: bool = Field(strict=True)


@app.delete("/history")
def clear_history(payload: ClearHistory):
    if not payload.confirm:
        raise HTTPException(422, "Confirm clearing all prediction history.")
    return {"deleted": history.clear()}
