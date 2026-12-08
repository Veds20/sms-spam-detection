"""Run locally with python -m uvicorn api:app."""
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from predict import MAX_LENGTH, predict, validate_message

app = FastAPI(title="SMS Spam Detection")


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


@app.post("/predict", response_model=Prediction)
def classify(payload: SMS):
    try:
        return predict(payload.message)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
