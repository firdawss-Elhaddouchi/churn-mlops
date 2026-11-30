import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


MODEL_PATH = os.getenv("MODEL_PATH", "model/model.joblib")
MODEL_VERSION = os.getenv("MODEL_VERSION", "champion")


class Client(BaseModel):
    anciennete_mois: int = Field(ge=0, le=1200)
    contrat: str
    forfait: str
    region: str
    charges_mensuelles: float = Field(gt=0, le=10000)
    data_go_mois: float = Field(ge=0, le=10000)
    nb_appels_service_client: int = Field(ge=0, le=1000)


class Prediction(BaseModel):
    probability: float
    prediction: int
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model = joblib.load(MODEL_PATH)
        app.state.model_version = MODEL_VERSION
    except Exception as exc:
        raise RuntimeError(f"Impossible de charger le modèle {MODEL_PATH}: {exc}") from exc
    yield


app = FastAPI(title="Churn Prediction API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    if not hasattr(app.state, "model"):
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model_version": app.state.model_version}


@app.post("/predict", response_model=Prediction)
def predict(client: Client):
    if client.contrat not in {"Annuel", "Biennal", "Mensuel"}:
        raise HTTPException(status_code=422, detail="Contrat inconnu")
    if client.forfait not in {"Postpaye", "Prepaye", "Pro"}:
        raise HTTPException(status_code=422, detail="Forfait inconnu")
    if client.region not in {"Centre", "Nord", "Oriental", "Sud"}:
        raise HTTPException(status_code=422, detail="Région inconnue")

    row = pd.DataFrame([client.model_dump()])
    model = app.state.model
    probability = float(model.predict_proba(row)[0][1])
    prediction = int(probability >= 0.5)

    return Prediction(
        probability=probability,
        prediction=prediction,
        model_version=app.state.model_version,
    )
