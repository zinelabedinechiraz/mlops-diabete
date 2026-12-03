"""
app.py — Atelier 4 : exposition de la fonction predict() avec FastAPI

Lancer l'API :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation interactive (Swagger) :
    http://127.0.0.1:8000/docs
"""

import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import model_pipeline as mp

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
state = {}  # le modèle chargé (model, threshold, features)


@asynccontextmanager
async def lifespan(_app):
    """Charge le modèle une seule fois, au démarrage de l'API."""
    if os.path.exists(MODEL_PATH):
        model, threshold, features = mp.load_model(MODEL_PATH)
        state.update(model=model, threshold=threshold, features=features)
        print(f"Modèle chargé depuis {MODEL_PATH} (seuil = {threshold})")
    else:
        print(
            f"ATTENTION : {MODEL_PATH} introuvable. Lancez d'abord : python main.py --train"
        )
    yield
    state.clear()


app = FastAPI(
    title="API Diabète : modification du traitement",
    description="Prédit si le traitement antidiabétique d'un patient va être modifié (modèle XGBoost).",
    version="1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Données d'entrée : les 30 variables utilisées par le modèle
# ---------------------------------------------------------------------------
def binaire(description):
    """Champ 0/1 (variable indicatrice)."""
    return Field(..., ge=0, le=1, description=description)


class Patient(BaseModel):
    """Caractéristiques d'un patient (mêmes variables que data_clean.csv)."""

    autres_medicaments: int = Field(
        ..., ge=0, description="Nombre de médicaments non antidiabétiques"
    )
    A1Cresult: int = Field(
        ..., ge=0, le=3, description="HbA1c : 0 = non fait, 1 = normal, 2 = >7, 3 = >8"
    )
    max_glu_serum: int = Field(
        ...,
        ge=0,
        le=3,
        description="Glucose : 0 = non fait, 1 = normal, 2 = >200, 3 = >300",
    )
    diag_1_Diabete: int = binaire("Diagnostic principal = diabète")
    time_in_hospital: int = Field(
        ..., ge=1, le=14, description="Jours d'hospitalisation"
    )
    diag_1_Digestif: int = binaire("Diagnostic principal = digestif")
    diag_2_Diabete: int = binaire("Diagnostic secondaire = diabète")
    num_procedures: int = Field(..., ge=0, description="Nombre d'actes médicaux")
    num_lab_procedures: int = Field(
        ..., ge=0, description="Nombre d'analyses de laboratoire"
    )
    admission_source_id_Autre: int = binaire("Source d'admission = autre")
    age: int = Field(
        ..., ge=5, le=95, description="Milieu de la tranche d'âge (5, 15, ..., 95)"
    )
    number_diagnoses: int = Field(..., ge=1, description="Nombre de diagnostics")
    number_emergency: float = Field(
        ..., ge=0, description="log(1 + passages aux urgences l'année d'avant)"
    )
    diag_3_Diabete: int = binaire("3e diagnostic = diabète")
    number_outpatient: float = Field(
        ..., ge=0, description="log(1 + consultations externes l'année d'avant)"
    )
    gender: int = binaire("0 = femme, 1 = homme")
    diag_2_Circulatoire: int = binaire("Diagnostic secondaire = circulatoire")
    admission_source_id_Urgences: int = binaire("Source d'admission = urgences")
    diag_2_Digestif: int = binaire("Diagnostic secondaire = digestif")
    admission_type_id_Urgence: int = binaire("Type d'admission = urgence")
    diag_1_Respiratoire: int = binaire("Diagnostic principal = respiratoire")
    diag_3_Autre: int = binaire("3e diagnostic = autre")
    race_Other: int = binaire("Origine = autre")
    number_inpatient: float = Field(
        ..., ge=0, description="log(1 + hospitalisations l'année d'avant)"
    )
    admission_type_id_Programmee: int = binaire("Type d'admission = programmée")
    race_Caucasian: int = binaire("Origine = caucasienne")
    diag_1_Autre: int = binaire("Diagnostic principal = autre")
    race_AfricanAmerican: int = binaire("Origine = afro-américaine")
    diag_1_Musculaire: int = binaire("Diagnostic principal = musculaire")
    diag_2_Musculaire: int = binaire("Diagnostic secondaire = musculaire")

    # Exemple affiché dans Swagger : un vrai patient du test (traitement modifié)
    model_config = {
        "json_schema_extra": {
            "example": {
                "autres_medicaments": 17,
                "A1Cresult": 3,
                "max_glu_serum": 0,
                "diag_1_Diabete": 1,
                "time_in_hospital": 2,
                "diag_1_Digestif": 0,
                "diag_2_Diabete": 0,
                "num_procedures": 1,
                "num_lab_procedures": 27,
                "admission_source_id_Autre": 0,
                "age": 45,
                "number_diagnoses": 7,
                "number_emergency": 0,
                "diag_3_Diabete": 0,
                "number_outpatient": 0,
                "gender": 1,
                "diag_2_Circulatoire": 0,
                "admission_source_id_Urgences": 0,
                "diag_2_Digestif": 0,
                "admission_type_id_Urgence": 0,
                "diag_1_Respiratoire": 0,
                "diag_3_Autre": 0,
                "race_Other": 0,
                "number_inpatient": 0,
                "admission_type_id_Programmee": 1,
                "race_Caucasian": 0,
                "diag_1_Autre": 0,
                "race_AfricanAmerican": 1,
                "diag_1_Musculaire": 0,
                "diag_2_Musculaire": 1,
            }
        }
    }


class Prediction(BaseModel):
    """Réponse de l'API."""

    probabilite: float = Field(
        ..., description="Probabilité que le traitement soit modifié"
    )
    alerte: int = Field(..., description="1 = traitement à vérifier, 0 = pas d'alerte")
    seuil: float = Field(..., description="Seuil de décision du modèle (rappel ≥ 80 %)")
    message: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def home():
    """Vérifie que l'API fonctionne et que le modèle est chargé."""
    return {
        "message": "API de prédiction : traitement antidiabétique",
        "modele_charge": "model" in state,
        "documentation": "/docs",
    }


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient):
    """Prédit si le traitement antidiabétique du patient va être modifié."""
    if "model" not in state:
        raise HTTPException(
            status_code=503,
            detail=f"Modèle non chargé : {MODEL_PATH} introuvable. Lancez d'abord : python main.py --train",
        )
    try:
        X = pd.DataFrame([patient.model_dump()])[state["features"]]
        result = mp.predict(state["model"], X, threshold=state["threshold"]).iloc[0]
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Erreur pendant la prédiction : {error}"
        ) from error

    alerte = int(result["alerte"])
    return Prediction(
        probabilite=round(float(result["probabilite"]), 3),
        alerte=alerte,
        seuil=state["threshold"],
        message=(
            "Alerte : le traitement risque d'être modifié, à vérifier par le médecin."
            if alerte
            else "Pas d'alerte : le traitement ne devrait pas être modifié."
        ),
    )
