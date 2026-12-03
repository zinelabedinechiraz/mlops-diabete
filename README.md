# Projet MLOps : modification du traitement antidiabétique

**Réalisé par :** Chiraz Zinelabedine (4DAS_I10)

Prédire si le traitement antidiabétique d'un patient va être modifié (cible `change`), à partir des données
« Diabetes 130-US hospitals ». Modèle : **XGBoost optimisé** (AUC test 0,663, rappel 0,807, seuil 0,36).

## Fichiers

| Fichier | Rôle |
|---|---|
| `requirements.txt` | Bibliothèques du projet |
| `test_environment.py` | Atelier 1 : test de l'environnement |
| `model_pipeline.py` | Atelier 2 : fonctions (préparation, entraînement, évaluation, sauvegarde, chargement, prédiction) |
| `main.py` | Atelier 2 : exécution des étapes en ligne de commande |
| `pipeline_prefect.py` | Atelier 3 : tasks et flows Prefect |
| `deploiement_prefect.py` | Atelier 3 : 6 déploiements Prefect (all planifié à 02:00) |
| `test_model_pipeline.py` | Atelier 3 : tests unitaires (pytest) |
| `app.py` | Atelier 4 : API FastAPI (route `POST /predict`) |
| `patient_alerte.json`, `patient_sans_alerte.json` | Exemples de requêtes pour l'API |
| `data_clean.csv` | Données préparées par le groupe |
| `model.joblib` | Modèle entraîné |

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

```bash
# Atelier 2
python main.py --prepare
python main.py --train
python main.py --evaluate
python main.py --predict

# Atelier 3
python pipeline_prefect.py --flow code      # formatage, qualité, sécurité, tests
python pipeline_prefect.py --flow all       # pipeline complet

# Atelier 4
uvicorn app:app --reload --host 0.0.0.0 --port 8000   # puis http://127.0.0.1:8000/docs
python pipeline_prefect.py --flow api
```
