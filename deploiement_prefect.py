"""
deploiement_prefect.py — Atelier 3 (étape 05) et Atelier 4 : lancement des flows

Crée 6 déploiements servis par un worker local :
    all/ml-pipeline-all            → planifié tous les jours à 02:00 (heure de Tunis)
    api/ml-pipeline-api            → à la demande (lance l'API FastAPI)
    code/ml-pipeline-code          → à la demande (formatage, qualité, sécurité, tests)
    evaluate/ml-pipeline-evaluate  → à la demande
    install/ml-pipeline-install    → à la demande
    train/ml-pipeline-train        → à la demande

Il faut 3 terminaux :
    Terminal 1 : prefect server start
    Terminal 2 : prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
                 python deploiement_prefect.py
    Terminal 3 : prefect deployment ls
                 prefect deployment run 'evaluate/ml-pipeline-evaluate'
"""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    flow_all,
    flow_api,
    flow_code,
    flow_evaluate,
    flow_install,
    flow_train,
)

TIMEZONE = "Africa/Tunis"

if __name__ == "__main__":
    serve(
        flow_all.to_deployment(
            name="ml-pipeline-all",
            schedules=[CronSchedule(cron="0 2 * * *", timezone=TIMEZONE)],
            tags=["full-pipeline", "mlops"],
        ),
        flow_api.to_deployment(
            name="ml-pipeline-api", schedules=[], tags=["api", "mlops"]
        ),
        flow_code.to_deployment(
            name="ml-pipeline-code", schedules=[], tags=["code-quality", "mlops"]
        ),
        flow_evaluate.to_deployment(
            name="ml-pipeline-evaluate", schedules=[], tags=["evaluation", "mlops"]
        ),
        flow_install.to_deployment(
            name="ml-pipeline-install", schedules=[], tags=["setup", "mlops"]
        ),
        flow_train.to_deployment(
            name="ml-pipeline-train", schedules=[], tags=["training", "mlops"]
        ),
    )
