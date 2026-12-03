"""
pipeline_prefect.py — Atelier 3 : pipeline ML orchestré avec Prefect

Tasks : installation, formatage, qualité, sécurité, tests unitaires,
        préparation, entraînement, sauvegarde, chargement, évaluation, prédiction, API.

Lancement :
    python pipeline_prefect.py --flow all          # tout le pipeline
    python pipeline_prefect.py --flow code         # formatage + qualité + sécurité + tests
    python pipeline_prefect.py --flow train        # préparation + entraînement + sauvegarde
    python pipeline_prefect.py --flow entrainement # (même chose que train)
    python pipeline_prefect.py --flow evaluate     # chargement + évaluation
    python pipeline_prefect.py --flow predict      # chargement + prédiction
    python pipeline_prefect.py --flow install      # installation des dépendances
    python pipeline_prefect.py --flow api          # lancement de l'API FastAPI (Atelier 4)
"""

import argparse

# subprocess sert uniquement à lancer nos propres outils (pip, black, flake8...)
import subprocess  # nosec B404
import sys

from prefect import flow, get_run_logger, task

import model_pipeline as mp

PYTHON = sys.executable  # le python du venv actif
DATA = "data_clean.csv"
MODEL = "model.joblib"
# Les étapes qualité / sécurité ne regardent QUE les fichiers du projet (pas le venv)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
TEST_FILE = "test_model_pipeline.py"
# L'énoncé demande --host 0.0.0.0 (API accessible depuis Windows)
API_HOST = "0.0.0.0"  # nosec B104


def _run(cmd):
    """Lance une commande, affiche sa sortie dans les logs Prefect, échoue si erreur."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec B603
    output = (result.stdout + result.stderr).strip()
    if output:
        logger.info(output)
    if result.returncode != 0:
        raise RuntimeError(f"Échec de la commande : {' '.join(cmd)}")


# ---------------------------------------------------------------------------
# Tasks liées au code
# ---------------------------------------------------------------------------
@task(name="installer-dependances")
def install_dependencies():
    """Installe les bibliothèques de requirements.txt."""
    _run([PYTHON, "-m", "pip", "install", "-q", "-r", "requirements.txt"])


@task(name="formatage-code")
def format_code():
    """Formate automatiquement le code avec black."""
    _run([PYTHON, "-m", "black"] + CODE_FILES + [TEST_FILE])


@task(name="qualite-code")
def check_quality():
    """Vérifie la qualité du code avec flake8 (erreurs, variables inutiles, style)."""
    _run([PYTHON, "-m", "flake8", "--max-line-length", "120"] + CODE_FILES)


@task(name="securite-code")
def check_security():
    """Cherche les failles de sécurité avec bandit."""
    _run([PYTHON, "-m", "bandit"] + CODE_FILES)


@task(name="tests-unitaires")
def run_tests():
    """Lance les tests unitaires avec pytest."""
    _run([PYTHON, "-m", "pytest", "-q", TEST_FILE])


# ---------------------------------------------------------------------------
# Tasks liées aux données et au modèle (fonctions de model_pipeline.py, utilisées par main.py)
# ---------------------------------------------------------------------------
@task(name="preparer-donnees")
def prepare_data():
    """Charge les données, retire les fuites et sépare train / test."""
    data = mp.prepare_data(DATA, features=mp.SELECTED_FEATURES)
    print(
        f"Train : {len(data[0])} patients | Test : {len(data[1])} patients | Variables : {data[0].shape[1]}"
    )
    return data


@task(name="entrainer-modele")
def train_model(data):
    """Entraîne XGBoost optimisé et choisit le seuil (rappel ≥ 80 %)."""
    X_train, _, y_train, _ = data
    model = mp.train_model(X_train, y_train)
    threshold = mp.find_threshold(model, X_train, y_train, target_recall=0.80)
    print(f"Seuil retenu : {threshold}")
    return model, threshold


@task(name="sauvegarder-modele")
def save_model(model, threshold):
    """Sauvegarde le modèle dans model.joblib."""
    mp.save_model(model, MODEL, threshold=threshold, features=mp.SELECTED_FEATURES)
    print(f"Modèle sauvegardé dans {MODEL}")


@task(name="charger-modele")
def load_model():
    """Recharge le modèle sauvegardé."""
    model, threshold, features = mp.load_model(MODEL)
    print(f"Modèle chargé depuis {MODEL} (seuil = {threshold})")
    return model, threshold, features


@task(name="evaluer-modele")
def evaluate_model(model, threshold, data):
    """Calcule les métriques sur le test."""
    _, X_test, _, y_test = data
    results = mp.evaluate_model(model, X_test, y_test, threshold=threshold)
    for name, value in results.items():
        print(f"{name:17s}: {value}")
    return results


@task(name="predire")
def predict(model, threshold, data):
    """Prédit 5 patients du test."""
    _, X_test, _, y_test = data
    result = mp.predict(model, X_test.head(5), threshold=threshold)
    result["reel"] = y_test.head(5).values
    print(result.to_string())
    return result


@task(name="lancer-api")
def start_api():
    """Lance l'API FastAPI (app.py) avec uvicorn sur le port 8000. Ctrl + C pour l'arrêter."""
    print(
        "API sur http://127.0.0.1:8000  |  documentation : http://127.0.0.1:8000/docs"
    )
    cmd = [
        PYTHON,
        "-m",
        "uvicorn",
        "app:app",
        "--reload",
        "--host",
        API_HOST,
        "--port",
        "8000",
    ]
    subprocess.run(cmd)  # nosec B603


# ---------------------------------------------------------------------------
# Flows
# ---------------------------------------------------------------------------
@flow(name="install", log_prints=True)
def flow_install():
    """Installe les dépendances."""
    install_dependencies()


@flow(name="code", log_prints=True)
def flow_code():
    """Formatage, qualité, sécurité et tests unitaires."""
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train", log_prints=True)
def flow_train():
    """Préparation des données, entraînement et sauvegarde du modèle."""
    data = prepare_data()
    model, threshold = train_model(data)
    save_model(model, threshold)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    """Chargement du modèle sauvegardé et évaluation."""
    data = prepare_data()
    model, threshold, _ = load_model()
    evaluate_model(model, threshold, data)


@flow(name="predict", log_prints=True)
def flow_predict():
    """Chargement du modèle sauvegardé et prédiction."""
    data = prepare_data()
    model, threshold, _ = load_model()
    predict(model, threshold, data)


@flow(name="all", log_prints=True)
def flow_all():
    """Pipeline complet : dépendances → code → données → modèle → évaluation → prédiction."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()
    data = prepare_data()
    model, threshold = train_model(data)
    save_model(model, threshold)
    evaluate_model(model, threshold, data)
    predict(model, threshold, data)


@flow(name="api", log_prints=True)
def flow_api():
    """Lance l'API FastAPI qui expose la fonction predict()."""
    start_api()


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "all": flow_all,
    "api": flow_api,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ML avec Prefect")
    parser.add_argument(
        "--flow", choices=FLOWS.keys(), default="all", help="flow à lancer"
    )
    args = parser.parse_args()
    FLOWS[args.flow]()
