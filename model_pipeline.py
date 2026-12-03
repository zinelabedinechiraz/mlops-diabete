"""
model_pipeline.py — Atelier 2 : modularisation du code
Projet : prédire la modification du traitement antidiabétique (cible `change`)
Données : data_clean.csv (préparées par le groupe), modèle : XGBoost

Chaque étape du notebook « membre_6_final.ipynb » devient une fonction :
    prepare_data()     → charger, retirer les fuites de données, séparer train / test
    select_features()  → choisir les variables les plus utiles (importance par permutation)
    train_model()      → entraîner XGBoost (avec les meilleurs réglages, ou GridSearchCV)
    find_threshold()   → choisir le seuil pour avoir un rappel ≥ 80 %
    evaluate_model()   → calculer AUC, rappel, précision, accuracy, F1
    save_model()       → sauvegarder le modèle avec joblib
    load_model()       → recharger un modèle sauvegardé
    predict()          → prédire de nouveaux patients
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Constantes (résultats du notebook)
# ---------------------------------------------------------------------------
TARGET = "change"  # 1 = traitement antidiabétique modifié
RANDOM_STATE = 42

# Variables connues seulement après la sortie du patient
AFTER_DISCHARGE = ["readmitted", "discharge_disposition_id"]
# Variables construites à partir des antidiabétiques : elles contiennent la réponse
LEAKAGE = ["diabetesMed", "nb_medicaments", "insulin_bin", "metformin_bin"]

# Meilleurs réglages trouvés par GridSearchCV dans le notebook (partie 8)
BEST_PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.03,
    "max_depth": 5,
    "min_child_weight": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
}

# Grille utilisée par GridSearchCV (option --tune)
PARAM_GRID = {
    "n_estimators": [300, 600],
    "learning_rate": [0.03, 0.06],
    "max_depth": [3, 5],
    "min_child_weight": [1, 20],
}

# Les 30 variables retenues dans le notebook (partie 7), de la plus utile à la moins utile
SELECTED_FEATURES = [
    "autres_medicaments",
    "A1Cresult",
    "max_glu_serum",
    "diag_1_Diabete",
    "time_in_hospital",
    "diag_1_Digestif",
    "diag_2_Diabete",
    "num_procedures",
    "num_lab_procedures",
    "admission_source_id_Autre",
    "age",
    "number_diagnoses",
    "number_emergency",
    "diag_3_Diabete",
    "number_outpatient",
    "gender",
    "diag_2_Circulatoire",
    "admission_source_id_Urgences",
    "diag_2_Digestif",
    "admission_type_id_Urgence",
    "diag_1_Respiratoire",
    "diag_3_Autre",
    "race_Other",
    "number_inpatient",
    "admission_type_id_Programmee",
    "race_Caucasian",
    "diag_1_Autre",
    "race_AfricanAmerican",
    "diag_1_Musculaire",
    "diag_2_Musculaire",
]


def _cv():
    """Validation croisée à 5 plis, utilisée partout (sur le train uniquement)."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ---------------------------------------------------------------------------
# 1. Préparation des données
# ---------------------------------------------------------------------------
def prepare_data(path="data_clean.csv", test_size=0.2, features=None):
    """Charge les données nettoyées, retire les fuites et sépare train / test.

    Étapes :
      1. lecture du CSV et suppression des doublons ;
      2. création de `autres_medicaments` = num_medications - nb_medicaments
         (médicaments qui ne sont pas des antidiabétiques) ;
      3. suppression des variables connues après la sortie et des variables
         qui contiennent la réponse, ainsi que `num_medications` ;
      4. séparation stratifiée train (80 %) / test (20 %) ;
      5. si `features` est donné, on garde seulement ces colonnes.

    Args:
        path: chemin du fichier CSV.
        test_size: part des données gardée pour le test.
        features: liste de colonnes à garder (None = toutes les 50 variables).

    Returns:
        X_train, X_test, y_train, y_test
    """
    df = pd.read_csv(path).drop_duplicates()
    if TARGET not in df.columns:
        raise ValueError(f"La colonne cible '{TARGET}' est absente de {path}")

    df["autres_medicaments"] = df["num_medications"] - df["nb_medicaments"]
    y = df[TARGET]
    X = df.drop(columns=[TARGET, "num_medications"] + AFTER_DISCHARGE + LEAKAGE)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    if features is not None:
        X_train, X_test = X_train[features], X_test[features]
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 2. Choix des variables
# ---------------------------------------------------------------------------
def select_features(X_train, y_train, n_features=30):
    """Classe les variables par importance par permutation et garde les meilleures.

    Le classement est fait uniquement à l'intérieur du train (75 % pour
    apprendre, 25 % pour mesurer) : le test n'est jamais utilisé.

    Returns:
        La liste des `n_features` variables les plus utiles.
    """
    Xa, Xb, ya, yb = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=0
    )
    model = XGBClassifier(**BEST_PARAMS, random_state=RANDOM_STATE).fit(Xa, ya)
    perm = permutation_importance(
        model,
        Xb,
        yb,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    ranking = pd.Series(perm.importances_mean, index=X_train.columns)
    return list(ranking.sort_values(ascending=False).index[:n_features])


# ---------------------------------------------------------------------------
# 3. Entraînement
# ---------------------------------------------------------------------------
def train_model(X_train, y_train, tune=False):
    """Entraîne un XGBoost.

    Args:
        tune: False = utilise les meilleurs réglages du notebook (rapide) ;
              True = relance GridSearchCV sur la grille PARAM_GRID (plus long).

    Returns:
        Le modèle entraîné sur tout le train.
    """
    if not tune:
        model = XGBClassifier(**BEST_PARAMS, random_state=RANDOM_STATE)
        return model.fit(X_train, y_train)

    base = XGBClassifier(subsample=0.8, colsample_bytree=0.7, random_state=RANDOM_STATE)
    search = GridSearchCV(base, PARAM_GRID, scoring="roc_auc", cv=_cv(), n_jobs=-1)
    search.fit(X_train, y_train)
    print("Meilleurs réglages :", search.best_params_)
    print("AUC validation     :", round(search.best_score_, 3))
    return search.best_estimator_


def find_threshold(model, X_train, y_train, target_recall=0.80):
    """Choisit le plus grand seuil qui garde un rappel ≥ `target_recall`.

    Les probabilités viennent de `cross_val_predict` : chaque patient du train
    est prédit par un modèle qui ne l'a pas vu. Le test n'est pas utilisé.
    """
    proba = cross_val_predict(
        clone(model), X_train, y_train, cv=_cv(), method="predict_proba"
    )[:, 1]
    thresholds = np.arange(0.05, 0.95, 0.01)
    valid = [
        s for s in thresholds if recall_score(y_train, proba >= s) >= target_recall
    ]
    return round(float(max(valid)), 2) if valid else 0.5


# ---------------------------------------------------------------------------
# 4. Évaluation
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, threshold=0.5):
    """Calcule les métriques sur le test.

    Returns:
        Un dictionnaire : auc, recall, precision, accuracy, f1, confusion_matrix.
    """
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "auc": round(roc_auc_score(y_test, proba), 3),
        "recall": round(recall_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "f1": round(f1_score(y_test, pred), 3),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


# ---------------------------------------------------------------------------
# 5. Sauvegarde / chargement
# ---------------------------------------------------------------------------
def save_model(model, path="model.joblib", threshold=0.5, features=None):
    """Sauvegarde le modèle, son seuil et la liste des colonnes avec joblib."""
    bundle = {
        "model": model,
        "threshold": threshold,
        "features": list(features) if features is not None else None,
    }
    joblib.dump(bundle, path)
    return path


def load_model(path="model.joblib"):
    """Recharge un modèle sauvegardé par save_model().

    Returns:
        model, threshold, features
    """
    bundle = joblib.load(path)
    return bundle["model"], bundle["threshold"], bundle["features"]


# ---------------------------------------------------------------------------
# 6. Prédiction
# ---------------------------------------------------------------------------
def predict(model, X, threshold=0.5):
    """Prédit la modification du traitement pour de nouveaux patients.

    Returns:
        Un DataFrame avec la probabilité de modification et l'alerte (1 = à vérifier).
    """
    proba = model.predict_proba(X)[:, 1]
    return pd.DataFrame(
        {"probabilite": proba.round(3), "alerte": (proba >= threshold).astype(int)},
        index=X.index,
    )
