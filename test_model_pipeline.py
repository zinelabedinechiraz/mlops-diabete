"""
test_model_pipeline.py — Atelier 3 : exemple de tests unitaires (pytest)

Chaque test vérifie une fonction de model_pipeline.py toute seule.
Lancer :  pytest -q test_model_pipeline.py
"""

import pytest

import model_pipeline as mp

DATA = "data_clean.csv"


@pytest.fixture(scope="module")
def data():
    """Prépare les données une seule fois pour tous les tests."""
    return mp.prepare_data(DATA, features=mp.SELECTED_FEATURES)


@pytest.fixture(scope="module")
def small_model(data):
    """Petit modèle entraîné sur 3 000 patients (pour des tests rapides)."""
    X_train, _, y_train, _ = data
    return mp.train_model(X_train.head(3000), y_train.head(3000))


def test_prepare_data_split(data):
    """Le découpage donne 80 % / 20 % et garde la même part de 'change'."""
    X_train, X_test, y_train, y_test = data
    total = len(X_train) + len(X_test)
    assert abs(len(X_test) / total - 0.2) < 0.01
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_prepare_data_no_leakage(data):
    """Les variables qui contiennent la réponse ont bien été retirées."""
    X_train = data[0]
    interdites = mp.LEAKAGE + mp.AFTER_DISCHARGE + [mp.TARGET, "num_medications"]
    assert not set(interdites) & set(X_train.columns)
    assert list(X_train.columns) == mp.SELECTED_FEATURES


def test_prepare_data_missing_file():
    """Un fichier qui n'existe pas doit lever une erreur."""
    with pytest.raises(FileNotFoundError):
        mp.prepare_data("fichier_inexistant.csv")


def test_evaluate_model_metrics(data, small_model):
    """Les métriques sont entre 0 et 1, et l'AUC est meilleure que le hasard."""
    _, X_test, _, y_test = data
    results = mp.evaluate_model(small_model, X_test, y_test, threshold=0.36)
    for name in ["auc", "recall", "precision", "accuracy", "f1"]:
        assert 0 <= results[name] <= 1
    assert results["auc"] > 0.5


def test_save_and_load_model(tmp_path, data, small_model):
    """Un modèle sauvegardé puis rechargé donne les mêmes prédictions."""
    X_test = data[1]
    path = tmp_path / "model.joblib"
    mp.save_model(small_model, path, threshold=0.36, features=mp.SELECTED_FEATURES)
    model, threshold, features = mp.load_model(path)
    assert threshold == 0.36
    assert features == mp.SELECTED_FEATURES
    assert (model.predict(X_test) == small_model.predict(X_test)).all()


def test_predict(data, small_model):
    """predict() renvoie une probabilité et une alerte pour chaque patient."""
    X_test = data[1].head(10)
    result = mp.predict(small_model, X_test, threshold=0.36)
    assert len(result) == 10
    assert result["probabilite"].between(0, 1).all()
    assert set(result["alerte"]) <= {0, 1}
