"""
main.py — Atelier 2 : exécution du pipeline ML depuis le terminal

Exemples :
    python main.py --prepare            # charger et préparer les données
    python main.py --train              # entraîner XGBoost et sauvegarder model.joblib
    python main.py --train --tune       # idem, mais en relançant GridSearchCV (plus long)
    python main.py --evaluate           # recharger model.joblib et l'évaluer sur le test
    python main.py --predict            # prédire 5 patients du test avec le modèle sauvegardé
    python main.py --select             # recalculer les 30 meilleures variables
    python main.py --all                # tout enchaîner
"""

import argparse

import model_pipeline as mp


def step_prepare(args):
    """Étape 1 : préparation des données."""
    print("=== Préparation des données ===")
    X_train, X_test, y_train, y_test = mp.prepare_data(
        args.data, features=mp.SELECTED_FEATURES
    )
    print(f"Train : {X_train.shape[0]} patients | Test : {X_test.shape[0]} patients")
    print(f"Variables utilisées : {X_train.shape[1]}")
    print(
        f"Traitement modifié → train : {y_train.mean():.1%} | test : {y_test.mean():.1%}"
    )
    return X_train, X_test, y_train, y_test


def step_select(args):
    """Recalcule le classement des variables (doit redonner SELECTED_FEATURES)."""
    print("=== Choix des variables (importance par permutation) ===")
    X_train, _, y_train, _ = mp.prepare_data(args.data)
    features = mp.select_features(X_train, y_train, n_features=30)
    print("30 meilleures variables :", features)
    print("Identique au notebook :", features == mp.SELECTED_FEATURES)


def step_train(args, data):
    """Étape 2 : entraînement, choix du seuil et sauvegarde."""
    X_train, _, y_train, _ = data
    print("=== Entraînement de XGBoost ===")
    model = mp.train_model(X_train, y_train, tune=args.tune)
    threshold = mp.find_threshold(model, X_train, y_train, target_recall=0.80)
    print(f"Seuil retenu (rappel ≥ 80 % sur le train) : {threshold}")
    mp.save_model(
        model, args.model, threshold=threshold, features=list(X_train.columns)
    )
    print(f"Modèle sauvegardé dans {args.model}")


def step_evaluate(args, data):
    """Étape 3 : chargement du modèle et évaluation sur le test."""
    _, X_test, _, y_test = data
    print("=== Évaluation sur le test ===")
    model, threshold, features = mp.load_model(args.model)
    results = mp.evaluate_model(model, X_test[features], y_test, threshold=threshold)
    for name, value in results.items():
        print(f"{name:17s}: {value}")


def step_predict(args, data):
    """Étape 4 : prédiction pour quelques patients du test."""
    _, X_test, _, y_test = data
    print("=== Prédiction (5 patients du test) ===")
    model, threshold, features = mp.load_model(args.model)
    result = mp.predict(model, X_test[features].head(5), threshold=threshold)
    result["reel"] = y_test.head(5).values
    print(result.to_string())


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline ML : modification du traitement antidiabétique"
    )
    parser.add_argument("--prepare", action="store_true", help="préparer les données")
    parser.add_argument(
        "--select", action="store_true", help="recalculer les meilleures variables"
    )
    parser.add_argument(
        "--train", action="store_true", help="entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--tune", action="store_true", help="relancer GridSearchCV pendant --train"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="évaluer le modèle sauvegardé"
    )
    parser.add_argument(
        "--predict", action="store_true", help="prédire avec le modèle sauvegardé"
    )
    parser.add_argument("--all", action="store_true", help="exécuter toutes les étapes")
    parser.add_argument(
        "--data", default="data_clean.csv", help="chemin du fichier CSV"
    )
    parser.add_argument(
        "--model", default="model.joblib", help="chemin du modèle sauvegardé"
    )
    args = parser.parse_args()

    if not any(
        [args.prepare, args.select, args.train, args.evaluate, args.predict, args.all]
    ):
        parser.print_help()
        return

    if args.select:
        step_select(args)

    if args.prepare or args.train or args.evaluate or args.predict or args.all:
        data = step_prepare(args)
        if args.train or args.all:
            step_train(args, data)
        if args.evaluate or args.all:
            step_evaluate(args, data)
        if args.predict or args.all:
            step_predict(args, data)


if __name__ == "__main__":
    main()
