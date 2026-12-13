import argparse
import sys
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TRAIN_PATH = ROOT / "data/processed/clients_prepared.csv"
BATCH_PATH = ROOT / "data/interim/lot_clients.csv"
REPORTS_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "model"
MODEL_NAME = "churn-model"
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"

FEATURE_COLUMNS = [
    "anciennete_mois",
    "contrat",
    "forfait",
    "region",
    "charges_mensuelles",
    "data_go_mois",
    "nb_appels_service_client",
]


def _setup():
    import os

    os.chdir(ROOT)
    mlflow.set_tracking_uri(TRACKING_URI)


def _read_data(path):
    return pd.read_csv(path)


def _features_and_labels(data):
    return data[FEATURE_COLUMNS], data["churn"].astype(int)


def collecter_lot(drift=0, seed=2027, n=2000):
    """Génère, nettoie et sauvegarde un nouveau lot de clients."""
    _setup()
    from src.generate_data import generate
    from src.pipeline import clean_clients
    from src.schema import validate_clients

    raw = generate(n=n, seed=seed, drift=float(drift))
    batch = clean_clients(raw)
    batch = validate_clients(batch)

    BATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(BATCH_PATH, index=False)
    print(f"Lot créé : {len(batch)} clients, drift={drift}, fichier={BATCH_PATH}")
    return str(BATCH_PATH)


def analyser_derive(batch_path=None):
    """Compare les variables explicatives du lot au jeu d'entraînement."""
    _setup()
    reference = _read_data(TRAIN_PATH)[FEATURE_COLUMNS]
    current = _read_data(batch_path or BATCH_PATH)[FEATURE_COLUMNS]

    report = Report(metrics=[DataDriftPreset(columns=FEATURE_COLUMNS)])
    snapshot = report.run(reference_data=reference, current_data=current)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REPORTS_DIR / "derive.html"
    snapshot.save_html(str(html_path))

    # Conserve aussi une copie distincte pour comparer drift=0 et drift=1.
    drift_value = int(round(
        float(_read_data(batch_path or BATCH_PATH)["charges_mensuelles"].mean())
        > float(reference["charges_mensuelles"].mean()) + 20
    ))
    snapshot.save_html(str(REPORTS_DIR / f"derive_drift_{drift_value}.html"))

    drift_share = None
    for metric in snapshot.dict().get("metrics", []):
        if metric.get("metric_name", "").startswith("DriftedColumnsCount"):
            value = metric.get("value") or {}
            drift_share = value.get("share")
            if drift_share is None:
                drift_share = value.get("share_of_drifted_columns")
            if drift_share is not None:
                break

    if drift_share is None:
        raise RuntimeError(
            "Impossible d'extraire la proportion de variables dérivées "
            "du rapport Evidently."
        )

    drift_share = float(drift_share)
    print(f"Part des variables dérivées : {drift_share:.1%}")
    print(f"Rapport HTML : {html_path}")
    return drift_share


def auc_champion_sur_lot(batch_path=None):
    """Mesure la perte d'AUC du champion sur le lot reçu."""
    _setup()
    client = MlflowClient(tracking_uri=TRACKING_URI)
    champion_version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champion_run = client.get_run(champion_version.run_id)

    auc_train = float(champion_run.data.metrics["auc"])
    batch = _read_data(batch_path or BATCH_PATH)
    X_batch, y_batch = _features_and_labels(batch)

    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    auc_batch = float(roc_auc_score(y_batch, champion.predict_proba(X_batch)[:, 1]))
    auc_loss = auc_train - auc_batch

    result = {
        "champion_version": int(champion_version.version),
        "auc_champion_train": auc_train,
        "auc_champion_lot": auc_batch,
        "perte_auc": auc_loss,
    }
    print(
        f"AUC entraînement={auc_train:.4f}, "
        f"AUC nouveau lot={auc_batch:.4f}, perte={auc_loss:.4f}"
    )
    return result


def decider(part_derive, perf):
    """Décide le réentraînement selon les seuils du TP."""
    retrain = float(part_derive) > 0.30 or float(perf["perte_auc"]) > 0.05
    bilan = {
        "part_variables_derivees": float(part_derive),
        **perf,
        "seuil_derive": 0.30,
        "seuil_perte_auc": 0.05,
        "reentrainement": bool(retrain),
        "decision": "reentrainer" if retrain else "rien_a_faire",
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "bilan.json").write_text(
        json.dumps(bilan, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(bilan, indent=2, ensure_ascii=False))
    return bilan


def reentrainer(batch_path=None):
    """Entraîne un challenger sur les anciennes données et la moitié du lot."""
    _setup()
    from src.schema import validate_clients

    old_data = _read_data(TRAIN_PATH)
    batch = validate_clients(_read_data(batch_path or BATCH_PATH))
    split_at = len(batch) // 2
    if split_at == 0 or split_at == len(batch):
        raise ValueError("Le lot doit contenir au moins deux clients.")

    training = pd.concat([old_data, batch.iloc[:split_at]], ignore_index=True)
    X_train, y_train = _features_and_labels(training)

    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    challenger = clone(champion)
    challenger.fit(X_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    challenger_path = MODEL_DIR / "challenger.joblib"
    joblib.dump(challenger, challenger_path)
    print(
        f"Challenger entraîné sur {len(training)} clients. "
        f"Évaluation réservée sur {len(batch) - split_at} clients."
    )
    return str(challenger_path)


def comparer_et_promouvoir(challenger_path, batch_path=None):
    """Compare champion et challenger sur la seconde moitié, puis promeut si meilleur."""
    _setup()
    client = MlflowClient(tracking_uri=TRACKING_URI)
    batch = _read_data(batch_path or BATCH_PATH)
    split_at = len(batch) // 2
    evaluation = batch.iloc[split_at:]
    X_eval, y_eval = _features_and_labels(evaluation)

    champion_version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    challenger = joblib.load(challenger_path)

    auc_champion = float(
        roc_auc_score(y_eval, champion.predict_proba(X_eval)[:, 1])
    )
    auc_challenger = float(
        roc_auc_score(y_eval, challenger.predict_proba(X_eval)[:, 1])
    )

    promoted = auc_challenger > auc_champion
    print(
        f"Comparaison sur le lot réservé : champion={auc_champion:.4f}, "
        f"challenger={auc_challenger:.4f}"
    )

    if promoted:
        with mlflow.start_run(run_name="challenger-surveillance") as run:
            mlflow.log_param("source", "mlops_surveillance")
            mlflow.log_param("champion_precedent", champion_version.version)
            mlflow.log_metrics({
                "auc": auc_challenger,
                "auc_evaluation_lot": auc_challenger,
            })
            model_info = mlflow.sklearn.log_model(
                sk_model=challenger,
                name="model",
            )

        registered = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=MODEL_NAME,
        )
        client.set_registered_model_alias(
            MODEL_NAME,
            "champion",
            int(registered.version),
        )
        print(f"Nouveau champion : version {registered.version}")
    else:
        print("Le challenger ne dépasse pas le champion : alias inchangé.")

    return {
        "promoted": promoted,
        "auc_champion_evaluation": auc_champion,
        "auc_challenger_evaluation": auc_challenger,
    }


def exporter_champion():
    """Exporte l'alias champion courant vers model/model.joblib."""
    _setup()
    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output = MODEL_DIR / "model.joblib"
    joblib.dump(champion, output)
    print(f"Champion exporté : {output}")
    return str(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drift", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()

    batch_path = collecter_lot(drift=args.drift)
    drift_share = analyser_derive(batch_path)
    performance = auc_champion_sur_lot(batch_path)
    decider(drift_share, performance)


if __name__ == "__main__":
    main()
