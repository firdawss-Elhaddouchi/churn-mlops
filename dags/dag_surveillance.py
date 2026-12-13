import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pendulum
from airflow.sdk import dag, task


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


@dag(
    dag_id="mlops_surveillance",
    description="Weekly drift monitoring and conditional model retraining",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule="@weekly",
    catchup=False,
    params={"drift": 0},
    tags=["mlops", "evidently", "churn"],
)
def mlops_surveillance():

    @task
    def collecter(params=None):
        import os
        os.chdir(PROJECT_ROOT)
        from src.monitor import collecter_lot

        drift = int((params or {}).get("drift", 0))
        return collecter_lot(drift=drift)

    @task
    def analyser(batch_path):
        import os
        os.chdir(PROJECT_ROOT)
        from src.monitor import analyser_derive

        return analyser_derive(batch_path)

    @task
    def mesurer_performance(batch_path):
        import os
        os.chdir(PROJECT_ROOT)
        from src.monitor import auc_champion_sur_lot

        return auc_champion_sur_lot(batch_path)

    @task
    def decider_tache(part_derive, performance):
        import os
        os.chdir(PROJECT_ROOT)
        from src.monitor import decider

        return decider(part_derive, performance)

    @task.branch
    def choisir_branche(bilan):
        if bilan["reentrainement"]:
            return "alerte_reentrainement"
        return "rien_a_faire"

    @task
    def alerte_reentrainement(bilan):
        alert_path = PROJECT_ROOT / "reports/alertes_reentrainement.log"
        alert_path.parent.mkdir(parents=True, exist_ok=True)

        alert = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **bilan,
        }
        with alert_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(alert, ensure_ascii=False) + "\n")

        print(f"Retraining alert written to {alert_path}")
        return str(alert_path)

    @task
    def reentrainer(batch_path):
        import os
        os.chdir(PROJECT_ROOT)
        from src.monitor import reentrainer as entrainer_challenger

        return entrainer_challenger(batch_path)

    @task
    def comparer_promouvoir(challenger_path):
        import os
        os.chdir(PROJECT_ROOT)
        from src.monitor import comparer_et_promouvoir

        return comparer_et_promouvoir(challenger_path)

    @task
    def exporter(resultat_comparaison):
        import os
        os.chdir(PROJECT_ROOT)
        from src.monitor import exporter_champion

        print(f"Comparison result: {resultat_comparaison}")
        return exporter_champion()

    @task
    def rien_a_faire():
        print("No retraining needed; the current champion is kept.")

    batch = collecter()
    drift_share = analyser(batch)
    performance = mesurer_performance(batch)
    bilan = decider_tache(drift_share, performance)
    branche = choisir_branche(bilan)

    alert = alerte_reentrainement(bilan)
    no_op = rien_a_faire()
    challenger = reentrainer(batch)

    branche >> [alert, no_op]
    alert >> challenger

    comparaison = comparer_promouvoir(challenger)
    exporter(comparaison)


mlops_surveillance()
