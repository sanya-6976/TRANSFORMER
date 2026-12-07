import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase15"


def test_human_evaluation_artifacts_exist_and_parse():
    json_path = OUTPUT_DIR / "human_evaluation_results.json"
    csv_path = OUTPUT_DIR / "human_evaluation_results.csv"

    report = json.loads(json_path.read_text(encoding="utf-8"))
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert report["evaluation_type"] == "UNBLINDED HUMAN EVALUATION"
    assert report["completed_comparisons"] == 30
    assert len(report["individual_records"]) == 30
    assert len(rows) == 30


def test_human_evaluation_aggregates():
    report = json.loads(
        (OUTPUT_DIR / "human_evaluation_results.json").read_text(
            encoding="utf-8"
        )
    )
    preference = report["aggregate"]["preference_totals"]
    quality = report["aggregate"]["quality_totals"]

    assert preference["v1.0"] == 9
    assert preference["Phase 14 candidate"] == 3
    assert preference["Tie"] == 18
    assert preference["Cannot decide"] == 0
    assert sum(preference.values()) == 30
    assert quality["Poor"] == 27
    assert quality["Average"] == 3
    assert quality["Very poor"] == 0
    assert quality["Good"] == 0
    assert quality["Excellent"] == 0
    assert sum(quality.values()) == 30


def test_human_comparison_ids_are_complete():
    report = json.loads(
        (OUTPUT_DIR / "human_evaluation_results.json").read_text(
            encoding="utf-8"
        )
    )
    ids = [
        record["comparison_id"]
        for record in report["individual_records"]
    ]
    assert ids == [f"BLIND-{index:03d}" for index in range(1, 31)]
