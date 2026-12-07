from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase15"
BLIND_DIR = OUTPUT_DIR / "blind_evaluation_package"
BLIND_PATH = BLIND_DIR / "blind_comparisons.json"
IDENTITY_PATH = BLIND_DIR / "identity_key.json"
SUMMARY_JSON_PATH = OUTPUT_DIR / "phase15_summary.json"
SUMMARY_MD_PATH = OUTPUT_DIR / "phase15_summary.md"

# identity_key.json uses these raw labels; reports use the display labels.
IDENTITY_LABELS = {
    "v1.0": "v1.0",
    "phase14-candidate": "Phase 14 candidate",
}

RATINGS = [
    ("BLIND-001", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-002", "Tie", None, "Poor", "Both outputs are repetitive and incoherent."),
    ("BLIND-003", "B", "v1.0", "Average", "No additional reason provided"),
    ("BLIND-004", "B", "v1.0", "Average", "No additional reason provided"),
    ("BLIND-005", "A", "v1.0", "Poor", "No additional reason provided"),
    ("BLIND-006", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-007", "B", "v1.0", "Poor", "No additional reason provided"),
    ("BLIND-008", "A", "v1.0", "Poor", "No additional reason provided"),
    ("BLIND-009", "A", "Phase 14 candidate", "Poor", "No additional reason provided"),
    ("BLIND-010", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-011", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-012", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-013", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-014", "A", "Phase 14 candidate", "Poor", "No additional reason provided"),
    ("BLIND-015", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-016", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-017", "A", "v1.0", "Poor", "No additional reason provided"),
    ("BLIND-018", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-019", "A", "Phase 14 candidate", "Poor", "No additional reason provided"),
    ("BLIND-020", "B", "v1.0", "Poor", "No additional reason provided"),
    ("BLIND-021", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-022", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-023", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-024", "A", "v1.0", "Average", "No additional reason provided"),
    ("BLIND-025", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-026", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-027", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-028", "Tie", None, "Poor", "No additional reason provided"),
    ("BLIND-029", "A", "v1.0", "Poor", "No additional reason provided"),
    ("BLIND-030", "Tie", None, "Poor", "No additional reason provided"),
]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculate_aggregates(records):
    preference_counts = Counter(
        record["resolved_preference"] for record in records
    )
    quality_counts = Counter(record["quality"] for record in records)
    total = len(records)
    preference_order = (
        "v1.0",
        "Phase 14 candidate",
        "Tie",
        "Cannot decide",
    )
    quality_order = (
        "Very poor",
        "Poor",
        "Average",
        "Good",
        "Excellent",
    )
    preference_totals = {
        label: preference_counts[label] for label in preference_order
    }
    quality_totals = {
        label: quality_counts[label] for label in quality_order
    }
    preference_percentages = {
        label: round(preference_totals[label] * 100 / total, 2)
        for label in preference_order
    }
    quality_percentages = {
        label: round(quality_totals[label] * 100 / total, 2)
        for label in quality_order
    }
    return {
        "preference_totals": preference_totals,
        "preference_percentages": preference_percentages,
        "quality_totals": quality_totals,
        "quality_percentages": quality_percentages,
        "total": total,
    }


def build_records():
    blind_items = json.loads(BLIND_PATH.read_text(encoding="utf-8"))
    identity = json.loads(IDENTITY_PATH.read_text(encoding="utf-8"))
    blind_by_id = {
        item["comparison_id"]: item
        for item in blind_items
    }
    records = []
    for comparison_id, anonymous_preference, mapped, quality, reason in RATINGS:
        blind = blind_by_id[comparison_id]
        mapping = identity[comparison_id]

        if anonymous_preference in ("A", "B"):
            resolved = IDENTITY_LABELS[mapping[anonymous_preference]]
        elif mapped is not None:
            raise ValueError(
                f"{comparison_id} has a mapped preference for a tie payload"
            )
        else:
            resolved = "Tie"

        if mapped is not None and resolved != mapped:
            raise ValueError(
                f"{comparison_id} mapped preference mismatch: "
                f"{resolved} != {mapped}"
            )
        records.append(
            {
                "comparison_id": comparison_id,
                "strategy": blind["strategy"],
                "seed": blind["seed"],
                "prompt_name": blind["prompt_name"],
                "anonymous_preference": anonymous_preference,
                "resolved_preference": resolved,
                "quality": quality,
                "reason": reason,
                "evaluation_status": "COMPLETED",
            }
        )
    return records


def write_json_results(records, blind_before, identity_before):
    aggregates = calculate_aggregates(records)
    result = {
        "evaluation_name": "Phase 15 Human Evaluation — 30 Comparisons",
        "evaluation_status": "COMPLETED",
        "evaluation_type": "UNBLINDED HUMAN EVALUATION",
        "completed_comparisons": len(records),
        "total_comparisons": 30,
        "completion_percentage": 100.0,
        "identity_mapping": {
            "v1.0": "original protected checkpoint",
            "candidate": "Phase 14 experimental candidate",
            "identity_key_reference": str(IDENTITY_PATH),
        },
        "aggregate": aggregates,
        "individual_records": records,
        "preservation": {
            "blind_comparisons_sha256": sha256_file(BLIND_PATH),
            "identity_key_sha256": sha256_file(IDENTITY_PATH),
            "blind_comparisons_sha256_before_ingestion": blind_before,
            "identity_key_sha256_before_ingestion": identity_before,
        },
        "limitations": [
            "The identity key was revealed during the evaluation process.",
            "This is an unblinded human evaluation, not a fully blind evaluation.",
            "No independent test set exists.",
            "Thirty comparisons are not enough to establish general language-model superiority.",
            "No statistical significance is claimed.",
        ],
        "release_recommendation": "D — RELEASE DECISION BLOCKED BY MISSING EVIDENCE",
    }
    path = OUTPUT_DIR / "human_evaluation_results.json"
    path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


def write_csv_results(records):
    path = OUTPUT_DIR / "human_evaluation_results.csv"
    fieldnames = [
        "comparison_id",
        "strategy",
        "seed",
        "anonymous_preference",
        "resolved_preference",
        "quality",
        "reason",
        "evaluation_status",
    ]
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    key: record[key]
                    for key in fieldnames
                }
            )
    return path


def write_report(records, result):
    aggregate = result["aggregate"]
    preference = aggregate["preference_totals"]
    preference_percent = aggregate["preference_percentages"]
    quality = aggregate["quality_totals"]
    quality_percent = aggregate["quality_percentages"]

    lines = [
        "# Phase 15 Human Evaluation Report",
        "",
        "## 1. Purpose and methodology",
        ("This report records the completed 30-comparison human evaluation "
        "of v1.0 and the Phase 14 experimental candidate."),
        "",
        ("The comparisons use the existing Phase 15 blind package metadata "
        "for prompt, strategy, seed, and anonymous A/B outputs."),
        "",
        "## 2. Evaluation status",
        "**Status: COMPLETED**",
        "",
        "**Evaluation type: UNBLINDED HUMAN EVALUATION**",
        "",
        "The identity key was revealed during the evaluation process.",
        "These ratings must not be described as a fully blind evaluation.",
        "The original blind package and identity key remain unchanged.",
        "",
        "## 3. Identity mapping",
        "- v1.0: protected original checkpoint",
        "- Phase 14 candidate: constant 1,500-update latest checkpoint",
        "",
        "## 4. Preference results",
        "",
        "| Preference | Count | Percentage |",
        "| --- | ---: | ---: |",
        f"| v1.0 | {preference['v1.0']} | {preference_percent['v1.0']:.2f}% |",
        (
            f"| Phase 14 candidate | {preference['Phase 14 candidate']} "
            f"| {preference_percent['Phase 14 candidate']:.2f}% |"
        ),
        f"| Tie | {preference['Tie']} | {preference_percent['Tie']:.2f}% |",
        (
            f"| Cannot decide | {preference['Cannot decide']} "
            f"| {preference_percent['Cannot decide']:.2f}% |"
        ),
        "",
        "## 5. Quality results",
        "",
        "| Rating | Count | Percentage |",
        "| --- | ---: | ---: |",
    ]
    for label in (
        "Very poor",
        "Poor",
        "Average",
        "Good",
        "Excellent",
    ):
        lines.append(
            f"| {label} | {quality[label]} "
            f"| {quality_percent[label]:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## 6. Individual comparison results",
            "",
            "| Comparison | Strategy | Seed | A/B preference | Resolved preference | Quality | Reason |",
            "| --- | --- | ---: | --- | --- | --- | --- |",
        ]
    )
    for record in records:
        reason = record["reason"].replace("|", "\\|")
        lines.append(
            f"| {record['comparison_id']} | {record['strategy']} "
            f"| {record['seed']} | {record['anonymous_preference']} "
            f"| {record['resolved_preference']} | {record['quality']} "
            f"| {reason} |"
        )
    lines.extend(
        [
            "",
            "## 7. Key observations",
            "- v1.0 received more preferences than the candidate.",
            "- The 60% tie rate makes the preference difference unsuitable for exaggeration.",
            "- 27 of 30 outputs were rated poor.",
            "- 3 of 30 outputs were rated average.",
            "- No output was rated good or excellent.",
            "",
            "## 8. Limitations",
            "- The identity key was revealed, so the evaluation was unblinded.",
            "- The 30 records do not establish general language-model superiority.",
            "- No independent test set is available.",
            "- No statistical significance is claimed.",
            "- Poor absolute quality ratings indicate that neither model has convincing quality in these comparisons.",
            "",
            "## 9. Implications for model release",
            ("The candidate remains experimental. The human evaluation does not "
            "resolve the missing independent-test requirement or establish "
            "general semantic quality."),
            "",
            "## 10. Final recommendation",
            "**D — RELEASE DECISION BLOCKED BY MISSING EVIDENCE**",
        ]
    )
    path = OUTPUT_DIR / "human_evaluation_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def update_summary(records, result):
    summary_backup_json = OUTPUT_DIR / "phase15_summary.pre-human-evaluation.json"
    summary_backup_md = OUTPUT_DIR / "phase15_summary.pre-human-evaluation.md"
    if not summary_backup_json.exists():
        summary_backup_json.write_text(
            SUMMARY_JSON_PATH.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    if not summary_backup_md.exists():
        summary_backup_md.write_text(
            SUMMARY_MD_PATH.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    summary = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    summary["human_evaluation"] = {
        "status": "COMPLETED",
        "evaluation_type": "UNBLINDED HUMAN EVALUATION",
        "completed_comparisons": len(records),
        "total_comparisons": 30,
        "results": str(OUTPUT_DIR / "human_evaluation_results.json"),
        "csv": str(OUTPUT_DIR / "human_evaluation_results.csv"),
        "report": str(OUTPUT_DIR / "human_evaluation_report.md"),
        "identity_key_was_revealed": True,
        "blind_package_preserved": True,
        "preferences": result["aggregate"]["preference_totals"],
        "preference_percentages": result["aggregate"]["preference_percentages"],
        "quality": result["aggregate"]["quality_totals"],
        "quality_percentages": result["aggregate"]["quality_percentages"],
    }
    summary["finding_status"]["human_generation_review"] = (
        "Completed; unblinded human evaluation"
    )
    summary["finding_status"]["human_blind_evaluation"] = (
        "Not applicable: identity key was revealed"
    )
    summary["release_recommendation"] = (
        "D — RELEASE DECISION BLOCKED BY MISSING EVIDENCE"
    )

    for finding in summary["evidence_table"]:
        if finding["finding"] == "Human blind evaluation":
            finding["classification"] = "Completed; unblinded"
            finding["evidence"] = (
                "30 ratings completed after identity-key revelation; "
                "not a fully blind evaluation"
            )
        if finding["finding"] == "Release qualification":
            finding["classification"] = "Blocked"
            finding["evidence"] = (
                "Independent test and remaining evidence gaps prevent release"
            )

    SUMMARY_JSON_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    original_markdown = SUMMARY_MD_PATH.read_text(encoding="utf-8")
    human_section = [
        "",
        "## Human evaluation update",
        "",
        "- Status: **COMPLETED**",
        "- Evaluation type: **UNBLINDED HUMAN EVALUATION**",
        "- v1.0 preferred: 9 (30%)",
        "- Phase 14 candidate preferred: 3 (10%)",
        "- Ties: 18 (60%)",
        "- Poor quality: 27 (90%)",
        "- Average quality: 3 (10%)",
        "",
        ("The identity key was revealed during evaluation, so this must not "
        "be described as fully blind. The original blind package remains "
        "unchanged."),
        "",
        ("Human evaluation does not resolve the missing independent-test "
        "requirement. The release recommendation remains:"),
        "",
        "**D. Release decision blocked by missing evidence.**",
        "",
    ]
    SUMMARY_MD_PATH.write_text(
        original_markdown.rstrip() + "\n" + "\n".join(human_section),
        encoding="utf-8",
    )


def validate(records, result, csv_path):
    if len(records) != 30:
        raise ValueError("Expected exactly 30 human records")
    ids = [record["comparison_id"] for record in records]
    expected_ids = [f"BLIND-{index:03d}" for index in range(1, 31)]
    if ids != expected_ids:
        raise ValueError("Comparison IDs are not the required complete sequence")

    blind_items = json.loads(BLIND_PATH.read_text(encoding="utf-8"))
    blind_ids = [item["comparison_id"] for item in blind_items]
    if set(blind_ids) != set(expected_ids) or len(blind_ids) != 30:
        raise ValueError("Blind package comparison metadata is incomplete")

    aggregates = calculate_aggregates(records)
    if aggregates != result["aggregate"]:
        raise ValueError("Recorded aggregate differs from recalculated aggregate")

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        csv_records = list(csv.DictReader(file))
    if len(csv_records) != 30:
        raise ValueError("CSV does not contain exactly 30 records")

    parsed = json.loads((OUTPUT_DIR / "human_evaluation_results.json").read_text(
        encoding="utf-8"
    ))
    if parsed["evaluation_type"] != "UNBLINDED HUMAN EVALUATION":
        raise ValueError("Unblinded status is missing")
    return parsed


def main():
    blind_before = sha256_file(BLIND_PATH)
    identity_before = sha256_file(IDENTITY_PATH)
    records = build_records()
    result = write_json_results(records, blind_before, identity_before)
    csv_path = write_csv_results(records)
    write_report(records, result)
    update_summary(records, result)
    parsed = validate(records, result, csv_path)
    print(json.dumps(parsed["aggregate"], indent=2))


if __name__ == "__main__":
    main()
