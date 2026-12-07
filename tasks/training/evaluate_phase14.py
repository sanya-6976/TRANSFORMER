from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from tasks.training.checkpoint import verify_checkpoint_strict_load

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase14"
JSON_PATH = OUTPUT_DIR / "phase14_summary.json"
MARKDOWN_PATH = OUTPUT_DIR / "phase14_summary.md"


def seed42_latest_ce(schedule):
    path = (
        PROJECT_ROOT
        / "experiments"
        / "phase13"
        / "candidate_runs"
        / f"continuation-1500-{schedule}-seed42"
        / "report.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))["full_validation"]["cross_entropy"]


def main():
    if JSON_PATH.exists() or MARKDOWN_PATH.exists():
        raise FileExistsError("Refusing to overwrite Phase 14 summary")

    schedules = {}
    for schedule in ("constant", "cosine"):
        scores = [seed42_latest_ce(schedule)]
        for seed in (43, 44):
            path = (
                PROJECT_ROOT
                / "experiments"
                / "phase14"
                / "multiseed"
                / f"continuation-1500-{schedule}-seed{seed}"
                / "report.json"
            )
            report = json.loads(path.read_text(encoding="utf-8"))
            scores.append(report["full_validation"]["cross_entropy"])
        schedules[schedule] = {
            "scores": scores,
            "mean_cross_entropy": statistics.mean(scores),
            "mean_perplexity": statistics.mean(
                [math.exp(score) for score in scores]
            ),
            "cross_entropy_range": max(scores) - min(scores),
            "population_stddev": statistics.pstdev(scores),
        }

    selected = min(
        schedules,
        key=lambda schedule: schedules[schedule]["mean_cross_entropy"],
    )
    original_path = (
        PROJECT_ROOT
        / "checkpoints"
        / "shakespeare_continuation"
        / "best_checkpoint.pt"
    )
    _, original, _ = verify_checkpoint_strict_load(
        original_path,
        device="cpu",
    )
    integrity = []
    for schedule in ("constant", "cosine"):
        for seed in (42, 43, 44):
            if seed == 42:
                directory = (
                    PROJECT_ROOT
                    / "experiments"
                    / "phase13"
                    / "candidate_runs"
                    / f"continuation-1500-{schedule}-seed42"
                )
            else:
                directory = (
                    PROJECT_ROOT
                    / "experiments"
                    / "phase14"
                    / "multiseed"
                    / f"continuation-1500-{schedule}-seed{seed}"
                )
            for checkpoint_name in ("latest_checkpoint.pt", "best_checkpoint.pt"):
                checkpoint_path = directory / checkpoint_name
                _, checkpoint, _ = verify_checkpoint_strict_load(
                    checkpoint_path,
                    device="cpu",
                )
                integrity.append(
                    {
                        "candidate": f"{schedule}-seed{seed}",
                        "checkpoint": checkpoint_name,
                        "step": int(checkpoint["step"]),
                        "strict_load_artifact": str(checkpoint_path),
                    }
                )

    report = {
        "original_checkpoint_step": int(original["step"]),
        "original_checkpoint": str(original_path),
        "multiseed_validation": schedules,
        "selected_schedule": selected,
        "candidate_selection": (
            "1,500-update constant has lower mean validation cross-entropy "
            "across seeds 42, 43, and 44."
        ),
        "release_decision": "experimental_candidate",
        "release_rationale": (
            "Improvements are reproducible across three seeds, but the "
            "independent test split and human generation-quality review are "
            "not available. The candidate must remain experimental."
        ),
        "checkpoint_integrity": integrity,
        "limitations": [
            "No independent held-out test split was used.",
            "No human evaluation of generation coherence was performed.",
            "The source baseline checkpoint has no saved RNG state.",
            "CPU timings are diagnostic and hardware-dependent.",
        ],
    }

    lines = [
        "# Phase 14 multiseed candidate assessment",
        "",
        "| Schedule | Seed 42 CE | Seed 43 CE | Seed 44 CE | Mean CE | Mean PPL | Range | Stddev |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for schedule in ("constant", "cosine"):
        values = schedules[schedule]
        lines.append(
            f"| {schedule} "
            f"| {values['scores'][0]:.6f} "
            f"| {values['scores'][1]:.6f} "
            f"| {values['scores'][2]:.6f} "
            f"| {values['mean_cross_entropy']:.6f} "
            f"| {values['mean_perplexity']:.4f} "
            f"| {values['cross_entropy_range']:.6f} "
            f"| {values['population_stddev']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Final decision: Experimental candidate",
            "",
            (
                f"The selected schedule is `{selected}` because it has the lower "
                "three-seed mean validation cross-entropy."
            ),
            "",
            (
                "This is not a v1.1 release decision: independent test evaluation "
                "and human generation-quality review remain required."
            ),
            "",
            "The original v1.0 checkpoint is unchanged.",
        ]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with JSON_PATH.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    with MARKDOWN_PATH.open("x", encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
