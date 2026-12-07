import json

import pytest

from tasks.model.evaluate_generation_quality import (
    PROJECT_ROOT,
    get_default_output_path,
    save_evaluation_report,
)


def test_default_report_path_matches_checkpoint_experiment():
    checkpoint = (
        PROJECT_ROOT
        / "checkpoints"
        / "shakespeare_continuation"
        / "best_checkpoint.pt"
    )

    assert get_default_output_path(checkpoint) == (
        PROJECT_ROOT
        / "outputs"
        / "shakespeare_continuation"
        / "generation_evaluation.json"
    )


def test_external_checkpoint_requires_explicit_report_path(tmp_path):
    checkpoint = tmp_path / "custom_checkpoint.pt"

    with pytest.raises(ValueError, match="require an explicit --output"):
        get_default_output_path(checkpoint)


def test_save_report_refuses_to_overwrite_existing_file(tmp_path):
    output_path = tmp_path / "report.json"
    output_path.write_text("existing report", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_evaluation_report({"result": "new"}, output_path)

    assert output_path.read_text(encoding="utf-8") == "existing report"


def test_save_report_writes_utf8_json_without_overwrite(tmp_path):
    output_path = tmp_path / "nested" / "report.json"
    report = {"continuation": "café"}

    save_evaluation_report(report, output_path)

    assert json.loads(output_path.read_text(encoding="utf-8")) == report
