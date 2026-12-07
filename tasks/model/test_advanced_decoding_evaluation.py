import torch

from tasks.model.evaluate_advanced_decoding import (
    build_settings_grid,
    choose_validation_starts,
    reference_overlap_metrics,
)


def test_reference_overlap_reports_unigram_bigram_and_lcs_scores():
    metrics = reference_overlap_metrics(
        candidate=[1, 2, 4],
        reference=[1, 2, 3],
    )

    assert metrics == {
        "reference_unigram_f1": 2 / 3,
        "reference_bigram_f1": 0.5,
        "reference_lcs_ratio": 2 / 3,
    }


def test_validation_prompts_are_selected_at_newline_boundaries():
    validation_ids = torch.zeros(200, dtype=torch.long)
    validation_ids[[9, 79, 129]] = 5

    starts = choose_validation_starts(validation_ids, newline_id=5)

    assert len(starts) == 3
    assert len(set(starts)) == 3
    assert all(validation_ids[start - 1].item() == 5 for start in starts)


def test_settings_grid_contains_sampling_penalty_and_stop_comparisons():
    settings = build_settings_grid(eos_id=3, newline_id=4)
    by_name = {item["name"]: item for item in settings}

    assert len(settings) == 26
    assert by_name["temperature_0.8"]["strategy"] == "temperature"
    assert by_name["top_k_20"]["top_k"] == 20
    assert by_name["top_p_0.90"]["top_p"] == 0.9
    assert by_name["combined_t0.8_k20_p0.90"]["strategy"] == "combined"
    assert by_name["repetition_penalty_1.10"]["repetition_penalty"] == 1.1
    assert by_name["frequency_penalty_0.25"]["frequency_penalty"] == 0.25
    assert by_name["combined_stop_at_eos"]["stop_token_ids"] == [3]
    assert by_name["combined_stop_at_newline"]["stop_token_ids"] == [4]
