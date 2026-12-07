from tasks.evaluation.run_phase15 import (
    bigram_trigram_metrics,
    discover_candidate_checkpoint,
    prepare_blind_package,
)


def test_phase14_candidate_identity_is_discovered_from_phase14_artifacts():
    summary, candidate = discover_candidate_checkpoint()

    assert summary["selected_schedule"] == "constant"
    assert candidate.name == "latest_checkpoint.pt"
    assert "continuation-1500-constant-seed42" in str(candidate)


def test_repetition_metrics_are_finite_and_bounded():
    repeated_bigram, repeated_trigram = bigram_trigram_metrics(
        [1, 1, 1, 1, 2, 2]
    )

    assert 0.0 <= repeated_bigram <= 1.0
    assert 0.0 <= repeated_trigram <= 1.0


def test_blind_package_hides_identity_map_from_public_output():
    original = [
        {
            "prompt_name": "dialogue",
            "prompt": "prompt",
            "strategy": "greedy",
            "seed": 42,
            "continuation": "original continuation",
            "generated_token_ids": [1, 2],
        }
    ]
    candidate = [
        {
            "prompt_name": "dialogue",
            "prompt": "prompt",
            "strategy": "greedy",
            "seed": 42,
            "continuation": "candidate continuation",
            "generated_token_ids": [3, 4],
        }
    ]

    blind = prepare_blind_package(original, candidate)

    assert blind[0]["comparison_id"] == "BLIND-001"
    assert set(blind[0]["outputs"][0]) == {"anonymous_id", "text"}
    assert set(blind[0]["_identity_map"]) == {"A", "B"}
