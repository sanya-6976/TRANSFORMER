import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

import torch

from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.evaluate_generation_quality import calculate_metrics
from tasks.model.generate_text import CHECKPOINT_PATH, load_model_and_tokenizer
from tasks.model.generation import generate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase13_4" / "advanced_decoding"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "validation.txt"
TOKENIZER_PATH = PROJECT_ROOT / "data" / "tokenized" / "bpe_tokenizer.json"
SEEDS = (42, 123)
PROMPT_LENGTH = 24
REFERENCE_LENGTH = 40
MAX_NEW_TOKENS = 40


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_validation_starts(validation_ids, newline_id):
    last_start = len(validation_ids) - PROMPT_LENGTH - REFERENCE_LENGTH
    candidates = [
        index
        for index in range(1, last_start + 1)
        if validation_ids[index - 1].item() == newline_id
    ]
    if len(candidates) < 3:
        raise ValueError(
            "Validation data has fewer than three usable line starts"
        )

    selected = []
    for fraction in (0.1, 0.5, 0.9):
        target = round(last_start * fraction)
        candidate = min(
            (index for index in candidates if index not in selected),
            key=lambda index: abs(index - target),
        )
        selected.append(candidate)
    return selected


def _ngram_counts(token_ids, n):
    return Counter(
        tuple(token_ids[index:index + n])
        for index in range(max(0, len(token_ids) - n + 1))
    )


def _multiset_f1(candidate, reference, n):
    candidate_counts = _ngram_counts(candidate, n)
    reference_counts = _ngram_counts(reference, n)
    candidate_total = sum(candidate_counts.values())
    reference_total = sum(reference_counts.values())
    if candidate_total == 0 or reference_total == 0:
        return 0.0
    overlap = sum((candidate_counts & reference_counts).values())
    precision = overlap / candidate_total
    recall = overlap / reference_total
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _lcs_ratio(candidate, reference):
    if not reference:
        return 0.0
    previous = [0] * (len(reference) + 1)
    for candidate_token in candidate:
        current = [0]
        for index, reference_token in enumerate(reference, start=1):
            if candidate_token == reference_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1] / len(reference)


def reference_overlap_metrics(candidate, reference):
    return {
        "reference_unigram_f1": _multiset_f1(candidate, reference, 1),
        "reference_bigram_f1": _multiset_f1(candidate, reference, 2),
        "reference_lcs_ratio": _lcs_ratio(candidate, reference),
    }


def _settings(
    name,
    strategy,
    temperature=1.0,
    top_k=None,
    top_p=0.9,
    repetition_penalty=1.0,
    frequency_penalty=0.0,
    stop_token_ids=None,
):
    return {
        "name": name,
        "strategy": strategy,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "frequency_penalty": frequency_penalty,
        "stop_token_ids": stop_token_ids,
    }


def build_settings_grid(eos_id, newline_id):
    settings = [
        _settings("greedy_control", "greedy"),
    ]

    for temperature in (0.6, 0.8, 1.0, 1.2):
        settings.append(
            _settings(
                f"temperature_{temperature:.1f}",
                "temperature",
                temperature=temperature,
            )
        )

    for top_k in (5, 10, 20, 40):
        settings.append(
            _settings(
                f"top_k_{top_k}",
                "top_k",
                top_k=top_k,
            )
        )

    for top_p in (0.7, 0.8, 0.9, 0.95):
        settings.append(
            _settings(
                f"top_p_{top_p:.2f}",
                "top_p",
                top_p=top_p,
            )
        )

    combined_settings = (
        (0.7, 10, 0.8),
        (0.8, 20, 0.9),
        (1.0, 20, 0.9),
        (0.8, 40, 0.95),
    )
    for temperature, top_k, top_p in combined_settings:
        name = f"combined_t{temperature:.1f}_k{top_k}_p{top_p:.2f}"
        settings.append(
            _settings(
                name,
                "combined",
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
        )

    for penalty in (1.05, 1.1, 1.2):
        settings.append(
            _settings(
                f"repetition_penalty_{penalty:.2f}",
                "temperature",
                temperature=0.8,
                repetition_penalty=penalty,
            )
        )

    for penalty in (0.1, 0.25, 0.5):
        settings.append(
            _settings(
                f"frequency_penalty_{penalty:.2f}",
                "temperature",
                temperature=0.8,
                frequency_penalty=penalty,
            )
        )

    settings.extend(
        [
            _settings(
                "combined_both_penalties",
                "combined",
                temperature=0.8,
                top_k=20,
                top_p=0.9,
                repetition_penalty=1.1,
                frequency_penalty=0.25,
            ),
            _settings(
                "combined_stop_at_eos",
                "combined",
                temperature=0.8,
                top_k=20,
                top_p=0.9,
                stop_token_ids=[eos_id],
            ),
            _settings(
                "combined_stop_at_newline",
                "combined",
                temperature=0.8,
                top_k=20,
                top_p=0.9,
                stop_token_ids=[newline_id],
            ),
        ]
    )
    return settings


def _make_validation_cases(validation_ids, tokenizer):
    eos_id = tokenizer.token_to_id[tokenizer.EOS_TOKEN]
    newline_id = tokenizer.token_to_id.get("\n")
    if newline_id is None:
        raise ValueError("Tokenizer has no standalone newline token")

    starts = choose_validation_starts(validation_ids, newline_id)
    cases = []
    for index, start in enumerate(starts, start=1):
        prompt_ids = validation_ids[start:start + PROMPT_LENGTH].tolist()
        reference_ids = validation_ids[
            start + PROMPT_LENGTH:
            start + PROMPT_LENGTH + REFERENCE_LENGTH
        ].tolist()
        cases.append(
            {
                "name": f"validation_excerpt_{index}",
                "start_token_index": start,
                "prompt_ids": prompt_ids,
                "prompt": tokenizer.decode(
                    prompt_ids,
                    skip_special_tokens=False,
                ),
                "reference_ids": reference_ids,
                "reference": tokenizer.decode(
                    reference_ids,
                    skip_special_tokens=False,
                ),
            }
        )

    return cases, eos_id, newline_id


def _eos_probe(model, tokenizer, device, cases):
    eos_id = tokenizer.token_to_id[tokenizer.EOS_TOKEN]
    probes = []
    for case in cases:
        prompt = torch.tensor(
            [case["prompt_ids"]],
            dtype=torch.long,
            device=device,
        )
        with torch.inference_mode():
            logits = model(prompt)[0, -1]
            probabilities = torch.softmax(logits, dim=-1)
        eos_logit = logits[eos_id].item()
        probes.append(
            {
                "prompt_name": case["name"],
                "eos_probability": probabilities[eos_id].item(),
                "eos_logit_rank": int((logits > eos_logit).sum().item()) + 1,
            }
        )
    return probes


def _evaluate_one(model, tokenizer, device, settings, case, seed, block_size):
    torch.manual_seed(seed)
    prompt = torch.tensor(
        [case["prompt_ids"]],
        dtype=torch.long,
        device=device,
    )
    generated = generate(
        model=model,
        input_ids=prompt,
        max_new_tokens=MAX_NEW_TOKENS,
        block_size=block_size,
        strategy=settings["strategy"],
        temperature=settings["temperature"],
        top_k=settings["top_k"],
        top_p=settings["top_p"],
        repetition_penalty=settings["repetition_penalty"],
        frequency_penalty=settings["frequency_penalty"],
        stop_token_ids=settings["stop_token_ids"],
        tokenizer=tokenizer,
    )
    generated_ids = generated[0, len(case["prompt_ids"]):].tolist()
    continuation = tokenizer.decode(
        generated_ids,
        skip_special_tokens=False,
    )
    metrics = calculate_metrics(generated_ids, continuation)
    metrics.update(
        reference_overlap_metrics(
            generated_ids,
            case["reference_ids"],
        )
    )
    stopped_on = None
    if (
        settings["stop_token_ids"]
        and generated_ids
        and generated_ids[-1] in settings["stop_token_ids"]
    ):
        stopped_on = generated_ids[-1]
    return {
        "prompt_name": case["name"],
        "seed": seed,
        "prompt": case["prompt"],
        "reference_continuation": case["reference"],
        "generated_continuation": continuation,
        "generated_token_ids": generated_ids,
        "stop_token_id": stopped_on,
        "reached_max_new_tokens": len(generated_ids) == MAX_NEW_TOKENS,
        "metrics": metrics,
    }


def aggregate_results(results):
    metric_names = (
        "reference_unigram_f1",
        "reference_bigram_f1",
        "reference_lcs_ratio",
        "unique_token_ratio",
        "repeated_trigram_ratio",
        "newline_ratio",
    )
    by_name = {}
    for result in results:
        by_name.setdefault(result["settings"]["name"], []).append(result)

    summaries = {}
    for name, group in by_name.items():
        summaries[name] = {
            metric: statistics.mean(
                item["metrics"][metric] for item in group
            )
            for metric in metric_names
        }

    return summaries


def render_samples(results):
    sections = [
        "Phase 13.4 validation excerpts and generated continuations",
        "Reference overlap is lexical only, not a semantic-quality score.",
    ]
    for result in results:
        sections.extend(
            [
                "",
                (
                    f"SETTING: {result['settings']['name']} | "
                    f"PROMPT: {result['prompt_name']} | SEED: {result['seed']}"
                ),
                f"PARAMETERS: {json.dumps(result['settings'], sort_keys=True)}",
                f"PROMPT: {result['prompt']!r}",
                f"REFERENCE: {result['reference_continuation']!r}",
                f"GENERATED: {result['generated_continuation']!r}",
                f"METRICS: {json.dumps(result['metrics'], sort_keys=True)}",
            ]
        )
    return "\n".join(sections) + "\n"


def run_evaluation():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite advanced-decoding output: {OUTPUT_DIR}"
        )

    model, tokenizer, device, model_config = load_model_and_tokenizer(
        CHECKPOINT_PATH
    )
    train_ids, validation_ids, data_tokenizer = prepare_bpe_data(
        val_path=VAL_PATH,
        tokenizer_path=TOKENIZER_PATH,
    )
    if data_tokenizer.token_to_id != tokenizer.token_to_id:
        raise ValueError("Generation and validation tokenizers differ")

    cases, eos_id, newline_id = _make_validation_cases(
        validation_ids,
        tokenizer,
    )
    settings_grid = build_settings_grid(eos_id, newline_id)

    results = []
    for settings in settings_grid:
        for case in cases:
            for seed in SEEDS:
                result = _evaluate_one(
                    model,
                    tokenizer,
                    device,
                    settings,
                    case,
                    seed,
                    model_config["block_size"],
                )
                result["settings"] = settings
                results.append(result)

    summaries = aggregate_results(results)
    report = {
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_step": torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )["step"],
        "checkpoint_sha256": sha256_file(CHECKPOINT_PATH),
        "device": str(device),
        "validation_split_sha256": sha256_file(VAL_PATH),
        "tokenizer_sha256": sha256_file(TOKENIZER_PATH),
        "generation": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "prompt_tokens": PROMPT_LENGTH,
            "reference_tokens": REFERENCE_LENGTH,
            "seeds": list(SEEDS),
            "settings_count": len(settings_grid),
            "settings": settings_grid,
        },
        "validation_prompts": [
            {
                key: case[key]
                for key in (
                    "name",
                    "start_token_index",
                    "prompt",
                    "reference",
                )
            }
            for case in cases
        ],
        "eos_and_stopping": {
            "eos_token": tokenizer.EOS_TOKEN,
            "eos_token_id": eos_id,
            "eos_train_occurrences": int(
                train_ids.eq(eos_id).sum().item()
            ),
            "eos_validation_occurrences": int(
                validation_ids.eq(eos_id).sum().item()
            ),
            "newline_token_id": newline_id,
            "raw_eos_probes": _eos_probe(
                model,
                tokenizer,
                device,
                cases,
            ),
            "policy": (
                "Default generation remains max_new_tokens bounded. EOS and "
                "newline stopping were explicit experimental settings only; "
                "the reserved EOS token does not occur in either data split."
            ),
        },
        "quality_metric_definitions": {
            "reference_unigram_f1": (
                "Multiset token unigram overlap F1 against the actual "
                "validation continuation."
            ),
            "reference_bigram_f1": (
                "Multiset token bigram overlap F1 against the actual "
                "validation continuation."
            ),
            "reference_lcs_ratio": (
                "Longest common subsequence of BPE token IDs divided by "
                "reference token count."
            ),
            "limitations": (
                "Reference overlap is a lexical proxy; valid alternative "
                "continuations may score poorly. Diversity, repetition, and "
                "these reference metrics do not establish semantic quality. "
                "The saved side-by-side samples require qualitative review."
            ),
        },
        "results": results,
        "averages_by_setting": summaries,
        "rankings_by_reference_bigram_f1": sorted(
            summaries,
            key=lambda name: summaries[name]["reference_bigram_f1"],
            reverse=True,
        ),
        "rankings_by_reference_lcs_ratio": sorted(
            summaries,
            key=lambda name: summaries[name]["reference_lcs_ratio"],
            reverse=True,
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    report_path = OUTPUT_DIR / "report.json"
    samples_path = OUTPUT_DIR / "samples.txt"
    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")
    with samples_path.open("x", encoding="utf-8") as file:
        file.write(render_samples(results))

    print(f"Settings: {len(settings_grid)}")
    print(f"Validation excerpts: {len(cases)}")
    print(f"Seeds: {list(SEEDS)}")
    print(f"Generation runs: {len(results)}")
    print(f"Report: {report_path}")
    print(f"Samples: {samples_path}")
    print("\nTop settings by validation bigram overlap (lexical proxy):")
    for name in report["rankings_by_reference_bigram_f1"][:5]:
        print(
            f"{name}: "
            f"{summaries[name]['reference_bigram_f1']:.4f} bigram F1, "
            f"{summaries[name]['reference_lcs_ratio']:.4f} LCS ratio, "
            f"{summaries[name]['repeated_trigram_ratio']:.4f} "
            "repeated-trigram ratio"
        )
    return report


if __name__ == "__main__":
    run_evaluation()
