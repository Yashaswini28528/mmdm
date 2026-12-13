 <p align="center"><img src="assets/mmdm-logo.png" width="140" alt="MMDM" /></p>

<h1 align="center">MMDM: Measuring Massive Multitask Decision Making</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.14309">📄 Paper</a> ·
  <a href="https://mmdm-benchmark.github.io">🌐 Homepage</a> ·
  <a href="https://huggingface.co/datasets/shenjunhao/mmdm">🤗 Dataset</a> ·
  <a href="https://mmdm-benchmark.github.io/#leaderboard">🏆 Leaderboard</a>
</p>

An independent implementation of the **MMDM evaluation framework**, a benchmark for text-based System-1 Decision Models.

This project provides dataset preparation, context-budget management, model inference integrations, hierarchical choice selection, and scoring for single-choice, multiple-correct-option, soft-distribution, and score tasks.

See the [official MMDM homepage](https://mmdm-benchmark.github.io) for benchmark information and published results.

## Installation

Python 3.11+ on Linux or macOS (Windows: WSL).

```bash
git clone https://github.com/Yashaswini28528/mmdm
cd mmdm
python3 -m venv .venv
source .venv/bin/activate

pip install -e .
```

## Quick Start

Prepare the first 20 questions without requiring an API key:

```bash
mmdm-eval --output runs/preflight \
  --context-limit 32768 \
  --service-overhead 1024 \
  --prepare-only \
  --limit 20
```

The toolkit automatically downloads and caches the dataset and tokenizer. Dataset files are pinned to a Hugging Face revision and checksum-verified.

The default Qwen3.5-4B tokenizer is used as a proxy for input-budget estimation. Only the tokenizer file is downloaded; this does not download or run the Qwen model.

Set the context budget according to the model or inference service being evaluated.

## Evaluate Models

### Remote API providers

For Jev:

```bash
export JEV_API_KEY="your-key"
bash examples/evaluate_jev.sh
```

For Microsoft Decision-1:

```bash
export OPENROUTER_API_KEY="your-key"
bash examples/evaluate_microsoft.sh
```

Both scripts evaluate the full dataset with 16 concurrent requests.

The evaluator maintains a resumable request cache. Repeating the same command with the same configuration allows completed requests to be reused.

For a short test, append `--limit 20` and use a separate output directory.

Override `--model` and `--expected-model` together when evaluating another model version.

### Local inference with Ollama

The project includes an optional Ollama transport for local model evaluation.

Start Ollama and ensure the configured model is available locally. The default configured model is:

```text
qwen2.5:1.5b
```

The default Ollama endpoint is:

```text
http://localhost:11434/api/chat
```

To use a different endpoint, set:

```bash
export OLLAMA_BASE_URL="http://localhost:11434/api/chat"
```

Run the evaluator using the Ollama provider:

```bash
mmdm-eval --provider ollama \
  --context-limit 32768 \
  --service-overhead 1024 \
  --output runs/ollama
```

Ollama does not require an API key.

The integration requests structured JSON responses and validates the model name, task type, option keys, and probability values before accepting a response.

**Important:** Valid JSON and normalized probabilities do not establish reasoning accuracy. Model quality must be assessed using the benchmark metrics and actual evaluation results.

### Evaluate a custom API

For a service implementing the typed decision API:

```bash
mmdm-eval --provider custom \
  --endpoint http://127.0.0.1:8000/v1/systemone \
  --model my-model \
  --tokenizer /path/to/tokenizer.json \
  --tokenizer-role provider \
  --context-limit 32768 \
  --service-overhead 1024 \
  --option-cap 1024 \
  --output runs/my-model
```

For other inference interfaces, generate predictions separately and use the scorer.

Example prediction:

```json
{"id": "question-id", "probabilities": [0.1, 0.7, 0.2]}
```

Probabilities must follow the dataset's option order. A mapping from option IDs to probabilities is also supported.

The [prediction example](examples/predict.py) shows where to integrate a custom model. Its default implementation is a uniform-probability baseline.

```bash
python examples/predict.py \
  --output runs/uniform/predictions.jsonl

mmdm-score \
  --predictions runs/uniform/predictions.jsonl \
  --output runs/uniform-score
```

The uniform baseline is intended for pipeline validation, not as a model-performance result.

## Dataset and Outputs

Use a local dataset:

```bash
mmdm-eval --input /path/to/mmdm.jsonl
```

Alternatively, download the dataset and tokenizer in advance:

```bash
mmdm-download --with-tokenizer
```

The [Hugging Face dataset](https://huggingface.co/datasets/shenjunhao/mmdm) also provides the dataset in Parquet format.

Each API evaluation run produces:

- `summary.json` — overall and per-category metrics.
- `scored.jsonl` — scored evaluation records.
- `predictions.jsonl` — model predictions.
- `calls.sqlite` — resumable request cache.
- `identity.json` — dataset, code, tokenizer, model, and context configuration.

## Evaluation Metrics

The implementation supports the following task types and metrics:

| Task | Evaluation |
|---|---|
| Single choice | Hard accuracy |
| Multiple correct options | Exact Top-N set match and probability-balance metrics |
| Soft targets | Brier score and Total Variation (TV) |
| Score tasks | Expected-score MAE and normalized MAE |

The implementation also includes the SB-F metric for native hard multiple-choice predictions.

Native and grouped evaluation results are reported separately.

## Context Management and Grouped Choice

The evaluator preserves the question, option names, and criteria while managing context limits.

When required, deterministic head–tail truncation is applied to the state. The original source state is not modified.

For eligible independent choice catalogs that exceed the configured option cap, the implementation supports hierarchical selection:

1. The complete option catalog is partitioned into manageable groups.
2. The model evaluates options within each group.
3. Group-level probabilities are used to rank candidates.
4. A final survivor set is selected.

The grouped-choice protocol is:

```text
hierarchical-choice-v1
```

Grouped probabilities are conditional on the final survivor set. They are **not full-catalog probability distributions**, so grouped results are kept separate from native full-catalog probability metrics.

The grouping process does not provide gold labels or correct option IDs to the model.

See [Evaluation Details and API Contract](docs/evaluation.md) for implementation details.

## Reproducibility and Limitations

This repository is an independent implementation of the MMDM evaluation framework. Its results should not automatically be interpreted as exact reproductions of the paper's experiments.

Reproducing published results requires matching the original model, version, evaluation protocol, and experimental conditions.

Additional considerations:

- Proxy tokenizers provide estimates rather than exact provider-side token counts.
- Provider-specific prompt formatting and hidden service overhead can affect actual context usage.
- Structured response validation checks output format, not reasoning correctness.
- Grouped-choice probabilities represent the final survivor set, not the original full catalog.
- Uniform predictions validate the evaluation pipeline but do not measure model capability.

## Official Leaderboard

🏆 Visit the [official MMDM leaderboard](https://mmdm-benchmark.github.io/#leaderboard) for published benchmark results.

## License and Dataset Attribution

The evaluation code is released under the [MIT License](LICENSE).

Dataset attribution and source terms are provided in the [Hugging Face source notices](https://huggingface.co/datasets/shenjunhao/mmdm/blob/main/SOURCE_NOTICES.md).
