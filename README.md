# ollama-vram-audit

Audit which local Ollama models fit in your GPU's VRAM. Loads each model smallest-first, benchmarks performance, checks GPU vs CPU memory offload, and offers to remove models that don't fit.

---

> 🤖 LLM/AI WARNING 🤖
>
> This project was contributed to by [Claude](https://claude.ai/)
>
> 🤖 LLM/AI WARNING 🤖

---

## Features

- Loads each model and reads `size_vram` vs `size` from `/api/ps` to determine GPU offload percentage
- Benchmarks generation tok/s, prefill tok/s, and time to first token (TTFT)
- Detects BERT-family embedding models and benchmarks them via `/api/embed`
- Identifies duplicate models (same digest, different tags) and skips redundant testing
- Tests VRAM at 2k/4k/8k/16k/32k context sizes to find where KV cache spills (`--bench`)
- Repeats benchmarks N times and reports median with min/max spread (`--runs N`)
- Uses the largest GPU-fitting model to analyze results and recommend removals (`--ai-review`)
- Generates timestamped markdown and JSON reports with per-model metrics and quantization comparisons
- Reads `nvidia-smi` / `rocm-smi` when available, infers VRAM from observed data otherwise
- Aborts early if the smallest model loads with 0% VRAM (GPU likely unavailable)

## Requirements

- [Ollama](https://ollama.com) server running (local or remote)
- `curl`, `jq`, `bc`
- Optional: `nvidia-smi` or `rocm-smi` for GPU hardware details

## Quick Start

```bash
chmod +x ollama-vram-audit.sh

# Basic audit: test all models, show summary table
./ollama-vram-audit.sh

# Remote Ollama server
./ollama-vram-audit.sh --host 192.168.1.100:11434

# Test a specific model you just pulled
./ollama-vram-audit.sh --model "qwen3:14b"

# Full deep benchmark with reports
./ollama-vram-audit.sh --runs 3 --bench --ai-review --json --report-dir ./reports
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--model NAME` | all | Test a single model (substring match, case-insensitive) |
| `--runs N` | 1 | Benchmark iterations per model; reports median |
| `--bench` | off | Test VRAM at 2k/4k/8k/16k/32k context sizes |
| `--ai-review` | off | Have the largest tested model analyze results |
| `--report-dir DIR` | off | Write timestamped markdown report to DIR |
| `--json` | off | Also generate JSON report (with `--report-dir`) |
| `--host HOST:PORT` | localhost:11434 | Ollama API endpoint |
| `--threshold PCT` | 90 | Min % of model in VRAM to count as "fits" |
| `--min-speed TOK/S` | 0 (off) | Keep models above this speed regardless of VRAM% |
| `--auto-remove` | off | Delete CPU-bound models without prompting |

The `OLLAMA_HOST` environment variable is also respected.

## Output

### Terminal

The summary table shows all tested models with color-coded verdicts:

```
──────────────────────────────────────────────────────────────────────────
  GPU: NVIDIA GeForce RTX 3060 | VRAM: 12288 MiB
──────────────────────────────────────────────────────────────────────────
  VRAM AUDIT SUMMARY
──────────────────────────────────────────────────────────────────────────
MODEL                                   DISK       VRAM    CPU RAM  GPU%   tok/s    TTFT VERDICT
──────────────────────────────────────────────────────────────────────────
qwen2.5-coder:1.5B                  940.3 MB     2.6 GB        0 B  100%   355.8   141ms GPU
qwen3:8b                              4.8 GB     9.5 GB        0 B  100%   114.0   136ms GPU
qwen3:latest                          4.8 GB     9.5 GB        0 B  100%   114.0   136ms GPU =qwen3:8b
mistral:latest                        4.0 GB     9.0 GB     1.1 GB   89%    12.6   215ms CPU
```

- Green (GPU): fits entirely in VRAM
- Yellow (PARTIAL): below VRAM threshold but meets `--min-speed`
- Red (CPU): spills to CPU RAM, runs slowly
- Dimmed (=name): duplicate of another model, results copied

### Markdown Report

Generated with `--report-dir`, the report includes:

- System info (GPU, Ollama version, timestamp)
- Summary table with all metrics
- Detailed per-model breakdown (params, quant, family, all speeds)
- Context window VRAM scaling tables (with `--bench`)
- Quantization comparison (groups model variants side-by-side)
- Duplicate model listing
- Recommendations (fastest gen, fastest embed, most capable, lowest TTFT)
- AI review analysis (with `--ai-review`)

### JSON Report

Generated with `--json --report-dir`, provides machine-readable output with proper types (`null` for missing values, numbers not strings). Includes all metrics, context scaling arrays, duplicate references, and AI review text.

## How It Works

1. Lists all local models via `/api/tags`, sorted by size (smallest first)
2. Detects duplicates by digest; identical models skip testing
3. Detects embedding models by architecture (`bert`, `nomic-bert`)
4. For each model:
   - Unloads previous model (polls `/api/ps` until confirmed)
   - Loads via `/api/generate` (generative) or `/api/embed` (embedding)
   - Polls `/api/ps` until model appears (confirmed loaded)
   - Runs benchmark(s) and parses response timing fields
   - Reads `size_vram` / `size` from `/api/ps` for VRAM split
   - Optionally tests at increasing context sizes (`--bench`)
5. If the smallest model shows 0% VRAM, the GPU is likely unavailable and the audit aborts
6. Generates reports and optionally runs AI review
7. Prompts for removal of models that don't fit

## Metrics

| Metric | Source | What It Tells You |
|--------|--------|-------------------|
| Gen tok/s | `eval_count / eval_duration` | Output generation speed |
| Prefill tok/s | `prompt_eval_count / prompt_eval_duration` | Input processing speed (matters for RAG/long context) |
| TTFT | `load_duration + prompt_eval_duration` | Latency before first token appears |
| GPU% | `size_vram / size` from `/api/ps` | How much of the model fits in VRAM |
| Context scaling | VRAM at each `num_ctx` value | Where KV cache growth causes VRAM spill |
