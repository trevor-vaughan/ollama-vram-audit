#!/usr/bin/env bash
# ollama-vram-audit.sh - Audit which local Ollama models fit in VRAM
#
# Loads each model smallest-first, checks GPU vs CPU offload via the
# Ollama API, benchmarks speed (generation, prefill, TTFT), and offers
# to remove models that don't fit in VRAM.
#
# With --bench: tests context window VRAM scaling at increasing sizes.
# With --report-dir: generates a timestamped markdown report with
# detailed metrics, quantization comparisons, and recommendations.
#
# Requirements: curl, jq, bc, a running Ollama server (default: localhost:11434)
# Usage: ./ollama-vram-audit.sh [--bench] [--report-dir DIR] [--host HOST:PORT]

set -euo pipefail

# ── defaults ─────────────────────────────────────────────────────────
OLLAMA_HOST="${OLLAMA_HOST:-localhost:11434}"
AUTO_REMOVE=false
VRAM_THRESHOLD=90  # % of model in VRAM to count as "fits"
MIN_SPEED=0        # tok/s; models above this pass regardless of VRAM%
BENCH_MODE=false   # --bench enables context window scaling tests
REPORT_DIR=""      # --report-dir enables markdown report output
JSON_OUTPUT=false  # --json enables JSON report output
AI_REVIEW=false    # --ai-review uses fastest model to analyze results
MODEL_FILTER=""    # --model targets a single model
BENCH_RUNS=1       # --runs N repeats benchmark N times, reports median

# ── parse args ───────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --auto-remove) AUTO_REMOVE=true; shift ;;
        --host)        OLLAMA_HOST="$2"; shift 2 ;;
        --threshold)   VRAM_THRESHOLD="$2"; shift 2 ;;
        --min-speed)   MIN_SPEED="$2"; shift 2 ;;
        --bench)       BENCH_MODE=true; shift ;;
        --report-dir)  REPORT_DIR="$2"; shift 2 ;;
        --json)        JSON_OUTPUT=true; shift ;;
        --runs)        BENCH_RUNS="$2"; shift 2 ;;
        --ai-review)   AI_REVIEW=true; shift ;;
        --model)       MODEL_FILTER="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--model NAME] [--bench] [--runs N] [--report-dir DIR] [--json] [--host HOST:PORT]"
            echo ""
            echo "  --model         Test a single model (exact name or substring match)"
            echo "  --runs          Benchmark iterations per model; reports median (default: 1)"
            echo "  --auto-remove   Skip prompts; remove all CPU-bound models"
            echo "  --host          Ollama API host (default: localhost:11434)"
            echo "  --threshold     Min % of model in VRAM to pass (default: 90)"
            echo "  --min-speed     Min tok/s to pass even with low VRAM% (default: 0 = off)"
            echo "  --bench         Enable deep benchmarks (context window VRAM scaling)"
            echo "  --report-dir    Write markdown/JSON reports to DIR (timestamped filename)"
            echo "  --json          Also generate JSON report (requires --report-dir)"
            echo "  --ai-review     Have the fastest tested model analyze results & suggest removals"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

BASE_URL="http://${OLLAMA_HOST}"

# ── colours & formatting ────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
DIM='\033[2m'
RESET='\033[0m'

hr()  { printf '%*s\n' "${COLUMNS:-72}" '' | tr ' ' '─'; }
info() { printf "${CYAN}▸${RESET} %s\n" "$*"; }
warn() { printf "${YELLOW}▸${RESET} %s\n" "$*"; }
fail() { printf "${RED}✗${RESET} %s\n" "$*"; }
pass() { printf "${GREEN}✓${RESET} %s\n" "$*"; }

# Compute median of a space-separated list of numbers (via sort + middle pick)
median_of() {
    local sorted count mid
    sorted=$(echo "$@" | tr ' ' '\n' | sort -g)
    count=$(echo "$sorted" | wc -l)
    mid=$(( (count + 1) / 2 ))
    echo "$sorted" | sed -n "${mid}p"
}

# Compute min of a space-separated list
min_of() { echo "$@" | tr ' ' '\n' | sort -g | head -1; }

# Compute max of a space-separated list
max_of() { echo "$@" | tr ' ' '\n' | sort -g | tail -1; }

human_bytes() {
    local bytes=$1
    if   (( bytes >= 1073741824 )); then
        printf "%.1f GB" "$(echo "scale=1; $bytes / 1073741824" | bc)"
    elif (( bytes >= 1048576 )); then
        printf "%.1f MB" "$(echo "scale=1; $bytes / 1048576" | bc)"
    else
        printf "%d B" "$bytes"
    fi
}

# ── preflight ────────────────────────────────────────────────────────
info "Checking Ollama at ${BASE_URL} ..."

if ! curl -sf "${BASE_URL}/api/version" >/dev/null 2>&1; then
    fail "Cannot reach Ollama at ${BASE_URL}. Is the server running?"
    exit 1
fi

OLLAMA_VERSION=$(curl -sf "${BASE_URL}/api/version" | jq -r '.version // "unknown"')
info "Ollama version: ${OLLAMA_VERSION}"

# ── GPU detection ────────────────────────────────────────────────────
GPU_NAME="unknown"
GPU_VRAM_TOTAL="unknown"
GPU_DRIVER="unknown"

if command -v nvidia-smi &>/dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | xargs)
    GPU_VRAM_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | xargs)
    [[ -n "$GPU_VRAM_TOTAL" ]] && GPU_VRAM_TOTAL="${GPU_VRAM_TOTAL} MiB"
    GPU_DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | xargs)
    info "GPU: ${GPU_NAME} (${GPU_VRAM_TOTAL}, driver ${GPU_DRIVER})"
elif command -v rocm-smi &>/dev/null; then
    GPU_NAME=$(rocm-smi --showproductname 2>/dev/null | grep -oP 'Card series:\s+\K.*' | head -1 | xargs)
    GPU_VRAM_TOTAL=$(rocm-smi --showmeminfo vram 2>/dev/null | grep -oP 'Total Memory.*:\s+\K[0-9]+' | head -1)
    [[ -n "$GPU_VRAM_TOTAL" ]] && GPU_VRAM_TOTAL="$(echo "scale=0; $GPU_VRAM_TOTAL / 1048576" | bc) MiB"
    info "GPU: ${GPU_NAME} (${GPU_VRAM_TOTAL})"
else
    info "GPU tools (nvidia-smi/rocm-smi) not found; will infer VRAM from model data"
fi

# ── gather models sorted by size (ascending) ─────────────────────────
info "Fetching local model list ..."
MODELS_JSON=$(curl -sf "${BASE_URL}/api/tags")
MODEL_COUNT=$(echo "$MODELS_JSON" | jq '.models | length')

if [[ "$MODEL_COUNT" -eq 0 ]]; then
    warn "No local models found. Nothing to audit."
    exit 0
fi

# Sort by size ascending (smallest first)
SORTED_MODELS=$(echo "$MODELS_JSON" | jq -r '
    [.models | sort_by(.size)[] | {name: .name, digest: .digest, size: .size, param_size: .details.parameter_size, quant: .details.quantization_level, family: .details.family}]
')

# Apply --model filter if specified (substring match)
if [[ -n "$MODEL_FILTER" ]]; then
    SORTED_MODELS=$(echo "$SORTED_MODELS" | jq --arg f "$MODEL_FILTER" '
        [.[] | select(.name | test($f; "i"))]
    ')
    MODEL_COUNT=$(echo "$SORTED_MODELS" | jq 'length')
    if [[ "$MODEL_COUNT" -eq 0 ]]; then
        fail "No models matching '${MODEL_FILTER}' found."
        info "Available models:"
        echo "$MODELS_JSON" | jq -r '.models[].name' | sed 's/^/    /'
        exit 1
    fi
    info "Filtered to ${MODEL_COUNT} model(s) matching '${MODEL_FILTER}'."
else
    info "Found ${MODEL_COUNT} model(s). Testing smallest first."
fi
echo ""
hr

# ── model lifecycle helpers ───────────────────────────────────────────
LOAD_TIMEOUT=120  # seconds to wait for load/unload before giving up

unload_all() {
    local running attempt
    running=$(curl -sf "${BASE_URL}/api/ps" | jq -r '.models[]?.name // empty' 2>/dev/null)
    if [[ -z "$running" ]]; then
        return 0
    fi
    for m in $running; do
        curl -sf "${BASE_URL}/api/generate" \
            -d "{\"model\":\"${m}\",\"keep_alive\":0}" >/dev/null 2>&1 || true
    done
    # Poll /api/ps until no models remain
    for (( attempt=0; attempt<LOAD_TIMEOUT; attempt++ )); do
        local count
        count=$(curl -sf "${BASE_URL}/api/ps" | jq '.models | length' 2>/dev/null || echo 1)
        if [[ "$count" -eq 0 ]]; then
            return 0
        fi
        sleep 1
    done
    warn "Timed out waiting for models to unload (${LOAD_TIMEOUT}s)"
}

# Wait until a specific model appears in /api/ps (fully loaded)
wait_for_model() {
    local model_name="$1"
    local attempt
    for (( attempt=0; attempt<LOAD_TIMEOUT; attempt++ )); do
        local match
        match=$(curl -sf "${BASE_URL}/api/ps" \
            | jq -r ".models[]? | select(.name==\"${model_name}\") | .name // empty" 2>/dev/null)
        if [[ -n "$match" ]]; then
            return 0
        fi
        sleep 1
    done
    return 1  # timed out
}

# ── results storage ──────────────────────────────────────────────────
declare -a RESULT_NAMES=()
declare -a RESULT_SIZES=()
declare -a RESULT_VRAM=()
declare -a RESULT_CPU=()
declare -a RESULT_PCT=()
declare -a RESULT_VERDICT=()
declare -a RESULT_TOKENS_SEC=()
declare -a RESULT_TOKENS_MIN=()
declare -a RESULT_TOKENS_MAX=()
declare -a RESULT_PREFILL_TOKS=()
declare -a RESULT_PREFILL_MIN=()
declare -a RESULT_PREFILL_MAX=()
declare -a RESULT_TTFT=()
declare -a RESULT_IS_EMBED=()
declare -a RESULT_PARAM_SIZE=()
declare -a RESULT_QUANT=()
declare -a RESULT_FAMILY=()
declare -a RESULT_CTX_WINDOW=()
declare -a RESULT_CTX_SCALING=()
declare -a RESULT_DUPLICATE_OF=()
declare -a REMOVAL_CANDIDATES=()
declare -A SEEN_DIGESTS=()  # digest -> index of first occurrence

# ── main loop ────────────────────────────────────────────────────────
GPU_DETECTED=true
FIRST_MODEL=true

for i in $(seq 0 $(( MODEL_COUNT - 1 ))); do
    MODEL_NAME=$(echo "$SORTED_MODELS"  | jq -r ".[$i].name")
    MODEL_SIZE=$(echo "$SORTED_MODELS"  | jq -r ".[$i].size")
    MODEL_DIGEST=$(echo "$SORTED_MODELS" | jq -r ".[$i].digest")
    PARAM_SIZE=$(echo "$SORTED_MODELS"  | jq -r ".[$i].param_size")
    QUANT=$(echo "$SORTED_MODELS"       | jq -r ".[$i].quant")
    FAMILY=$(echo "$SORTED_MODELS"      | jq -r ".[$i].family")

    printf "\n${BOLD}[%d/%d] %s${RESET}  ${DIM}(%s, %s, %s)${RESET}\n" \
        $((i+1)) "$MODEL_COUNT" "$MODEL_NAME" "$PARAM_SIZE" "$QUANT" "$FAMILY"

    # Skip duplicates: same digest means identical model files
    if [[ -n "${SEEN_DIGESTS[$MODEL_DIGEST]+x}" ]]; then
        ORIG_IDX="${SEEN_DIGESTS[$MODEL_DIGEST]}"
        ORIG_NAME="${RESULT_NAMES[$ORIG_IDX]}"
        warn "Duplicate of ${ORIG_NAME} (same digest), copying results"
        RESULT_NAMES+=("$MODEL_NAME"); RESULT_SIZES+=("$MODEL_SIZE")
        RESULT_VRAM+=("${RESULT_VRAM[$ORIG_IDX]}"); RESULT_CPU+=("${RESULT_CPU[$ORIG_IDX]}")
        RESULT_PCT+=("${RESULT_PCT[$ORIG_IDX]}"); RESULT_VERDICT+=("${RESULT_VERDICT[$ORIG_IDX]}")
        RESULT_TOKENS_SEC+=("${RESULT_TOKENS_SEC[$ORIG_IDX]}")
        RESULT_TOKENS_MIN+=("${RESULT_TOKENS_MIN[$ORIG_IDX]}")
        RESULT_TOKENS_MAX+=("${RESULT_TOKENS_MAX[$ORIG_IDX]}")
        RESULT_PREFILL_TOKS+=("${RESULT_PREFILL_TOKS[$ORIG_IDX]}")
        RESULT_PREFILL_MIN+=("${RESULT_PREFILL_MIN[$ORIG_IDX]}")
        RESULT_PREFILL_MAX+=("${RESULT_PREFILL_MAX[$ORIG_IDX]}")
        RESULT_TTFT+=("${RESULT_TTFT[$ORIG_IDX]}"); RESULT_IS_EMBED+=("${RESULT_IS_EMBED[$ORIG_IDX]}")
        RESULT_PARAM_SIZE+=("$PARAM_SIZE"); RESULT_QUANT+=("$QUANT"); RESULT_FAMILY+=("$FAMILY")
        RESULT_CTX_WINDOW+=("${RESULT_CTX_WINDOW[$ORIG_IDX]}")
        RESULT_CTX_SCALING+=("${RESULT_CTX_SCALING[$ORIG_IDX]}")
        RESULT_DUPLICATE_OF+=("$ORIG_NAME")
        continue
    fi

    # Embedding-only models (BERT etc.) need /api/embed instead of /api/generate
    IS_EMBEDDING=false
    MODEL_ARCH=$(curl -sf "${BASE_URL}/api/show" \
        -d "{\"name\":\"${MODEL_NAME}\"}" 2>/dev/null \
        | jq -r '.model_info["general.architecture"] // ""')
    if echo "$MODEL_ARCH" | grep -qiE '^(bert|nomic-bert)$'; then
        IS_EMBEDDING=true
    fi

    # Unload whatever is in memory
    info "Unloading active model(s) ..."
    unload_all

    # Helper to record a skip/error result with all arrays
    record_skip() {
        local verdict="$1"
        RESULT_NAMES+=("$MODEL_NAME"); RESULT_SIZES+=("$MODEL_SIZE")
        RESULT_VRAM+=("0"); RESULT_CPU+=("0"); RESULT_PCT+=("ERR")
        RESULT_VERDICT+=("$verdict"); RESULT_TOKENS_SEC+=("N/A")
        RESULT_TOKENS_MIN+=("N/A"); RESULT_TOKENS_MAX+=("N/A")
        RESULT_PREFILL_TOKS+=("N/A"); RESULT_PREFILL_MIN+=("N/A"); RESULT_PREFILL_MAX+=("N/A")
        RESULT_TTFT+=("N/A")
        RESULT_IS_EMBED+=("$IS_EMBEDDING"); RESULT_PARAM_SIZE+=("$PARAM_SIZE")
        RESULT_QUANT+=("$QUANT"); RESULT_FAMILY+=("$FAMILY")
        RESULT_CTX_WINDOW+=("—"); RESULT_CTX_SCALING+=("")
        RESULT_DUPLICATE_OF+=("")
    }

    # Load the model using the appropriate API
    if [[ "$IS_EMBEDDING" == true ]]; then
        info "Loading ${MODEL_NAME} via /api/embed (embedding model) ..."
        curl -sf "${BASE_URL}/api/embed" \
            -d "{\"model\":\"${MODEL_NAME}\",\"input\":\"benchmark test input\",\"keep_alive\":\"10m\"}" >/dev/null 2>&1 || {
            fail "Failed to load ${MODEL_NAME}. Skipping."
            record_skip "LOAD_FAIL"; continue
        }
    else
        info "Loading ${MODEL_NAME} into memory ..."
        curl -sf "${BASE_URL}/api/generate" \
            -d "{\"model\":\"${MODEL_NAME}\",\"stream\":false}" >/dev/null 2>&1 || {
            # If /api/generate fails, try /api/embed as a fallback (e.g. qwen3-embedding)
            info "Generate failed, trying /api/embed fallback ..."
            curl -sf "${BASE_URL}/api/embed" \
                -d "{\"model\":\"${MODEL_NAME}\",\"input\":\"benchmark test input\",\"keep_alive\":\"10m\"}" >/dev/null 2>&1 || {
                fail "Failed to load ${MODEL_NAME}. Skipping."
                record_skip "LOAD_FAIL"; continue
            }
            IS_EMBEDDING=true
        }
    fi

    if ! wait_for_model "$MODEL_NAME"; then
        fail "Timed out waiting for ${MODEL_NAME} to load (${LOAD_TIMEOUT}s). Skipping."
        record_skip "TIMEOUT"; continue
    fi

    # Get advertised context window from model metadata
    MODEL_CTX=$(curl -sf "${BASE_URL}/api/ps" \
        | jq -r ".models[] | select(.name==\"${MODEL_NAME}\") | .context_length // 0" 2>/dev/null)
    MODEL_CTX=${MODEL_CTX:-0}

    # Benchmark: run BENCH_RUNS iterations, collect samples, report median
    TOKENS_SEC="N/A"; PREFILL_TOKS="N/A"; TTFT_MS="N/A"
    TOKENS_MIN="N/A"; TOKENS_MAX="N/A"
    PREFILL_MIN="N/A"; PREFILL_MAX="N/A"
    GEN_SAMPLES="" ; PREFILL_SAMPLES="" ; TTFT_SAMPLES=""

    RUN_LABEL="benchmark"
    [[ "$IS_EMBEDDING" == true ]] && RUN_LABEL="embedding benchmark"
    if [[ "$BENCH_RUNS" -gt 1 ]]; then
        info "Running ${RUN_LABEL} (${BENCH_RUNS} runs) ..."
    else
        info "Running ${RUN_LABEL} ..."
    fi

    for (( run=1; run<=BENCH_RUNS; run++ )); do
        [[ "$BENCH_RUNS" -gt 1 ]] && printf "${DIM}  run %d/%d ...${RESET}\r" "$run" "$BENCH_RUNS"

        if [[ "$IS_EMBEDDING" == true ]]; then
            EMBED_RESULT=$(curl -sf "${BASE_URL}/api/embed" \
                -d "{\"model\":\"${MODEL_NAME}\",\"input\":[\"The quick brown fox jumps over the lazy dog\",\"Benchmark sentence for embedding throughput measurement\",\"A third sentence to increase the batch size slightly\"],\"keep_alive\":\"10m\"}" 2>&1) || true
            EMBED_DURATION=$(echo "$EMBED_RESULT" | jq -r '.total_duration // 0')
            EMBED_COUNT=$(echo "$EMBED_RESULT" | jq -r '.prompt_eval_count // 0')
            EMBED_LOAD=$(echo "$EMBED_RESULT" | jq -r '.load_duration // 0')
            if [[ "$EMBED_COUNT" -gt 0 && "$EMBED_DURATION" -gt 0 ]]; then
                RUN_TOKS=$(echo "scale=1; $EMBED_COUNT * 1000000000 / $EMBED_DURATION" | bc 2>/dev/null)
                [[ -n "$RUN_TOKS" ]] && GEN_SAMPLES+="$RUN_TOKS " && PREFILL_SAMPLES+="$RUN_TOKS "
            fi
            if [[ "$EMBED_DURATION" -gt 0 ]]; then
                RUN_TTFT=$(echo "scale=0; ($EMBED_DURATION - $EMBED_LOAD) / 1000000" | bc 2>/dev/null)
                [[ -n "$RUN_TTFT" ]] && TTFT_SAMPLES+="$RUN_TTFT "
            fi
        else
            BENCH_RESULT=$(curl -sf "${BASE_URL}/api/generate" \
                -d "{\"model\":\"${MODEL_NAME}\",\"prompt\":\"Write one sentence about the weather.\",\"stream\":false,\"options\":{\"num_predict\":32}}" 2>&1) || true

            EVAL_COUNT=$(echo "$BENCH_RESULT" | jq -r '.eval_count // 0')
            EVAL_DURATION=$(echo "$BENCH_RESULT" | jq -r '.eval_duration // 1')
            if [[ "$EVAL_COUNT" -gt 0 && "$EVAL_DURATION" -gt 0 ]]; then
                RUN_TOKS=$(echo "scale=1; $EVAL_COUNT * 1000000000 / $EVAL_DURATION" | bc 2>/dev/null)
                [[ -n "$RUN_TOKS" ]] && GEN_SAMPLES+="$RUN_TOKS "
            fi

            PROMPT_EVAL_COUNT=$(echo "$BENCH_RESULT" | jq -r '.prompt_eval_count // 0')
            PROMPT_EVAL_DURATION=$(echo "$BENCH_RESULT" | jq -r '.prompt_eval_duration // 0')
            if [[ "$PROMPT_EVAL_COUNT" -gt 0 && "$PROMPT_EVAL_DURATION" -gt 0 ]]; then
                RUN_PREFILL=$(echo "scale=1; $PROMPT_EVAL_COUNT * 1000000000 / $PROMPT_EVAL_DURATION" | bc 2>/dev/null)
                [[ -n "$RUN_PREFILL" ]] && PREFILL_SAMPLES+="$RUN_PREFILL "
            fi

            LOAD_DUR=$(echo "$BENCH_RESULT" | jq -r '.load_duration // 0')
            if [[ "$PROMPT_EVAL_DURATION" -gt 0 ]]; then
                RUN_TTFT=$(echo "scale=0; ($LOAD_DUR + $PROMPT_EVAL_DURATION) / 1000000" | bc 2>/dev/null)
                [[ -n "$RUN_TTFT" ]] && TTFT_SAMPLES+="$RUN_TTFT "
            fi
        fi
    done

    # Clear the run counter line
    [[ "$BENCH_RUNS" -gt 1 ]] && printf "\033[2K"

    # Compute median (and min/max for multi-run spread)
    # Word splitting is intentional: each space-separated number becomes a function argument
    if [[ -n "$GEN_SAMPLES" ]]; then
        # shellcheck disable=SC2086
        TOKENS_SEC=$(median_of $GEN_SAMPLES)
        # shellcheck disable=SC2086
        TOKENS_MIN=$(min_of $GEN_SAMPLES)
        # shellcheck disable=SC2086
        TOKENS_MAX=$(max_of $GEN_SAMPLES)
    fi
    if [[ -n "$PREFILL_SAMPLES" ]]; then
        # shellcheck disable=SC2086
        PREFILL_TOKS=$(median_of $PREFILL_SAMPLES)
        # shellcheck disable=SC2086
        PREFILL_MIN=$(min_of $PREFILL_SAMPLES)
        # shellcheck disable=SC2086
        PREFILL_MAX=$(max_of $PREFILL_SAMPLES)
    fi
    if [[ -n "$TTFT_SAMPLES" ]]; then
        # shellcheck disable=SC2086
        TTFT_MS=$(median_of $TTFT_SAMPLES)
    fi

    # Query running model stats
    PS_JSON=$(curl -sf "${BASE_URL}/api/ps")
    SIZE_TOTAL=$(echo "$PS_JSON" | jq -r ".models[] | select(.name==\"${MODEL_NAME}\") | .size // 0")
    SIZE_VRAM=$(echo "$PS_JSON"  | jq -r ".models[] | select(.name==\"${MODEL_NAME}\") | .size_vram // 0")

    # Handle missing data
    SIZE_TOTAL=${SIZE_TOTAL:-0}
    SIZE_VRAM=${SIZE_VRAM:-0}

    if [[ "$SIZE_TOTAL" -eq 0 ]]; then
        fail "Could not read memory stats for ${MODEL_NAME}."
        record_skip "NO_STATS"; continue
    fi

    SIZE_CPU=$(( SIZE_TOTAL - SIZE_VRAM ))
    if [[ "$SIZE_TOTAL" -gt 0 ]]; then
        VRAM_PCT=$(( SIZE_VRAM * 100 / SIZE_TOTAL ))
    else
        VRAM_PCT=0
    fi

    # Determine verdict
    # A model passes if it meets the VRAM threshold OR exceeds --min-speed
    SPEED_OVERRIDE=false
    if [[ "$MIN_SPEED" -gt 0 && "$TOKENS_SEC" != "N/A" ]]; then
        SPEED_OK=$(echo "$TOKENS_SEC >= $MIN_SPEED" | bc 2>/dev/null || echo 0)
        [[ "$SPEED_OK" -eq 1 ]] && SPEED_OVERRIDE=true
    fi

    # Tag for embedding models in output
    TYPE_TAG=""
    [[ "$IS_EMBEDDING" == true ]] && TYPE_TAG=" (embed)"

    if [[ "$VRAM_PCT" -ge "$VRAM_THRESHOLD" ]]; then
        VERDICT="GPU${TYPE_TAG}"
        pass "Fits in VRAM: $(human_bytes "$SIZE_VRAM") / $(human_bytes "$SIZE_TOTAL") (${VRAM_PCT}%)"
    elif [[ "$SPEED_OVERRIDE" == true ]]; then
        VERDICT="PARTIAL${TYPE_TAG}"
        warn "Partial VRAM (${VRAM_PCT}%) but ${TOKENS_SEC} tok/s meets --min-speed ${MIN_SPEED}, keeping"
    else
        VERDICT="CPU${TYPE_TAG}"
        fail "Does NOT fit: VRAM $(human_bytes "$SIZE_VRAM"), CPU $(human_bytes "$SIZE_CPU") (${VRAM_PCT}% GPU)"
        REMOVAL_CANDIDATES+=("$MODEL_NAME")
    fi

    # Display metrics
    SPEED_LINE=""
    if [[ "$TOKENS_SEC" != "N/A" ]]; then
        SPEED_LINE+="${TOKENS_SEC} tok/s"
        [[ "$BENCH_RUNS" -gt 1 && "$TOKENS_MIN" != "$TOKENS_MAX" ]] && \
            SPEED_LINE+=" (${TOKENS_MIN}–${TOKENS_MAX})"
    fi
    if [[ "$PREFILL_TOKS" != "N/A" && "$IS_EMBEDDING" != true ]]; then
        SPEED_LINE+=", prefill ${PREFILL_TOKS} tok/s"
        [[ "$BENCH_RUNS" -gt 1 && "$PREFILL_MIN" != "$PREFILL_MAX" ]] && \
            SPEED_LINE+=" (${PREFILL_MIN}–${PREFILL_MAX})"
    fi
    [[ "$TTFT_MS" != "N/A" ]] && SPEED_LINE+=", TTFT ${TTFT_MS}ms"
    [[ -n "$SPEED_LINE" ]] && info "${SPEED_LINE}${TYPE_TAG}"

    # Record results
    RESULT_NAMES+=("$MODEL_NAME")
    RESULT_SIZES+=("$MODEL_SIZE")
    RESULT_VRAM+=("$SIZE_VRAM")
    RESULT_CPU+=("$SIZE_CPU")
    RESULT_PCT+=("$VRAM_PCT")
    RESULT_VERDICT+=("$VERDICT")
    RESULT_TOKENS_SEC+=("$TOKENS_SEC")
    RESULT_TOKENS_MIN+=("$TOKENS_MIN")
    RESULT_TOKENS_MAX+=("$TOKENS_MAX")
    RESULT_PREFILL_TOKS+=("$PREFILL_TOKS")
    RESULT_PREFILL_MIN+=("$PREFILL_MIN")
    RESULT_PREFILL_MAX+=("$PREFILL_MAX")
    RESULT_TTFT+=("$TTFT_MS")
    RESULT_IS_EMBED+=("$IS_EMBEDDING")
    RESULT_PARAM_SIZE+=("$PARAM_SIZE")
    RESULT_QUANT+=("$QUANT")
    RESULT_FAMILY+=("$FAMILY")
    RESULT_CTX_WINDOW+=("$MODEL_CTX")
    RESULT_DUPLICATE_OF+=("")
    SEEN_DIGESTS[$MODEL_DIGEST]=$(( ${#RESULT_NAMES[@]} - 1 ))  # index of the entry we just added

    # ── Context window VRAM scaling (--bench only, generative models only) ──
    CTX_SCALING_DATA=""
    if [[ "$BENCH_MODE" == true && "$IS_EMBEDDING" != true && "$VRAM_PCT" -gt 0 ]]; then
        info "Context scaling test ..."
        CTX_SIZES=(2048 4096 8192 16384 32768)
        for ctx in "${CTX_SIZES[@]}"; do
            # Unload, reload with this context size
            unload_all
            curl -sf "${BASE_URL}/api/generate" \
                -d "{\"model\":\"${MODEL_NAME}\",\"stream\":false,\"options\":{\"num_ctx\":${ctx}}}" >/dev/null 2>&1 || {
                CTX_SCALING_DATA+="${ctx}:FAIL "
                continue
            }
            wait_for_model "$MODEL_NAME" || {
                CTX_SCALING_DATA+="${ctx}:TIMEOUT "
                continue
            }
            # Read VRAM at this context size
            CTX_PS=$(curl -sf "${BASE_URL}/api/ps")
            CTX_SIZE_TOTAL=$(echo "$CTX_PS" | jq -r ".models[] | select(.name==\"${MODEL_NAME}\") | .size // 0")
            CTX_SIZE_VRAM=$(echo "$CTX_PS"  | jq -r ".models[] | select(.name==\"${MODEL_NAME}\") | .size_vram // 0")
            CTX_SIZE_TOTAL=${CTX_SIZE_TOTAL:-0}
            CTX_SIZE_VRAM=${CTX_SIZE_VRAM:-0}
            if [[ "$CTX_SIZE_TOTAL" -gt 0 ]]; then
                CTX_VRAM_PCT=$(( CTX_SIZE_VRAM * 100 / CTX_SIZE_TOTAL ))
            else
                CTX_VRAM_PCT=0
            fi
            CTX_SCALING_DATA+="${ctx}:${CTX_SIZE_VRAM}:${CTX_SIZE_TOTAL}:${CTX_VRAM_PCT} "

            # Report inline
            if [[ "$CTX_VRAM_PCT" -ge "$VRAM_THRESHOLD" ]]; then
                pass "  ctx=${ctx}: $(human_bytes "$CTX_SIZE_VRAM") / $(human_bytes "$CTX_SIZE_TOTAL") (${CTX_VRAM_PCT}% GPU)"
            else
                fail "  ctx=${ctx}: $(human_bytes "$CTX_SIZE_VRAM") / $(human_bytes "$CTX_SIZE_TOTAL") (${CTX_VRAM_PCT}% GPU) SPILLS"
            fi
        done
    fi
    RESULT_CTX_SCALING+=("$CTX_SCALING_DATA")

    # GPU detection check: if the smallest model is fully CPU, GPU may be off
    if [[ "$FIRST_MODEL" == true ]]; then
        FIRST_MODEL=false
        if [[ "$VRAM_PCT" -eq 0 ]]; then
            echo ""
            fail "The smallest model (${MODEL_NAME}) loaded with 0% VRAM."
            fail "Your GPU may not be available or recognized by Ollama."
            fail "Aborting. Results would be meaningless."
            GPU_DETECTED=false
            break
        fi
    fi
done

# ── final cleanup: unload ────────────────────────────────────────────
info "Unloading all models ..."
unload_all

# ── infer GPU VRAM if not detected via tools ─────────────────────────
if [[ "$GPU_VRAM_TOTAL" == "unknown" ]]; then
    MAX_OBSERVED_VRAM=0
    for v in "${RESULT_VRAM[@]}"; do
        [[ "$v" -gt "$MAX_OBSERVED_VRAM" ]] 2>/dev/null && MAX_OBSERVED_VRAM="$v"
    done
    if [[ "$MAX_OBSERVED_VRAM" -gt 0 ]]; then
        GPU_VRAM_TOTAL="~$(human_bytes "$MAX_OBSERVED_VRAM") (inferred from max observed)"
        info "Inferred GPU VRAM: ${GPU_VRAM_TOTAL}"
    fi
fi

# ── summary table ────────────────────────────────────────────────────
echo ""
hr
printf "${BOLD}  GPU: %s | VRAM: %s${RESET}\n" "$GPU_NAME" "$GPU_VRAM_TOTAL"
hr
printf '%b  VRAM AUDIT SUMMARY%b\n' "$BOLD" "$RESET"
hr
printf "${BOLD}%-35s %8s %10s %10s %5s %7s %7s %s${RESET}\n" \
    "MODEL" "DISK" "VRAM" "CPU RAM" "GPU%" "tok/s" "TTFT" "VERDICT"
hr

for i in "${!RESULT_NAMES[@]}"; do
    DISK_H=$(human_bytes "${RESULT_SIZES[$i]}")
    if [[ "${RESULT_VRAM[$i]}" == "0" && "${RESULT_PCT[$i]}" == "ERR" ]]; then
        VRAM_H="—"
        CPU_H="—"
    else
        VRAM_H=$(human_bytes "${RESULT_VRAM[$i]}")
        CPU_H=$(human_bytes "${RESULT_CPU[$i]}")
    fi

    TTFT_DISPLAY="${RESULT_TTFT[$i]}"
    [[ "$TTFT_DISPLAY" != "N/A" && "$TTFT_DISPLAY" != "—" ]] && TTFT_DISPLAY+="ms"

    VERDICT_DISPLAY="${RESULT_VERDICT[$i]}"
    if [[ -n "${RESULT_DUPLICATE_OF[$i]}" ]]; then
        VERDICT_DISPLAY+=" =${RESULT_DUPLICATE_OF[$i]}"
    fi

    case "${RESULT_VERDICT[$i]}" in
        GPU*)      V_COLOR="$GREEN" ;;
        PARTIAL*)  V_COLOR="$YELLOW" ;;
        CPU*)      V_COLOR="$RED" ;;
        *)         V_COLOR="$YELLOW" ;;
    esac

    # Dim duplicates
    [[ -n "${RESULT_DUPLICATE_OF[$i]}" ]] && V_COLOR="$DIM"

    printf "%-35s %8s %10s %10s %4s%% %7s %7s ${V_COLOR}%s${RESET}\n" \
        "${RESULT_NAMES[$i]}" \
        "$DISK_H" \
        "$VRAM_H" \
        "$CPU_H" \
        "${RESULT_PCT[$i]}" \
        "${RESULT_TOKENS_SEC[$i]}" \
        "$TTFT_DISPLAY" \
        "$VERDICT_DISPLAY"
done
hr

if [[ "$GPU_DETECTED" == false ]]; then
    echo ""
    warn "GPU was not detected. No models were fully evaluated."
    warn "Check: nvidia-smi, rocm-smi, or Ollama GPU configuration."
    # Still generate report if requested, then exit
    [[ -z "$REPORT_DIR" ]] && exit 2
fi

# ── markdown report ──────────────────────────────────────────────────
if [[ -n "$REPORT_DIR" ]]; then
    mkdir -p "$REPORT_DIR"
    REPORT_TS=$(date +%Y-%m-%d-%H%M%S)
    REPORT_FILE="${REPORT_DIR}/ollama-audit-${REPORT_TS}.md"

    {
        echo "# Ollama VRAM Audit Report"
        echo ""
        echo "**Date:** $(date '+%Y-%m-%d %H:%M:%S %Z')"
        echo "**Ollama Version:** ${OLLAMA_VERSION}"
        echo "**Host:** ${OLLAMA_HOST}"
        echo "**GPU:** ${GPU_NAME}"
        echo "**VRAM:** ${GPU_VRAM_TOTAL}"
        [[ "$GPU_DRIVER" != "unknown" ]] && echo "**GPU Driver:** ${GPU_DRIVER}"
        echo "**VRAM Threshold:** ${VRAM_THRESHOLD}%"
        [[ "$MIN_SPEED" -gt 0 ]] && echo "**Min Speed Override:** ${MIN_SPEED} tok/s"
        [[ "$BENCH_MODE" == true ]] && echo "**Bench Mode:** enabled (context scaling)"
        echo ""

        # ── Summary Table ──
        echo "## Summary"
        echo ""
        echo "| Model | Params | Quant | Disk | VRAM | CPU RAM | GPU% | Gen tok/s | Prefill tok/s | TTFT (ms) | Context | Verdict |"
        echo "|-------|--------|-------|------|------|---------|------|-----------|---------------|-----------|---------|---------|"
        for i in "${!RESULT_NAMES[@]}"; do
            DISK_H=$(human_bytes "${RESULT_SIZES[$i]}")
            if [[ "${RESULT_VRAM[$i]}" == "0" && "${RESULT_PCT[$i]}" == "ERR" ]]; then
                VRAM_H="—"; CPU_H="—"
            else
                VRAM_H=$(human_bytes "${RESULT_VRAM[$i]}")
                CPU_H=$(human_bytes "${RESULT_CPU[$i]}")
            fi
            CTX_DISPLAY="${RESULT_CTX_WINDOW[$i]}"
            [[ "$CTX_DISPLAY" == "0" || "$CTX_DISPLAY" == "—" ]] && CTX_DISPLAY="—"

            echo "| ${RESULT_NAMES[$i]} | ${RESULT_PARAM_SIZE[$i]} | ${RESULT_QUANT[$i]} | ${DISK_H} | ${VRAM_H} | ${CPU_H} | ${RESULT_PCT[$i]}% | ${RESULT_TOKENS_SEC[$i]} | ${RESULT_PREFILL_TOKS[$i]} | ${RESULT_TTFT[$i]} | ${CTX_DISPLAY} | ${RESULT_VERDICT[$i]} |"
        done
        echo ""

        # ── Detailed per-model results ──
        echo "## Detailed Results"
        echo ""
        for i in "${!RESULT_NAMES[@]}"; do
            echo "### ${RESULT_NAMES[$i]}"
            echo ""
            echo "| Metric | Value |"
            echo "|--------|-------|"
            echo "| Parameters | ${RESULT_PARAM_SIZE[$i]} |"
            echo "| Quantization | ${RESULT_QUANT[$i]} |"
            echo "| Family | ${RESULT_FAMILY[$i]} |"
            echo "| Disk Size | $(human_bytes "${RESULT_SIZES[$i]}") |"
            if [[ "${RESULT_PCT[$i]}" != "ERR" ]]; then
                echo "| VRAM Used | $(human_bytes "${RESULT_VRAM[$i]}") |"
                echo "| CPU RAM Used | $(human_bytes "${RESULT_CPU[$i]}") |"
                echo "| GPU Offload | ${RESULT_PCT[$i]}% |"
            fi
            GEN_DETAIL="${RESULT_TOKENS_SEC[$i]} tok/s"
            [[ "$BENCH_RUNS" -gt 1 && "${RESULT_TOKENS_MIN[$i]}" != "${RESULT_TOKENS_MAX[$i]}" ]] && \
                GEN_DETAIL+=" (${RESULT_TOKENS_MIN[$i]}–${RESULT_TOKENS_MAX[$i]})"
            PREFILL_DETAIL="${RESULT_PREFILL_TOKS[$i]} tok/s"
            [[ "$BENCH_RUNS" -gt 1 && "${RESULT_PREFILL_MIN[$i]}" != "${RESULT_PREFILL_MAX[$i]}" ]] && \
                PREFILL_DETAIL+=" (${RESULT_PREFILL_MIN[$i]}–${RESULT_PREFILL_MAX[$i]})"
            echo "| Generation Speed | ${GEN_DETAIL} |"
            echo "| Prefill Speed | ${PREFILL_DETAIL} |"
            echo "| Time to First Token | ${RESULT_TTFT[$i]} ms |"
            echo "| Context Window | ${RESULT_CTX_WINDOW[$i]} |"
            [[ "${RESULT_IS_EMBED[$i]}" == true ]] && echo "| Type | Embedding |"
            echo "| **Verdict** | **${RESULT_VERDICT[$i]}** |"
            echo ""

            # Context scaling data if available
            if [[ -n "${RESULT_CTX_SCALING[$i]}" ]]; then
                echo "**Context Window VRAM Scaling:**"
                echo ""
                echo "| Context Size | VRAM | Total | GPU% | Status |"
                echo "|-------------|------|-------|------|--------|"
                for entry in ${RESULT_CTX_SCALING[$i]}; do
                    CTX_KEY=$(echo "$entry" | cut -d: -f1)
                    CTX_F2=$(echo "$entry" | cut -d: -f2)
                    if [[ "$CTX_F2" == "FAIL" || "$CTX_F2" == "TIMEOUT" ]]; then
                        echo "| ${CTX_KEY} | — | — | — | ${CTX_F2} |"
                    else
                        CTX_VRAM_B=$(echo "$entry" | cut -d: -f2)
                        CTX_TOTAL_B=$(echo "$entry" | cut -d: -f3)
                        CTX_GPU_PCT=$(echo "$entry" | cut -d: -f4)
                        CTX_STATUS="GPU"
                        [[ "$CTX_GPU_PCT" -lt "$VRAM_THRESHOLD" ]] && CTX_STATUS="SPILLS"
                        echo "| ${CTX_KEY} | $(human_bytes "$CTX_VRAM_B") | $(human_bytes "$CTX_TOTAL_B") | ${CTX_GPU_PCT}% | ${CTX_STATUS} |"
                    fi
                done
                echo ""
            fi
        done

        # ── Duplicate Detection ──
        HAS_DUPES=false
        for i in "${!RESULT_NAMES[@]}"; do
            [[ -n "${RESULT_DUPLICATE_OF[$i]}" ]] && HAS_DUPES=true && break
        done
        if [[ "$HAS_DUPES" == true ]]; then
            echo "## Duplicate Models"
            echo ""
            echo "These models share identical digests (same model files with different tags):"
            echo ""
            echo "| Alias | Identical To |"
            echo "|-------|-------------|"
            for i in "${!RESULT_NAMES[@]}"; do
                [[ -n "${RESULT_DUPLICATE_OF[$i]}" ]] && \
                    echo "| ${RESULT_NAMES[$i]} | ${RESULT_DUPLICATE_OF[$i]} |"
            done
            echo ""
        fi

        # ── Quantization Comparison ──
        # Group models by base name (strip :tag) and compare variants
        echo "## Quantization Comparison"
        echo ""
        echo "Models grouped by base name to compare quantization trade-offs."
        echo ""

        # Extract unique base names (everything before the colon, or the full name if no colon)
        declare -A BASE_GROUPS
        for i in "${!RESULT_NAMES[@]}"; do
            BASE="${RESULT_NAMES[$i]%%:*}"
            if [[ -n "${BASE_GROUPS[$BASE]+x}" ]]; then
                BASE_GROUPS[$BASE]+=" $i"
            else
                BASE_GROUPS[$BASE]="$i"
            fi
        done

        for base in $(echo "${!BASE_GROUPS[@]}" | tr ' ' '\n' | sort); do
            read -ra INDICES <<< "${BASE_GROUPS[$base]}"
            # Only show groups with 2+ variants
            if [[ ${#INDICES[@]} -ge 2 ]]; then
                echo "### ${base}"
                echo ""
                echo "| Variant | Quant | Disk | VRAM | GPU% | Gen tok/s | Prefill tok/s | TTFT (ms) | Verdict |"
                echo "|---------|-------|------|------|------|-----------|---------------|-----------|---------|"
                for idx in "${INDICES[@]}"; do
                    TAG="${RESULT_NAMES[$idx]#*:}"
                    DISK_H=$(human_bytes "${RESULT_SIZES[$idx]}")
                    if [[ "${RESULT_PCT[$idx]}" == "ERR" ]]; then
                        VRAM_H="—"
                    else
                        VRAM_H=$(human_bytes "${RESULT_VRAM[$idx]}")
                    fi
                    echo "| ${TAG} | ${RESULT_QUANT[$idx]} | ${DISK_H} | ${VRAM_H} | ${RESULT_PCT[$idx]}% | ${RESULT_TOKENS_SEC[$idx]} | ${RESULT_PREFILL_TOKS[$idx]} | ${RESULT_TTFT[$idx]} | ${RESULT_VERDICT[$idx]} |"
                done
                echo ""
            fi
        done

        # ── Recommendations ──
        echo "## Recommendations"
        echo ""

        # Find best generative GPU model by tok/s
        BEST_IDX=-1
        BEST_TOKS=0
        for i in "${!RESULT_NAMES[@]}"; do
            if [[ "${RESULT_VERDICT[$i]}" == GPU* && "${RESULT_IS_EMBED[$i]}" != true && "${RESULT_TOKENS_SEC[$i]}" != "N/A" ]]; then
                CMP=$(echo "${RESULT_TOKENS_SEC[$i]} > $BEST_TOKS" | bc 2>/dev/null || echo 0)
                if [[ "$CMP" -eq 1 ]]; then
                    BEST_TOKS="${RESULT_TOKENS_SEC[$i]}"
                    BEST_IDX=$i
                fi
            fi
        done

        # Find best embedding model by tok/s
        BEST_EMBED_IDX=-1
        BEST_EMBED_TOKS=0
        for i in "${!RESULT_NAMES[@]}"; do
            if [[ "${RESULT_VERDICT[$i]}" == GPU* && "${RESULT_IS_EMBED[$i]}" == true && "${RESULT_TOKENS_SEC[$i]}" != "N/A" ]]; then
                CMP=$(echo "${RESULT_TOKENS_SEC[$i]} > $BEST_EMBED_TOKS" | bc 2>/dev/null || echo 0)
                if [[ "$CMP" -eq 1 ]]; then
                    BEST_EMBED_TOKS="${RESULT_TOKENS_SEC[$i]}"
                    BEST_EMBED_IDX=$i
                fi
            fi
        done

        # Find largest GPU model (most capable that fits)
        LARGEST_GPU_IDX=-1
        LARGEST_GPU_SIZE=0
        for i in "${!RESULT_NAMES[@]}"; do
            if [[ "${RESULT_VERDICT[$i]}" == GPU* && "${RESULT_IS_EMBED[$i]}" != true ]]; then
                if [[ "${RESULT_SIZES[$i]}" -gt "$LARGEST_GPU_SIZE" ]]; then
                    LARGEST_GPU_SIZE="${RESULT_SIZES[$i]}"
                    LARGEST_GPU_IDX=$i
                fi
            fi
        done

        # Find fastest TTFT
        FASTEST_TTFT_IDX=-1
        FASTEST_TTFT_VAL=999999
        for i in "${!RESULT_NAMES[@]}"; do
            if [[ "${RESULT_VERDICT[$i]}" == GPU* && "${RESULT_TTFT[$i]}" != "N/A" && "${RESULT_IS_EMBED[$i]}" != true ]]; then
                CMP=$(echo "${RESULT_TTFT[$i]} < $FASTEST_TTFT_VAL" | bc 2>/dev/null || echo 0)
                if [[ "$CMP" -eq 1 ]]; then
                    FASTEST_TTFT_VAL="${RESULT_TTFT[$i]}"
                    FASTEST_TTFT_IDX=$i
                fi
            fi
        done

        if [[ $BEST_IDX -ge 0 ]]; then
            echo "- **Fastest generation:** ${RESULT_NAMES[$BEST_IDX]} (${BEST_TOKS} tok/s)"
        fi
        if [[ $BEST_EMBED_IDX -ge 0 ]]; then
            echo "- **Fastest embedding:** ${RESULT_NAMES[$BEST_EMBED_IDX]} (${BEST_EMBED_TOKS} tok/s)"
        fi
        if [[ $LARGEST_GPU_IDX -ge 0 ]]; then
            echo "- **Most capable (fits VRAM):** ${RESULT_NAMES[$LARGEST_GPU_IDX]} (${RESULT_PARAM_SIZE[$LARGEST_GPU_IDX]})"
        fi
        if [[ $FASTEST_TTFT_IDX -ge 0 ]]; then
            echo "- **Lowest latency (TTFT):** ${RESULT_NAMES[$FASTEST_TTFT_IDX]} (${FASTEST_TTFT_VAL}ms)"
        fi

        CANDIDATE_COUNT=${#REMOVAL_CANDIDATES[@]}
        if [[ "$CANDIDATE_COUNT" -gt 0 ]]; then
            echo ""
            echo "### Models that don't fit in VRAM"
            echo ""
            echo "These models spill to CPU RAM and run significantly slower:"
            echo ""
            for m in "${REMOVAL_CANDIDATES[@]}"; do
                echo "- \`${m}\`"
            done
        fi
        echo ""
        echo "---"
        echo "*Generated by ollama-vram-audit.sh*"
    } > "$REPORT_FILE"

    pass "Report saved: ${REPORT_FILE}"
fi

# ── JSON report ──────────────────────────────────────────────────────
if [[ "$JSON_OUTPUT" == true && -n "$REPORT_DIR" ]]; then
    REPORT_TS=${REPORT_TS:-$(date +%Y-%m-%d-%H%M%S)}
    JSON_FILE="${REPORT_DIR}/ollama-audit-${REPORT_TS}.json"

    # Build JSON with jq (feed data via env to avoid injection)
    JSON_MODELS="[]"
    for i in "${!RESULT_NAMES[@]}"; do
        # Parse context scaling into JSON array
        CTX_JSON="[]"
        if [[ -n "${RESULT_CTX_SCALING[$i]}" ]]; then
            for entry in ${RESULT_CTX_SCALING[$i]}; do
                CTX_KEY=$(echo "$entry" | cut -d: -f1)
                CTX_F2=$(echo "$entry" | cut -d: -f2)
                if [[ "$CTX_F2" == "FAIL" || "$CTX_F2" == "TIMEOUT" ]]; then
                    CTX_JSON=$(echo "$CTX_JSON" | jq --arg ctx "$CTX_KEY" --arg s "$CTX_F2" \
                        '. + [{"context_size": ($ctx|tonumber), "status": $s}]')
                else
                    CTX_VRAM_B=$(echo "$entry" | cut -d: -f2)
                    CTX_TOTAL_B=$(echo "$entry" | cut -d: -f3)
                    CTX_GPU_PCT=$(echo "$entry" | cut -d: -f4)
                    CTX_JSON=$(echo "$CTX_JSON" | jq \
                        --arg ctx "$CTX_KEY" --arg v "$CTX_VRAM_B" --arg t "$CTX_TOTAL_B" --arg p "$CTX_GPU_PCT" \
                        '. + [{"context_size": ($ctx|tonumber), "vram_bytes": ($v|tonumber), "total_bytes": ($t|tonumber), "gpu_percent": ($p|tonumber)}]')
                fi
            done
        fi

        JSON_MODELS=$(echo "$JSON_MODELS" | jq \
            --arg name "${RESULT_NAMES[$i]}" \
            --arg param_size "${RESULT_PARAM_SIZE[$i]}" \
            --arg quant "${RESULT_QUANT[$i]}" \
            --arg family "${RESULT_FAMILY[$i]}" \
            --argjson disk_bytes "${RESULT_SIZES[$i]}" \
            --argjson vram_bytes "${RESULT_VRAM[$i]}" \
            --argjson cpu_bytes "${RESULT_CPU[$i]}" \
            --arg gpu_percent "${RESULT_PCT[$i]}" \
            --arg gen_tok_s "${RESULT_TOKENS_SEC[$i]}" \
            --arg gen_min "${RESULT_TOKENS_MIN[$i]}" \
            --arg gen_max "${RESULT_TOKENS_MAX[$i]}" \
            --arg prefill_tok_s "${RESULT_PREFILL_TOKS[$i]}" \
            --arg prefill_min "${RESULT_PREFILL_MIN[$i]}" \
            --arg prefill_max "${RESULT_PREFILL_MAX[$i]}" \
            --arg ttft_ms "${RESULT_TTFT[$i]}" \
            --arg context_window "${RESULT_CTX_WINDOW[$i]}" \
            --arg verdict "${RESULT_VERDICT[$i]}" \
            --argjson is_embedding "${RESULT_IS_EMBED[$i]}" \
            --arg duplicate_of "${RESULT_DUPLICATE_OF[$i]}" \
            --argjson ctx_scaling "$CTX_JSON" \
            --argjson bench_runs "$BENCH_RUNS" \
            '. + [{
                name: $name,
                param_size: $param_size,
                quantization: $quant,
                family: $family,
                disk_bytes: $disk_bytes,
                vram_bytes: $vram_bytes,
                cpu_bytes: $cpu_bytes,
                gpu_percent: (if $gpu_percent == "ERR" then null else ($gpu_percent|tonumber) end),
                gen_tok_s: (if $gen_tok_s == "N/A" then null else ($gen_tok_s|tonumber) end),
                gen_tok_s_min: (if $gen_min == "N/A" or $bench_runs == 1 then null else ($gen_min|tonumber) end),
                gen_tok_s_max: (if $gen_max == "N/A" or $bench_runs == 1 then null else ($gen_max|tonumber) end),
                prefill_tok_s: (if $prefill_tok_s == "N/A" then null else ($prefill_tok_s|tonumber) end),
                prefill_tok_s_min: (if $prefill_min == "N/A" or $bench_runs == 1 then null else ($prefill_min|tonumber) end),
                prefill_tok_s_max: (if $prefill_max == "N/A" or $bench_runs == 1 then null else ($prefill_max|tonumber) end),
                ttft_ms: (if $ttft_ms == "N/A" then null else ($ttft_ms|tonumber) end),
                context_window: (if $context_window == "—" or $context_window == "0" then null else ($context_window|tonumber) end),
                verdict: $verdict,
                is_embedding: $is_embedding,
                duplicate_of: (if $duplicate_of == "" then null else $duplicate_of end),
                bench_runs: $bench_runs,
                context_scaling: (if ($ctx_scaling|length) > 0 then $ctx_scaling else null end)
            }]')
    done

    # Assemble final JSON document
    echo "$JSON_MODELS" | jq \
        --arg date "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" \
        --arg ollama_version "$OLLAMA_VERSION" \
        --arg host "$OLLAMA_HOST" \
        --arg gpu_name "$GPU_NAME" \
        --arg gpu_vram "$GPU_VRAM_TOTAL" \
        --arg gpu_driver "$GPU_DRIVER" \
        --argjson vram_threshold "$VRAM_THRESHOLD" \
        --arg bench_mode "$BENCH_MODE" \
        '{
            meta: {
                date: $date,
                ollama_version: $ollama_version,
                host: $host,
                gpu: {
                    name: (if $gpu_name == "unknown" then null else $gpu_name end),
                    vram: $gpu_vram,
                    driver: (if $gpu_driver == "unknown" then null else $gpu_driver end)
                },
                vram_threshold_percent: $vram_threshold,
                bench_mode: ($bench_mode == "true")
            },
            models: .
        }' > "$JSON_FILE"

    pass "JSON saved: ${JSON_FILE}"
fi

[[ "$GPU_DETECTED" == false ]] && exit 2

# ── AI review ────────────────────────────────────────────────────────
if [[ "$AI_REVIEW" == true ]]; then
    # Find largest (most capable) generative GPU model for review quality
    REVIEWER_IDX=-1
    REVIEWER_SIZE=0
    REVIEWER_TOKS=0
    for i in "${!RESULT_NAMES[@]}"; do
        if [[ "${RESULT_VERDICT[$i]}" == GPU* && "${RESULT_IS_EMBED[$i]}" != true \
              && "${RESULT_TOKENS_SEC[$i]}" != "N/A" && -z "${RESULT_DUPLICATE_OF[$i]}" ]]; then
            if [[ "${RESULT_SIZES[$i]}" -gt "$REVIEWER_SIZE" ]]; then
                REVIEWER_SIZE="${RESULT_SIZES[$i]}"
                REVIEWER_TOKS="${RESULT_TOKENS_SEC[$i]}"
                REVIEWER_IDX=$i
            fi
        fi
    done

    if [[ $REVIEWER_IDX -ge 0 ]]; then
        REVIEWER_MODEL="${RESULT_NAMES[$REVIEWER_IDX]}"
        echo ""
        hr
        printf "${BOLD}  AI REVIEW${RESET}  ${DIM}(by %s @ %s tok/s)${RESET}\n" "$REVIEWER_MODEL" "$REVIEWER_TOKS"
        hr

        # Build compact audit summary as a pipe-delimited table (more token-efficient than JSON)
        AUDIT_TABLE="MODEL|PARAMS|QUANT|FAMILY|DISK|VRAM|CPU_RAM|GPU%|GEN_TOK/S|PREFILL_TOK/S|TTFT_MS|VERDICT|NOTE"
        for i in "${!RESULT_NAMES[@]}"; do
            NOTE=""
            [[ -n "${RESULT_DUPLICATE_OF[$i]}" ]] && NOTE="dup=${RESULT_DUPLICATE_OF[$i]}"
            [[ "${RESULT_IS_EMBED[$i]}" == true ]] && NOTE+="${NOTE:+,}embed"
            AUDIT_TABLE+=$'\n'"${RESULT_NAMES[$i]}|${RESULT_PARAM_SIZE[$i]}|${RESULT_QUANT[$i]}|${RESULT_FAMILY[$i]}|$(human_bytes "${RESULT_SIZES[$i]}")|$(human_bytes "${RESULT_VRAM[$i]}")|$(human_bytes "${RESULT_CPU[$i]}")|${RESULT_PCT[$i]}%|${RESULT_TOKENS_SEC[$i]}|${RESULT_PREFILL_TOKS[$i]}|${RESULT_TTFT[$i]}|${RESULT_VERDICT[$i]}|${NOTE}"
        done

        # Load the reviewer model with boosted context
        info "Loading ${REVIEWER_MODEL} for analysis ..."
        unload_all
        curl -sf "${BASE_URL}/api/generate" \
            -d "{\"model\":\"${REVIEWER_MODEL}\",\"stream\":false,\"options\":{\"num_ctx\":32768}}" >/dev/null 2>&1
        wait_for_model "$REVIEWER_MODEL" || {
            fail "Could not load reviewer model. Skipping AI review."
            AI_REVIEW_TEXT=""
        }

        if [[ "$AI_REVIEW" == true ]]; then
            REVIEW_PROMPT="You are a systems engineer reviewing an Ollama VRAM audit. GPU VRAM: ${GPU_VRAM_TOTAL}. Models tested: ${MODEL_COUNT}.

Audit results (pipe-delimited):
${AUDIT_TABLE}

Verdict key: GPU=fits VRAM, CPU=spills to CPU RAM (slow), PARTIAL=borderline. Note column: dup=identical to another model, embed=embedding-only model.

Analyze concisely:
1. REMOVE: Which models to delete and why? Flag: CPU-verdict models (too slow), duplicates (wasting disk), inferior models (same family but worse metrics).
2. KEEP: Best performers per category (fastest gen, best embed, most capable).
3. SAVINGS: Estimate total disk freed if removals are done.

Be direct. Use model names. Bullet points only."

            info "Analyzing audit results ..."
            # Let the model think for better analysis quality. If it produces an
            # empty response (thinking exhausted the token budget), retry with
            # think:false as a fallback.
            REVIEW_RESPONSE=$(curl -sf "${BASE_URL}/api/chat" \
                -d "$(jq -n \
                    --arg model "$REVIEWER_MODEL" \
                    --arg prompt "$REVIEW_PROMPT" \
                    '{model: $model, messages: [{role: "user", content: $prompt}], stream: false, options: {num_ctx: 32768, num_predict: 8192}}')" 2>&1)

            AI_REVIEW_TEXT=$(echo "$REVIEW_RESPONSE" | jq -r '.message.content // ""')

            # Strip <think> blocks if they leaked into the visible response
            AI_REVIEW_TEXT=$(echo "$AI_REVIEW_TEXT" | perl -0pe 's/<think>.*?<\/think>\s*//gs' 2>/dev/null || echo "$AI_REVIEW_TEXT")

            # Fallback: if response is empty (thinking used all tokens), retry without thinking
            if [[ -z "${AI_REVIEW_TEXT// /}" ]]; then
                warn "Thinking model exhausted token budget, retrying with think:false ..."
                REVIEW_RESPONSE=$(curl -sf "${BASE_URL}/api/chat" \
                    -d "$(jq -n \
                        --arg model "$REVIEWER_MODEL" \
                        --arg prompt "$REVIEW_PROMPT" \
                        '{model: $model, messages: [{role: "user", content: $prompt}], stream: false, think: false, options: {num_ctx: 32768, num_predict: 8192}}')" 2>&1)
                AI_REVIEW_TEXT=$(echo "$REVIEW_RESPONSE" | jq -r '.message.content // "No response generated."')
            fi

            echo ""
            echo "$AI_REVIEW_TEXT"
            echo ""

            # Append to markdown report if it exists
            if [[ -n "$REPORT_DIR" && -f "$REPORT_FILE" ]]; then
                {
                    echo ""
                    echo "## AI Review"
                    echo ""
                    echo "*Analyzed by \`${REVIEWER_MODEL}\` (${REVIEWER_TOKS} tok/s)*"
                    echo ""
                    echo "$AI_REVIEW_TEXT"
                } >> "$REPORT_FILE"
            fi

            # Append to JSON report if it exists
            if [[ "$JSON_OUTPUT" == true && -n "$REPORT_DIR" && -f "$JSON_FILE" ]]; then
                ESCAPED_REVIEW=$(echo "$AI_REVIEW_TEXT" | jq -Rs '.')
                TMP_JSON="${JSON_FILE}.tmp"
                jq --arg model "$REVIEWER_MODEL" \
                   --argjson review "$ESCAPED_REVIEW" \
                   '. + {ai_review: {model: $model, analysis: $review}}' \
                   "$JSON_FILE" > "$TMP_JSON" && cp "$TMP_JSON" "$JSON_FILE" && rm -f "$TMP_JSON"
            fi
        fi

        # Unload the reviewer
        unload_all
    else
        warn "No GPU generative model available for AI review."
    fi
fi

# ── removal prompt ───────────────────────────────────────────────────
CANDIDATE_COUNT=${#REMOVAL_CANDIDATES[@]}

if [[ "$CANDIDATE_COUNT" -eq 0 ]]; then
    echo ""
    pass "All models fit in VRAM. Nothing to remove."
    exit 0
fi

echo ""
warn "${CANDIDATE_COUNT} model(s) did not fit in VRAM:"
for m in "${REMOVAL_CANDIDATES[@]}"; do
    echo "    - ${m}"
done
echo ""

if [[ "$AUTO_REMOVE" == true ]]; then
    info "Auto-remove enabled. Deleting CPU-bound models ..."
    for m in "${REMOVAL_CANDIDATES[@]}"; do
        info "Removing ${m} ..."
        HTTP_CODE=$(curl -sf -o /dev/null -w '%{http_code}' \
            -X DELETE "${BASE_URL}/api/delete" \
            -d "{\"name\":\"${m}\"}")
        if [[ "$HTTP_CODE" == "200" ]]; then
            pass "Removed ${m}"
        else
            fail "Failed to remove ${m} (HTTP ${HTTP_CODE})"
        fi
    done
    exit 0
fi

# Interactive removal (requires a TTY)
if [[ ! -t 0 ]] && [[ ! -e /dev/tty ]]; then
    warn "No TTY available for interactive prompts."
    warn "Re-run with --auto-remove to delete these models, or run in a terminal."
    exit 1
fi

for m in "${REMOVAL_CANDIDATES[@]}"; do
    printf "Remove ${RED}%s${RESET}? [y/N] " "$m"
    if [[ -e /dev/tty ]]; then
        read -r answer </dev/tty
    else
        read -r answer
    fi
    case "$answer" in
        [yY]|[yY][eE][sS])
            info "Removing ${m} ..."
            HTTP_CODE=$(curl -sf -o /dev/null -w '%{http_code}' \
                -X DELETE "${BASE_URL}/api/delete" \
                -d "{\"name\":\"${m}\"}")
            if [[ "$HTTP_CODE" == "200" ]]; then
                pass "Removed ${m}"
            else
                fail "Failed to remove ${m} (HTTP ${HTTP_CODE})"
            fi
            ;;
        *)
            info "Keeping ${m}"
            ;;
    esac
done

echo ""
pass "Audit complete."
