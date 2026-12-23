#!/usr/bin/env bash
# Online serving benchmark: start `vllm serve` with a given attention backend
# (and optional speculative config), then hit it with `vllm bench serve` at a
# few concurrency levels. Closer to production than the offline scripts:
# you get TTFT / TPOT / ITL percentiles measured at the client.
#
# Usage:
#   bench/serve_bench.sh MODEL BACKEND [SPEC_JSON] [TAG]
#   bench/serve_bench.sh Qwen/Qwen3-1.7B TRITON_ATTN '' kaggle-t4
#   bench/serve_bench.sh Qwen/Qwen3-1.7B auto '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":5,"prompt_lookup_min":2}' modal-l4
#
# Extra flags for `vllm serve` can go in SERVE_ARGS, e.g. SERVE_ARGS="--dtype half".
set -euo pipefail

MODEL=${1:?model}
BACKEND=${2:-auto}
SPEC=${3:-}
TAG=${4:-local}
PORT=${PORT:-8011}
CONCURRENCY=${CONCURRENCY:-"1 4 16 64"}
NUM_PROMPTS=${NUM_PROMPTS:-200}
IN_LEN=${IN_LEN:-512}
OUT_LEN=${OUT_LEN:-256}
OUTDIR=${OUTDIR:-results/serve}
mkdir -p "$OUTDIR"

args=(serve "$MODEL" --port "$PORT" --max-model-len 4096 --gpu-memory-utilization 0.85 --no-enable-prefix-caching)
[[ "$BACKEND" != "auto" ]] && args+=(--attention-backend "$BACKEND")
[[ -n "$SPEC" ]] && args+=(--speculative-config "$SPEC")
# shellcheck disable=SC2206
[[ -n "${SERVE_ARGS:-}" ]] && args+=($SERVE_ARGS)

LOG="$OUTDIR/server-${TAG}-${BACKEND}-$(date +%s).log"
echo "starting: vllm ${args[*]}"
# DEBUG because vLLM 0.35+ only logs the chosen attention backend at that level.
VLLM_LOGGING_LEVEL=DEBUG vllm "${args[@]}" >"$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

# Wait for /health. First boot includes download + torch.compile + graph capture.
READY=0
for _ in $(seq 1 180); do
  if curl -sf "http://localhost:$PORT/health" >/dev/null; then READY=1; break; fi
  if ! kill -0 $SERVER_PID 2>/dev/null; then
    echo "server died during startup; last lines of $LOG:"; tail -n 30 "$LOG"; exit 1
  fi
  sleep 5
done
if [[ $READY -eq 0 ]]; then
  echo "server not healthy after 15 minutes; last lines of $LOG:"; tail -n 30 "$LOG"; exit 1
fi
grep -E "attention backend|Using .* backend|KV cache size|Maximum concurrency" "$LOG" | head -n 5 || true

SEED=0
for C in $CONCURRENCY; do
  SEED=$((SEED + 1))  # new seed each run so the prefix cache can't help (belt and braces)
  vllm bench serve \
    --port "$PORT" --model "$MODEL" \
    --dataset-name random --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
    --num-prompts "$NUM_PROMPTS" --max-concurrency "$C" --seed "$SEED" --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --result-dir "$OUTDIR" \
    --result-filename "${TAG}-${BACKEND}-$([[ -n "$SPEC" ]] && echo spec || echo nospec)-c${C}.json"
done
