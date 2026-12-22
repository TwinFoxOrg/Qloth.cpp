#!/usr/bin/env bash
# Qloth.cpp standalone server launcher (llama.cpp b12845 + Qloth patches)
#   CUDA: Auto-Scale Elastic VMM (0–512k / 0–1M unified KV x MoE VRAM pool + Real-Time VRAM Governor)
#   Metal / ROCm / Vulkan / SYCL / CPU: static KV, layers fitted to the device memory by llama.cpp (--fit)
#   All: compressed k_eq_v global KV + pruned MTP drafter. MLX: mlx-lm server with the compressed KV.
#
# Usage:
#   scripts/serve.sh --model <model.gguf> [--draft <mtp.gguf>] [--elastic|--no-elastic]
#                    [--ctx N] [--q4|--q8|--f16] [--np N] [--game] [--fit-profile]
#                    [--no-mtp] [--port N] [--host H] [--smoke] [-- extra args]
#                    [--backend cuda|metal|rocm|vulkan|sycl|cpu|mlx | --bin DIR]   (default: the first one built)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN=""
BACKEND=""
MODEL="${MODEL:-}"
DRAFT="${DRAFT:-}"
KV=auto
ELASTIC=auto
MTP=1
SMOKE=0
GAME=0
PROFILE=full
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|-m) MODEL="$2"; shift ;;
    --model=*) MODEL="${1#*=}" ;;
    --draft|-md) DRAFT="$2"; shift ;;
    --draft=*) DRAFT="${1#*=}" ;;
    --bin) BIN="$2"; shift ;;
    --backend) BACKEND="$2"; shift ;;
    --backend=*) BACKEND="${1#*=}" ;;
    --elastic) ELASTIC=1 ;;
    --no-elastic|--static) ELASTIC=0 ;;
    --game|--light) GAME=1 ;;
    --ctx|-c) CTX="$2"; shift ;;
    --ctx=*) CTX="${1#*=}" ;;
    --port) PORT="$2"; shift ;;
    --port=*) PORT="${1#*=}" ;;
    --host) HOST="$2"; shift ;;
    --host=*) HOST="${1#*=}" ;;
    --np) NP="$2"; shift ;;
    --np=*) NP="${1#*=}" ;;
    --fit-profile) PROFILE=fit ;;
    --f16) KV=f16 ;;
    --q8|--q8_0) KV=q8_0 ;;
    --q4|--q4_0) KV=q4_0 ;;
    --no-mtp) MTP=0 ;;
    --smoke) SMOKE=1 ;;
    -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) MODEL="$1" ;;
  esac
  shift
done

case "$BACKEND" in
  ""|cuda|metal|rocm|vulkan|sycl|cpu|mlx) ;;
  *) echo "ERROR: unknown --backend $BACKEND" >&2; exit 2 ;;
esac
if [[ -z "$BIN" && -z "$BACKEND" ]]; then BIN="${QLOTH_BIN:-}"; fi
if [[ -z "$BIN" ]]; then
  BASE="$ROOT/bin/qloth-engine-b12845"
  BIN="$BASE"
  for b in ${BACKEND:-cuda metal rocm vulkan sycl cpu}; do
    DIR="$BASE-$b"
    [[ "$b" == cuda ]] && DIR="$BASE"
    if [[ -n "$BACKEND" || -x "$DIR/llama-server" ]]; then BIN="$DIR"; BACKEND="$b"; break; fi
  done
fi

if [[ "$BACKEND" == mlx ]]; then
  [[ -n "$MODEL" ]] || { echo "ERROR: specify --model <MLX model directory or Hugging Face repo>" >&2; exit 1; }
  [[ -x "$BIN/bin/qloth-mlx-serve" ]] || { echo "ERROR: MLX runtime not found in $BIN (run BACKEND=mlx scripts/build.sh first)" >&2; exit 1; }
  [[ -z "$DRAFT" ]] || echo "WARNING: --draft is ignored, the MTP drafter needs the metal backend" >&2
  CMD=("$BIN/bin/qloth-mlx-serve" --model "$MODEL" --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}")
  case "$KV" in q4_0) CMD+=(--kv-bits 4) ;; q8_0) CMD+=(--kv-bits 8) ;; esac
  exec "${CMD[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
fi

[[ -n "$MODEL" && -f "$MODEL" ]] || { echo "ERROR: specify --model <path.gguf>" >&2; exit 1; }
[[ -x "$BIN/llama-server" ]] || { echo "ERROR: llama-server not found in $BIN (run scripts/build.sh first)" >&2; exit 1; }

# CUDA unless the engine is known to be another backend
CUDA=1
if [[ -n "$BACKEND" ]]; then
  [[ "$BACKEND" == cuda ]] || CUDA=0
elif ! compgen -G "$BIN/libggml-cuda.*" >/dev/null; then
  for b in metal hip vulkan sycl; do
    if compgen -G "$BIN/libggml-$b.*" >/dev/null; then CUDA=0; fi
  done
  [[ "$BIN" != *-cpu ]] || CUDA=0
fi
if [[ "$CUDA" == 0 ]]; then
  [[ "$ELASTIC" != 1 ]] || { echo "ERROR: --elastic needs the CUDA backend" >&2; exit 1; }
  [[ "$GAME" == 0 ]] || echo "WARNING: --game is ignored, it needs the CUDA elastic pool" >&2
  ELASTIC=0
fi

if [[ "$ELASTIC" == auto ]]; then
  if [[ -n "${NCMOE:-}" || "$KV" == f16 || "$KV" == q8_0 ]]; then
    ELASTIC=0
  else
    ELASTIC=1
  fi
fi

if [[ "$ELASTIC" == 1 ]]; then
  CTX="${CTX:-524288}"
  if [[ "$KV" == auto ]]; then KV=q4_0; fi
  NCMOE="${NCMOE:-30}"
else
  CTX="${CTX:-32768}"
  if [[ "$KV" == auto ]]; then
    if (( CTX <= 32768 )); then KV=f16; else KV=q8_0; fi
  fi
fi

ncmoe_for() {
  local v=$1 kv=$2 c=$3
  if [[ "$v" == fit ]]; then
    if [[ "$kv" == q8_0 ]]; then
      if (( c <= 16384 )); then echo 0; elif (( c <= 32768 )); then echo 1; elif (( c <= 65536 )); then echo 3; elif (( c <= 131072 )); then echo 6; else echo X; fi
    else
      if (( c <= 4096 )); then echo 0; elif (( c <= 16384 )); then echo 1; elif (( c <= 32768 )); then echo 2; else echo X; fi
    fi
  else
    if [[ "$kv" == q8_0 ]]; then
      if (( c <= 4096 )); then echo 3; elif (( c <= 16384 )); then echo 4; elif (( c <= 32768 )); then echo 5; elif (( c <= 65536 )); then echo 6; elif (( c <= 131072 )); then echo 9; else echo X; fi
    else
      if (( c <= 8192 )); then echo 4; elif (( c <= 16384 )); then echo 5; elif (( c <= 32768 )); then echo 6; elif (( c <= 65536 )); then echo 7; else echo X; fi
    fi
  fi
}

if [[ -z "${NCMOE:-}" && "$CUDA" == 1 ]]; then
  NCMOE="$(ncmoe_for "$PROFILE" "$KV" "$CTX")"
  [[ "$NCMOE" != X ]] || { echo "ERROR: CTX=$CTX with $KV KV exceeds 12 GiB static table (use --elastic or set NCMOE manually)" >&2; exit 1; }
  DESK="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
  if [[ "$DESK" =~ ^[0-9]+$ ]] && (( DESK > 1100 )); then
    LAYER=291; [[ "$PROFILE" == fit ]] && LAYER=255
    NCMOE=$(( NCMOE + (DESK - 1100 + LAYER / 2) / LAYER ))
    echo "desktop VRAM in use: ${DESK} MiB -> n-cpu-moe raised to $NCMOE" >&2
  fi
fi

PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
if [[ "$ELASTIC" == 1 ]]; then
  NP="${NP:-8}"
else
  NP="${NP:-1}"
fi
ALIAS="${ALIAS:-$(basename "$MODEL" .gguf)}"

SPEC=()
if [[ "$MTP" == 1 && -n "$DRAFT" ]]; then
  [[ -f "$DRAFT" ]] || { echo "ERROR: drafter not found: $DRAFT" >&2; exit 1; }
  if [[ "$ELASTIC" == 1 ]]; then
    SPEC=(-md "$DRAFT" --spec-type ngram-mod,draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0 --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 60 -ngld 99)
  else
    SPEC=(-md "$DRAFT" --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0 -ngld 99)
  fi
fi

YARN=()
if (( CTX > 262144 )); then
  ROPE_SCALE=2
  if (( CTX > 524288 )); then ROPE_SCALE=4; fi
  YARN=(--rope-scaling yarn --rope-scale "$ROPE_SCALE" --yarn-orig-ctx 262144)
fi

ELASTIC_ARGS=()
if [[ "$ELASTIC" == 1 ]]; then
  UB=256
  if (( CTX > 524288 || GAME == 1 )); then UB=128; fi
  BATCH=1024; [[ "$GAME" == 1 ]] && BATCH=512
  ELASTIC_ARGS=(
    --moe-cache-mib -1 --moe-cache-cpu-share 0.0
    -kvu -b "$BATCH" -ub "$UB" --no-context-shift
    --ctx-checkpoints 48 --checkpoint-min-step 512 -sps 0.05
    --reasoning-format deepseek
  )
  if [[ "$GAME" == 1 ]]; then
    ELASTIC_ARGS+=(-t 4 -tb 8 --prio -1 --poll 0 --cache-ram 2048)
    export QLOTH_MOE_CACHE_MARGIN_MIB="${QLOTH_MOE_CACHE_MARGIN_MIB:-1536}"
  else
    ELASTIC_ARGS+=(-t 6 -tb 10 --poll 0 --cache-ram 8192)
    export QLOTH_MOE_CACHE_MARGIN_MIB="${QLOTH_MOE_CACHE_MARGIN_MIB:-1024}"
  fi
  export QLOTH_SWA_KV_TYPE="${QLOTH_SWA_KV_TYPE:-$KV}"
  export QLOTH_MOE_CACHE_RESERVE_MTP="${QLOTH_MOE_CACHE_RESERVE_MTP:-1}"
  export QLOTH_MOE_MAX_BATCH="${QLOTH_MOE_MAX_BATCH:-128}"
  export QLOTH_SPEC_BATCH_BUDGET="${QLOTH_SPEC_BATCH_BUDGET:-128}"
  export QLOTH_ELASTIC_KV="${QLOTH_ELASTIC_KV:-1}"
  export QLOTH_ELASTIC_MOE="${QLOTH_ELASTIC_MOE:-1}"
  export QLOTH_VRAM_GOVERNOR="${QLOTH_VRAM_GOVERNOR:-1}"
fi

# The n-cpu-moe table is for 12 GiB CUDA cards. Elsewhere llama.cpp fits the layers (drafter included).
if [[ -n "${NCMOE:-}" ]]; then
  FIT=(-ngl 99 --n-cpu-moe "$NCMOE" --fit off)
else
  FIT=(--fit on)
fi

export QLOTH_KEQV=1
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "Qloth.cpp: model=$(basename "$MODEL") mode=$([[ "$ELASTIC" == 1 ]] && echo elastic || echo static) ctx=$CTX kv=$KV n-cpu-moe=${NCMOE:-fit} mtp=$([[ ${#SPEC[@]} -gt 0 ]] && echo on || echo off) np=$NP" >&2

CMD=("$BIN/llama-server"
  -m "$MODEL" --alias "$ALIAS" --host "$HOST" --port "$PORT"
  "${FIT[@]}" -c "$CTX" -np "$NP"
  ${YARN[@]+"${YARN[@]}"}
  ${ELASTIC_ARGS[@]+"${ELASTIC_ARGS[@]}"}
  -fa on -ctk "$KV" -ctv "$KV" -bs
  ${SPEC[@]+"${SPEC[@]}"}
  --jinja --metrics
  ${EXTRA[@]+"${EXTRA[@]}"})

if [[ "$SMOKE" == 0 ]]; then
  exec "${CMD[@]}"
fi

LOG="$(mktemp -t qloth_smoke.XXXXXX.log)"
"${CMD[@]}" >"$LOG" 2>&1 &
SRV=$!
cleanup() { kill "$SRV" 2>/dev/null || true; wait "$SRV" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
for _ in $(seq 1 300); do
  if ! kill -0 "$SRV" 2>/dev/null; then echo "SMOKE FAIL (log: $LOG)" >&2; tail -5 "$LOG" >&2; exit 1; fi
  if curl -sf "http://$HOST:$PORT/health" 2>/dev/null | grep -q '"ok"'; then break; fi
  sleep 1
done
RESP="$(curl -sf "http://$HOST:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a 3-line Python function to compute Fibonacci numbers."}],
  "max_tokens": 128, "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}')"
python3 - "$RESP" <<'PY'
import json, sys
d = json.loads(sys.argv[1]); t = d.get("timings", {})
dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
print(f"SMOKE OK: {t.get('predicted_n')} tok at {t.get('predicted_per_second', 0):.1f} tok/s, draft accept {da}/{dn}")
PY
rm -f "$LOG"
