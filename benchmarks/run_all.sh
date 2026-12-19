#!/usr/bin/env bash
# One command for every benchmark and chart:
#   HF generate()  vs  mini-vLLM  (vs vLLM when it is installed and a GPU is present).
#
#   bash benchmarks/run_all.sh            # sizes adapt to GPU / CPU
#   MODEL=Qwen/Qwen2.5-0.5B-Instruct SKIP_SPEC=1 bash benchmarks/run_all.sh
#
# Results: results/{gpu,cpu}/*.json, charts: docs/img/{gpu,cpu}_*.png
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
SPEC_TARGET=${SPEC_TARGET:-Qwen/Qwen2.5-1.5B-Instruct}
SPEC_DRAFT=${SPEC_DRAFT:-$MODEL}
PY=${PYTHON:-python}
GPU=$($PY -c "import torch;print(int(torch.cuda.is_available()))")
HAVE_VLLM=$($PY -c "import importlib.util as u;print(int(u.find_spec('vllm') is not None))")
if [ "$GPU" = 1 ]; then
  DTYPE=$($PY -c "import torch;print('bfloat16' if torch.cuda.get_device_capability()[0]>=8 else 'float16')")
  TAG=gpu; NREQ=${NREQ:-256}; IN=${IN:-"64 1024"}; OUT=${OUT:-"16 512"}; BS=${BS:-"1 8 32 64 128 256"}
  # HF serves one request at a time, so it sets the pace: 64 requests per rate keep its runs to a few minutes
  S_NREQ=${S_NREQ:-64}; S_IN=${S_IN:-"64 1024"}; S_OUT=${S_OUT:-"16 256"}; RATES=${RATES:-"1 4 16 inf"}; DUR=${DUR:-60}
else
  DTYPE=bfloat16; TAG=cpu; HAVE_VLLM=0; NREQ=${NREQ:-64}; IN=${IN:-"64 512"}; OUT=${OUT:-"16 256"}; BS=${BS:-"1 8 32 64"}
  S_NREQ=${S_NREQ:-64}; S_IN=${S_IN:-"32 256"}; S_OUT=${S_OUT:-"16 128"}; RATES=${RATES:-"0.25 0.5 1 2"}; DUR=${DUR:-60}
fi
LOGS=results/$TAG/logs; mkdir -p "$LOGS"
echo "== hardware=$TAG dtype=$DTYPE vllm=$HAVE_VLLM model=$MODEL"

wait_ready() {  # port pid
  for _ in $(seq 1 900); do
    curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null 2>&1 && return 0
    kill -0 "$2" 2>/dev/null || return 1
    sleep 1
  done
  return 1
}
serve_and_bench() {  # label port model-name cmd...
  local label=$1 port=$2 name=$3; shift 3
  "$@" > "$LOGS/server_$label.log" 2>&1 &
  local pid=$!
  if wait_ready "$port" "$pid"; then
    $PY benchmarks/bench_serving.py --base-url "http://127.0.0.1:$port/v1" --model "$name" --tokenizer "$MODEL" \
      --label "$label" --num-requests "$S_NREQ" --input-len $S_IN --output-len $S_OUT --request-rates $RATES --max-duration "$DUR" \
      2>&1 | tee "$LOGS/serving_$label.log"
  else
    echo "!! $label server failed to start; see $LOGS/server_$label.log"
  fi
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; sleep 3
}

echo "== 1/6 offline throughput"
for sys in hf minivllm $([ "$HAVE_VLLM" = 1 ] && echo vllm); do
  $PY benchmarks/bench_offline.py --system "$sys" --model "$MODEL" --dtype "$DTYPE" --num-requests "$NREQ" \
    --input-len $IN --output-len $OUT --batch-sizes $BS 2>&1 | tee "$LOGS/offline_$sys.log"
done

echo "== 2/6 online serving (TTFT / TPOT under Poisson load)"
serve_and_bench minivllm 8000 minivllm $PY -m minivllm.entrypoints.api_server --model "$MODEL" --dtype "$DTYPE" \
  --port 8000 --served-model-name minivllm --max-num-seqs 256
serve_and_bench hf 8002 hf $PY benchmarks/hf_server.py --model "$MODEL" --dtype "$DTYPE" --port 8002
if [ "$HAVE_VLLM" = 1 ]; then
  serve_and_bench vllm 8001 vllm vllm serve "$MODEL" --dtype "$DTYPE" \
    --port 8001 --served-model-name vllm --max-num-seqs 256 --gpu-memory-utilization 0.85
fi

echo "== 3/6 prefix caching"
BENCH_DTYPE=$DTYPE $PY benchmarks/bench_features.py prefix --model "$MODEL" 2>&1 | tee "$LOGS/prefix.log"
echo "== 4/6 quantization"
BENCH_DTYPE=$DTYPE $PY benchmarks/bench_features.py quant --model "$MODEL" 2>&1 | tee "$LOGS/quant.log"
if [ "${SKIP_SPEC:-0}" != 1 ]; then
  echo "== 5/6 speculative decoding ($SPEC_TARGET drafted by $SPEC_DRAFT)"
  BENCH_DTYPE=$DTYPE $PY benchmarks/bench_features.py spec --target "$SPEC_TARGET" --draft "$SPEC_DRAFT" 2>&1 | tee "$LOGS/spec.log"
fi
if [ "${SKIP_LORA:-0}" != 1 ]; then
  echo "== 6/6 multi-LoRA serving"
  BENCH_DTYPE=$DTYPE $PY benchmarks/bench_lora.py --model "$MODEL" --num-adapters "${NUM_LORAS:-50}" \
    --num-requests "${LORA_NREQ:-$S_NREQ}" 2>&1 | tee "$LOGS/lora.log"
fi
$PY benchmarks/plot.py --tag "$TAG"
