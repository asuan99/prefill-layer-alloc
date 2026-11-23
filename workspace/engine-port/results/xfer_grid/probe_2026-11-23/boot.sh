#!/bin/bash
# REFERENCE ONLY (Workspace probe, not a measurement). usage: boot.sh <unified|disagg> <tag> [nano|a31]
# Server args = xt_spec.server_argv + xl_spec.EXTRA_SERVER_FLAGS (hand-copied; CTX 66560, decode mrr 64, NVLink env), plus probe-only
# --decode-log-interval 1 and SGLANG_LOG_MS / SGLANG_LOG_FORWARD_ITERS so decode log gives one line per step with ms stamps.
mode=$1; tag=$2; model=${3:-nano}
export PATH=/opt/sg312-venv/bin:$PATH HF_HOME=/data/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 LANG=C.UTF-8 CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
W=/root/pg_$tag; mkdir -p $W/cache/triton $W/cache/xdg $W/cache/fi $W/cache/hfm
export TRITON_CACHE_DIR=$W/cache/triton XDG_CACHE_HOME=$W/cache/xdg FLASHINFER_WORKSPACE_BASE=$W/cache/fi HF_MODULES_CACHE=$W/cache/hfm
export SGLANG_LOG_MS=1 SGLANG_LOG_FORWARD_ITERS=1
if [ $model = nano ]; then M="--model-path nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base --revision dc0661c829b14e5b9246c05cfa89094a0875e052"
else M="--model-path /root/variants/a31 --load-format dummy --max-mamba-cache-size 64"; fi
C="$M --trust-remote-code --dtype bfloat16 --attention-backend flashinfer --disable-radix-cache --mem-fraction-static 0.7 --context-length 66560 --random-seed 1 --disable-piecewise-cuda-graph --host 127.0.0.1 --enable-request-time-stats-logging"
PY=/opt/sg312-venv/bin/python
if [ $mode = unified ]; then
  setsid $PY -m sglang.launch_server $C --base-gpu-id 0 --chunked-prefill-size -1 --max-running-requests 64 --port 30000 > $W/unified.log 2>&1 &
else
  export MC_INTRANODE_NVLINK=1 SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK
  C="$C --disaggregation-transfer-backend mooncake"
  setsid $PY -m sglang.launch_server $C --disaggregation-mode prefill --base-gpu-id 0 --chunked-prefill-size -1 --enable-metrics --disaggregation-bootstrap-port 8998 --port 30000 > $W/prefill.log 2>&1 &
  sleep 3
  setsid $PY -m sglang.launch_server $C --disaggregation-mode decode --base-gpu-id 1 --max-running-requests 64 --decode-log-interval 1 --port 30001 > $W/decode.log 2>&1 &
fi
for i in $(seq 1 120); do
  n=$(grep -l "fired up" $W/*.log 2>/dev/null | wc -l); want=$([ $mode = unified ] && echo 1 || echo 2)
  [ "$n" = "$want" ] && { echo READY; exit 0; }; sleep 5; done
echo BOOT_TIMEOUT; exit 1
