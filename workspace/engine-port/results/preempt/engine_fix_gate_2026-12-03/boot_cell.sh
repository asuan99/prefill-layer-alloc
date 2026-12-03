#!/bin/bash
# usage: boot_cell.sh <cell> <disagg|unified> <model_path> <retract 0|1> <extra common args...>
# retract applies: disagg -> decode server only; unified -> the one server.
cell=$1; kind=$2; model=$3; retract=$4; shift 4
export PATH=/opt/sg312-venv/bin:$PATH
export HF_HOME=/data/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 LANG=C.UTF-8 CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
W=/root/probe/$cell; rm -rf $W; mkdir -p $W/cache/triton $W/cache/xdg $W/cache/fi $W/cache/hfm
export TRITON_CACHE_DIR=$W/cache/triton XDG_CACHE_HOME=$W/cache/xdg FLASHINFER_WORKSPACE_BASE=$W/cache/fi HF_MODULES_CACHE=$W/cache/hfm
PY=/opt/sg312-venv/bin/python
BASE="--model-path $model --trust-remote-code --dtype bfloat16 --attention-backend flashinfer --mem-fraction-static 0.7 --context-length 16384 --random-seed 1 --disable-piecewise-cuda-graph --host 127.0.0.1"
RET=""; [ "$retract" = 1 ] && RET="SGLANG_TEST_RETRACT=1 SGLANG_TEST_RETRACT_INTERVAL=3"
if [ $kind = disagg ]; then
  export MC_INTRANODE_NVLINK=1 SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK
  D="$BASE --disaggregation-transfer-backend mooncake $LOADARGS"
  env CUDA_VISIBLE_DEVICES= true
  setsid $PY -m sglang.launch_server $D --disable-radix-cache --disaggregation-mode prefill --base-gpu-id 0 --chunked-prefill-size -1 --enable-metrics --disaggregation-bootstrap-port 8998 --port 30000 > $W/prefill.log 2>&1 &
  sleep 3
  setsid env $RET $PY -m sglang.launch_server $D --disable-radix-cache --disaggregation-mode decode --base-gpu-id 1 --max-running-requests 64 --port 30001 "$@" > $W/decode.log 2>&1 &
  for i in $(seq 1 120); do
    n=$(grep -l "fired up" $W/prefill.log $W/decode.log 2>/dev/null | wc -l); [ "$n" = 2 ] && break
    grep -q "Traceback\|Scheduler hit an exception" $W/prefill.log $W/decode.log && break; sleep 5; done
else
  setsid env $RET $PY -m sglang.launch_server $BASE $LOADARGS --base-gpu-id 0 --chunked-prefill-size -1 --max-running-requests 64 --port 30000 "$@" > $W/server.log 2>&1 &
  for i in $(seq 1 120); do grep -q "fired up" $W/server.log && break; grep -q "Traceback" $W/server.log && break; sleep 5; done
fi
echo booted $cell
