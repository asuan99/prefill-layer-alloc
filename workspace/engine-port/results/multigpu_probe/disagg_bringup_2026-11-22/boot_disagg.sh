#!/bin/bash
# bring-up only. usage: boot_disagg.sh <tcp|nvlink> <model_path_or_id> <tag> [extra decode args...]
# env CTX (default 16384), LOAD (extra args for both, e.g. "--load-format dummy --max-mamba-cache-size 4")
path=$1; model=$2; tag=$3; shift 3
export PATH=/opt/sg312-venv/bin:$PATH
export HF_HOME=/data/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 LANG=C.UTF-8 CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
W=/root/disagg_$tag; mkdir -p $W/cache/triton $W/cache/xdg $W/cache/fi $W/cache/hfm
export TRITON_CACHE_DIR=$W/cache/triton XDG_CACHE_HOME=$W/cache/xdg FLASHINFER_WORKSPACE_BASE=$W/cache/fi HF_MODULES_CACHE=$W/cache/hfm
case $path in
  tcp) export MC_FORCE_TCP=1 ;;
  nvlink) export MC_INTRANODE_NVLINK=1 SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK ;;
esac
COMMON="--model-path $model --trust-remote-code --dtype bfloat16 --attention-backend flashinfer --disable-radix-cache --mem-fraction-static 0.7 --context-length ${CTX:-16384} --random-seed 1 --disable-piecewise-cuda-graph --host 127.0.0.1 --disaggregation-transfer-backend mooncake ${LOAD:-}"
PY=/opt/sg312-venv/bin/python
setsid $PY -m sglang.launch_server $COMMON --disaggregation-mode prefill --base-gpu-id 0 --chunked-prefill-size -1 --enable-metrics --disaggregation-bootstrap-port 8998 --port 30000 > $W/prefill.log 2>&1 &
sleep 3
setsid $PY -m sglang.launch_server $COMMON --disaggregation-mode decode --base-gpu-id 1 --max-running-requests 4 --port 30001 "$@" > $W/decode.log 2>&1 &
echo "started; logs in $W"
