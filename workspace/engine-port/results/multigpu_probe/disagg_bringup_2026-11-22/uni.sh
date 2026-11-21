bash /root/killall.sh
export PATH=/opt/sg312-venv/bin:$PATH HF_HOME=/data/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 LANG=C.UTF-8 CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64
W=/root/disagg_uni1; mkdir -p $W/cache/triton $W/cache/xdg $W/cache/fi $W/cache/hfm
export TRITON_CACHE_DIR=$W/cache/triton XDG_CACHE_HOME=$W/cache/xdg FLASHINFER_WORKSPACE_BASE=$W/cache/fi HF_MODULES_CACHE=$W/cache/hfm
setsid python -m sglang.launch_server --model-path nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base --revision dc0661c829b14e5b9246c05cfa89094a0875e052 --trust-remote-code --dtype bfloat16 --attention-backend flashinfer --disable-radix-cache --mem-fraction-static 0.7 --context-length 16384 --random-seed 1 --disable-piecewise-cuda-graph --host 127.0.0.1 --chunked-prefill-size -1 --max-running-requests 64 --port 30000 > $W/server.log 2>&1 &
for i in $(seq 1 60); do grep -q "fired up" $W/server.log && break; sleep 5; done
cd /root
python disagg_client.py unified 1024 32 3 /root/out_uni_1k.json > /root/client_uni_1k.log 2>&1
python disagg_client.py unified 8192 32 3 /root/out_uni_8k.json > /root/client_uni_8k.log 2>&1
echo finished > /root/run_uni.done
