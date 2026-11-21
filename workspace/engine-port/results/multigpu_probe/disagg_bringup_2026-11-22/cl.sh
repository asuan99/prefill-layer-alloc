export PATH=/opt/sg312-venv/bin:$PATH HF_HOME=/data/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; cd /root
tag=$1; shift
for i in $(seq 1 60); do grep -q "fired up" /root/disagg_$tag/prefill.log /root/disagg_$tag/decode.log 2>/dev/null && [ $(grep -l "fired up" /root/disagg_$tag/*.log | wc -l) = 2 ] && break; sleep 5; done
python disagg_client.py "$@" 2>&1 | grep --line-buffered -v -i -E "warn|pynvml"
