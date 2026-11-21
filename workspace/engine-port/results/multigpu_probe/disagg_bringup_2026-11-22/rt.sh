bash /root/killall.sh
bash /root/boot_disagg.sh nvlink nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base rt1 --revision dc0661c829b14e5b9246c05cfa89094a0875e052 --max-running-requests 64
export PATH=/opt/sg312-venv/bin:$PATH
for i in $(seq 1 60); do [ $(grep -l "fired up" /root/disagg_rt1/*.log 2>/dev/null | wc -l) = 2 ] && break; sleep 5; done
setsid python -m sglang_router.launch_router --pd-disaggregation --prefill http://127.0.0.1:30000 8998 --decode http://127.0.0.1:30001 --host 127.0.0.1 --port 8000 > /root/router_rt1.log 2>&1 &
sleep 8
bash /root/cl.sh rt1 router 1024 32 3 /root/out_rt1_1k.json > /root/client_rt1_1k.log 2>&1
echo finished > /root/run_rt1.done
