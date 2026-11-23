pkill -f sglang.launch_server; sleep 5; pkill -9 -f sglang; sleep 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader
