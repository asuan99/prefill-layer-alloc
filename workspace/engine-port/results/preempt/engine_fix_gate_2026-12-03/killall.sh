pkill -f sglang.launch_server; pkill -f "sglang::" ; sleep 5; pkill -9 -f sglang; sleep 3; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
