# usage: run_path.sh <path> <tag>   (boot + 1k x6 + 8k x6), background-safe
path=$1; tag=$2
bash /root/killall.sh
bash /root/boot_disagg.sh $path nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base $tag --revision dc0661c829b14e5b9246c05cfa89094a0875e052 --max-running-requests 64
bash /root/cl.sh $tag disagg 1024 32 6 /root/out_${tag}_1k.json > /root/client_${tag}_1k.log 2>&1
bash /root/cl.sh $tag disagg 8192 32 6 /root/out_${tag}_8k.json > /root/client_${tag}_8k.log 2>&1
echo finished > /root/run_${tag}.done
