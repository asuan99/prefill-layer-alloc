path=$1; tag=$2
bash /root/killall.sh
LOAD="--load-format dummy --max-mamba-cache-size 64" bash /root/boot_disagg.sh $path /root/variants/a31 $tag --max-running-requests 64
bash /root/cl.sh $tag disagg 8192 32 6 /root/out_${tag}_8k.json > /root/client_${tag}_8k.log 2>&1
echo finished > /root/run_${tag}.done
