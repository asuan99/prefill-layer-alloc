# usage runB.sh <cell> <retract> <extra server args...>
cell=$1; ret=$2; shift 2
export LOADARGS="--revision dc0661c829b14e5b9246c05cfa89094a0875e052"
bash /root/killall.sh >/dev/null 2>&1
bash /root/boot_cell.sh $cell unified nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base $ret "$@"
export PATH=/opt/sg312-venv/bin:$PATH HF_HOME=/data/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /root
for p in 1 2; do for L in 1024 8192; do
  python probe_client.py unified $L 128 8 /root/probe/$cell/out_p${p}_${L}.json 100 > /root/probe/$cell/client_p${p}_${L}.log 2>&1
done; done
echo done > /root/probe/$cell/DONE
