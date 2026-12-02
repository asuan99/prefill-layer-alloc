# usage runA.sh <cell> <retract> <model> <loadargs> <ntok> <nout>
cell=$1; ret=$2; model=$3; export LOADARGS="$4"
bash /root/killall.sh >/dev/null 2>&1
bash /root/boot_cell.sh $cell disagg $model $ret
export PATH=/opt/sg312-venv/bin:$PATH HF_HOME=/data/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /root; python probe_client.py disagg $5 $6 8 /root/probe/$cell/out.json 100 > /root/probe/$cell/client.log 2>&1
echo done > /root/probe/$cell/DONE
