#!/bin/bash
export PATH=/opt/sg312-venv/bin:$PATH HF_HOME=/data/hf HF_HUB_OFFLINE=1
for p in tcp nvlink; do
  echo START $p $(date -u +%FT%TZ) >> /root/work/seq.log
  nvidia-smi --query-gpu=index,uuid,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv,noheader > /root/work/smi_pre_$p.txt
  python /root/work/probe3_driver.py $p $p /root/work/out_$p > /root/work/$p.stdout 2>&1
  echo END $p rc=$? $(date -u +%FT%TZ) >> /root/work/seq.log
done
echo ALLDONE >> /root/work/seq.log
