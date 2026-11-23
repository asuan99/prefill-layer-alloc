#!/bin/bash
export PATH=/opt/sg312-venv/bin:$PATH HF_HOME=/data/hf HF_HUB_OFFLINE=1
echo START nvlink2 $(date -u +%FT%TZ) >> /root/work/seq.log
nvidia-smi --query-gpu=index,uuid,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv,noheader > /root/work/smi_pre_nvlink2.txt
python /root/work/probe3_driver.py nvlink nvlink2 /root/work/out_nvlink2 > /root/work/nvlink2.stdout 2>&1
echo END nvlink2 rc=$? $(date -u +%FT%TZ) >> /root/work/seq.log
echo ALLDONE2 >> /root/work/seq.log
