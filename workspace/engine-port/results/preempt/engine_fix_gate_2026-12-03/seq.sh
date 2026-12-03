#!/bin/bash
NANO=nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base
REV="--revision dc0661c829b14e5b9246c05cfa89094a0875e052"
A31=$(ls -d /data/runs/pdmux-xfer-load-8469aca-*/xload_cache/variants/a31)
mkdir -p /root/probe
log=/root/probe/seq.log
run(){ echo "$(date -u +%FT%TZ) START $*" >> $log; bash "$@" >> $log 2>&1; echo "$(date -u +%FT%TZ) END $1 $2" >> $log; }
run /root/runA2.sh A0 0 $NANO "$REV" 1024 64
run /root/runA2.sh A1 1 $NANO "$REV" 1024 64
run /root/runA2.sh A1n 1 $NANO "$REV" 1024 64 --disable-overlap-schedule
run /root/runA2.sh A2 1 $A31 "--load-format dummy --max-mamba-cache-size 64" 1024 64
run /root/runA2.sh A0p 0 $NANO "$REV" 1024 64
run /root/runB.sh B0 0
run /root/runB.sh B1 1
bash /root/killall.sh >/dev/null 2>&1
echo ALLDONE >> $log
