# usage: xf.sh tag size envassignments...
tag=$1; size=$2; shift 2
P=/opt/sg312-venv/bin/python
rm -rf /root/xfer_$tag
env "$@" $P /root/mooncake_xfer_test.py recv $size $tag > /root/xfer_$tag.recv.log 2>&1 &
sleep 8
env "$@" timeout 150 $P /root/mooncake_xfer_test.py send $size $tag > /root/xfer_$tag.send.log 2>&1; echo send_rc=$?
wait
echo "== recv"; grep -v Warning /root/xfer_$tag.recv.log | tail -15; echo "== send"; grep -v Warning /root/xfer_$tag.send.log | tail -15
