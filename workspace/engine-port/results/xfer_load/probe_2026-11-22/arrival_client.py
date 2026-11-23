#!/usr/bin/env python3
"""Separate-process sender of ONE long request to the decode server ONLY (no prefill POST: the decode server waits for KV that never comes),
to isolate the decode-side arrival cost of a long-input request from the bg-stream client's GIL.  Prints t_send_ns (perf_counter_ns, same clock
as the driver) then holds the connection `hold` seconds.  REFERENCE ONLY."""
import http.client, json, sys, time
sys.path.insert(0, "/root/eng/engine-port/results/xfer_time")
import xt_spec as XS
L, tag, k, hold, rid = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
ids = XS.make_prompt(L, tag, k)
body = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True}, "stream": True, "rid": rid,
        "bootstrap_host": XS.HOST, "bootstrap_port": XS.BOOTSTRAP_PORT, "bootstrap_room": 7000000000000 + k + L}
raw = json.dumps(body)
c = http.client.HTTPConnection(XS.HOST, XS.DECODE_PORT, timeout=30)
t = time.perf_counter_ns()
print(t, flush=True)
c.request("POST", "/generate", raw, {"Content-Type": "application/json"})
time.sleep(hold)
c.close()
