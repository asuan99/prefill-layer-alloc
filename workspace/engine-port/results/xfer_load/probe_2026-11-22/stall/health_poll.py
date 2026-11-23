#!/usr/bin/env python3
"""GET PATH (default /model_info; /health took ~1.0 s per call in the first run (cause not checked), so it cannot resolve a 50 ms stall) every ~5 ms on a keep-alive connection; one JSON line per request: [t_start_ns, t_end_ns, status].  REFERENCE ONLY.
usage: health_poll.py PORT OUTFILE [PATH]   (stops on SIGTERM)"""
import http.client, json, sys, time, signal
port, out = int(sys.argv[1]), sys.argv[2]
PATH = sys.argv[3] if len(sys.argv) > 3 else "/model_info"
stop = []
signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
f = open(out, "w", buffering=1)
c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
while not stop:
    t0 = time.perf_counter_ns()
    try:
        c.request("GET", PATH); r = c.getresponse(); r.read(); st = r.status
    except Exception as e:  # noqa: BLE001
        st = repr(e)[:40]; c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    f.write(json.dumps([t0, time.perf_counter_ns(), st]) + "\n")
    time.sleep(0.005)
