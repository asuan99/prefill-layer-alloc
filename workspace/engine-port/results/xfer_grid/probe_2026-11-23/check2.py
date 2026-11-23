#!/usr/bin/env python3
"""REFERENCE ONLY (Workspace probe). Check 2: decode server with b background streams + one 4k request joining.
usage: check2.py <outdir> [bs=11,12,15,16,23] [events_per_b=2] [model-tag]
Ascending b in ONE boot (bg streams are added, not restarted): 11 -> +1 -> +3 -> +1 -> +7.  bg: input 128, output 20000, ignore_eos, dual-send (prefill GPU0 once, decode GPU1).
Event: 4096-token dual-send, output 128 tokens, 6 s apart. Client wall-clock stamps (time.time()) are written so decode.log lines (SGLANG_LOG_MS) can be windowed."""
import json, os, random, sys, threading, time, urllib.request
out = sys.argv[1]; BS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "11,12,15,16,23").split(",")]
EV = int(sys.argv[3]) if len(sys.argv) > 3 else 2
os.makedirs(out, exist_ok=True)
def prompt(tag, k, n):
    r = random.Random(f"7:{tag}:{n}:{k}"); return [1] + [r.randrange(1000, 30000) for _ in range(n - 1)]
def post(port, path, body, t=300):
    q = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(q, timeout=t).read() or b"null")
def sbody(ids, n_out, room):
    return {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": n_out, "ignore_eos": True},
            "bootstrap_host": "127.0.0.1", "bootstrap_port": 8998, "bootstrap_room": room}
def dual(ids, n_out, sink=None):
    room = random.getrandbits(63); b = sbody(ids, n_out, room); box = {}
    th = threading.Thread(target=lambda: box.__setitem__("p", post(30000, "/generate", b))); th.start()
    bb = dict(b); bb["stream"] = True
    q = urllib.request.Request("http://127.0.0.1:30001/generate", data=json.dumps(bb).encode(), headers={"Content-Type": "application/json"})
    n = 0; t_first = None
    with urllib.request.urlopen(q, timeout=600) as r:
        for line in r:
            if line.startswith(b"data:") and b"[DONE]" not in line:
                n += 1; t_first = t_first or time.time()
                if sink is not None: sink["n"] = n; sink["t_first"] = t_first
    th.join(); return {"t_first": t_first, "t_end": time.time(), "n_chunks": n}
bg = []
def add_bg(k):
    st = {"n": 0}; bg.append(st)
    th = threading.Thread(target=lambda: st.__setitem__("res", dual(prompt("bg", len(bg), 128), int(os.environ.get("BG_OUT", "20000")), st)), daemon=True)
    th.start(); time.sleep(0.2)
for _ in range(3): dual(prompt("w", _, 1024), 8)      # conn warm
dual(prompt("w4k", 0, 4096), 8)                        # shape warm
log = []
t0 = time.time()
for b in BS:
    while len(bg) < b: add_bg(len(bg))
    for _ in range(300):
        if all(s["n"] >= 1 for s in bg): break
        time.sleep(0.2)
    time.sleep(5.0)                                    # settle
    for e in range(EV):
        t_s = time.time(); r = dual(prompt(f"ev{b}", e, 4096), 128); t_e = time.time()
        log.append({"b": b, "event": e, "t_send": t_s, "t_first": r["t_first"], "t_end": r["t_end"], "n_chunks": r["n_chunks"], "bg_alive": sum(1 for s in bg if "res" not in s)})
        print("b", b, "event", e, "ttft_s %.3f e2e_s %.3f" % (r["t_first"] - t_s, t_e - t_s), "bg_alive", log[-1]["bg_alive"], flush=True)
        time.sleep(6.0)
json.dump({"BS": BS, "events": log, "t_start": t0, "t_end": time.time()}, open(f"{out}/check2_events.json", "w"), indent=1)
try: print("abort", post(30001, "/abort_request", {"abort_all": True}, 60))
except Exception as ex: print("abort err", repr(ex))
