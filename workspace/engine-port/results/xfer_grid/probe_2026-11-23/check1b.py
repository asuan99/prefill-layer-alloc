#!/usr/bin/env python3
"""REFERENCE ONLY. Check 1 diagnostic variants on the disagg pair (each variant on a fresh boot if the previous one killed prefill).
usage: check1b.py <variant: B|A> <outdir>   B: both bodies return_logprob true, top_logprobs_num 0.  A: prefill body without logprob, decode body with logprob + top 2."""
import json, random, sys, threading, os, urllib.request
var, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
def prompt(k, n=4096):
    r = random.Random(f"7:chk1:{n}:{k}"); return [1] + [r.randrange(1000, 30000) for _ in range(n - 1)]
def post(port, body, t=90):
    q = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(q, timeout=t).read())
def stream(port, body, t=90):
    b = dict(body); b["stream"] = True
    q = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    ch = []
    with urllib.request.urlopen(q, timeout=t) as r:
        for line in r:
            line = line.decode().strip()
            if line.startswith("data:") and line[5:].strip() != "[DONE]": ch.append(json.loads(line[5:].strip()))
    return ch
def mk(lp, top, room):
    b = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": 16, "ignore_eos": True},
         "bootstrap_host": "127.0.0.1", "bootstrap_port": 8998, "bootstrap_room": room}
    if lp: b.update({"return_logprob": True, "top_logprobs_num": top})
    return b
def dual(ids_, pf_lp, pf_top, dc_lp, dc_top):
    global ids; ids = ids_; room = random.getrandbits(63); box = {}
    def pf():
        try: box["p"] = post(30000, mk(pf_lp, pf_top, room))
        except Exception as e: box["p_err"] = repr(e)
    th = threading.Thread(target=pf); th.start()
    try: d = stream(30001, mk(dc_lp, dc_top, room)); derr = None
    except Exception as e: d, derr = None, repr(e)
    th.join(100); return box, d, derr
ids = None
_, plain, _ = dual(prompt(0), False, 0, False, 0); plain_ids = plain[-1]["output_ids"]
cfg = {"B": (True, 0, True, 0), "A": (False, 0, True, 2), "C": (True, 0, True, 2)}[var]
box, d, derr = dual(prompt(0), *cfg)
rep = {"variant": var, "cfg(pf_lp,pf_top,dc_lp,dc_top)": cfg, "prefill_err": box.get("p_err"), "decode_err": derr}
pf = box.get("p")
if pf: m = pf["meta_info"]; rep["prefill_resp"] = {"output_ids": pf.get("output_ids"), "otl": m.get("output_token_logprobs"), "otop": m.get("output_top_logprobs")}
if d:
    m = d[-1]["meta_info"]; rep["decode_last"] = {"nchunks": len(d), "output_ids_len": len(d[-1]["output_ids"]), "ids_eq_plain": d[-1]["output_ids"] == plain_ids,
        "otl_len": len(m.get("output_token_logprobs") or []), "top_len": len(m.get("output_top_logprobs") or []),
        "otl_head": (m.get("output_token_logprobs") or [])[:2], "top_head": (m.get("output_top_logprobs") or [])[:2],
        "n_none_otl": sum(1 for e in (m.get("output_token_logprobs") or []) if e is None or e[0] is None)}
json.dump(rep, open(f"{out}/check1b_{var}.json", "w"), indent=1); print(json.dumps(rep)[:2500])
