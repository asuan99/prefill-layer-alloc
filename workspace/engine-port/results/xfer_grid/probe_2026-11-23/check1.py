#!/usr/bin/env python3
"""REFERENCE ONLY. Check 1: return_logprob via unified / disagg. usage: check1.py <unified|disagg> <outdir>
Disagg = harness way (xl_runner.dual_send): prefill POST non-stream + decode POST stream, same body incl. bootstrap room. 4k seeded random ids."""
import json, os, random, sys, threading, time, urllib.request
mode, out = sys.argv[1], sys.argv[2]
import os; os.makedirs(out, exist_ok=True)
def prompt(k, n=4096):
    r = random.Random(f"7:chk1:{n}:{k}"); return [1] + [r.randrange(1000, 30000) for _ in range(n - 1)]
def sp(): return {"temperature": 0, "max_new_tokens": 16, "ignore_eos": True}
def post(port, body, t=90):
    q = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(q, timeout=t).read())
def stream(port, body, t=90):
    b = dict(body); b["stream"] = True
    q = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    chunks = []
    with urllib.request.urlopen(q, timeout=t) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            chunks.append(json.loads(d))
    return chunks
def body(ids, lp, room=None):
    b = {"input_ids": ids, "sampling_params": sp()}
    if lp: b.update({"return_logprob": True, "top_logprobs_num": 2})
    if room is not None: b.update({"bootstrap_host": "127.0.0.1", "bootstrap_port": 8998, "bootstrap_room": room})
    return b
def send(ids, lp, how="stream", T=90):
    """returns dict(prefill=resp|None, decode=resp|chunks)"""
    if mode == "unified":
        return {"decode": post(30000, body(ids, lp)) if how == "nonstream" else stream(30000, body(ids, lp))}
    room = random.getrandbits(63); b = body(ids, lp, room); box = {}
    def _pf():
        bp = dict(b)
        if lp and os.environ.get("PF_TOP") is not None: bp["top_logprobs_num"] = int(os.environ["PF_TOP"])
        try: box["p"] = post(30000, bp)
        except Exception as e: box["p_err"] = repr(e)
    th = threading.Thread(target=_pf); th.start()
    d = post(30001, b) if how == "nonstream" else stream(30001, b)
    th.join(100); return {"prefill": box.get("p"), "prefill_err": box.get("p_err"), "decode": d}
def ids_of(r):
    d = r["decode"]
    if isinstance(d, list): d = d[-1]
    if isinstance(d, list): d = d[0]
    return d.get("output_ids")
def lp_summary(r):
    """what is in meta_info of the final decode response and of the prefill response"""
    def one(x):
        if x is None: return None
        if isinstance(x, list): x = x[0] if x and isinstance(x[0], dict) and "meta_info" in x[0] else x[-1]
        m = x.get("meta_info", {}); s = {"meta_keys": sorted(m.keys()), "output_ids_len": len(x.get("output_ids", []) or [])}
        for k in ("output_token_logprobs", "output_top_logprobs", "input_token_logprobs", "input_top_logprobs"):
            v = m.get(k); s[k] = None if v is None else {"len": len(v), "head": v[:3] if k.startswith("output") else "(%d entries)" % len(v),
                                                         "n_none": sum(1 for e in v if e is None)}
        s["completion_tokens"] = m.get("completion_tokens"); return s
    d = r["decode"]
    return {"prefill": one(r.get("prefill")), "decode_final": one(d)}
res = {"mode": mode}
def save(): json.dump(res, open(f"{out}/check1_{mode}{os.environ.get('PF_TOP', '') and '_pftop' + os.environ['PF_TOP']}.json", "w"))
def step(name, fn):
    try:
        res[name] = fn(); print("STEP OK", name, flush=True)
    except Exception as e:
        res[name] = {"error": repr(e)}; print("STEP FAIL", name, repr(e)[:300], flush=True); save(); raise SystemExit(1)
    save()
P = [prompt(0), prompt(1)]
for k in range(2): send(prompt(100 + k, 1024), False)
step("plain", lambda: [{"i": i, "ids": ids_of(send(p, False))} for i, p in enumerate(P)])
step("lp_single", lambda: [dict(i=i, **(lambda r: {"ids": ids_of(r), "summary": lp_summary(r), "raw": r})(send(p, True))) for i, p in enumerate(P)])
step("lp_single_nonstream", lambda: (lambda r: {"ids": ids_of(r), "summary": lp_summary(r), "raw": r})(send(P[0], True, "nonstream")))
Q = [prompt(10 + k) for k in range(4)]
def conc():
    box = [None] * 4
    def w(k): box[k] = send(Q[k], True)
    ths = [threading.Thread(target=w, args=(k,)) for k in range(4)]
    [t.start() for t in ths]; [t.join() for t in ths]
    return [{"i": k, "ids": ids_of(box[k]), "summary": lp_summary(box[k]), "raw": box[k]} for k in range(4)]
step("lp_conc4", conc)
step("plain_for_conc4", lambda: [{"i": k, "ids": ids_of(send(Q[k], False))} for k in range(4)])
print("done")
