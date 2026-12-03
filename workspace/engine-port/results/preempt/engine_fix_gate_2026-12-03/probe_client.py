# retract probe client (qualitative, not a measurement). usage: probe_client.py <disagg|unified> <ntok> <nout> <nreq> <outfile> [seed_base]
import sys, json, random, time, urllib.request, concurrent.futures as cf
mode, ntok, nout, nreq, outf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
seed_base = int(sys.argv[6]) if len(sys.argv) > 6 else 100
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base", revision="dc0661c829b14e5b9246c05cfa89094a0875e052", trust_remote_code=True)
def prompt(i):
    rng = random.Random(seed_base + i)
    return [tok.bos_token_id or 1] + [rng.choice(range(1000, 30000)) for _ in range(ntok - 1)]
sp = {"temperature": 0, "max_new_tokens": nout, "ignore_eos": True}
def post(url, body, to=900):
    r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=to).read())
def one(i):
    ids = prompt(i); t0 = time.time()
    try:
        if mode == "disagg":
            body = {"input_ids": ids, "sampling_params": sp, "bootstrap_host": "127.0.0.1", "bootstrap_port": 8998, "bootstrap_room": random.getrandbits(63)}
            with cf.ThreadPoolExecutor(2) as ex:
                fp = ex.submit(post, "http://127.0.0.1:30000/generate", body)
                fd = ex.submit(post, "http://127.0.0.1:30001/generate", body)
                try: rp = fp.result()
                except Exception as e: rp = {"error": repr(e)}
                try: rd = fd.result()
                except Exception as e: rd = {"error": repr(e)}
        else:
            rd = post("http://127.0.0.1:30000/generate", {"input_ids": ids, "sampling_params": sp}); rp = None
    except Exception as e:
        return {"i": i, "status": "EXC", "error": repr(e), "e2e_s": time.time()-t0}
    if isinstance(rd, list): rd = rd[0]
    if "error" in rd: return {"i": i, "status": "ERR", "error": rd["error"], "e2e_s": time.time()-t0}
    mi = rd.get("meta_info", {})
    return {"i": i, "status": "OK", "out_ids": rd.get("output_ids"), "total_retractions": mi.get("total_retractions"),
            "finish": mi.get("finish_reason"), "e2e_s": time.time()-t0, "prefill_resp_err": (rp or {}).get("error") if isinstance(rp, dict) else None}
with cf.ThreadPoolExecutor(nreq) as ex:
    res = list(ex.map(one, range(nreq)))
for r in res:
    print(r["i"], r["status"], "retr", r.get("total_retractions"), "n_out", len(r.get("out_ids") or []), "e2e %.2f" % r["e2e_s"], r.get("error", ""), flush=True)
json.dump({"mode": mode, "ntok": ntok, "nout": nout, "seed_base": seed_base, "results": res}, open(outf, "w"))
