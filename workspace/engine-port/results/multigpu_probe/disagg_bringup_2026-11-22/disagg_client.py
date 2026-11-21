# bring-up only (not a measurement). usage: disagg_client.py <disagg|unified|router> <n_tokens> <n_out> <n_req> <outfile>
import sys, json, random, time, re, urllib.request, concurrent.futures as cf
mode, ntok, nout, nreq, outf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base", revision="dc0661c829b14e5b9246c05cfa89094a0875e052", trust_remote_code=True)
rng = random.Random(7)
vocab = [i for i in range(1000, 30000)]
ids = [tok.bos_token_id or 1] + [rng.choice(vocab) for _ in range(ntok - 1)]   # fixed pseudo-random prompt (seeded), exact length
def post(url, body, to=600):
    r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=to).read())
def metric(name):
    t = urllib.request.urlopen("http://127.0.0.1:30000/metrics").read().decode()
    s = c = 0.0
    for l in t.splitlines():
        if l.startswith(f"sglang:{name}_sum"): s += float(l.split()[-1])
        if l.startswith(f"sglang:{name}_count"): c += float(l.split()[-1])
    return s, c
sp = {"temperature": 0, "max_new_tokens": nout, "ignore_eos": True}
res = []
for k in range(nreq):
    t0 = time.time(); m0 = metric("kv_transfer_latency_ms") if mode == "disagg" else (0, 0)
    if mode == "disagg":
        room = random.getrandbits(63)
        body = {"input_ids": ids, "sampling_params": sp, "bootstrap_host": "127.0.0.1", "bootstrap_port": 8998, "bootstrap_room": room}
        with cf.ThreadPoolExecutor(2) as ex:
            fp = ex.submit(post, "http://127.0.0.1:30000/generate", body)
            fd = ex.submit(post, "http://127.0.0.1:30001/generate", body)
            rp, rd = fp.result(), fd.result()
        out = rd["output_ids"] if isinstance(rd, dict) else rd[0]["output_ids"]
    else:
        url = "http://127.0.0.1:30000/generate" if mode == "unified" else "http://127.0.0.1:8000/generate"
        rd = post(url, {"input_ids": ids, "sampling_params": sp}); out = rd["output_ids"]
    m1 = metric("kv_transfer_latency_ms") if mode == "disagg" else (0, 0)
    d = {"req": k, "e2e_s": time.time() - t0, "out_ids": out, "kvxfer_sum_delta_ms": m1[0] - m0[0], "kvxfer_count_delta": m1[1] - m0[1]}
    res.append(d); print(k, "e2e_s %.3f" % d["e2e_s"], "xfer_ms", d["kvxfer_sum_delta_ms"], "cnt", d["kvxfer_count_delta"], "out[:8]", out[:8], flush=True)
json.dump({"mode": mode, "ntok": ntok, "nout": nout, "prompt_ids_head": ids[:5], "results": res}, open(outf, "w"))
