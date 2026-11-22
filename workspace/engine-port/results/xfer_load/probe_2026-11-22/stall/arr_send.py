#!/usr/bin/env python3
"""Separate-process sender of ONE long request (REFERENCE ONLY).  usage: arr_send.py PORT L MODE(ids|text) RID HOLD BOOT(0|1) [TAG K]
MODE ids: JSON body with input_ids of length L.  MODE text: same-length text built from single-token words (tokenizer count printed).
Prints t_send_ns (perf_counter_ns) and the payload byte size, sends, holds HOLD s, closes."""
import http.client, json, sys, time, random
sys.path.insert(0, "/root/eng/results/xfer_time")
import xt_spec as XS
port, L, mode, rid, hold, boot = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]), int(sys.argv[6])
tag = sys.argv[7] if len(sys.argv) > 7 else "arr"; k = int(sys.argv[8]) if len(sys.argv) > 8 else 0
body = {"sampling_params": {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True}, "stream": True, "rid": rid}
ntok = L
if mode == "ids":
    body["input_ids"] = XS.make_prompt(L, tag, k)
else:
    import pickle, os
    cache = "/root/stall/words.pkl"
    if os.path.exists(cache):
        words, = pickle.load(open(cache, "rb"))
    else:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained("nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base", revision="dc0661c829b14e5b9246c05cfa89094a0875e052", trust_remote_code=True, local_files_only=True)
        words = []
        for i in range(2000, 60000):
            s = tk.decode([i])
            if s.startswith(" ") and s[1:].isalpha() and len(tk.encode(s, add_special_tokens=False)) == 1:
                words.append(s)
        pickle.dump((words,), open(cache, "wb"))
    rng = random.Random(f"{tag}:{L}:{k}")
    body["text"] = "".join(rng.choice(words) for _ in range(L))
if boot:
    body.update({"bootstrap_host": XS.HOST, "bootstrap_port": XS.BOOTSTRAP_PORT, "bootstrap_room": 7000000000000 + k + L})
raw = json.dumps(body)
c = http.client.HTTPConnection(XS.HOST, port, timeout=30)
t = time.perf_counter_ns()
print(t, len(raw), flush=True)
c.request("POST", "/generate", raw, {"Content-Type": "application/json"})
time.sleep(hold)
c.close()
