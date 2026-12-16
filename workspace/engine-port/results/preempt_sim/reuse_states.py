"""Conversation-sampled load: which states are kept, and how the same GPU memory is split between Mamba states and KV.  [유도], 인용 불가, 사후 계산."""
import json, random
import reuse_count as C
S, KB = 143_548_416, 16_384
R = C.rows(); cid, _ = C.conversations(R)
T = [q["t_ms"] / 1000 for q in C.LD.trace_rows()[0] if q["input_length"] + q["output_length"] <= C.CTX]
rate = len(R) / (T[-1] - T[0])
src = open(C.__file__).read()
only_end = {"__file__": C.__file__, "__name__": "only_end"}
a = "        while p < L:\n            save(hs[(p - 1) // BLK], p, p - prev)\n            prev, p = p, p + CHUNK\n        save(hs[(L - 1) // BLK], L, L - prev)\n"
assert src.count(a) == 1
exec(compile(src.replace(a, "").replace("save(end, L + O, O)", "save(end, L + O, L + O - prev)"), "only_end", "exec"), only_end)
total = 116 * S + 1_702_371 * KB
out = {}
for g in (1, 2):
    sets = []
    for seed in range(8):
        rng = random.Random(seed)
        keep = {c for c in range(max(cid) + 1) if rng.random() < 0.4394 * g / rate}
        sets.append([r for r, c in zip(R, cid) if c in keep])
    tot = sum(x[0] for w in sets for x in w)
    for lab, fn in (("every chunk end + prompt end + answer end", C.reuse), ("answer end only", only_end["reuse"])):
        for n in (116, 160, 200, 240, 280):
            kv = (total - n * S) / KB
            out[f"{g} GPU | {lab} | {n} states"] = v = sum(sum(fn(w, "turn", n * g, kv * g)) for w in sets) / tot
            print(g, lab, n, "KV M tok", round(kv / 1e6, 2), round(100 * v, 1))
(C.HERE / "out_2026-12-16" / "REUSE_STATES.json").write_text(json.dumps(out, indent=1))
