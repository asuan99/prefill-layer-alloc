"""Measured cached_tokens (Job 3, each boot starts with an empty cache, flush before each cell) against the counting rules; and which memory limit binds."""
import glob, gzip, json, re, sys
import ps_load as LD, reuse_count as C
res = {"measured_vs_rule": {}, "limit": {}}
rows, _ = LD.trace_rows()
by = {r["row"]: r for r in rows}
d0 = LD.boot_dir(LD.JOB3, LD.JOB3_BOOTS[0])
t = (d0 / "boot.json").read_text()
print("boot:", sorted(set(re.findall(r"(?:mamba|radix|chunked_prefill|page_size)[a-z_]*=[^,)]*", t))))
for b in LD.JOB3_BOOTS:
    for f in sorted(LD.boot_dir(LD.JOB3, b).glob("cells/*/requests.jsonl.gz")):
        R = sorted((json.loads(l) for l in gzip.open(f, "rt")), key=lambda r: r["arrival_s"])
        q = [(r["input_len"], r["output_len"], by[int(r["request_id"].split("r")[-1])]["hash_ids"]) for r in R]
        m = [(r.get("meta") or {}).get("cached_tokens") or 0 for r in R]
        tot = sum(x[0] for x in q)
        o = {k: C.reuse(q, k) for k in ("saved", "kv", "turn")} | {f"saved{n}": C.reuse(q, "saved", n, 1_702_371) for n in (174, 150, 130, 116, 90)}
        res["measured_vs_rule"][f"{b}/{f.parts[-2]}"] = v = {"n": len(q), "measured": sum(m) / tot, **{k: sum(x) / tot for k, x in o.items()}, "hits_measured": sum(x > 0 for x in m),
             "equal_150": sum(a == c for a, c in zip(m, o["saved150"])), "deep_measured": sum(a > 512 for a in m), "deep_saved": sum(a > 512 for a in o["saved"]), "deep_150": sum(a > 512 for a in o["saved150"]), "values": sorted(set(m))[:12]}
        print(b, f.parts[-2], {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})
T = C.rows()
w = [T[s:s + 3164] for s in (0, 4000, 8800)]
tot = sum(x[0] for W in w for x in W)
for lab, mode, st, kv in (("no limit", "turn", None, None), ("Mamba states 116 only", "turn", 116, None), ("KV 1.70M tokens only", "turn", None, 1_702_371), ("KV 0.85M tokens only (half in use)", "turn", None, 851_185), ("both", "turn", 116, 1_702_371),
                          ("saved rule, both", "saved", 116, 1_702_371), ("2 GPU Mamba states 232 only", "turn", 232, None), ("2 GPU KV only", "turn", None, 3_404_742)):
    res["limit"][lab] = sum(sum(C.reuse(W, mode, st, kv)) for W in w) / tot
    print(lab, round(100 * res["limit"][lab], 1))
(C.HERE / "out_2026-12-16" / "REUSE_CHECK.json").write_text(json.dumps(res, indent=1))
