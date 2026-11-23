#!/usr/bin/env python3
"""Probe 3 token / recording checks (REFERENCE ONLY, NOT A MEASUREMENT).  usage: probe3_tokens.py OUT.json BOOTDIR_A PATH_A BOOTDIR_B PATH_B [BOOTDIR_C PATH_C ...]
Uses xl_analyze.load_boot + token_cross_check (v7 rule: first 16 tokens block; whole 128 tokens descriptive).  Adds: (a) out_ids / out_sha16 recording audit per record kind,
(b) per-key first-differing index list with the room, (c) the S n=1 reference cell is reported apart (it is not in sec 16)."""
import json, os, sys, collections
from pathlib import Path
HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "xfer_time"))
import xl_analyze as A   # noqa: E402
import xl_spec as L      # noqa: E402

out = sys.argv[1]; args = sys.argv[2:]
boots = {}
for i in range(0, len(args), 2):
    d = Path(args[i]); pth = args[i + 1]
    boots[d.parent.name] = A.load_boot(d, {"model": "nano", "path": pth, "boot_id": d.parent.name})
tc = A.token_cross_check(boots)
rep = A.token_mismatch_report(tc)
res = {"boots": {k: v["meta"]["path"] for k, v in boots.items()}, "token_report": rep}
# recording audit
aud = {}
for bid, b in boots.items():
    a = collections.Counter()
    for ev in b["events"]:
        if ev.get("kind") == "R_event":
            a["R_events"] += 1
            a["R_with_out_ids_len128"] += (len(ev.get("out_ids") or []) == L.OUT_LONG)
            a["R_with_out_sha16"] += bool(ev.get("out_sha16"))
            a["R_error"] += bool(ev.get("error"))
            if ev.get("out_ids") and ev.get("out_sha16"):
                a["R_sha16_matches_ids"] += (L.XS.ids_sha(ev["out_ids"][:L.PREFIX_N]) == ev["out_sha16"])
        elif ev.get("kind") == "S_rep" and ev.get("phase") == "meas":
            for r in ev["requests"]:
                a["S_reqs"] += 1
                a["S_with_out_ids_len16"] += (len(r.get("out_ids") or []) == L.OUT_S)
                a["S_with_out_sha16"] += bool(r.get("out_sha16"))
                a["S_error"] += bool(r.get("error"))
    aud[bid] = dict(a)
res["recording_audit"] = aud
# per-key listing of mismatches (any position), with ids around the first difference
seen = {}
for bid, b in boots.items():
    for ev in b["events"]:
        if ev.get("kind") == "R_event" and not ev.get("error") and ev.get("out_ids") is not None:
            seen.setdefault(("R", ev["b"], ev["L"], ev["k"]), {})[bid] = (ev["room"], ev["out_ids"])
        elif ev.get("kind") == "S_rep" and ev.get("phase") == "meas":
            for r in ev["requests"]:
                if not r.get("error") and r.get("out_ids") is not None:
                    seen.setdefault(("S", ev["L"], ev["n"], ev["rep"], r["i"]), {})[bid] = (r["room"], r["out_ids"])
diffs = []; n_keys = collections.Counter(); n_diff = collections.Counter(); pos = collections.defaultdict(list)
for key, per in sorted(seen.items()):
    if len(per) < 2: continue
    (b1, (r1, i1)), (b2, (r2, i2)) = sorted(per.items())[:2]
    cell = f"R|b{key[1]}|L{key[2]}" if key[0] == "R" else f"S|L{key[1]}|n{key[2]}"
    n_keys[cell] += 1
    d = A.first_diff_index(i1, i2)
    if d is not None:
        n_diff[cell] += 1; pos[cell].append(d)
        diffs.append({"key": list(key), "cell": cell, "first_diff_index": d, "rooms": {b1: r1, b2: r2}, "ids_around": {b1: i1[max(0, d - 2):d + 3], b2: i2[max(0, d - 2):d + 3]}, "len": [len(i1), len(i2)]})
res["by_cell"] = {c: {"keys": n_keys[c], "full128_or_16_mismatch": n_diff[c], "first_diff_positions": sorted(pos[c])} for c in sorted(n_keys)}
res["mismatch_detail"] = diffs
Path(out).write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({"by_cell": res["by_cell"], "prefix16": {k: v for k, v in rep["full_output_by_boot_pair_and_cell"].items()}, "audit": aud}, indent=1, default=str))
