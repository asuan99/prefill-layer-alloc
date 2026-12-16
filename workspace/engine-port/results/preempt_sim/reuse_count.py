#!/usr/bin/env python3
"""How much prompt prefix can be reused, by window length and by what may be reused (2026-12-16).  CPU 재분석·미감사·인용 불가 · [유도] unless marked measured.
Trace = Mooncake conversation (512-token block ids).  Requests are taken one after another (a request can reuse everything earlier ones left; concurrency ignored -> upper side).

  kv     attention-only rule: the longest shared block prefix
  saved  this engine on Nano (radix ON, no extra Mamba buffer): a Mamba state exists only at prefill chunk ends and at the end of a prompt / of a finished request,
         so the reuse is the longest SAVED point inside the shared prefix.  Tokens as our replay sends them (the next turn does not contain the model's own answer)
  turn   as saved, but a request that continues an earlier one (shares every full block of its prompt and is at least prompt + answer long) reuses prompt + answer: what a real
         chat server would see, where the next turn repeats the previous prompt and answer exactly
Capacity: unlimited, or LRU over Mamba states (slots) and KV tokens.
"""
import json
import sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ps_load as LD  # noqa: E402

CHUNK, BLK, CTX = 8192, 512, 131072
N = {"10 min": 264, "30 min": 791, "1 h": 1582, "2 h": 3164, "whole trace (7.6 h)": 12031}     # requests at 0.4394 req/s


def reuse(reqs, mode, states=None, kv=None):
    """reqs: (input_len, output_len, hash_ids).  Returns per-request reused tokens.  A saved state is a token position p of a block path; another request can use it iff its own path has the same
    block ids up to the block that holds token p (block contents are a function of the id) and p <= its length - 1.  States: every chunk end, the prompt end, the end of the finished request."""
    pts, used_kv, out, blocks, at = OrderedDict(), 0, [], set(), {}

    def drop(k):
        nonlocal used_kv
        used_kv -= pts.pop(k)
        at[k[0]].discard(k[1])

    def save(h, p, cost):
        nonlocal used_kv
        k = (h, p)
        if k not in pts:
            pts[k] = cost
            used_kv += cost
            at.setdefault(h, set()).add(p)
        pts.move_to_end(k)
    for L, O, h in reqs:
        acc, hs = 0, []
        for x in h:
            acc = hash((acc, x))
            hs.append(acc)
        best, hit = 0, []
        if mode == "kv":
            for i, a in enumerate(hs):
                if a not in blocks:
                    break
                best = min((i + 1) * BLK, L - 1)
            blocks.update(hs)
            out.append(best)
            continue
        for a in hs:                                              # every saved point on this path: the deepest is used, all are refreshed
            hit += [(a, p) for p in at.get(a, ()) if p <= L - 1]
        if mode == "turn":                                        # the finished request's end, reachable by a request that continues it
            for i in range(len(hs)):
                hit += [(("e", hs[i]), p) for p in at.get(("e", hs[i]), ()) if p <= L - 1]
        hit.sort(key=lambda k: k[1])
        best = hit[-1][1] if hit else 0
        for k in hit:
            pts.move_to_end(k)
        out.append(best)
        prev, p = best, best + CHUNK
        while p < L:
            save(hs[(p - 1) // BLK], p, p - prev)
            prev, p = p, p + CHUNK
        save(hs[(L - 1) // BLK], L, L - prev)
        end = ("e", hs[L // BLK - 1]) if L >= 2 * BLK else ("e", ("solo", len(out), hs[0]))      # block 0 is common to most requests: sharing it alone is not a continuation
        save(end, L + O, O)
        while pts and ((states and len(pts) > states) or (kv and used_kv > kv)):
            drop(next(iter(pts)))
    return out


def rows():
    r, _ = LD.trace_rows()
    return [(q["input_length"], q["output_length"], q["hash_ids"]) for q in r if q["input_length"] + q["output_length"] <= CTX]


def conversations(R):
    """Conversation id per request: a request joins the latest earlier request whose full blocks (at least 2) are all a prefix of its own and whose prompt + answer fits inside its prompt."""
    end, cid, gap, n = {}, [], [], 0
    for i, (L, O, h) in enumerate(R):
        acc, hs, par = 0, [], None
        for x in h:
            acc = hash((acc, x))
            hs.append(acc)
        for a in reversed(hs[1:]):
            e = end.get(a)
            if e and e[1] <= L - 1:
                par = e[0]
                break
        if par is None:
            cid.append(n)
            n += 1
        else:
            cid.append(cid[par])
            gap.append((i, par))
        if L >= 2 * BLK:
            end[hs[L // BLK - 1]] = (i, L + O)
    return cid, gap


def by_conversation():
    """Same request rate, two ways to get it from the cluster trace: stretch time (what the replay does) or keep a random share of whole conversations at the original pace."""
    import random
    R = rows()
    T = [q["t_ms"] / 1000 for q in LD.trace_rows()[0] if q["input_length"] + q["output_length"] <= CTX]
    cid, gap = conversations(R)
    g = sorted(T[i] - T[j] for i, j in gap)
    res = {"n_requests": len(R), "n_conversations": max(cid) + 1, "share_of_requests_that_continue": len(gap) / len(R), "gap_s_p50": g[len(g) // 2], "gap_s_p90": g[int(.9 * len(g))]}
    rate = len(R) / (T[-1] - T[0])
    for gpus in (1, 2):
        frac_keep = 0.4394 * gpus / rate
        M, K = 116 * gpus, 1_702_371 * gpus
        n = int(len(R) * frac_keep)
        rowsets = {"stretch": [R[int(k * (len(R) - n) / 7):][:n] for k in range(8)], "conversations": []}
        for seed in range(8):
            rng = random.Random(seed)
            keep = {c for c in range(max(cid) + 1) if rng.random() < frac_keep}
            rowsets["conversations"].append([r for r, c in zip(R, cid) if c in keep])
        for lab, sets in rowsets.items():
            tot = sum(x[0] for w in sets for x in w)
            o = {"requests": sum(map(len, sets)) / 8}
            for name, st, kv in (("no limit", None, None), ("memory", M, K), ("KV limit only", None, K), ("Mamba limit only", M, None)):
                o[name] = sum(sum(reuse(w, "turn", st, kv)) for w in sets) / tot
            res[f"{gpus} GPU, {lab}"] = o
    return res


def table():
    R = rows()
    res = {}
    for name, n in N.items():
        starts = [int(k * (len(R) - n) / 7) for k in range(8)] if n < len(R) else [0]
        o = {}
        for lab, mode, st, kv in (("kv", "kv", None, None), ("saved", "saved", None, None), ("turn", "turn", None, None), ("turn, 1 GPU memory", "turn", 116, 1_702_371), ("turn, 2 GPU memory", "turn", 232, 3_404_742)):
            a = b = 0
            for s in starts:
                w = R[s:s + n]
                a += sum(reuse(w, mode, st, kv))
                b += sum(x[0] for x in w)
            o[lab] = a / b
        res[name] = o
        print(name, {k: round(100 * v, 1) for k, v in o.items()}, flush=True)
    return res


if __name__ == "__main__":
    (HERE / "out_2026-12-16").mkdir(exist_ok=True)
    (HERE / "out_2026-12-16" / "REUSE_COUNT.json").write_text(json.dumps({"by_window": table(), "by_conversation": by_conversation()}, indent=1))
