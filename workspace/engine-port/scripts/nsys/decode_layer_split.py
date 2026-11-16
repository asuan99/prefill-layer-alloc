#!/usr/bin/env python3
"""decode_layer_split.py — per-decode-step GPU time by layer type from an nsys sqlite export
(CUDA graph replay, `--cuda-graph-trace=node`). CPU only, stdlib only.

What it does
------------
1. Reads kernel (and, if present, memset/memcpy) records that carry a ``graphNodeId`` — i.e. the
   kernels that ran INSIDE a CUDA graph replay. Graph-level traces (default
   ``--cuda-graph-trace=graph``) have no such rows; the tool stops with an explicit error.
2. Groups them into replays: one replay = one (exec graph, correlationId) pair. The correlationId
   of every node kernel is the correlationId of the ``cudaGraphLaunch`` that replayed it (checked
   on a real nsys 2025.3 export: Stage 0‴ A0 Q2b, 100/100 joined). One decode replay = one decode
   step's forward. Work outside the graph (sampling, scheduler copies) is NOT in these numbers.
3. Labels every graph node once (labels are per node, so they are identical for every replay of
   that exec graph) with a layer index and a layer type, using the methods below, and sums
   kernel durations per replay per type. ``other`` = graph work outside decoder layers
   (embedding, final norm, logits); ``unclassified`` = nodes no method could place. Both are
   always reported; nothing is dropped, and per replay
   ``sum(types) + other + unclassified == total kernel time`` (closure, asserted).

Layer index and type: methods
-----------------------------
Kernel names alone cannot separate layer types: the projection GEMMs, the decoder-layer RMSNorm
and elementwise kernels have the same names in attention, Mamba2 and MLP layers. Only a few
kernels are unique to one type (``ANCHOR`` column of ``RULES``). Two position-based methods place
the rest:

* ``nvtx`` (primary). Boot SGLang with ``--enable-layerwise-nvtx-marker`` (upstream server flag,
  no engine patch) and let nsys trace NVTX through graph CAPTURE. Each exec node is followed back
  to the node created at capture time (``CUDA_GRAPH_NODE_EVENTS.originalGraphNodeId`` chain); the
  creation timestamp and thread are matched to the innermost enclosing NVTX range on that thread,
  whose ``Module`` text (``model.model.layers.<i>.<sub>``) gives the layer index; the type is
  ``pattern[i]`` (``hybrid_override_pattern``).
  ★Coverage limit (code fact, SGLang v0.5.10 nemotron_h.py): the model calls ``layer.forward``,
  ``mixer.forward`` and ``attn.forward`` directly, so forward hooks do NOT fire for decoder layers,
  mixers or RadixAttention. Ranges exist only for submodules called through ``__call__``: the
  layer norm, ``in_proj``/``out_proj``/Mamba gated norm, ``qkv_proj``/``o_proj``,
  ``up_proj``/``act_fn``/``down_proj``, ``embed_tokens``, ``norm_f``, ``logits_processor``. Nodes
  without a layer range (attention core, KV write, conv1d update, state update, glue
  elementwise) are placed by ``between`` fill: if the nearest layer-labelled nodes before and
  after it in capture order carry the same layer index, it takes that index. Otherwise, if it is
  an anchor kernel and exactly one neighbour has the anchor's type, it takes that neighbour's
  layer (``anchor_neighbor``). Otherwise it is ``unclassified``.
* ``order`` (fallback, and cross-check when NVTX exists). Capture order of the graph nodes is cut
  at decoder-layer norm kernels (``RULES`` family ``layer_norm``; expected count =
  ``len(pattern) + 1``, the last one being ``norm_f``). Segment k -> layer k. Before the first
  boundary -> ``other`` (embedding); after the last -> ``other`` (final norm, logits). If the
  boundary count is not ``len(pattern) + 1`` the method refuses (all nodes ``unclassified``)
  instead of guessing.

Anchors are a check, never a source of time: a node whose anchor type disagrees with its
position-derived type is counted in ``conflicts`` (pass criterion), its time stays where the
position put it, and the run is flagged.

Limits (read before using numbers)
----------------------------------
* Node-level tracing perturbs graph replay (per-node CUPTI records). Kernel DURATIONS are the
  measured quantity; replay span and inter-kernel gaps under node tracing are not untraced step
  times. The tool reports both sum-of-durations and span, and the overlap between kernels.
* The ``between`` rule assumes that a layer's unlabelled kernels are captured between that
  layer's labelled kernels (true for the code paths read: norm -> in_proj -> conv/SSU/glue ->
  gated norm -> out_proj; norm -> qkv_proj -> KV write/attention -> o_proj). A kernel issued
  between the last labelled node of layer i and the norm of layer i+1 would be ``unclassified``,
  not guessed.
* Rule regexes are written from code reading and opchar kernel names; the kernel names of the
  Nano decode graph have NOT been observed in an nsys trace yet (no GPU run). ``--rules`` takes
  a JSON override; the first check run is what fixes them.

Usage
-----
  decode_layer_split.py TRACE.sqlite (--pattern STR | --config config.json)
        [--method auto|nvtx|order] [--graph-id N ...] [--window-nvtx REGEX]
        [--min-nodes N] [--rules rules.json] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

TOOL_VERSION = 1

# pattern char -> layer type (NemotronH hybrid_override_pattern alphabet)
PATTERN_TYPES = {"M": "mamba2", "*": "attention", "-": "mlp", "E": "moe"}
LAYER_TYPES = ("attention", "mamba2", "mlp", "moe")

# ---------------------------------------------------------------------------------------------
# Name rule table. First match wins (order matters). Columns:
#   family  : name family (reported as a cross-check table)
#   regex   : case-insensitive search on the demangled name (short name if absent)
#   anchor  : layer type if this family exists ONLY in that layer type, else None (ambiguous)
# Families with anchor None are exactly the kernels that need position mapping.
# ---------------------------------------------------------------------------------------------
RULES: List[Tuple[str, str, Optional[str]]] = [
    # Mamba2 decode (sglang layers/attention/mamba/mamba.py decode branch)
    ("ssm_state_update", r"selective_state_update|selective_scan_update|_ssu_|state_update", "mamba2"),
    ("conv1d_update", r"causal_conv1d_update|_causal_conv1d_update|conv1d_update", "mamba2"),
    ("ssm_prefill_scan", r"chunk_scan|chunk_state|state_passing|chunk_cumsum|bmm_chunk|_ssd_", "mamba2"),
    ("conv1d_fwd", r"causal_conv1d_fwd|_causal_conv1d_fwd|causal_conv1d", "mamba2"),
    ("gated_norm", r"_layer_norm_fwd_1pass|rmsnorm_gated|rms_norm_gated|gated_rms", "mamba2"),
    # Attention core and KV write (flashinfer / triton / fa3 backends)
    ("attn_core", r"batchdecode|batchprefill|decodewithkvcache|prefillwithkvcache|flashinfer|"
                  r"_fwd_kernel_stage[12]|_fwd_grouped_kernel_stage1|decode_attention|"
                  r"flash_fwd|fmha|merge_state", "attention"),
    ("kv_write", r"store_kv|store_cache|set_kv_buffer|appendpagedkvcache|reshape_and_cache", "attention"),
    # Ambiguous across layer types -> position mapping required
    ("layer_norm", r"fusedaddrmsnorm|fused_add_rmsnorm|rmsnormkernel|rms_norm_kernel|"
                   r"\brmsnorm|rmsnorm_kernel", None),
    ("gemm", r"gemm|gemv|cutlass|cublas|xmma|s16816|s1688|splitk|sm80_.*tensorop|ampere_.*_tn|"
             r"ampere_.*_nn|ampere_.*_nt", None),
    ("embedding", r"indexselect|index_select|embedding", None),
    ("elementwise", r"elementwise|vectorized|unrolled|reduce_kernel|triton_|copy_kernel|"
                    r"direct_copy|cat_|catarray|index_put|indexput|scatter|gather|fill", None),
    ("memop", r"^\[memset\]$|^\[memcpy\]$", None),
]

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
MODULE_RE = re.compile(r"""['"]Module['"]\s*:\s*['"]([^'"]+)['"]""")
OUTSIDE_RE = re.compile(r"embed_tokens|norm_f|logits_processor|lm_head")
GRAPH_LAUNCH_RE = re.compile(r"graphlaunch", re.I)


def compile_rules(rules: Sequence[Tuple[str, str, Optional[str]]]):
    out = []
    for fam, pat, anchor in rules:
        if anchor is not None and anchor not in LAYER_TYPES:
            raise ValueError(f"rule {fam}: anchor {anchor!r} not in {LAYER_TYPES}")
        out.append((fam, re.compile(pat, re.I), anchor))
    return out


def classify_name(name: str, crules) -> Tuple[str, Optional[str]]:
    for fam, rx, anchor in crules:
        if rx.search(name or ""):
            return fam, anchor
    return "unmatched", None


# ---------------------------------------------------------------------------------------------
# sqlite loading
# ---------------------------------------------------------------------------------------------
def _tables(db) -> set:
    return {r[0] for r in db.execute("select name from sqlite_master where type='table'")}


def _cols(db, t) -> List[str]:
    return [r[1] for r in db.execute(f'pragma table_info("{t}")')]


def _strings(db) -> Dict[int, str]:
    return dict(db.execute("select id, value from StringIds")) if "StringIds" in _tables(db) else {}


def load_trace(path: str) -> dict:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = _tables(db)
    S = _strings(db)
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        raise SystemExit(f"{path}: no CUPTI_ACTIVITY_KIND_KERNEL table (CUDA trace off?)")
    kcols = _cols(db, "CUPTI_ACTIVITY_KIND_KERNEL")
    if "graphNodeId" not in kcols:
        raise SystemExit(f"{path}: kernel table has no graphNodeId column (nsys too old?)")
    name_col = "demangledName" if "demangledName" in kcols else "shortName"
    gid_col = "graphId" if "graphId" in kcols else None
    q = (f"select start, end, correlationId, graphNodeId, {gid_col or 'NULL'}, streamId, "
         f"{'greenContextId' if 'greenContextId' in kcols else 'NULL'}, {name_col}, shortName "
         f"from CUPTI_ACTIVITY_KIND_KERNEL")
    nodes, eager = [], 0
    for st, en, corr, gnode, gid, stream, green, nm, short in db.execute(q):
        if gnode is None:
            eager += 1
            continue
        name = S.get(nm, nm) if isinstance(nm, int) else nm
        if not name:
            name = S.get(short, short) if isinstance(short, int) else short
        nodes.append({"start": st, "end": en, "corr": corr, "node": gnode, "graph": gid,
                      "stream": stream, "green": green, "name": str(name or "?"), "kind": "kernel"})
    for t, label in (("CUPTI_ACTIVITY_KIND_MEMSET", "[memset]"), ("CUPTI_ACTIVITY_KIND_MEMCPY", "[memcpy]")):
        if t in tables and "graphNodeId" in _cols(db, t):
            gc = "graphId" if "graphId" in _cols(db, t) else "NULL"
            for st, en, corr, gnode, gid, stream in db.execute(
                    f'select start, end, correlationId, graphNodeId, {gc}, streamId from "{t}" '
                    f"where graphNodeId is not null"):
                nodes.append({"start": st, "end": en, "corr": corr, "node": gnode, "graph": gid,
                              "stream": stream, "green": None, "name": label, "kind": "memop"})

    launches = set()
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        for corr, nid in db.execute("select correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME"):
            if GRAPH_LAUNCH_RE.search(S.get(nid, "")):
                launches.add(corr)

    # graph node events: creation (orig NULL) and instantiation clone (orig = source node)
    created: Dict[int, Tuple[int, int]] = {}
    clone_of: Dict[int, int] = {}
    if "CUDA_GRAPH_NODE_EVENTS" in tables:
        for st, tid, gnode, orig in db.execute(
                "select start, globalTid, graphNodeId, originalGraphNodeId from CUDA_GRAPH_NODE_EVENTS"):
            if orig is None:
                created.setdefault(gnode, (st, tid))
            else:
                clone_of[gnode] = orig

    nvtx: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    if "NVTX_EVENTS" in tables:
        ncols = _cols(db, "NVTX_EVENTS")
        tid_q = "textId" if "textId" in ncols else "NULL"
        for st, en, text, tid_txt, tid in db.execute(
                f"select start, end, text, {tid_q}, globalTid from NVTX_EVENTS "
                f"where end is not null and eventType in (59, 60)"):
            if text is None and tid_txt is not None:
                text = S.get(tid_txt)
            nvtx[tid].append((st, en, text or ""))
    meta = {}
    if "META_DATA_EXPORT" in tables:
        meta = {k: v for k, v in db.execute("select name, value from META_DATA_EXPORT")
                if k in ("EXPORT_PRODUCT_VERSION", "EXPORT_SCHEMA_VERSION")}
    db.close()
    return {"nodes": nodes, "eager_kernels": eager, "graph_launch_corrs": launches,
            "created": created, "clone_of": clone_of, "nvtx": dict(nvtx), "meta": meta,
            "graph_id_source": "graphId column" if gid_col else "graphNodeId>>32 (inferred)"}


# ---------------------------------------------------------------------------------------------
# node identity: exec node -> captured root node -> (creation time, thread)
# ---------------------------------------------------------------------------------------------
def root_of(node: int, clone_of: Dict[int, int], limit: int = 16) -> Tuple[int, int]:
    depth = 0
    while node in clone_of and depth < limit:
        node = clone_of[node]
        depth += 1
    return node, depth


class NvtxIndex:
    """Innermost-enclosing NVTX range lookup per thread (push/pop ranges nest per thread)."""

    def __init__(self, ranges_by_tid: Dict[int, List[Tuple[int, int, str]]]):
        self.by_tid = {}
        for tid, rs in ranges_by_tid.items():
            rs = sorted(rs, key=lambda r: (r[0], -r[1]))
            self.by_tid[tid] = (rs, [r[0] for r in rs])

    def enclosing(self, tid: int, t: int) -> List[str]:
        """Texts of all ranges on ``tid`` containing ``t``, outermost first."""
        if tid not in self.by_tid:
            return []
        rs, starts = self.by_tid[tid]
        i = bisect_right(starts, t)
        out = [r for r in rs[:i] if r[0] <= t <= r[1]]
        out.sort(key=lambda r: (r[0], -r[1]))
        return [r[2] for r in out]


def module_of(text: str) -> Optional[str]:
    m = MODULE_RE.search(text or "")
    return m.group(1) if m else None


# ---------------------------------------------------------------------------------------------
# labelling of one exec graph
# ---------------------------------------------------------------------------------------------
def label_graph(node_ids: List[int], names: Dict[int, str], kinds: Dict[int, str], trace: dict,
                pattern: str, crules, method: str, first_start: Dict[int, int]) -> dict:
    """Return per-node labels for one exec graph. ``node_ids`` are the exec nodes seen in replays."""
    nidx = NvtxIndex(trace["nvtx"])
    info = {}
    for n in node_ids:
        root, depth = root_of(n, trace["clone_of"])
        cr = trace["created"].get(root)
        fam, anchor = classify_name(names[n], crules)
        rec = {"root": root, "clone_depth": depth, "created": cr, "family": fam, "anchor": anchor,
               "module": None, "layer_nvtx": None, "outside_nvtx": False}
        if cr is not None:
            texts = nidx.enclosing(cr[1], cr[0])
            mods = [m for m in (module_of(t) for t in texts) if m]
            if mods:
                rec["module"] = mods[-1]
                for m in reversed(mods):          # innermost layer-bearing range
                    lm = LAYER_RE.search(m)
                    if lm:
                        rec["layer_nvtx"] = int(lm.group(1))
                        break
                if rec["layer_nvtx"] is None and any(OUTSIDE_RE.search(m) for m in mods):
                    rec["outside_nvtx"] = True
        info[n] = rec

    # capture order: creation time of the captured root; fallback first replay start time
    have_cr = all(info[n]["created"] is not None for n in node_ids)
    order_key = (lambda n: (info[n]["created"][0], n)) if have_cr else (lambda n: (first_start[n], n))
    ordered = sorted(node_ids, key=order_key)
    exec_order = sorted(node_ids, key=lambda n: (first_start[n], n))
    order_source = "capture_creation_time" if have_cr else "first_replay_start_time"

    n_layers = len(pattern)
    nvtx_available = any(info[n]["layer_nvtx"] is not None for n in node_ids)
    if method == "auto":
        method = "nvtx" if nvtx_available else "order"
    if method == "nvtx" and not nvtx_available:
        raise SystemExit("method nvtx requested but no graph node maps to a 'layers.<i>' NVTX range "
                         "(boot without --enable-layerwise-nvtx-marker, or capture not traced?)")

    lab_nvtx = _label_nvtx(ordered, info, pattern) if nvtx_available else None
    lab_order = _label_order(ordered, info, n_layers)
    labels = lab_nvtx if method == "nvtx" else lab_order

    def typed(lab):
        out = {}
        for n in node_ids:
            layer, src = lab[n]
            if layer == "other":
                out[n] = ("other", None, src)
            elif layer is None:
                out[n] = ("unclassified", None, src)
            else:
                out[n] = (PATTERN_TYPES.get(pattern[layer], "unclassified"), layer, src)
        return out

    final = typed(labels)
    conflicts = [n for n in node_ids
                 if info[n]["anchor"] and final[n][0] in LAYER_TYPES and final[n][0] != info[n]["anchor"]]
    agreement = None
    if lab_nvtx is not None:
        a = typed(lab_nvtx)
        b = typed(lab_order)
        agreement = {"nodes_same_layer": sum(1 for n in node_ids if a[n][:2] == b[n][:2]),
                     "nodes": len(node_ids), "_a": a, "_b": b}
    return {"info": info, "ordered": ordered, "final": final, "conflicts": conflicts,
            "method": method, "order_source": order_source,
            "capture_order_equals_exec_order": ordered == exec_order if have_cr else None,
            "agreement": agreement, "nvtx_available": nvtx_available}


def _label_nvtx(ordered, info, pattern: str) -> Dict[int, Tuple[object, str]]:
    n_layers = len(pattern)
    lab: Dict[int, Tuple[object, str]] = {}
    pos_layer = []   # (position, layer) of nvtx-labelled nodes
    for i, n in enumerate(ordered):
        li = info[n]["layer_nvtx"]
        if li is not None and 0 <= li < n_layers:
            lab[n] = (li, "nvtx")
            pos_layer.append((i, li))
        elif li is not None:
            lab[n] = (None, "nvtx_layer_out_of_pattern")
        elif info[n]["outside_nvtx"]:
            lab[n] = ("other", "nvtx_outside_layers")
    positions = [p for p, _ in pos_layer]
    for i, n in enumerate(ordered):
        if n in lab:
            continue
        j = bisect_right(positions, i)
        prev = pos_layer[j - 1][1] if j > 0 else None
        nxt = pos_layer[j][1] if j < len(pos_layer) else None
        if prev is not None and prev == nxt:
            lab[n] = (prev, "between")
            continue
        anchor = info[n]["anchor"]
        cands = [x for x in (prev, nxt) if x is not None]
        if anchor and cands:
            from_type = {x for x in cands if PATTERN_TYPES[pattern[x]] == anchor}
            if len(from_type) == 1:
                lab[n] = (from_type.pop(), "anchor_neighbor")
                continue
        if prev is None and nxt is not None:
            lab[n] = ("other", "before_first_layer")
        elif nxt is None and prev is not None:
            lab[n] = ("other", "after_last_layer")
        else:
            lab[n] = (None, "unplaced")
    return lab


def _label_order(ordered, info, n_layers) -> Dict[int, Tuple[object, str]]:
    bounds = [i for i, n in enumerate(ordered) if info[n]["family"] == "layer_norm"]
    lab: Dict[int, Tuple[object, str]] = {}
    if len(bounds) != n_layers + 1:
        for n in ordered:
            lab[n] = (None, f"order_refused_boundaries_{len(bounds)}_expected_{n_layers + 1}")
        return lab
    for i, n in enumerate(ordered):
        if i < bounds[0] or i >= bounds[-1]:
            lab[n] = ("other", "order_outside_layers")
        else:
            lab[n] = (bisect_right(bounds, i) - 1, "order")
    return lab


# ---------------------------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------------------------
def _q(xs: List[float], p: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _stats(xs: List[float]) -> dict:
    return {"n": len(xs), "mean": (sum(xs) / len(xs)) if xs else None,
            "p10": _q(xs, 0.1), "median": _q(xs, 0.5), "p90": _q(xs, 0.9)}


def _union_len(iv: List[Tuple[int, int]]) -> int:
    tot, cur_s, cur_e = 0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def analyze(trace: dict, pattern: str, method: str = "auto", graph_ids: Optional[Iterable[int]] = None,
            min_nodes: int = 1, rules=None, window_nvtx: Optional[str] = None) -> dict:
    if not pattern or any(c not in PATTERN_TYPES for c in pattern):
        raise SystemExit(f"bad pattern {pattern!r}: alphabet {sorted(PATTERN_TYPES)}")
    crules = compile_rules(rules or RULES)
    nodes = trace["nodes"]
    if not nodes:
        raise SystemExit("no kernel rows with graphNodeId: graph replay was traced as a whole "
                         "(rerun nsys with --cuda-graph-trace=node) or no graph ran in the window")

    windows = None
    if window_nvtx:
        rx = re.compile(window_nvtx)
        windows = sorted((s, e, t) for rs in trace["nvtx"].values() for s, e, t in rs if rx.search(t))
        if not windows:
            raise SystemExit(f"--window-nvtx {window_nvtx!r} matched no NVTX range")

    def gid_of(r):
        return r["graph"] if r["graph"] is not None else (r["node"] >> 32)

    replays: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
    for r in nodes:
        replays[(gid_of(r), r["corr"])].append(r)
    by_graph: Dict[int, List[Tuple[int, List[dict]]]] = defaultdict(list)
    for (g, corr), rs in replays.items():
        if graph_ids is not None and g not in set(graph_ids):
            continue
        by_graph[g].append((corr, sorted(rs, key=lambda r: (r["start"], r["node"]))))

    report = {"tool": "decode_layer_split", "tool_version": TOOL_VERSION, "pattern": pattern,
              "pattern_counts": {PATTERN_TYPES[c]: pattern.count(c) for c in sorted(set(pattern))},
              "nsys_export": trace["meta"], "graph_id_source": trace["graph_id_source"],
              "eager_kernels_ignored": trace["eager_kernels"], "graphs": []}
    for g in sorted(by_graph):
        reps = sorted(by_graph[g], key=lambda x: x[1][0]["start"])
        node_sets = [tuple(sorted(r["node"] for r in rs)) for _, rs in reps]
        mode_set, mode_n = Counter(node_sets).most_common(1)[0]
        if len(mode_set) < min_nodes:
            continue
        names, kinds, first_start = {}, {}, {}
        for _, rs in reps:
            for r in rs:
                names.setdefault(r["node"], r["name"])
                kinds.setdefault(r["node"], r["kind"])
                first_start.setdefault(r["node"], r["start"])
        all_nodes = sorted(names)
        lab = label_graph(all_nodes, names, kinds, trace, pattern, crules, method, first_start)
        final, info = lab["final"], lab["info"]

        per_rep = []
        unc_time = tot_time = 0
        fam_ms = defaultdict(list)
        layer_ms = defaultdict(list)
        for corr, rs in reps:
            w = None
            if windows is not None:
                t0 = rs[0]["start"]
                hit = [x for x in windows if x[0] <= t0 <= x[1]]
                if not hit:
                    continue
                w = hit[-1][2]
            acc = {t: 0 for t in LAYER_TYPES + ("other", "unclassified")}
            fam = defaultdict(int)
            lay = defaultdict(int)
            for r in rs:
                d = r["end"] - r["start"]
                t, li, _ = final[r["node"]]
                acc[t] += d
                fam[info[r["node"]]["family"]] += d
                if li is not None:
                    lay[li] += d
            total = sum(r["end"] - r["start"] for r in rs)
            assert sum(acc.values()) == total, "closure violated"
            unc_time += acc["unclassified"]
            tot_time += total
            span = max(r["end"] for r in rs) - min(r["start"] for r in rs)
            union = _union_len([(r["start"], r["end"]) for r in rs])
            per_rep.append({"corr": corr, "window": w, "n_nodes": len(rs), "total_ns": total,
                            "span_ns": span, "overlap_ns": total - union,
                            "graph_launch_joined": corr in trace["graph_launch_corrs"], **acc})
            for k, v in fam.items():
                fam_ms[k].append(v / 1e6)
            for k in range(len(pattern)):
                layer_ms[k].append(lay.get(k, 0) / 1e6)
        if not per_rep:
            continue

        groups = defaultdict(list)
        for p in per_rep:
            groups[p["window"]].append(p)
        layer_cov = Counter(final[n][1] for n in all_nodes if final[n][1] is not None)
        missing_layers = [k for k in range(len(pattern)) if layer_cov.get(k, 0) == 0]
        anchors_missing = []
        for k, c in enumerate(pattern):
            want = {"M": "mamba2", "*": "attention"}.get(c)
            if want and not any(final[n][1] == k and info[n]["anchor"] == want for n in all_nodes):
                anchors_missing.append(k)
        src_counts = Counter(final[n][2] for n in all_nodes)
        unc_nodes = [n for n in all_nodes if final[n][0] == "unclassified"]
        unc_names = Counter(names[n][:80] for n in unc_nodes)
        kept = {p["corr"] for p in per_rep}
        name_only_typed_ns = sum(p["total_ns"] for p in per_rep)  # denominator
        name_only_anchor = sum(r["end"] - r["start"] for c, rs in reps if c in kept for r in rs
                               if info[r["node"]]["anchor"] is not None)

        gout = {
            "graph_id": g, "method": lab["method"], "order_source": lab["order_source"],
            "capture_order_equals_exec_order": lab["capture_order_equals_exec_order"],
            "replays": len(per_rep),
            "nodes_per_replay_mode": len(mode_set),
            "frac_replays_same_node_set": mode_n / len(reps),
            "frac_replays_graph_launch_joined": (sum(p["graph_launch_joined"] for p in per_rep) / len(per_rep)),
            "unclassified_time_frac": (unc_time / tot_time) if tot_time else None,
            "unclassified_nodes": len(unc_nodes),
            "unclassified_kernel_names": dict(unc_names.most_common(20)),
            "conflict_nodes": len(lab["conflicts"]),
            "conflicts": [{"name": names[n][:80], "anchor": info[n]["anchor"],
                           "placed_as": final[n][0], "layer": final[n][1]} for n in lab["conflicts"][:20]],
            "label_sources": dict(src_counts),
            "layers_without_nodes": missing_layers,
            "typed_layers_without_anchor": anchors_missing,
            "name_only_anchor_time_frac": (name_only_anchor / name_only_typed_ns) if name_only_typed_ns else None,
            "nvtx_vs_order": None,
            "per_window": {},
            "family_ms": {k: _stats(v) for k, v in sorted(fam_ms.items())},
            "per_layer_ms_median": [_q(layer_ms[k], 0.5) for k in range(len(pattern))],
        }
        if lab["agreement"] is not None:
            a = lab["agreement"]
            agree_ns = sum(r["end"] - r["start"] for c, rs in reps if c in kept for r in rs
                           if a["_a"][r["node"]][:2] == a["_b"][r["node"]][:2])
            gout["nvtx_vs_order"] = {"nodes_same_layer": a["nodes_same_layer"], "nodes": a["nodes"],
                                     "time_frac_same_layer": agree_ns / tot_time if tot_time else None}
        for w, ps in groups.items():
            gout["per_window"][str(w)] = {
                "replays": len(ps),
                "ms": {t: _stats([p[t] / 1e6 for p in ps]) for t in LAYER_TYPES + ("other", "unclassified")
                       if any(p[t] for p in ps) or t == "unclassified"},
                "total_kernel_ms": _stats([p["total_ns"] / 1e6 for p in ps]),
                "span_ms": _stats([p["span_ns"] / 1e6 for p in ps]),
                "overlap_ms": _stats([p["overlap_ns"] / 1e6 for p in ps]),
                "nodes_per_replay": dict(Counter(p["n_nodes"] for p in ps)),
            }
        report["graphs"].append(gout)
    if not report["graphs"]:
        raise SystemExit("no graph replay survived the filters (--graph-id/--min-nodes/--window-nvtx)")
    return report


def print_summary(rep: dict, out=None) -> None:
    out = out or sys.stdout
    pr = lambda *a: print(*a, file=out)
    pr(f"decode_layer_split v{rep['tool_version']}  pattern={len(rep['pattern'])} layers "
       f"{rep['pattern_counts']}  export={rep['nsys_export']}  graph id: {rep['graph_id_source']}")
    for g in rep["graphs"]:
        pr(f"\n[graph {g['graph_id']}] method={g['method']} replays={g['replays']} "
           f"nodes/replay={g['nodes_per_replay_mode']} same-node-set={g['frac_replays_same_node_set']:.3f} "
           f"launch-joined={g['frac_replays_graph_launch_joined']:.3f}")
        pr(f"  UNCLASSIFIED time frac = {g['unclassified_time_frac']:.4f} "
           f"({g['unclassified_nodes']} nodes)  conflicts={g['conflict_nodes']}  "
           f"layers w/o nodes={len(g['layers_without_nodes'])}  typed layers w/o anchor={len(g['typed_layers_without_anchor'])}")
        pr(f"  label sources {g['label_sources']}  order={g['order_source']} "
           f"capture==exec order: {g['capture_order_equals_exec_order']}")
        if g["nvtx_vs_order"]:
            v = g["nvtx_vs_order"]
            pr(f"  nvtx vs order: {v['nodes_same_layer']}/{v['nodes']} nodes same layer, "
               f"time frac {v['time_frac_same_layer']:.4f}")
        pr(f"  name-only anchor time frac = {g['name_only_anchor_time_frac']:.4f} (rest needs position)")
        for w, d in g["per_window"].items():
            pr(f"  window {w}: replays={d['replays']}")
            for t, s in d["ms"].items():
                pr(f"    {t:13s} median {s['median']:.4f} ms  p10 {s['p10']:.4f}  p90 {s['p90']:.4f}")
            pr(f"    {'kernel sum':13s} median {d['total_kernel_ms']['median']:.4f} ms   "
               f"span median {d['span_ms']['median']:.4f} ms   overlap median {d['overlap_ms']['median']:.4f} ms")
        if g["unclassified_kernel_names"]:
            pr(f"  unclassified names: {g['unclassified_kernel_names']}")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sqlite")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pattern", help="hybrid_override_pattern string")
    src.add_argument("--config", help="model config.json carrying hybrid_override_pattern")
    ap.add_argument("--method", choices=("auto", "nvtx", "order"), default="auto")
    ap.add_argument("--graph-id", type=int, action="append")
    ap.add_argument("--min-nodes", type=int, default=1)
    ap.add_argument("--window-nvtx", help="regex; only replays starting inside a matching NVTX range")
    ap.add_argument("--rules", help="JSON list of [family, regex, anchor|null] replacing RULES")
    ap.add_argument("--json", help="write the full report here")
    a = ap.parse_args(argv)
    pattern = a.pattern
    if a.config:
        with open(a.config) as f:
            pattern = json.load(f)["hybrid_override_pattern"]
    rules = None
    if a.rules:
        with open(a.rules) as f:
            rules = [tuple(x) for x in json.load(f)]
    trace = load_trace(a.sqlite)
    rep = analyze(trace, pattern, a.method, a.graph_id, a.min_nodes, rules, a.window_nvtx)
    rep["input"] = {"path": a.sqlite, "sha256": sha256(a.sqlite)}
    rep["rules"] = [list(r) for r in (rules or RULES)]
    print_summary(rep)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
