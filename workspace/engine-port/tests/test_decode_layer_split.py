"""Tests for scripts/nsys/decode_layer_split.py (per-step decode GPU time by layer type).

Inputs used, stated plainly:
  * ONE real nsys export: `results/kernel_mech/stage0ppp/a0_node_892556.sqlite` (nsys 2025.3.2,
    VESSL-era KISTI A100 job 892556, `--cuda-graph-trace=node`). It is a hand-built 5-node spin-kernel
    graph, NOT an SGLang decode graph and it has no NVTX. It checks only the generic plumbing on a
    real schema: replay grouping by correlationId, the graph-launch join, the exec-node ->
    captured-node chain, and that unknown kernels surface as `unclassified` instead of vanishing.
  * Everything about layer types is checked on SYNTHETIC sqlite files written below with the same
    table/column names as real nsys exports (kernel, runtime, CUDA_GRAPH_NODE_EVENTS, NVTX_EVENTS
    schema copied from real exports). Kernel names follow code reading of SGLang v0.5.10, not an
    observed Nano trace. No test here shows that a real Nano decode graph separates by layer.
"""
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "nsys"))
import decode_layer_split as dls  # noqa: E402

REAL = os.path.join(HERE, "..", "results", "kernel_mech", "stage0ppp", "a0_node_892556.sqlite")

TID = 1000          # capture / host thread
WIN_TID = 2000      # harness window thread

GEMM = "ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x3_tn"
EW = "void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>>"
RED = "void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float>>"


def layer_template(i, c, first):
    norm = ("RMSNormKernel" if first else "FusedAddRMSNormKernel", f"model.model.layers.{i}.norm")
    if c == "M":
        return [norm, (GEMM, f"model.model.layers.{i}.mixer.in_proj"),
                ("_causal_conv1d_update_kernel", None), (EW, None),
                ("_selective_scan_update_kernel", None),
                (RED, f"model.model.layers.{i}.mixer.norm"), (EW, f"model.model.layers.{i}.mixer.norm"),
                (GEMM, f"model.model.layers.{i}.mixer.out_proj")]
    if c == "*":
        return [norm, (GEMM, f"model.model.layers.{i}.mixer.qkv_proj"),
                ("void at::native::index_put_kernel_impl", None),          # KV write: generic name
                ("BatchDecodeWithPagedKVCacheKernel", None),
                (GEMM, f"model.model.layers.{i}.mixer.o_proj")]
    if c == "-":
        return [norm, (GEMM, f"model.model.layers.{i}.mixer.up_proj"),
                (EW, f"model.model.layers.{i}.mixer.act_fn"),
                (GEMM, f"model.model.layers.{i}.mixer.down_proj")]
    raise ValueError(c)


DUR = {"M": 30_000, "*": 20_000, "-": 10_000, "other": 5_000}


def build(path, pattern, replays=6, nvtx=True, graph_id_col=False, node_trace=True,
          inject_unknown_after=None, drop_in_replay=None, windows=None, outer_range=True):
    """Write a synthetic nsys-like sqlite. Returns the truth dict per replay index."""
    seq = [("void at::native::indexSelectLargeIndex", "model.model.embed_tokens", "other", None)]
    for i, c in enumerate(pattern):
        for name, mod in layer_template(i, c, i == 0):
            seq.append((name, mod, c, i))
        if inject_unknown_after == i:
            seq.append(("mystery_kernel_xyz", None, "unknown", None))
    seq.append(("FusedAddRMSNormKernel", "model.model.norm_f", "other", None))
    seq.append((GEMM, "model.logits_processor", "other", None))

    db = sqlite3.connect(path)
    db.executescript("""
      create table StringIds(id integer primary key, value text);
      create table META_DATA_EXPORT(name text, value text);
      create table CUPTI_ACTIVITY_KIND_RUNTIME(start int, end int, eventClass int, globalTid int,
          correlationId int, nameId int, returnValue int, callchainId int);
      create table CUDA_GRAPH_NODE_EVENTS(start int, end int, eventClass int, globalTid int, nameId int,
          graphNodeId int, originalGraphNodeId int);
      create table NVTX_EVENTS(start int, end int, eventType int, rangeId int, category int, color int,
          text text, globalTid int, endGlobalTid int, textId int, domainId int);
    """)
    kcols = ("start int, end int, deviceId int, contextId int, greenContextId int, streamId int, "
             "correlationId int, globalPid int, demangledName int, shortName int, mangledName int, "
             "graphNodeId int" + (", graphId int" if graph_id_col else ""))
    db.execute(f"create table CUPTI_ACTIVITY_KIND_KERNEL({kcols})")
    db.execute("insert into META_DATA_EXPORT values ('EXPORT_PRODUCT_VERSION','synthetic')")
    strings = {}

    def sid(s):
        if s not in strings:
            strings[s] = len(strings) + 1
            db.execute("insert into StringIds values (?,?)", (strings[s], s))
        return strings[s]

    # capture: graph 1 nodes, creation inside NVTX ranges on TID
    t = 1_000_000
    CAP_G, EXEC_G = 1, 2
    if nvtx and outer_range:
        db.execute("insert into NVTX_EVENTS(start,end,eventType,text,globalTid) values (?,?,?,?,?)",
                   (t - 10, t + 100 * len(seq) + 10, 59, "{'Module': 'model.model'}", TID))
    for k, (name, mod, _, _) in enumerate(seq):
        tc = t + 100 * k + 50
        if nvtx and mod is not None:
            db.execute("insert into NVTX_EVENTS(start,end,eventType,text,globalTid) values (?,?,?,?,?)",
                       (tc - 20, tc + 20, 59, f"{{'Module': '{mod}', 'Inputs': [[8, 4480]]}}", TID))
        db.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?,?,?,?,?,?,?,?)",
                   (tc - 5, tc + 5, 1, TID, 10 + k, sid("cuLaunchKernel"), 0, None))
        db.execute("insert into CUDA_GRAPH_NODE_EVENTS values (?,?,?,?,?,?,?)",
                   (tc, tc, 77, TID, sid("Graph Node Creation"), (CAP_G << 32) | k, None))
    # instantiate: exec graph 2
    ti = t + 100 * len(seq) + 1000
    for k in range(len(seq)):
        db.execute("insert into CUDA_GRAPH_NODE_EVENTS values (?,?,?,?,?,?,?)",
                   (ti + k, ti + k, 77, TID, sid("Graph Node Creation"), (EXEC_G << 32) | k, None))
        db.execute("insert into CUDA_GRAPH_NODE_EVENTS values (?,?,?,?,?,?,?)",
                   (ti + k, ti + k, 77, TID, sid("Graph Node Creation"), (EXEC_G << 32) | k, (CAP_G << 32) | k))

    truth = []
    t = 10_000_000
    for r in range(replays):
        corr = 5000 + r
        db.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?,?,?,?,?,?,?,?)",
                   (t - 100, t - 50, 1, TID, corr, sid("cudaGraphLaunch_v10000"), 0, None))
        acc = {"mamba2": 0, "attention": 0, "mlp": 0, "other": 0, "unknown": 0}
        for k, (name, _, c, _) in enumerate(seq):
            if drop_in_replay == (r, k):
                continue
            d = DUR.get(c, 7_000) + 37 * r + k     # jitter, deterministic
            key = {"M": "mamba2", "*": "attention", "-": "mlp"}.get(c, c)
            acc[key] += d
            gnode = ((EXEC_G << 32) | k) if node_trace else None
            row = [t, t + d, 0, 1, 4, 13, corr, 1, sid(name), sid(name[:30]), None, gnode]
            if graph_id_col:
                row.append(EXEC_G if node_trace else None)
            db.execute(f"insert into CUPTI_ACTIVITY_KIND_KERNEL values ({','.join('?' * len(row))})", row)
            t += d + 300
        truth.append(acc)
        t += 50_000
    for (s, e, text) in (windows or []):
        db.execute("insert into NVTX_EVENTS(start,end,eventType,text,globalTid) values (?,?,?,?,?)",
                   (s, e, 59, text, WIN_TID))
    db.commit()
    db.close()
    return truth


PATTERN = "M-*-M*-M-"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name=None):
        self._n = getattr(self, "_n", 0) + 1
        return os.path.join(self.tmp.name, name or f"t{self._n}.sqlite")

    def run_tool(self, pattern=PATTERN, method="auto", **kw):
        p = self.path()
        truth = build(p, kw.pop("build_pattern", pattern), **kw)
        rep = dls.analyze(dls.load_trace(p), pattern, method)
        return truth, rep


class TestRealExport(unittest.TestCase):
    """Real nsys 2025.3 export of a synthetic spin graph (not SGLang) — plumbing only."""

    @unittest.skipUnless(os.path.exists(REAL), "real A0 export not present")
    def test_replay_grouping_chain_and_unclassified_surface(self):
        rep = dls.analyze(dls.load_trace(REAL), "M*-", "auto")
        self.assertEqual([g["graph_id"] for g in rep["graphs"]], [2, 5, 8])
        for g in rep["graphs"]:
            self.assertEqual(g["replays"], 20)
            self.assertEqual(g["nodes_per_replay_mode"], 5)
            self.assertEqual(g["frac_replays_same_node_set"], 1.0)
            self.assertEqual(g["frac_replays_graph_launch_joined"], 1.0)
            # exec node -> captured node -> creation time resolved for every node
            self.assertEqual(g["order_source"], "capture_creation_time")
            self.assertTrue(g["capture_order_equals_exec_order"])
            # spin kernels match no rule: all time is reported as unclassified, none dropped
            self.assertEqual(g["unclassified_time_frac"], 1.0)
            w = g["per_window"]["None"]
            self.assertAlmostEqual(w["ms"]["unclassified"]["median"], w["total_kernel_ms"]["median"])


class TestSyntheticLayerTypes(Base):
    def assert_truth(self, truth, rep, types=("mamba2", "attention", "mlp", "other")):
        g = rep["graphs"][0]
        w = g["per_window"]["None"]
        for t in types:
            exp = sorted(x[t] / 1e6 for x in truth)
            self.assertAlmostEqual(w["ms"][t]["median"], dls._q(exp, 0.5), places=9, msg=t)

    def test_nvtx_method_recovers_truth_exactly(self):
        truth, rep = self.run_tool()
        g = rep["graphs"][0]
        self.assertEqual(g["method"], "nvtx")
        self.assert_truth(truth, rep)
        self.assertEqual(g["unclassified_time_frac"], 0.0)
        self.assertEqual(g["conflict_nodes"], 0)
        self.assertEqual(g["layers_without_nodes"], [])
        self.assertEqual(g["typed_layers_without_anchor"], [])
        self.assertIn("between", g["label_sources"])              # unlabelled kernels placed by position
        self.assertEqual(g["nvtx_vs_order"]["time_frac_same_layer"], 1.0)

    def test_order_fallback_without_nvtx(self):
        truth, rep = self.run_tool(nvtx=False)
        g = rep["graphs"][0]
        self.assertEqual(g["method"], "order")
        self.assertIsNone(g["nvtx_vs_order"])
        self.assert_truth(truth, rep)
        self.assertEqual(g["unclassified_time_frac"], 0.0)

    def test_nvtx_requested_but_absent_is_an_error(self):
        p = self.path()
        build(p, PATTERN, nvtx=False)
        with self.assertRaises(SystemExit):
            dls.analyze(dls.load_trace(p), PATTERN, "nvtx")

    def test_graph_id_column_used_when_present(self):
        truth, rep = self.run_tool(graph_id_col=True)
        self.assertEqual(rep["graph_id_source"], "graphId column")
        self.assert_truth(truth, rep)

    def test_name_only_cannot_type_shared_kernels(self):
        truth, rep = self.run_tool()
        g = rep["graphs"][0]
        # anchors here: conv1d update, state update, attention core. GEMM/norm/elementwise are not.
        frac = g["name_only_anchor_time_frac"]
        self.assertGreater(frac, 0.0)
        self.assertLess(frac, 0.5)

    def test_unknown_kernel_between_layers_is_unclassified_not_dropped(self):
        # mystery kernel after layer 0 (M) and before layer 1 (-): neighbours differ, no anchor
        truth, rep = self.run_tool(inject_unknown_after=0)
        g = rep["graphs"][0]
        tot = sum(sum(x.values()) for x in truth)
        unk = sum(x["unknown"] for x in truth)
        self.assertAlmostEqual(g["unclassified_time_frac"], unk / tot, places=12)
        self.assertIn("mystery_kernel_xyz", g["unclassified_kernel_names"])
        # order method puts it in segment 0, nvtx leaves it unplaced -> the two disagree, visibly
        self.assertLess(g["nvtx_vs_order"]["time_frac_same_layer"], 1.0)
        self.assert_truth(truth, rep)                 # typed time unchanged

    def test_wrong_pattern_is_caught_by_anchors(self):
        # mutation: swap layer 2 (attention) and layer 4 (mamba) in the pattern the tool is given.
        wrong = "M-M-**-M-"
        self.assertEqual(len(wrong), len(PATTERN))
        _, rep = self.run_tool(pattern=wrong, build_pattern=PATTERN)
        g = rep["graphs"][0]
        self.assertGreater(g["conflict_nodes"], 0)
        self.assertTrue(g["typed_layers_without_anchor"])
        # discriminating: the correct pattern gives zero on the same trace
        _, rep_ok = self.run_tool(pattern=PATTERN)
        self.assertEqual(rep_ok["graphs"][0]["conflict_nodes"], 0)

    def test_order_method_refuses_on_boundary_count_mismatch(self):
        _, rep = self.run_tool(pattern=PATTERN[:-1], build_pattern=PATTERN, nvtx=False)
        g = rep["graphs"][0]
        self.assertEqual(g["unclassified_time_frac"], 1.0)
        self.assertTrue(any(k.startswith("order_refused") for k in g["label_sources"]))

    def test_nvtx_layer_index_beyond_pattern_is_unclassified(self):
        _, rep = self.run_tool(pattern=PATTERN[:-1], build_pattern=PATTERN)
        g = rep["graphs"][0]
        self.assertGreater(g["unclassified_time_frac"], 0.0)
        self.assertIn("nvtx_layer_out_of_pattern", g["label_sources"])

    def test_graph_level_trace_is_an_error(self):
        p = self.path()
        build(p, PATTERN, node_trace=False)
        with self.assertRaises(SystemExit) as cm:
            dls.analyze(dls.load_trace(p), PATTERN, "auto")
        self.assertIn("cuda-graph-trace=node", str(cm.exception))

    def test_missing_node_in_one_replay_is_flagged(self):
        _, rep = self.run_tool(drop_in_replay=(3, 5))
        g = rep["graphs"][0]
        self.assertAlmostEqual(g["frac_replays_same_node_set"], 5 / 6)
        self.assertEqual(len(g["per_window"]["None"]["nodes_per_replay"]), 2)

    def test_closure_and_no_overlap_single_stream(self):
        truth, rep = self.run_tool()
        w = rep["graphs"][0]["per_window"]["None"]
        exp = sorted(sum(x.values()) / 1e6 for x in truth)
        self.assertAlmostEqual(w["total_kernel_ms"]["median"], dls._q(exp, 0.5), places=9)
        self.assertEqual(w["overlap_ms"]["median"], 0.0)
        self.assertGreater(w["span_ms"]["median"], w["total_kernel_ms"]["median"])   # gaps are not kernel time

    def test_window_filter_splits_replays(self):
        p = self.path()
        build(p, PATTERN, replays=6, windows=[(9_000_000, 10_400_000, "cell:a"),
                                              (10_400_001, 99_000_000, "cell:b")])
        rep = dls.analyze(dls.load_trace(p), PATTERN, "auto", window_nvtx=r"^cell:")
        pw = rep["graphs"][0]["per_window"]
        self.assertEqual(set(pw), {"cell:a", "cell:b"})
        self.assertEqual(sum(v["replays"] for v in pw.values()), rep["graphs"][0]["replays"])

    def test_without_outer_model_range(self):
        truth, rep = self.run_tool(outer_range=False)
        self.assert_truth(truth, rep)

    def test_cli_writes_json(self):
        p = self.path()
        build(p, PATTERN)
        out = os.path.join(self.tmp.name, "r.json")
        cfg = os.path.join(self.tmp.name, "config.json")
        with open(cfg, "w") as f:
            json.dump({"hybrid_override_pattern": PATTERN}, f)
        buf = io.StringIO()
        old, sys.stdout = sys.stdout, buf
        try:
            rc = dls.main([p, "--config", cfg, "--json", out])
        finally:
            sys.stdout = old
        self.assertEqual(rc, 0)
        self.assertIn("UNCLASSIFIED time frac", buf.getvalue())
        with open(out) as f:
            rep = json.load(f)
        self.assertEqual(len(rep["input"]["sha256"]), 64)
        self.assertEqual(rep["graphs"][0]["method"], "nvtx")

    def test_bad_rule_anchor_rejected(self):
        with self.assertRaises(ValueError):
            dls.compile_rules([("x", "foo", "ssm")])


if __name__ == "__main__":
    unittest.main()
