"""CPU checks for src/patches/pd_decode_retract_hybrid_state.patch (2026-12-02).

What is (and is not) tested here:
  * static: sync_engine_tree.sh applies the patch after the mamba2 / device-assert patches and before
    the manifest, behind a grep guard whose marker only appears in ADDED lines; the patch touches
    exactly memory_pool.py, schedule_batch.py and scheduler.py; the scheduler.py change is one
    same-line edit plus an EOF append (no Scheduler line moves);
  * apply (needs the runtime tree): the patch applies forward to the runtime files brought to the
    pre-patch state, reverses to the same bytes, and every pre-EOF scheduler.py line keeps its number;
  * functional (needs a PATCHED runtime tree importable on CPU, i.e. tests/cpu_stub on PYTHONPATH --
    tests/run_pd_retract_tests_with_stub.sh does both): real MambaPool / HybridLinearKVPool /
    HybridMambaDecodeReqToTokenPool / TokenToKVPoolAllocator objects on CPU tensors
    (torch.cuda.synchronize mocked) -- Mamba conv+temporal and full-attention KV survive
    offload -> release -> slot reuse by another request -> re-alloc (zeroed) -> load; the a31 case
    (0 Mamba layers) round-trips; the settle helper's gates and drain order; the real
    Scheduler.update_running_batch processes the queued result BEFORE retract_decode.
NOT tested: any GPU kernel, cudagraph, the mooncake transfer, token equality of a resumed request.
Those are the GPU correctness gate (results/preempt/engine_fix_2026-12-02/NOTE.txt sec 5), NOT RUN.
"""

from __future__ import annotations

import collections
import os
import re
import shutil
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ENG = Path(__file__).resolve().parents[1]
PATCH = ENG / "src" / "patches" / "pd_decode_retract_hybrid_state.patch"
SYNC = ENG / "scripts" / "bootstrap" / "sync_engine_tree.sh"
MARK = "_pdmux_settle_pd_decode_inflight"
FILES = (
    "sglang/srt/mem_cache/memory_pool.py",
    "sglang/srt/managers/schedule_batch.py",
    "sglang/srt/managers/scheduler.py",
)
RUNTIME = Path(
    os.environ.get("SGLANG_ENGINE_DEV")
    or os.path.join(os.environ.get("PDMUX_ROOT", str(Path(__file__).resolve().parents[4])),
                    "sglang_engine_dev", "python")
)


def _patch(tmp, *args):
    with open(PATCH, "rb") as fh:
        return subprocess.run(["patch", *args, "--batch", "-p1", "-d", str(tmp)], stdin=fh, capture_output=True)


def _hunks(text):
    """{file: [(old_start, old_len, new_start, new_len, body_lines)]}"""
    out, cur = {}, None
    body = text.split("\n--- a/", 1)[1]
    for line in ("--- a/" + body).splitlines():
        if line.startswith("--- a/"):
            cur = line[6:].strip()
            out[cur] = []
        elif line.startswith("+++ "):
            continue
        elif line.startswith("@@"):
            m = re.match(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@", line)
            out[cur].append([*map(int, m.groups()), []])
        elif out.get(cur):
            out[cur][-1][4].append(line)
    return out


class PatchStatic(unittest.TestCase):
    def setUp(self):
        self.text = PATCH.read_text(encoding="utf-8")
        self.sync = SYNC.read_text(encoding="utf-8")

    def test_touches_exactly_three_files(self):
        self.assertEqual(sorted(_hunks(self.text)), sorted(FILES))

    def test_sync_wiring_order_and_guard(self):
        mamba2 = self.sync.index('patch --forward --batch -p1 -d "${runtime_python}" < "${mamba2_patch}"')
        dev = self.sync.index('patch --forward --batch -p1 -d "${runtime_python}" < "${device_assert_patch}"')
        mine = self.sync.index('patch --forward --batch -p1 -d "${runtime_python}" < "${pd_retract_patch}"')
        manifest = self.sync.index('manifest_tmp="$(mktemp')
        self.assertLess(mamba2, mine)
        self.assertLess(dev, mine)
        self.assertLess(mine, manifest)
        self.assertIn('pd_retract_patch="${track_root}/src/patches/pd_decode_retract_hybrid_state.patch"', self.sync)
        self.assertIn(f'grep -q "{MARK}"', self.sync)
        # the guard marker only appears in ADDED lines of the patch (else the guard could be satisfied
        # by an unpatched file, or the patch could never apply)
        body = self.text.split("\n--- a/", 1)[1]
        marked = [l for l in body.splitlines() if MARK in l]
        self.assertTrue(marked and all(l.startswith("+") for l in marked))

    def test_scheduler_change_is_line_neutral_for_the_class(self):
        h = _hunks(self.text)["sglang/srt/managers/scheduler.py"]
        self.assertEqual(len(h), 2)
        (o1, ol1, n1, nl1, b1), (o2, ol2, n2, nl2, b2) = h
        self.assertEqual((o1, ol1), (n1, nl1))  # hunk 1 keeps line count and position
        self.assertEqual([l for l in b1 if l[:1] in "+-"][0][:1], "-")
        self.assertEqual(sum(1 for l in b1 if l.startswith("-")), 1)
        self.assertEqual(sum(1 for l in b1 if l.startswith("+")), 1)
        self.assertIn("# Check if decode out of memory", [l for l in b1 if l.startswith("-")][0])
        self.assertFalse(any(l.startswith("-") for l in b2))  # hunk 2 is a pure append
        self.assertTrue(b2[-1].startswith("+"))

    def test_only_decode_reached_branches_documented(self):
        for needle in ("disaggregation_mode", "#22493", "#39743", "NOT RUN"):
            self.assertIn(needle, self.text.split("\n--- a/", 1)[0])


class _RuntimeCopy(unittest.TestCase):
    def setUp(self):
        if not all((RUNTIME / f).is_file() for f in FILES):
            self.skipTest(f"runtime tree absent: {RUNTIME}")
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for f in FILES:
            (self.tmp / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(RUNTIME / f, self.tmp / f)
        if MARK in (self.tmp / FILES[2]).read_text():
            r = _patch(self.tmp, "--reverse", "--no-backup-if-mismatch")
            self.assertEqual(r.returncode, 0, r.stderr.decode() + r.stdout.decode())
        self.pre = {f: (self.tmp / f).read_bytes() for f in FILES}


class PatchApply(_RuntimeCopy):
    def test_forward_then_reverse_is_identity(self):
        r = _patch(self.tmp, "--forward", "--no-backup-if-mismatch")
        self.assertEqual(r.returncode, 0, r.stderr.decode() + r.stdout.decode())
        self.assertIn(MARK, (self.tmp / FILES[2]).read_text())
        r = _patch(self.tmp, "--reverse", "--no-backup-if-mismatch")
        self.assertEqual(r.returncode, 0, r.stderr.decode() + r.stdout.decode())
        for f in FILES:
            self.assertEqual((self.tmp / f).read_bytes(), self.pre[f], f)

    def test_no_pre_eof_scheduler_line_moves(self):
        before = self.pre[FILES[2]].decode().splitlines()
        self.assertEqual(_patch(self.tmp, "--forward", "--no-backup-if-mismatch").returncode, 0)
        after = (self.tmp / FILES[2]).read_text().splitlines()
        changed = [i for i in range(len(before)) if before[i] != after[i]]
        self.assertEqual(len(changed), 1)
        self.assertIn("# Check if decode out of memory", after[changed[0]])
        self.assertTrue(after[changed[0] + 1].lstrip().startswith("if (kv_full_retract_flag := not batch.check_decode_mem())"))


def _import_patched():
    """Real engine modules, only when the importable tree is the PATCHED one (else skip)."""
    try:
        import torch  # noqa: F401
        from sglang.srt.managers import scheduler as sc
        from sglang.srt.managers import schedule_batch as sb
        from sglang.srt.mem_cache import memory_pool as mp
        from sglang.srt.mem_cache import allocator as al
        from sglang.srt.disaggregation import decode as dd
    except Exception as e:  # noqa: BLE001 -- sgl_kernel absent / ABI-broken without tests/cpu_stub
        raise unittest.SkipTest(f"engine not importable on CPU ({type(e).__name__}: {e}); "
                                "use tests/run_pd_retract_tests_with_stub.sh")
    if not hasattr(sc, MARK):
        raise unittest.SkipTest(f"importable tree is not patched ({sc.__file__})")
    return types.SimpleNamespace(sc=sc, sb=sb, mp=mp, al=al, dd=dd)


def _cache_params(torch, n_layers):
    return types.SimpleNamespace(
        shape=types.SimpleNamespace(conv=[(6, 3)], temporal=(2, 4, 5)),
        dtype=types.SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
        layers=list(range(n_layers)),
    )


class Functional(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.E = _import_patched()
        import torch
        cls.torch = torch
        cls._sync = mock.patch.object(torch.cuda, "synchronize", lambda *a, **k: None)
        cls._sync.start()

    @classmethod
    def tearDownClass(cls):
        cls._sync.stop()

    # ---- pools ------------------------------------------------------------------------------
    def _pools(self, mamba_layers, full_layers=(1, 3), size=8, tokens=64):
        torch, E = self.torch, self.E
        rtp = E.dd.HybridMambaDecodeReqToTokenPool(
            size=size, max_context_len=32, device="cpu", enable_memory_saver=False,
            cache_params=_cache_params(torch, len(mamba_layers)), mamba_layer_ids=list(mamba_layers),
            speculative_num_draft_tokens=None, enable_mamba_extra_buffer=False, pre_alloc_size=0,
            enable_overlap_schedule=True,
        )
        kv = E.mp.HybridLinearKVPool(
            size=tokens, dtype=torch.bfloat16, page_size=1, head_num=2, head_dim=4,
            full_attention_layer_ids=list(full_layers), enable_kvcache_transpose=False, device="cpu",
            mamba_pool=rtp.mamba_pool,
        )
        alloc = E.al.TokenToKVPoolAllocator(size=tokens, dtype=torch.bfloat16, device="cpu", kvcache=kv,
                                            need_sort=False)
        return rtp, kv, alloc

    def _req(self, rid, n_in, n_out):
        return types.SimpleNamespace(
            rid=rid, req_pool_idx=None, mamba_pool_idx=None, mamba_ping_pong_track_buffer=None,
            is_chunked=0, kv_committed_len=0, kv_allocated_len=0, retraction_count=0, input_embeds=None,
            origin_input_ids=list(range(n_in)), output_ids=list(range(n_out)), seqlen=n_in + n_out,
        )

    def _admit(self, rtp, alloc, req):
        """= DecodePreallocQueue._pre_alloc for page_size 1 (fill_len = seqlen - 1)."""
        rtp.alloc([req])
        fill = len(req.origin_input_ids) + max(len(req.output_ids) - 1, 0)
        loc = alloc.alloc(fill)
        rtp.write((req.req_pool_idx, slice(0, len(loc))), loc.to(self.torch.int32))
        req.kv_committed_len = req.kv_allocated_len = fill
        return loc

    def _fill_state(self, rtp, kv, req, loc, seed):
        g = self.torch.Generator().manual_seed(seed)
        mc = rtp.mamba_pool.mamba_cache
        for c in mc.conv:
            c[:, req.mamba_pool_idx] = self.torch.randn(c[:, req.mamba_pool_idx].shape, generator=g).to(c.dtype)
        mc.temporal[:, req.mamba_pool_idx] = self.torch.randn(mc.temporal[:, req.mamba_pool_idx].shape, generator=g)
        for buf in (kv.full_kv_pool.k_buffer, kv.full_kv_pool.v_buffer):
            for layer in buf:
                layer[loc.long()] = self.torch.randn(layer[loc.long()].shape, generator=g).to(layer.dtype)

    def _snap(self, rtp, kv, req, loc):
        mc = rtp.mamba_pool.mamba_cache
        return ([c[:, req.mamba_pool_idx].clone() for c in mc.conv], mc.temporal[:, req.mamba_pool_idx].clone(),
                [l[loc.long()].clone() for l in kv.full_kv_pool.k_buffer],
                [l[loc.long()].clone() for l in kv.full_kv_pool.v_buffer])

    def _assert_snap_equal(self, a, b, equal=True):
        torch = self.torch
        flat = lambda s: list(s[0]) + [s[1]] + list(s[2]) + list(s[3])  # noqa: E731
        same = all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(flat(a), flat(b)))
        self.assertEqual(same, equal)

    def _retract_resume(self, mamba_layers, offload=None, load=None):
        """Decode-mode release_req order: offload -> release_kv_cache (no tree) -> reset_for_retract;
        another request then takes and dirties the freed slots; resume = _pre_alloc + load_kv_cache."""
        E = self.E
        offload = offload or E.sb.Req.offload_kv_cache
        load = load or E.sb.Req.load_kv_cache
        rtp, kv, alloc = self._pools(mamba_layers)
        req = self._req("victim", 5, 3)
        loc = self._admit(rtp, alloc, req)
        self._fill_state(rtp, kv, req, loc, seed=1)
        before = self._snap(rtp, kv, req, loc)
        offload(req, rtp, alloc)
        # release_kv_cache for a non-radix tree: free tokens, Mamba slot, req slot
        alloc.free(rtp.req_to_token[req.req_pool_idx, : req.kv_committed_len].long())
        rtp.free_mamba_cache(req)
        rtp.free(req)
        E.sb.Req.reset_for_retract(req)
        self.assertIsNone(req.mamba_pool_idx)
        other = self._req("other", 6, 2)
        oloc = self._admit(rtp, alloc, other)
        self._fill_state(rtp, kv, other, oloc, seed=2)  # dirties whatever slots it got
        req.is_retracted = False
        loc2 = self._admit(rtp, alloc, req)  # zeroed Mamba slot (MambaPool.alloc)
        load(req, rtp, alloc)
        return before, self._snap(rtp, kv, req, loc2), req

    def test_hybrid_state_survives_retraction(self):
        before, after, req = self._retract_resume(mamba_layers=(0, 2))
        self._assert_snap_equal(before, after, True)
        self.assertFalse(hasattr(req, "mamba_state_cpu"))
        self.assertFalse(hasattr(req, "kv_cache_cpu"))

    def test_zero_mamba_layer_variant_round_trips(self):  # a31: NemotronH pool with 0 Mamba layers
        before, after, _ = self._retract_resume(mamba_layers=())
        self.assertEqual(before[1].numel(), 0)
        self._assert_snap_equal(before, after, True)

    def test_mutant_kv_only_offload_loses_mamba_state(self):
        """Lesson 53: the round-trip check must FAIL on the reverted Req hunk (KV copied, Mamba slot not)."""
        def kv_only_offload(self_, rtp, alloc):
            idx = rtp.req_to_token[self_.req_pool_idx, : self_.seqlen - 1]
            self_.kv_cache_cpu = alloc.get_cpu_copy(idx)

        def kv_only_load(self_, rtp, alloc):
            idx = rtp.req_to_token[self_.req_pool_idx, : self_.seqlen - 1]
            alloc.load_cpu_copy(self_.kv_cache_cpu, idx)
            del self_.kv_cache_cpu

        before, after, _ = self._retract_resume((0, 2), kv_only_offload, kv_only_load)
        self._assert_snap_equal(before, after, False)
        self.assertTrue(all(self.torch.count_nonzero(c) == 0 for c in after[0]))  # fresh zeroed slot

    def test_mamba_pool_round_trip_direct(self):
        rtp, _, _ = self._pools((0, 1, 2))
        mp_ = rtp.mamba_pool
        idx = mp_.alloc(2)
        for c in mp_.mamba_cache.conv:
            c[:, idx] = 1.0
        mp_.mamba_cache.temporal[:, idx] = 2.0
        saved = mp_.get_cpu_copy(idx)
        for c in mp_.mamba_cache.conv:
            c[:, idx] = 0.0
        mp_.mamba_cache.temporal[:, idx] = 0.0
        mp_.load_cpu_copy(saved, idx)
        self.assertTrue(all(bool((c[:, idx] == 1.0).all()) for c in mp_.mamba_cache.conv))
        self.assertTrue(bool((mp_.mamba_cache.temporal[:, idx] == 2.0).all()))

    def test_kv_pool_no_longer_raises(self):
        _, kv, _ = self._pools((0,))
        idx = self.torch.tensor([1, 2, 3])
        cpu = kv.get_cpu_copy(idx)
        kv.load_cpu_copy(cpu, idx)
        self.assertEqual(len(cpu), len(kv.full_kv_pool.k_buffer))

    # ---- settle helper ----------------------------------------------------------------------
    def _sched(self, mode=None, overlap=True, pp=1, mamba=True, queued=2):
        DM = self.E.sc.DisaggregationMode
        log = []
        s = types.SimpleNamespace(
            disaggregation_mode=DM.DECODE if mode is None else mode, enable_overlap=overlap,
            server_args=types.SimpleNamespace(pp_size=pp),
            req_to_token_pool=types.SimpleNamespace(mamba_pool=object() if mamba else None),
            result_queue=collections.deque((f"b{i}", f"r{i}") for i in range(queued)),
            last_batch="last", forward_ct=1, log=log,
        )
        s.process_batch_result = lambda b, r: log.append(("process", b, r))
        return s

    def _batch(self, mem_ok, empty_after=False, log=None):
        log = log if log is not None else []
        b = types.SimpleNamespace(batch_is_full=True, log=log, _empty=False)
        b.check_decode_mem = lambda selected_indices=None: log.append(("check",)) or mem_ok
        def _filter(**kw):
            log.append(("filter", kw))
            b._empty = empty_after
        b.filter_batch = _filter
        b.is_empty = lambda: b._empty
        return b

    def test_gates_are_side_effect_free(self):
        DM = self.E.sc.DisaggregationMode
        settle = getattr(self.E.sc, MARK)
        for kw in (dict(mode=DM.NULL), dict(mode=DM.PREFILL), dict(overlap=False), dict(pp=2),
                   dict(mamba=False), dict(queued=0)):
            s, b = self._sched(**kw), self._batch(mem_ok=False)
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                self.assertFalse(settle(s, b))
                self.assertEqual(s.log, [])
                self.assertEqual(b.log, [])  # check_decode_mem not even called
                self.assertEqual(s.last_batch, "last")
                self.assertEqual(len(s.result_queue), kw.get("queued", 2))
        s, b = self._sched(), self._batch(mem_ok=True)
        with mock.patch.object(self.E.sc, "TEST_RETRACT", False):
            self.assertFalse(settle(s, b))
        self.assertEqual((s.log, s.last_batch, len(s.result_queue)), ([], "last", 2))

    def test_drains_in_order_when_retracting(self):
        settle = getattr(self.E.sc, MARK)
        s, b = self._sched(), self._batch(mem_ok=False)
        with mock.patch.object(self.E.sc, "TEST_RETRACT", False):
            self.assertFalse(settle(s, b))
        self.assertEqual(s.log, [("process", "b0", "r0"), ("process", "b1", "r1")])
        self.assertIsNone(s.last_batch)
        self.assertEqual(len(s.result_queue), 0)
        self.assertIn(("filter", {"v1_spec_info_filtered": True}), b.log)
        # TEST_RETRACT tick with enough memory also settles; an emptied batch returns True
        s, b = self._sched(), self._batch(mem_ok=True, empty_after=True)
        with mock.patch.object(self.E.sc, "TEST_RETRACT", True), \
                mock.patch.object(self.E.sc, "TEST_RETRACT_INTERVAL", 1):
            self.assertTrue(settle(s, b))
        self.assertFalse(b.batch_is_full)
        self.assertEqual(len(s.log), 2)

    def test_update_running_batch_settles_before_retract(self):
        """The real Scheduler.update_running_batch: queued result processed BEFORE retract_decode."""
        sc = self.E.sc
        events = []
        s = self._sched()
        s.process_batch_result = lambda b_, r_: events.append("process")
        s.enable_hierarchical_cache = False
        s.token_to_kv_pool_allocator = types.SimpleNamespace(available_size=lambda: 0)
        s.new_token_ratio, s.new_token_ratio_decay, s.min_new_token_ratio = 0.5, 0.1, 0.1
        s.enable_metrics = False
        s.enable_hisparse = False
        s._add_request_to_queue = lambda req, is_retracted=False: events.append("requeue")
        b = self._batch(mem_ok=False)
        b.batch_size = lambda: 2
        b.retract_decode = lambda server_args: (events.append("retract") or (["req"], 0.5, []))
        b.prepare_for_decode = lambda: events.append("prepare")
        with mock.patch.object(sc, "TEST_RETRACT", False):
            sc.Scheduler.update_running_batch(s, b)
        self.assertEqual(events, ["process", "process", "retract", "requeue", "prepare"])
        # unified (NULL) server: no settle, pristine order
        events.clear()
        s2 = self._sched(mode=sc.DisaggregationMode.NULL)
        s2.__dict__.update({k: v for k, v in s.__dict__.items() if k not in s2.__dict__ or k in (
            "process_batch_result", "enable_hierarchical_cache", "token_to_kv_pool_allocator")})
        s2.disaggregation_mode = sc.DisaggregationMode.NULL
        s2.result_queue = collections.deque([("b0", "r0")])
        b2 = self._batch(mem_ok=False)
        b2.batch_size, b2.retract_decode, b2.prepare_for_decode = b.batch_size, b.retract_decode, b.prepare_for_decode
        with mock.patch.object(sc, "TEST_RETRACT", False):
            sc.Scheduler.update_running_batch(s2, b2)
        self.assertEqual(events, ["retract", "requeue", "prepare"])
        self.assertEqual(len(s2.result_queue), 1)


if __name__ == "__main__":
    unittest.main()
