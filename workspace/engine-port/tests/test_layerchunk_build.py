"""Build wiring of the layerchunk opt-in (sync_engine_tree.sh PDMUX_LAYERCHUNK_ENGINE), on scratch copies of the local tree.

  unset / 0       tree bytes unchanged, no module, no label; ENGINE_DIGEST equal to the parent commit's sync script output
  1               module installed, both patches applied, label = 5 lines with the right sha256s, idempotent
  1 + preempt     both opt-ins: scheduler.py bytes == applying the two scheduler patches in the OTHER order (fuzz 0)
  off afterwards  rc 5 (also when only one of the three pieces is present); any other value rc 2
  reverse         reversing both patches restores the pristine bytes; manifest stays 30 entries
  fuzz 0          both layerchunk patches are applied with --fuzz=0 (review r1 m3): a drifted context line that default fuzz
                  would absorb makes the sync FAIL; both orders with the preempt patch apply with --fuzz=0

Skipped without a local engine tree (the default build is expected there).  CPU only; no GPU, no performance claim.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ENG = Path(__file__).resolve().parents[1]
REPO = ENG.parents[1]
SYNC = ENG / "scripts" / "bootstrap" / "sync_engine_tree.sh"
DIGEST = ENG / "scripts" / "bootstrap" / "engine_digest.py"
MOD_PY = ENG / "src" / "multiplex" / "layerchunk.py"
SCHED_PATCH = ENG / "src" / "patches" / "layerchunk_scheduler.patch"
TPW_PATCH = ENG / "src" / "patches" / "layerchunk_tp_worker.patch"
PB_PATCH = ENG / "src" / "patches" / "preempt_pb_scheduler.patch"
RUNTIME = Path(os.environ.get("SGLANG_ENGINE_DEV") or os.path.join(
    os.environ.get("PDMUX_ROOT", str(Path(__file__).resolve().parents[4])), "sglang_engine_dev", "python"))
SCHED_REL = "sglang/srt/managers/scheduler.py"
TPW_REL = "sglang/srt/managers/tp_worker.py"
MOD_REL = "sglang/srt/multiplex/layerchunk.py"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _have_tree():
    return (RUNTIME / SCHED_REL).exists() and shutil.which("patch") is not None


class TestStaticWiring(unittest.TestCase):
    def test_sync_block(self):
        t = SYNC.read_text()
        self.assertIn('layerchunk_engine="${PDMUX_LAYERCHUNK_ENGINE:-0}"', t)
        arm = t.split('case "${layerchunk_engine}" in', 1)[1].split("esac", 1)[0]
        one, rest = arm.split("  0)", 1)
        self.assertIn('patch --forward --batch --fuzz=0 -p1 -d "${runtime_python}" < "${layerchunk_sched_patch}"', one)
        self.assertIn('patch --forward --batch --fuzz=0 -p1 -d "${runtime_python}" < "${layerchunk_tpw_patch}"', one)
        self.assertEqual(one.count("patch --forward"), 2)
        self.assertNotIn("patch --forward", rest)
        self.assertIn("exit 5", rest)
        # after the preempt block; not in the default install loop nor in the 30-entry manifest
        self.assertLess(t.index('case "${preempt_engine}" in'), t.index('case "${layerchunk_engine}" in'))
        loop = t.split("for source in", 1)[1].split("done", 1)[0]
        self.assertNotIn("layerchunk", loop)
        block = t.split("sha256sum \\\n", 1)[1].split('> "${manifest_tmp}"', 1)[0]
        self.assertNotIn("layerchunk", block)
        self.assertNotIn("tp_worker", block)
        inst = ENG / "scripts/vessl/install_runtime.sh"
        if inst.exists():                 # its bytes are sealed elsewhere; the build flag reaches sync through the env
            self.assertNotIn("PDMUX_LAYERCHUNK", inst.read_text())


@unittest.skipUnless(_have_tree(), "no local engine tree")
class TestBuildOptIn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        txt = (RUNTIME / SCHED_REL).read_text()
        if "maybe_create_layerchunk_controller" in txt or "maybe_create_preempt_controller" in txt:
            raise unittest.SkipTest("installed tree is an opt-in build")
        cls.base = Path(tempfile.mkdtemp())
        shutil.copytree(RUNTIME, cls.base / "python", symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
        cls.pristine = {rel: (cls.base / "python" / rel).read_bytes() for rel in (SCHED_REL, TPW_REL)}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.base, ignore_errors=True)

    def _tree(self):
        d = Path(tempfile.mkdtemp())
        shutil.copytree(self.base / "python", d / "python", symlinks=True)
        self.addCleanup(shutil.rmtree, d, True)
        return d

    def _sync(self, tree, lc=None, pb=None, script=SYNC):
        env = {k: v for k, v in os.environ.items() if not k.startswith("PDMUX_")}
        env.update(SGLANG_ENGINE_DEV=str(tree / "python"), PDMUX_SYNC_LOCK=str(tree / "lock"))
        if lc is not None:
            env["PDMUX_LAYERCHUNK_ENGINE"] = lc
        if pb is not None:
            env["PDMUX_PREEMPT_ENGINE"] = pb
        return subprocess.run(["bash", str(script), str(tree / "m.sha256")], env=env, capture_output=True, text=True)

    def _digest(self, manifest):
        r = subprocess.run(["python3", str(DIGEST), "digest", "--manifest", str(manifest)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.strip()

    def _parent_sync_script(self):
        """The newest committed sync script WITHOUT the layerchunk block (the one before the layerchunk commits; it may be
        several commits back once the block itself is revised), placed so that its track_root sees this checkout's src/."""
        rel = "workspace/engine-port/scripts/bootstrap/sync_engine_tree.sh"
        r = subprocess.run(["git", "-C", str(REPO), "log", "--format=%H", "--", rel], capture_output=True, text=True)
        cur = None
        for h in r.stdout.split():
            c = subprocess.run(["git", "-C", str(REPO), "show", f"{h}:{rel}"], capture_output=True, text=True)
            if c.returncode == 0 and "layerchunk" not in c.stdout:
                cur = c
                break
        if cur is None:
            self.skipTest("pre-layerchunk sync script not found in git")
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        (root / "scripts/bootstrap").mkdir(parents=True)
        (root / "src").symlink_to(ENG / "src")
        p = root / "scripts/bootstrap/sync_engine_tree.sh"
        p.write_text(cur.stdout)
        p.chmod(0o755)                    # the flock wrapper re-executes the script itself
        return p

    def test_off_changes_nothing(self):
        for val in (None, "0"):
            t = self._tree()
            r = self._sync(t, val)
            self.assertEqual(r.returncode, 0, r.stderr)
            for rel, b in self.pristine.items():
                self.assertEqual((t / "python" / rel).read_bytes(), b, rel)
            self.assertFalse((t / "python" / MOD_REL).exists())
            self.assertFalse((t / "m.sha256.layerchunk_engine").exists())
            self.assertEqual(len((t / "m.sha256").read_text().splitlines()), 30)

    def test_off_digest_equals_parent_script(self):
        t1, t2 = self._tree(), self._tree()
        self.assertEqual(self._sync(t1).returncode, 0)
        r = self._sync(t2, script=self._parent_sync_script())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self._digest(t1 / "m.sha256"), self._digest(t2 / "m.sha256"))
        # and with the preempt opt-in on, too (the layerchunk block must not disturb it)
        t3, t4 = self._tree(), self._tree()
        self.assertEqual(self._sync(t3, pb="1").returncode, 0)
        self.assertEqual(self._sync(t4, pb="1", script=self._parent_sync_script()).returncode, 0)
        self.assertEqual(self._digest(t3 / "m.sha256"), self._digest(t4 / "m.sha256"))
        self.assertEqual((t3 / "m.sha256.preempt_engine").read_text(), (t4 / "m.sha256.preempt_engine").read_text())

    def test_on_label_idempotent_refusals_reverse(self):
        t = self._tree()
        r = self._sync(t, "1")
        self.assertEqual(r.returncode, 0, r.stderr)
        sched = (t / "python" / SCHED_REL).read_text()
        self.assertIn("maybe_create_layerchunk_controller", sched)
        self.assertNotIn("maybe_create_preempt_controller", sched)
        self.assertEqual((t / "python" / MOD_REL).read_bytes(), MOD_PY.read_bytes())
        self.assertIn("PDMUX layerchunk: resume after another forward", (t / "python" / TPW_REL).read_text())
        lab = dict(l.split("=", 1) for l in (t / "m.sha256.layerchunk_engine").read_text().splitlines())
        self.assertEqual(lab, {"layerchunk_engine": "1", "scheduler_patch_sha256": _sha(SCHED_PATCH),
                               "tp_worker_patch_sha256": _sha(TPW_PATCH), "layerchunk_sha256": _sha(MOD_PY),
                               "tp_worker_sha256": _sha(t / "python" / TPW_REL)})
        self.assertEqual(len((t / "m.sha256").read_text().splitlines()), 30)
        before = {rel: (t / "python" / rel).read_bytes() for rel in (SCHED_REL, TPW_REL)}
        self.assertEqual(self._sync(t, "1").returncode, 0)                    # idempotent
        for rel, b in before.items():
            self.assertEqual((t / "python" / rel).read_bytes(), b)
        self.assertEqual(self._sync(t, None).returncode, 5)
        self.assertEqual(self._sync(t, "0").returncode, 5)
        self.assertEqual(self._sync(t, "2").returncode, 2)
        for p in (SCHED_PATCH, TPW_PATCH):
            rr = subprocess.run(["patch", "--reverse", "--batch", "--fuzz=0", "-p1", "-d", str(t / "python")],
                                input=p.read_bytes(), capture_output=True)
            self.assertEqual(rr.returncode, 0, rr.stdout)
        for rel, b in self.pristine.items():
            self.assertEqual((t / "python" / rel).read_bytes(), b, rel)
        # module still present -> off is still refused
        self.assertEqual(self._sync(t, None).returncode, 5)
        (t / "python" / MOD_REL).unlink()
        self.assertEqual(self._sync(t, None).returncode, 0)

    def test_each_piece_alone_is_refused_when_off(self):
        t = self._tree()
        (t / "python" / MOD_REL).write_bytes(MOD_PY.read_bytes())
        self.assertEqual(self._sync(t, None).returncode, 5)
        t = self._tree()
        rr = subprocess.run(["patch", "--forward", "--batch", "-p1", "-d", str(t / "python")], input=TPW_PATCH.read_bytes(),
                            capture_output=True)
        self.assertEqual(rr.returncode, 0)
        self.assertEqual(self._sync(t, "0").returncode, 5)
        t = self._tree()
        rr = subprocess.run(["patch", "--forward", "--batch", "-p1", "-d", str(t / "python")], input=SCHED_PATCH.read_bytes(),
                            capture_output=True)
        self.assertEqual(rr.returncode, 0)
        self.assertEqual(self._sync(t, None).returncode, 5)

    def test_fuzz0_refuses_a_drifted_tree(self):
        # drift: the outermost leading context line of the first hunk (a comment) -- default fuzz would absorb it
        drift_old = "    # default so `run_batch` can read it unconditionally even on code paths\n"
        t = self._tree()
        sp_ = t / "python" / SCHED_REL
        txt = sp_.read_text()
        self.assertEqual(txt.count(drift_old), 1)
        sp_.write_text(txt.replace(drift_old, "    # default so run_batch can read it unconditionally on code paths\n"))
        drifted = sp_.read_bytes()
        r = self._sync(t, "1")
        self.assertNotEqual(r.returncode, 0)
        # the reverted mutation (default fuzz) WOULD have applied the patch to this drifted tree
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        (d / SCHED_REL).parent.mkdir(parents=True)
        (d / SCHED_REL).write_bytes(drifted)
        rr = subprocess.run(["patch", "--forward", "--batch", "-p1", "-d", str(d)], input=SCHED_PATCH.read_bytes(),
                            capture_output=True)
        self.assertEqual(rr.returncode, 0, rr.stdout)
        self.assertIn(b"fuzz", rr.stdout)

    def test_both_orders_with_preempt_fuzz0(self):
        outs = []
        for order in ((PB_PATCH, SCHED_PATCH), (SCHED_PATCH, PB_PATCH)):
            d = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, d, True)
            (d / SCHED_REL).parent.mkdir(parents=True)
            (d / SCHED_REL).write_bytes(self.pristine[SCHED_REL])
            for p in order:
                rr = subprocess.run(["patch", "--forward", "--batch", "--fuzz=0", "-p1", "-d", str(d)],
                                    input=p.read_bytes(), capture_output=True)
                self.assertEqual(rr.returncode, 0, rr.stdout)
            outs.append((d / SCHED_REL).read_bytes())
        self.assertEqual(outs[0], outs[1])
        # tp_worker patch alone, fuzz 0
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        (d / TPW_REL).parent.mkdir(parents=True)
        (d / TPW_REL).write_bytes(self.pristine[TPW_REL])
        rr = subprocess.run(["patch", "--forward", "--batch", "--fuzz=0", "-p1", "-d", str(d)], input=TPW_PATCH.read_bytes(),
                            capture_output=True)
        self.assertEqual(rr.returncode, 0, rr.stdout)

    def test_both_opt_ins_commute(self):
        t = self._tree()
        r = self._sync(t, "1", pb="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        both = (t / "python" / SCHED_REL).read_bytes()
        self.assertIn(b"maybe_create_preempt_controller", both)
        self.assertIn(b"maybe_create_layerchunk_controller", both)
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        (d / SCHED_REL).parent.mkdir(parents=True)
        (d / SCHED_REL).write_bytes(self.pristine[SCHED_REL])
        for p in (SCHED_PATCH, PB_PATCH):                                    # the other order, no fuzz
            rr = subprocess.run(["patch", "--forward", "--batch", "--fuzz=0", "-p1", "-d", str(d)], input=p.read_bytes(),
                                capture_output=True)
            self.assertEqual(rr.returncode, 0, rr.stdout)
        self.assertEqual((d / SCHED_REL).read_bytes(), both)
        self.assertTrue((t / "m.sha256.preempt_engine").exists() and (t / "m.sha256.layerchunk_engine").exists())
        # with both on, switching only layerchunk off is refused; the preempt label is untouched by that refusal
        self.assertEqual(self._sync(t, None, pb="1").returncode, 5)


if __name__ == "__main__":
    unittest.main()
