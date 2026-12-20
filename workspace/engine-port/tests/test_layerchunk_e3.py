"""CPU gate for layerchunk E3 option (A) (src/multiplex/layerchunk.py, DESIGN_E3a_2026-12-21.html).

NO GPU.  Nothing here says the layer-boundary decision helps or is numerically neutral.  What is pinned (each check has a
mutant it must FAIL on, lesson 53; the mutants are run by TestMutants at the end):

  A. Configuration: DECODE_GATE needs E3_CONFIG, LEAD 0/1, no FORCE, no mutation switch; E3_CONFIG without DECODE_GATE is
     refused; every config key is required (no default), unknown keys / non-finite / negative values / bad schema / status
     refuse; preempt PB / GATE combinable with E1 / E3, COST / COST_LOG / ITER_SYNC never, any preempt flag with FORCE never;
     boot (validate): model pattern, live preempt tpot, s_max < tpot, preempt flag without a controller.
  B. Pure decision function: cell time per layer type, rho only after another forward, join term only before the final cell,
     Q bound by LEAD, decode_urgent reused unchanged (theta passed, `lost` mutated); reduction at K = 1 to the sealed
     preempt_pb.cost_block / cost_theta_g with the FLOP-prior config (make_e3_prior_config.py).
  C. Flags off: with DECODE_GATE unset the module behaves, event for event and record for record, as the parent commit's
     layerchunk.py (E1 / E2 / LEAD / LOG scenarios on the test_layerchunk World).
  D. Combination with the SEALED preempt_pb (its real admission code, AST-cut with its patch, on the test_preempt_pb World,
     extended here with cells): plan 56 + E3 never decides (no interior boundary) and preempt_pb's decisions and records are
     identical to the preempt-only run (Pb, N6, Pd); E1 (cuts, no E3) keeps preempt decisions identical; E3 with cuts + Pb /
     N6 / Pd: every request finishes, the world invariants hold after every step, preempt hooks never run while a chunk is
     in flight, the parked request is never in the in-flight batch, the gate's `lost` set is shared (GATE on).
  FAKE-BOUND: the condensed event loop of the World (stash / admission / cell / decode), time advance, the decode step.
"""
from __future__ import annotations

import enum as _enum
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ENG = HERE.parent
REPO = ENG.parents[1]
MOD_PY = ENG / "src" / "multiplex" / "layerchunk.py"
PB_PY = ENG / "src" / "multiplex" / "preempt_pb.py"
PRIOR_PY = ENG / "scripts" / "layerchunk" / "make_e3_prior_config.py"
PRIOR_JSON = ENG / "results" / "layerchunk_e3" / "layerchunk_e3_config_nano_prior_2026-12-21.json"
PB_COST_JSON = ENG / "results" / "preempt_engine" / "preempt_config_nano_costgate_2026-12-18.json"
PARENT = "bcbb2721"
NANO = "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lc = _load("layerchunk_e3_under_test", MOD_PY)
pp = _load("preempt_pb_for_e3_test", PB_PY)
TL = _load("test_layerchunk_for_e3", HERE / "test_layerchunk.py")
TP = _load("test_preempt_pb_for_e3", HERE / "test_preempt_pb.py")
PRIOR = _load("make_e3_prior_config_for_test", PRIOR_PY)

_MUT_DIR = Path(tempfile.mkdtemp(prefix="lc_e3_mut_"))
_MUT_N = [0]


def mutant(old, new, count=1):
    """layerchunk.py with `old` replaced by `new` (must occur exactly `count` times), loaded next to the real preempt_pb.py."""
    src = MOD_PY.read_text()
    if src.count(old) != count:
        raise AssertionError(f"mutation anchor found {src.count(old)} times: {old[:80]!r}")
    _MUT_N[0] += 1
    d = _MUT_DIR / f"m{_MUT_N[0]}"
    d.mkdir()
    (d / "layerchunk.py").write_text(src.replace(old, new))
    shutil.copy(PB_PY, d / "preempt_pb.py")
    return _load(f"layerchunk_mutant_{_MUT_N[0]}", d / "layerchunk.py")


def prior_mutant(old, new):
    src = PRIOR_PY.read_text()
    assert src.count(old) == 1, old
    d = _MUT_DIR / f"p{_MUT_N[0]}"
    _MUT_N[0] += 1
    d.mkdir()
    p = d / "make_e3_prior_config.py"
    p.write_text(src.replace(old, new))
    sys.path.insert(0, str(ENG / "scripts" / "costmodel"))
    try:
        spec = importlib.util.spec_from_file_location(f"prior_mut_{_MUT_N[0]}", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        sys.path.remove(str(ENG / "scripts" / "costmodel"))
    return m


def must_fail(test, check, *a):
    """A check run on a mutant must raise AssertionError (anything else = the mutant is not the one meant)."""
    try:
        check(*a)
    except AssertionError:
        return
    test.fail(f"{check.__name__} passed on its mutant")


# ------------------------------------------------------------------------------------------------ config fixtures
def e3_json(**over):
    js = json.loads(PRIOR_JSON.read_text())
    for k, v in over.items():
        js[k] = v
    return js


def write_json(js):
    d = tempfile.mkdtemp()
    p = Path(d) / "e3.json"
    p.write_text(json.dumps(js))
    return str(p)


def e3_env(js=None, **kw):
    env = {"PDMUX_LAYERCHUNK": "1", "PDMUX_LAYERCHUNK_DECODE_GATE": "1",
           "PDMUX_LAYERCHUNK_E3_CONFIG": write_json(js if js is not None else e3_json()), "PDMUX_LAYERCHUNK_LEAD": "0",
           "PDMUX_LAYERCHUNK_PLAN": "14,28,42"}
    for k, v in kw.items():
        key = k.upper() if k.upper().startswith("PDMUX_") else "PDMUX_LAYERCHUNK_" + k.upper()
        if v is None:
            env.pop(key, None)
        else:
            env[key] = str(v)
    return env


def flat_model(L=56, kappa=1e-3 / 56, a0=0.02, tpot=0.0690275, omega=0.0, r0=0.0, r1=0.0, lam=0.0, eta=0.0, q_mode="bound",
               lt=None, margin=1.1, a1=0.0, a2=0.0):
    lt = lt or "M" * L
    types = sorted(set(lt))
    return {"_status": "prior", "schema": "layerchunk_e3_config/v1", "layer_types": lt,
            "cell_model": {"kappa_s_per_tok": {t: kappa for t in types}, "lambda_A_s_per_tok2": lam,
                           "eta_s": {t: eta for t in types}},
            "omega_s": omega, "rho": {"r0_s": r0, "r1_s_per_prefix_tok": r1}, "q_mode": q_mode,
            "decode_model": {"a0_s": a0, "a1_s_per_req": a1, "a2_s_per_tok": a2}, "cost_margin": margin, "tpot_s": tpot}


# ================================================================================================ A. configuration
def check_config_refusals(m):
    bad = [
        e3_env(e3_config=None),                                 # DECODE_GATE without config
        e3_env(lead=None), e3_env(lead="2"),                    # LEAD unset / > 1
        e3_env(force="all:28:1"),                               # FORCE exclusive
        e3_env(mut_no_stash_skip="1", mutation_gate="1"),       # mutation switch
        e3_env(decode_gate=None),                               # E3_CONFIG without DECODE_GATE
        e3_env(decode_gate="2"),
    ]
    for env in bad:
        try:
            m.LayerChunkConfig.from_env(env)
        except ValueError:
            continue
        except Exception as e:
            raise AssertionError(f"{env}: {e!r} instead of ValueError")
        raise AssertionError(f"accepted {env}")


def check_config_keys_required(m):
    base = e3_json()
    cases = []
    for k in list(base):
        if not k.startswith("_"):
            js = dict(base)
            del js[k]
            cases.append(("missing " + k, js))
    for sub, key in (("cell_model", "eta_s"), ("cell_model", "lambda_A_s_per_tok2"), ("rho", "r1_s_per_prefix_tok"),
                     ("decode_model", "a2_s_per_tok")):
        js = json.loads(json.dumps(base))
        del js[sub][key]
        cases.append((f"missing {sub}.{key}", js))
    js = json.loads(json.dumps(base))
    del js["cell_model"]["kappa_s_per_tok"]["*"]
    cases.append(("kappa without the attention type", js))
    js = json.loads(json.dumps(base))
    js["cell_model"]["kappa_s_per_tok"]["E"] = 1.0
    cases.append(("kappa type not in layer_types", js))
    cases += [("unknown key", dict(base, omega=0.0)), ("schema", dict(base, schema="v0")),
              ("status", dict(base, _status="guess")), ("no status", {k: v for k, v in base.items() if k != "_status"}),
              ("q_mode", dict(base, q_mode="exact")), ("omega NaN", dict(base, omega_s=float("nan"))),
              ("omega inf", dict(base, omega_s=float("inf"))), ("omega < 0", dict(base, omega_s=-1e-3)),
              ("omega str", dict(base, omega_s="0")), ("omega bool", dict(base, omega_s=False)),
              ("margin 0", dict(base, cost_margin=0)), ("tpot 0", dict(base, tpot_s=0.0)),
              ("layer_types empty", dict(base, layer_types=""))]
    for what, js in cases:
        p = write_json(js)
        try:
            m.LayerChunkConfig.from_env(e3_env(e3_config=p))
        except ValueError:
            continue
        except Exception as e:
            raise AssertionError(f"{what}: {e!r} instead of ValueError")
        raise AssertionError(f"accepted config with {what}")
    for p in ("/nonexistent/e3.json",):
        try:
            m.LayerChunkConfig.from_env(e3_env(e3_config=p))
        except (ValueError, OSError):
            continue
        raise AssertionError("accepted a missing file")
    try:
        nj = tempfile.mkdtemp() + "/x.json"
        Path(nj).write_text("{not json")
        m.LayerChunkConfig.from_env(e3_env(e3_config=nj))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted non-JSON")


def check_preempt_env_rules(m):
    ok = [{"PDMUX_PREEMPT_PB": "1"}, {"PDMUX_PREEMPT_GATE": "1"}, {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_GATE": "1"}]
    for extra in ok:
        for env in (e3_env(), {"PDMUX_LAYERCHUNK": "1", "PDMUX_LAYERCHUNK_PLAN": "14,28,42"},
                    {"PDMUX_LAYERCHUNK": "1", "PDMUX_LAYERCHUNK_PLAN": "56"}):
            cfg = m.LayerChunkConfig.from_env(dict(env, **extra))
            assert cfg.preempt_envs == tuple(k for k in m.PREEMPT_RUNTIME_ENVS if k in extra), cfg.preempt_envs
    for pe in m.PREEMPT_REFUSED_ENVS:
        for env in (e3_env(), {"PDMUX_LAYERCHUNK": "1", "PDMUX_LAYERCHUNK_PLAN": "28"}):
            try:
                m.LayerChunkConfig.from_env(dict(env, **{pe: "1", "PDMUX_PREEMPT_GATE": "1"}))
            except ValueError:
                continue
            raise AssertionError(f"accepted {pe}")
    for pe in m.PREEMPT_COMBINABLE_ENVS:
        env = {"PDMUX_LAYERCHUNK": "1", "PDMUX_LAYERCHUNK_PLAN": "28", "PDMUX_LAYERCHUNK_FORCE": "all:28:1", pe: "1"}
        try:
            m.LayerChunkConfig.from_env(env)
        except ValueError:
            continue
        raise AssertionError(f"accepted FORCE + {pe}")


class TestConfig(unittest.TestCase):
    def test_refusals(self):
        check_config_refusals(lc)

    def test_keys_required(self):
        check_config_keys_required(lc)

    def test_preempt_env_rules(self):
        check_preempt_env_rules(lc)

    def test_prior_config_loads_and_is_marked(self):
        cfg = lc.LayerChunkConfig.from_env(e3_env())
        self.assertEqual(cfg.e3.status, "prior")
        self.assertEqual(cfg.e3.layer_types, NANO)
        self.assertEqual(cfg.echo()["e3"]["sha256"], __import__("hashlib").sha256(
            Path(e3_env()["PDMUX_LAYERCHUNK_E3_CONFIG"]).read_bytes()).hexdigest())
        self.assertIn("[유도]", json.loads(PRIOR_JSON.read_text())["_label"])
        # the shipped file is exactly what the generator writes from the sealed preempt config
        out = Path(tempfile.mkdtemp()) / "x.json"
        subprocess.run([sys.executable, str(PRIOR_PY), "--preempt-config",
                        "results/preempt_engine/preempt_config_nano_costgate_2026-12-18.json", "--out", str(out)],
                       cwd=str(ENG), check=True, capture_output=True)
        self.assertEqual(out.read_bytes(), PRIOR_JSON.read_bytes())

    def test_env_names_and_off(self):
        self.assertEqual(lc.ENV_DECODE_GATE, "PDMUX_LAYERCHUNK_DECODE_GATE")
        self.assertEqual(lc.ENV_E3_CONFIG, "PDMUX_LAYERCHUNK_E3_CONFIG")
        self.assertTrue(all(n.startswith("PDMUX_LAYERCHUNK_") for n in lc.RUNTIME_ENVS))
        self.assertEqual(lc.PREEMPT_RUNTIME_ENVS, (pp.ENV_PB, pp.ENV_GATE, pp.ENV_COST, pp.ENV_COST_LOG, pp.ENV_ITER_SYNC))
        with self.assertRaises(ValueError):        # E3 knobs without the runtime flag: never a silent stock run
            lc.LayerChunkConfig.from_env({"PDMUX_LAYERCHUNK_DECODE_GATE": "1"})
        with self.assertRaises(ValueError):
            lc.LayerChunkConfig.from_env({"PDMUX_LAYERCHUNK_E3_CONFIG": str(PRIOR_JSON)})
        c = lc.LayerChunkConfig.from_env({"PDMUX_LAYERCHUNK": "1", "PDMUX_LAYERCHUNK_PLAN": "28"})
        self.assertIsNone(c.e3)
        self.assertNotIn("e3", c.echo())
        self.assertNotIn("preempt_envs", c.echo())

    def test_e3_needs_preempt_module_in_the_tree(self):
        # build with PDMUX_LAYERCHUNK_ENGINE=1 alone: no sglang/srt/multiplex/preempt_pb.py next to layerchunk.py -> E3 refused
        d = _MUT_DIR / "lc_only"
        d.mkdir(exist_ok=True)
        shutil.copy(MOD_PY, d / "layerchunk.py")
        m = _load("layerchunk_lc_only_build", d / "layerchunk.py")
        cfg = m.LayerChunkConfig.from_env(e3_env())
        saved = sys.modules.pop("_layerchunk_preempt_pb", None)
        try:
            with self.assertRaises(ValueError):
                m.LayerChunkController(cfg, 56, events=TL.FakeEvents([]))
        finally:
            if saved is not None:
                sys.modules["_layerchunk_preempt_pb"] = saved
        # E1 / E2 on the same tree do not need it
        m.LayerChunkController(m.LayerChunkConfig.from_env({"PDMUX_LAYERCHUNK": "1", "PDMUX_LAYERCHUNK_PLAN": "28"}), 56)

    def test_layer_count_mismatch(self):
        cfg = lc.LayerChunkConfig.from_env(e3_env(flat_model(L=40)))
        with self.assertRaises(ValueError):
            lc.LayerChunkController(cfg, 56, events=TL.FakeEvents([]))


def e3_server(pattern=NANO, mrr=48, mtt=200000, pb=None, **over):
    s = TL.server(**over)
    s.model_config.hf_config = SimpleNamespace(hybrid_override_pattern=pattern)
    s.max_running_requests, s.max_total_num_tokens = mrr, mtt
    s._pdmux_pb = pb
    return s


def mk_pb(pb=True, gate=False, js=None, **kw):
    d = tempfile.mkdtemp()
    env = {"PDMUX_PREEMPT_CONFIG": TP.write_cfg(d, **(js or {}))}
    if pb:
        env["PDMUX_PREEMPT_PB"] = "1"
    if gate:
        env["PDMUX_PREEMPT_GATE"] = "1"
    for k, v in kw.items():
        env["PDMUX_PREEMPT_" + k.upper()] = str(v)
    return pp.PreemptController(pp.PreemptConfig.from_env(env), sink=None), env


def boot(m, env, s):
    cfg = m.LayerChunkConfig.from_env(env)
    ctl = m.LayerChunkController(cfg, 56, events=TL.FakeEvents([]))
    ctl.validate(s)
    return ctl


def check_boot_refusals(m):
    tpot = TP.SLO["tpot_s"]
    js = e3_json(tpot_s=tpot)
    boot(m, e3_env(js), e3_server())
    refused = [("pattern differs", e3_env(js), e3_server(pattern=NANO[::-1])),
               ("pattern unreadable", e3_env(js), e3_server(pattern=None)),
               ("s_max >= tpot", e3_env(js), e3_server(mrr=10 ** 6)),
               ("mrr unknown", e3_env(js), e3_server(mrr=None))]
    pbc, penv = mk_pb(pb=False, gate=True)
    refused.append(("preempt flag without controller", dict(e3_env(js), **{"PDMUX_PREEMPT_GATE": "1"}), e3_server()))
    refused.append(("controller without flag", e3_env(js), e3_server(pb=pbc)))
    pbc2, _ = mk_pb(pb=False, gate=True)
    refused.append(("tpot mismatch", dict(e3_env(e3_json(tpot_s=tpot * 2)), PDMUX_PREEMPT_GATE="1"), e3_server(pb=pbc2)))
    for what, env, s in refused:
        try:
            boot(m, env, s)
        except RuntimeError:
            continue
        except Exception as e:
            raise AssertionError(f"{what}: {e!r} instead of RuntimeError")
        raise AssertionError(f"booted with {what}")
    # COST-mode controller (env check bypassed): refused by validate as well
    cc = pp.PreemptController(pp.PreemptConfig.from_env({"PDMUX_PREEMPT_CONFIG": str(PB_COST_JSON),
                                                         "PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1"}), sink=None)
    cfg = m.LayerChunkConfig.from_env(dict(e3_env(e3_json(tpot_s=cc.cfg.tpot)), PDMUX_PREEMPT_GATE="1"))
    ctl = m.LayerChunkController(cfg, 56, events=TL.FakeEvents([]))
    try:
        ctl.validate(e3_server(pb=cc))
    except RuntimeError:
        pass
    else:
        raise AssertionError("booted with a COST preempt controller")
    # accepted: N6 with matching tpot -> lost shared; Pb only -> own set
    for pbf, gatef, shared in ((False, True, True), (True, False, False), (True, True, True)):
        c, _ = mk_pb(pb=pbf, gate=gatef)
        env = dict(e3_env(js))
        if pbf:
            env["PDMUX_PREEMPT_PB"] = "1"
        if gatef:
            env["PDMUX_PREEMPT_GATE"] = "1"
        ctl = boot(m, env, e3_server(pb=c))
        assert ctl.pb is c and ctl._lost_shared is shared, (pbf, gatef, ctl._lost_shared)
        assert ctl._e3_lost() is (c.lost if shared else ctl._lost_own)


class TestBoot(unittest.TestCase):
    def test_boot_refusals(self):
        check_boot_refusals(lc)

    def test_boot_record(self):
        recs = []
        js = e3_json(tpot_s=TP.SLO["tpot_s"])
        c, _ = mk_pb(pb=True, gate=True)
        cfg = lc.LayerChunkConfig.from_env(dict(e3_env(js), PDMUX_PREEMPT_PB="1", PDMUX_PREEMPT_GATE="1"))
        ctl = lc.LayerChunkController(cfg, 56, events=TL.FakeEvents([]), sink=recs.append)
        with self.assertLogs(lc.logger, "WARNING"):
            ctl.validate(e3_server(pb=c))
        b = recs[0]
        self.assertEqual(b["ev"], "boot")
        self.assertEqual(b["preempt"]["mode"], "Pd")
        self.assertEqual(b["e3"], {"lost_shared": True, "interior_boundaries": [1, 2, 3], "status": "prior"})
        self.assertEqual(b["config"]["e3"]["status"], "prior")
        self.assertEqual(b["config"]["preempt_envs"], ["PDMUX_PREEMPT_PB", "PDMUX_PREEMPT_GATE"])

    def test_e1_with_preempt_boots_e2_does_not(self):
        c, _ = mk_pb(pb=False, gate=True)
        ctl = boot(lc, {"PDMUX_LAYERCHUNK": "1", "PDMUX_LAYERCHUNK_PLAN": "14,28,42", "PDMUX_PREEMPT_GATE": "1"},
                   e3_server(pb=c))
        self.assertIs(ctl.pb, c)
        self.assertIsNone(ctl.e3)


# ================================================================================================ B. pure decision function
def model_of(js):
    return lc.E3Model.from_json(js)


def check_cell_time(m):
    js = flat_model(lt="M*-M", L=4, kappa=0.0)
    js["cell_model"]["kappa_s_per_tok"] = {"M": 1.0, "*": 10.0, "-": 100.0}
    js["cell_model"]["eta_s"] = {"M": 0.5, "*": 0.25, "-": 0.125}
    js["cell_model"]["lambda_A_s_per_tok2"] = 0.001
    mod = m.E3Model.from_json(js)
    cc = m.cell_coefs(mod, ((0, 2), (2, 4)))
    reqs = ((10, 3), (0, 5))
    # cell [0,2) = M + *: eta .75, kappa 11 * 8 tokens, attention 1 layer: .001 * ((13^2-10^2) + 25)
    assert math.isclose(m.cell_time(cc[0], reqs), 0.75 + 11 * 8 + 0.001 * (69 + 25)), m.cell_time(cc[0], reqs)
    assert math.isclose(m.cell_time(cc[1], reqs), 0.625 + 101 * 8), m.cell_time(cc[1], reqs)
    assert m.interior_boundaries(((0, 56),)) == ()
    assert m.interior_boundaries(((0, 14), (14, 28), (28, 56))) == (1, 2)


def _inp(m, **kw):
    d = dict(k=1, K=3, reqs=((100, 50),), joins=2, jctx=300, dirty=False, q_s=0.0, running=((10, 3), (20, 5)))
    d.update(kw)
    return m.LayerBoundaryInputs(**d)


def check_terms(m):
    js = flat_model(L=6, kappa=1e-3, omega=0.002, r0=0.003, r1=1e-5, a0=0.01, a1=0.001, a2=1e-6, margin=1.5)
    mod = m.E3Model.from_json(js)
    cc = m.cell_coefs(mod, ((0, 2), (2, 4), (4, 6)))
    t = m.layer_boundary_terms(mod, cc, _inp(m), pp)
    T1 = 2 * 1e-3 * 50
    s = 0.01 + 0.001 * 2 + 1e-6 * (13 + 25)
    assert math.isclose(t["T_k"], T1) and t["rho"] == 0.0 and math.isclose(t["B_L"], T1 + 0.002), t
    assert math.isclose(t["s"], s) and t["joins"] == 0 and t["join_s"] == 0 and not t["final_next"], t
    assert math.isclose(t["theta_L"], 1.5 * (T1 + 0.002 + s)), t
    t = m.layer_boundary_terms(mod, cc, _inp(m, dirty=True, q_s=0.05), pp)          # rho after another forward, Q added
    assert math.isclose(t["rho"], 0.003 + 1e-5 * 100) and math.isclose(t["B_L"], 0.05 + 0.004 + T1 + 0.002), t
    t = m.layer_boundary_terms(mod, cc, _inp(m, k=2), pp)                            # next cell is the final one: joins
    assert t["final_next"] and t["joins"] == 2 and t["jctx"] == 300, t
    assert math.isclose(t["theta_L"], 1.5 * (T1 + 0.002 + s + 0.001 * 2 + 1e-6 * 300)), t
    # Q bound
    assert m.q_backlog(0, "bound", False, 0.7, None) == 0.0
    assert m.q_backlog(1, "bound", False, 0.7, True) == 0.7
    assert m.q_backlog(1, "query", False, 0.7, True) == 0.0
    assert m.q_backlog(1, "query", False, 0.7, False) == 0.7
    assert m.q_backlog(1, "bound", True, 0.7, None) == 0.0                          # after a decode (synchronized)


def check_decide(m):
    js = flat_model(L=6, kappa=1e-3, a0=0.01)
    mod = m.E3Model.from_json(js)
    cc = m.cell_coefs(mod, ((0, 2), (2, 4), (4, 6)))
    cfg = m.SlackCfg(tpot=0.05)
    V = pp.View
    now = 10.0
    inp = _inp(m, running=((10, 3), (10, 3), (10, 3)))
    th = m.layer_boundary_terms(mod, cc, inp, pp)["theta_L"]
    # slack = ft + g * tpot - now
    views = [V("a", 0, 10, 0, 3, math.inf, now - 3 * 0.05 + th * 0.5),            # 0 <= slack < theta -> urgent
             V("b", 0, 10, 0, 3, math.inf, now - 3 * 0.05 - 0.01),                 # late -> lost
             V("c", 0, 10, 0, 3, math.inf, now - 3 * 0.05 + th * 2)]               # roomy
    lost = set()
    u, t = m.decide_layer_boundary(mod, cc, inp, views, now, lost, cfg, pp)
    assert u and lost == {"b"} and t["lost_before"] == 0 and t["lost_after"] == 1, (u, lost, t)
    assert math.isclose(t["min_slack"], th * 0.5), t
    u, t = m.decide_layer_boundary(mod, cc, inp, views[1:], now, lost, cfg, pp)
    assert not u, t
    lost2 = {"a"}                                                                    # a request already given up is not protected
    u, _ = m.decide_layer_boundary(mod, cc, inp, views[:1], now, lost2, cfg, pp)
    assert not u
    # identical to the sealed function with the same theta
    for seed in range(50):
        rng = random.Random(seed)
        vs = [V(f"r{i}", 0, 10, 0, rng.randrange(1, 9), math.inf, now - rng.uniform(0, 1)) for i in range(rng.randrange(1, 9))]
        l1, l2 = set(), set()
        u1, t1 = m.decide_layer_boundary(mod, cc, inp, vs, now, l1, cfg, pp)
        u2 = pp.decode_urgent(cfg, vs, now, l2, theta_g=t1["theta_L"])
        assert u1 == u2 and l1 == l2, seed
    for k in (0, 3):                                                                 # option (A): interior boundaries only
        try:
            m.decide_layer_boundary(mod, cc, _inp(m, k=k), views, now, set(), cfg, pp)
        except ValueError:
            continue
        except Exception as e:
            raise AssertionError(f"k={k}: {e!r}")
        raise AssertionError(f"decided at k={k}")


def _cost_pb_cfg():
    return pp.PreemptConfig.from_env({"PDMUX_PREEMPT_CONFIG": str(PB_COST_JSON), "PDMUX_PREEMPT_GATE": "1",
                                      "PDMUX_PREEMPT_COST": "1"})


def check_reduction_k1(m, prior_mod=None):
    """Plan 56 (K = 1) with the FLOP prior and eta = omega = rho = Q = 0: the one cell's time is the sealed cost_block term
    sum_r F(o_r + c_r) - F(o_r) and the threshold is the sealed cost_theta_g -- DESIGN_E3_formula sec 2.5."""
    pc = _cost_pb_cfg()
    pj = json.loads(PB_COST_JSON.read_text())
    js = (prior_mod or PRIOR).build(pj, "x")
    js.pop("_label")
    mod = m.E3Model.from_json(js)
    cells = lc.LayerPlan.parse("56").cells(56)
    cc = m.cell_coefs(mod, cells)
    assert m.interior_boundaries(cells) == ()
    rng = random.Random(7)
    for trial in range(200):
        n = rng.randrange(1, 5)
        reqs, room = [], 8192
        for i in range(n):
            c = rng.randrange(1, max(2, room // (n - i)))
            o = rng.choice([0, 0, rng.randrange(0, 120000)])
            reqs.append((o, c))
            room -= c
        reqs = tuple(reqs)
        ordered = [(f"r{i}", o + c, o) for i, (o, c) in enumerate(reqs)]
        B, joins, jctx = pp.cost_block(pc, None, ordered, None, False, 8192)
        T0 = m.cell_time(cc[0], reqs)
        assert math.isclose(T0, B, rel_tol=1e-9, abs_tol=1e-12), (trial, T0, B)
        running = tuple((rng.randrange(100, 9000), rng.randrange(1, 300)) for _ in range(rng.randrange(1, 20)))
        s = pp.cost_step(pc, running)
        inp = m.LayerBoundaryInputs(k=0, K=1, reqs=reqs, joins=joins, jctx=jctx, dirty=False, q_s=0.0, running=running)
        t = m.layer_boundary_terms(mod, cc, inp, pp)
        sealed = pp.cost_theta_g(pc, B, s, joins, jctx)
        assert math.isclose(t["theta_L"], sealed, rel_tol=1e-9), (trial, t["theta_L"], sealed)
        assert math.isclose(t["s"], s, rel_tol=1e-12)


class TestDecision(unittest.TestCase):
    def test_cell_time(self):
        check_cell_time(lc)

    def test_terms(self):
        check_terms(lc)

    def test_decide(self):
        check_decide(lc)

    def test_reduction_k1(self):
        check_reduction_k1(lc)


# ================================================================================================ C. flags off = parent commit
def _parent_module():
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{PARENT}:workspace/engine-port/src/multiplex/layerchunk.py"],
                             capture_output=True, check=True).stdout
    except Exception:
        return None
    d = _MUT_DIR / "parent"
    d.mkdir(exist_ok=True)
    (d / "layerchunk.py").write_bytes(src)
    return _load("layerchunk_parent_bcbb2721", d / "layerchunk.py")


PARENT_MOD = _parent_module()
OFF_ENVS = [{"PDMUX_LAYERCHUNK_PLAN": "56"}, {"PDMUX_LAYERCHUNK_PLAN": "14,28,42"},
            {"PDMUX_LAYERCHUNK_PLAN": "14,28,42", "PDMUX_LAYERCHUNK_FORCE": "all:28:2"},
            {"PDMUX_LAYERCHUNK_PLAN": "every:1", "PDMUX_LAYERCHUNK_LEAD": "2", "PDMUX_LAYERCHUNK_LOG": "/dev/null"},
            {"PDMUX_LAYERCHUNK_PLAN": "28", "PDMUX_LAYERCHUNK_LOG": "/dev/null", "PDMUX_LAYERCHUNK_LOG_GPU": "1"}]


def run_tl_world(mod, env):
    recs = []
    w = TL.World(patched=True, env=None)
    full = dict(env, PDMUX_LAYERCHUNK="1")
    cfg = mod.LayerChunkConfig.from_env(full)
    w.ctl = mod.LayerChunkController(cfg, TL.World.L, clock=w._clock, events=TL.FakeEvents(w.log), sink=recs.append,
                                     wall=lambda: 0.0)
    w.s._pdmux_lc = w.ctl
    w.add("d", 40, 50)
    for _ in range(50):
        w.step()
        if w.s.running_batch.reqs and w.ctl.active is None and w.s.running_batch.reqs[0].output_ids:
            break
    w.add("p", 250, 2)
    w.add("q", 120, 3)
    w.run()
    w.ctl.emit_summary("exit")
    return w.log, recs, cfg.echo()


def check_off_equals_parent(m):
    for env in OFF_ENVS:
        a = run_tl_world(PARENT_MOD, env)
        b = run_tl_world(m, env)
        assert a[0] == b[0], ("log", env)
        assert a[1] == b[1], ("records", env)
        assert a[2] == b[2], ("echo", env)


@unittest.skipUnless(TL.HAVE_ENGINE and PARENT_MOD is not None, "no local engine tree or no git history")
class TestFlagsOff(unittest.TestCase):
    def test_off_equals_parent_commit(self):
        check_off_equals_parent(lc)


# ================================================================================================ D. combined world
FM = _enum.IntEnum("ForwardMode", "EXTEND DECODE MIXED IDLE SPLIT_PREFILL")


class LcEvents:
    def record(self, timing=False):
        return object()

    def wait(self, e):
        pass

    def done(self, e):
        return True

    def elapsed_ms(self, a, b):
        return 0.0


class CombinedWorld(TP.World):
    """test_preempt_pb's World (REAL _get_new_batch_prefill_raw with the preempt patch + REAL PrefillAdder) where every
    prefill batch is handed to the REAL LayerChunkController (on_batch_formed / between_cells / run_cell / after_forward),
    as the layerchunk scheduler hooks do: head of get_next_batch_to_run while a chunk is in flight, tail after admission."""

    def __init__(self, ns, *, lc_mod=None, lc_env=None, controller=None, pattern="M" * 56, mut_admit_between=False, **kw):
        super().__init__(ns, controller=controller, **kw)
        s = self.s
        self.lc_recs, self.hook_log, self.cell_log = [], [], []
        self.mut_admit_between = mut_admit_between
        rb = s.running_batch
        rb.is_prefill_only = False
        s.update_running_batch = lambda b: b
        s.tp_worker = SimpleNamespace(forward_batch_split_prefill=self._fwd, model_runner=SimpleNamespace(
            model=SimpleNamespace(forward_split_prefill=lambda *a, **k: None), prefill_attention_backend_str="flashinfer",
            decode_attention_backend_str="flashinfer"))
        s.model_config = SimpleNamespace(num_hidden_layers=56, hf_config=SimpleNamespace(hybrid_override_pattern=pattern))
        s.max_total_num_tokens = self.kv_total
        for k, v in dict(enable_dp_attention=False, disable_piecewise_cuda_graph=True, attention_backend="flashinfer",
                         prefill_attention_backend=None, decode_attention_backend=None,
                         mamba_scheduler_strategy="no_buffer").items():
            setattr(s.server_args, k, v)
        for k, v in dict(attn_cp_size=1, enable_lora=False, dllm_config=None, use_ngram_embedding=False, is_generation=True,
                         spec_algorithm=SimpleNamespace(is_none=lambda: True), enable_overlap=False).items():
            setattr(s, k, v)
        pb = controller
        if pb is not None:
            orig = pb.before_admission

            def traced(sched, _o=orig):
                self.hook_log.append(None if self.lc is None or self.lc.active is None else self.lc.active.idx)
                return _o(sched)
            pb.before_admission = traced
        self.lc = None
        if lc_env is not None:
            cfg = lc_mod.LayerChunkConfig.from_env(lc_env)
            self.lc = lc_mod.LayerChunkController(cfg, 56, clock=lambda: self.t, events=LcEvents(), sink=self.lc_recs.append,
                                                  wall=lambda: 0.0)
            self.lc.validate(s)

    def _fwd(self, batch, reinit_attn_backend=False):
        hi = batch.split_index + batch.split_forward_count
        self.cell_log.append(([r.rid for r in batch.reqs], batch.split_index, hi, reinit_attn_backend))
        return SimpleNamespace(next_token_ids=([0] * len(batch.reqs) if hi == 56 else None))

    def _finish_prefill(self, b):
        s = self.s
        for r in b.reqs:
            if r is s.chunked_req:
                r.is_chunked -= 1
                continue
            r.output_ids.append(0)
            r.time_stats.prefill_finished_time = self.t
            if r.finished():
                self.release(r)
                s.running_batch.batch_is_full = False
            else:
                s.running_batch.reqs.append(r)

    def _decode(self):
        s = self.s
        live = [r for r in s.running_batch.reqs if not r.finished()]
        self.log.append(("decode", [r.rid for r in live]))
        self.t += self.decode_s
        keep = []
        for r in live:
            r.output_ids.append(0)
            self.kv_used += 1
            r.kv_tokens += 1
            if r.finished():
                self.release(r)
                s.running_batch.batch_is_full = False
            else:
                keep.append(r)
        s.running_batch.reqs = keep

    def _cell(self, b):
        lcx, s = self.lc, self.s
        a = lcx.active
        lo, hi = a.cells[a.idx]
        res = lcx.run_cell(s, b)
        tok = sum(r.extend_input_len for r in b.reqs)
        if (lo, hi) == (0, 56):
            self.t += self.clock_per_tok * tok + 1e-3                # the preempt World's own expression (plan 56 exact)
        else:
            self.t += self.clock_per_tok * tok * (hi - lo) / 56 + (1e-3 if hi == 56 else 0.0)
        if not lcx.after_forward(s, b, res):
            self._finish_prefill(b)
        self.check()
        return b

    def check(self):
        """test_preempt_pb World.check plus the in-flight chunk: its requests hold a seat, a req slot, a Mamba slot and one
        radix lock while they are in none of waiting / running / parked (only the continuing one is chunked_req)."""
        s = self.s
        pb = s._pdmux_pb
        parked = pb.parked if pb is not None else None
        a = self.lc.active if self.lc is not None else None
        places = {}
        inflight = list(a.batch.reqs) if a is not None else []
        for where, reqs in (("waiting", s.waiting_queue), ("running", s.running_batch.reqs),
                            ("chunked", [s.chunked_req] if s.chunked_req else []), ("parked", [parked] if parked else [])):
            for r in reqs:
                assert r.rid not in places, f"{r.rid} in {places[r.rid]} and {where}"
                places[r.rid] = where
        if parked is not None:
            assert parked not in inflight, "parked request inside the in-flight batch"
        assert not [r for r in inflight if places.get(r.rid) in ("waiting", "running")], "in-flight request also queued"
        live = list(s.running_batch.reqs) + ([s.chunked_req] if s.chunked_req else []) + ([parked] if parked else [])
        live += [r for r in inflight if r.rid not in places]
        assert len(live) <= self.cap, f"seats {len(live)} > cap {self.cap}"
        assert len(self.free_slots) + len(live) == self.cap, "req slot leak / double use"
        ms = [r.mamba_pool_idx for r in live]
        assert None not in ms and len(set(ms)) == len(ms), "mamba slot double use"
        assert not (set(self.mamba_free) & set(ms)), "mamba slot both free and held"
        for r in live:
            assert r.last_node.lock == 1, f"{r.rid} lock {r.last_node.lock}"
        for r in s.waiting_queue:
            assert r.last_node.lock == 0, f"waiting {r.rid} lock {r.last_node.lock}"
        for rid, n in self.computed.items():
            assert n <= self._len[rid], f"{rid} computed {n} > input"

    def step(self):
        s, lcx = self.s, self.lc
        if lcx is None:
            return super().step()
        if lcx.active is not None:
            if self.mut_admit_between:                               # MUTANT world: the head hook is gone
                s._pdmux_pb.before_admission(s) if s._pdmux_pb is not None else None
            ret = lcx.between_cells(s)
            if ret is lcx.active.batch:
                return self._cell(ret)
            self._decode()
            lcx.after_forward(s, ret, None)
            self.check()
            return "decode"
        if s.chunked_req is not None:
            self.stash(s.chunked_req)
        b = s._get_new_batch_prefill_raw(None)
        if b is not None:
            self.log.append(("prefill", [r.rid for r in b.reqs]))
            b.forward_mode = FM.EXTEND
            b.prefix_lens = [len(r.prefix_indices) for r in b.reqs]
            b.extend_lens = [r.extend_input_len for r in b.reqs]
            lcx.on_batch_formed(s, b)
            return self._cell(b)
        if any(not r.finished() for r in s.running_batch.reqs):
            self._decode()
            self.check()
            return "decode"
        self.log.append(("idle", []))
        pb = s._pdmux_pb
        assert pb is None or pb.parked is None, "empty step while a request is parked"
        lcx.on_batch_formed(s, None)
        self.check()
        return None


def pb_ctl(pb=True, gate=False, rec=None, **kw):
    cfg = TP.make_cfg(pb=pb, gate=gate, **kw)
    return pp.PreemptController(cfg, sink=(rec.append if rec is not None else None), wall=lambda: 0.0)


def pb_env(pb, gate):
    e = {}
    if pb:
        e["PDMUX_PREEMPT_PB"] = "1"
    if gate:
        e["PDMUX_PREEMPT_GATE"] = "1"
    return e


WORLD_E3 = flat_model()           # T_cell = tokens * 1e-3 * (b - a) / 56 = the World's prefill clock; s = decode_s = 0.02


def lc_e3_env(plan, pbf, gatef, js=None, lead="0"):
    env = {"PDMUX_LAYERCHUNK": "1", "PDMUX_LAYERCHUNK_PLAN": plan, "PDMUX_LAYERCHUNK_DECODE_GATE": "1",
           "PDMUX_LAYERCHUNK_E3_CONFIG": write_json(js or WORLD_E3), "PDMUX_LAYERCHUNK_LEAD": lead,
           "PDMUX_LAYERCHUNK_LOG": "/dev/null"}
    env.update(pb_env(pbf, gatef))
    return env


def scenario_arrivals(w, seed):
    rng = random.Random(seed)
    arr = [(0.0, w.req("d0", 12, max_new=rng.choice([40, 80])))]
    t = 0.0
    for i in range(rng.randrange(4, 10)):
        t += rng.uniform(0.01, 0.4)
        n = rng.choice([8, 20, 60, 150, 400, 700])
        arr.append((t, w.req(f"r{i}", n, max_new=rng.choice([2, 10, 40]))))
    return arr


def run_combined(seed, pbf, gatef, lc_mod=None, plan=None, e3=True, mut_admit_between=False, pb_kw=None, js=None):
    rec = []
    kw = dict(theta_p=4.0, tau="inf") if pbf else {}
    if gatef:
        kw["theta_g"] = 0.1
    kw.update(pb_kw or {})
    ctl = pb_ctl(pb=pbf, gate=gatef, rec=rec, **kw) if (pbf or gatef) else None
    env = None
    if plan is not None:
        env = (lc_e3_env(plan, pbf, gatef, js=js) if e3 else
               dict({"PDMUX_LAYERCHUNK": "1", "PDMUX_LAYERCHUNK_PLAN": plan}, **pb_env(pbf, gatef)))
    w = CombinedWorld(TP.NS_P, lc_mod=lc_mod or lc, lc_env=env, controller=ctl, cap=6, kv=6000, chunk=64,
                      mut_admit_between=mut_admit_between)
    w.run(scenario_arrivals(w, seed))
    return w, ctl, rec


def _norm(rec):
    """preempt_pb records without host CPU time and the per-run temp config path."""
    out = []
    for r in rec:
        r = json.loads(json.dumps(r))
        r.get("c", {}).pop("host_s", None)
        if r.get("ev") == "boot":
            r["config"].pop("config_path", None)
        out.append(r)
    return out


def _decisions(rec):
    """_norm and without clocks (E1 cells change the float time by ulps)."""
    return [{k: v for k, v in r.items() if k not in ("t", "wall", "dwell_s", "slack_i", "slack_j")} for r in _norm(rec)]


MODES = ((True, False), (False, True), (True, True))


def check_plan56_identical_to_preempt_only(m, seeds=range(12)):
    for seed in seeds:
        for pbf, gatef in MODES:
            ref, rc, rrec = run_combined(seed, pbf, gatef)
            w, c, wrec = run_combined(seed, pbf, gatef, lc_mod=m, plan="56")
            assert w.log == ref.log, (seed, pbf, gatef, "schedule")
            assert _norm(wrec) == _norm(rrec), (seed, pbf, gatef, "preempt records")
            assert w.lc.c["e3_evals"] == 0 and w.lc.c["interleaves"] == 0 and w.lc.c["e3_no_running"] == 0
            assert not [r for r in w.lc_recs if r["ev"] == "e3"]
            assert all((lo, hi) == (0, 56) for _, lo, hi, _ in w.cell_log)


def check_e1_cuts_keep_preempt_decisions(m, seeds=range(12)):
    for seed in seeds:
        for pbf, gatef in MODES:
            ref, _, rrec = run_combined(seed, pbf, gatef)
            w, _, wrec = run_combined(seed, pbf, gatef, lc_mod=m, plan="14,28,42", e3=False)
            assert w.log == ref.log, (seed, pbf, gatef)
            assert _decisions(wrec) == _decisions(rrec), (seed, pbf, gatef)
            assert all(h is None for h in w.hook_log)


def check_e3_cuts_combined(m, seeds=range(30), plan="14,28,42"):
    tot = {"e3_decode": 0, "e3_evals": 0, "park": 0, "gated": 0, "hold": 0, "reinit": 0}
    for seed in seeds:
        for pbf, gatef in MODES:
            w, c, rec = run_combined(seed, pbf, gatef, lc_mod=m, plan=plan)
            assert all(h is None for h in w.hook_log), (seed, pbf, gatef, "preempt hook while a chunk is in flight")
            assert w.lc.active is None
            e3r = [r for r in w.lc_recs if r["ev"] == "e3"]
            assert len(e3r) == w.lc.c["e3_evals"] + w.lc.c["e3_no_running"], (seed, "one record per decision")
            for r in e3r:
                if r["outcome"] != "no_running":
                    for k in ("Q", "dirty", "rho", "T_k", "omega", "B_L", "s", "joins", "jctx", "theta_L", "urgent",
                              "min_slack", "lost_before", "lost_after", "now", "lost_shared"):
                        assert k in r, k
                    assert r["lost_shared"] == gatef
                    assert (r["outcome"] in ("decode", "decode_empty")) == r["urgent"], r
            # every interleaved decode is followed by a reinit of the resumed cell (I3)
            n_reinit = sum(1 for x in w.cell_log if x[3])
            assert n_reinit == w.lc.c["reinits"]
            assert w.lc.c["reinits"] <= w.lc.c["interleaves"] and (w.lc.c["interleaves"] == 0) == (n_reinit == 0)
            tot["e3_decode"] += w.lc.c["e3_decode"]
            tot["e3_evals"] += w.lc.c["e3_evals"]
            tot["reinit"] += n_reinit
            tot["park"] += c.c["park_urgent"] + c.c["park_decode"]
            tot["gated"] += c.c["gated_iters"]
            tot["hold"] += c.c["hold_iters"]
            assert (w.lc._e3_lost() is c.lost) is gatef
    for k, v in tot.items():                    # the scenarios are not vacuous
        assert v > 0, (k, tot)


@unittest.skipUnless(TP.HAVE_ENGINE, "no local SGLang tree / torch")
class TestCombined(unittest.TestCase):
    def test_plan56_e3_identical_to_preempt_only(self):
        check_plan56_identical_to_preempt_only(lc)

    def test_e1_cuts_keep_preempt_decisions(self):
        check_e1_cuts_keep_preempt_decisions(lc)

    def test_e3_cuts_combined_sequences(self):
        check_e3_cuts_combined(lc)

    def test_e3_interleaves_where_preempt_only_starves(self):
        # N6 holds new prefill and lets the in-flight chunked prompt continue alone (decode starved until it ends); with E3
        # the decode runs inside those chunks.  A scheduling-ORDER fact of the fake world, not a performance statement.
        def longest_prefill_run(w):
            best = cur = 0
            for k, r in w.log:
                if k == "prefill" and "long" in r:
                    cur += 1
                    best = max(best, cur)
                elif k == "decode":
                    cur = 0
            return best
        runs = {}
        for e3 in (False, True):
            ctl = pb_ctl(pb=False, gate=True, rec=[], theta_g=0.1)
            env = lc_e3_env("14,28,42", False, True) if e3 else None
            w = CombinedWorld(TP.NS_P, lc_mod=lc, lc_env=env, controller=ctl, cap=6, kv=6000, chunk=64)
            w.run([(0.0, w.req("d", 12, max_new=60)), (0.03, w.req("long", 900, max_new=2))])
            runs[e3] = (w, ctl, longest_prefill_run(w))
        self.assertGreaterEqual(runs[False][2], 10)                    # 900 tokens / 64 = 15 chunks back to back
        self.assertGreater(runs[False][1].c["hold_iters"], 0)
        w, ctl, best = runs[True]
        self.assertLessEqual(best, 2)
        dec = [r for r in w.lc_recs if r["ev"] == "e3" and r["outcome"] == "decode"]
        self.assertTrue(dec)
        self.assertTrue(all(1 <= r["k"] <= 3 for r in dec))
        for r in dec:
            self.assertAlmostEqual(r["theta_L"], 1.1 * (r["B_L"] + r["s"] + r["join_s"]), places=12)
            self.assertTrue(0 <= r["min_slack"] < r["theta_L"])
        # the resumed cell after each decode run carries reinit (I3)
        self.assertEqual(w.lc.c["reinits"], sum(1 for x in w.cell_log if x[3]))
        self.assertGreater(w.lc.c["reinits"], 0)

    def test_lost_shared_with_gate(self):
        # a running request seen late at a layer boundary is in preempt_pb's own `lost` set afterwards (GATE on)
        check_lost_shared(lc)


def check_lost_shared(m):
    for gatef, shared in ((True, True), (False, False)):
        # theta_g tiny: the chunk-boundary gate does not fire on d (slack ~ tpot), so the long prompt is admitted
        ctl = pb_ctl(pb=True, gate=gatef, theta_g=1e-4, theta_p=4.0, tau="inf")
        w = CombinedWorld(TP.NS_P, lc_mod=m, lc_env=lc_e3_env("14,28,42", True, gatef), controller=ctl, cap=6, kv=6000,
                          chunk=64)
        d = w.req("d", 12, max_new=200)
        w.add(d)
        w.step()
        while w.lc.active is not None:
            w.step()
        assert d in w.s.running_batch.reqs
        L = w.req("long", 400, max_new=2)
        w.add(L)
        w.step()                                                          # admission (gate sees d on time) + first cell
        assert w.lc.active is not None and w.lc.active.batch.reqs == [L] and not ctl.lost, w.log
        w.t += 10.0                                                       # d is now long late
        w.step()                                                          # boundary 1: E3 is the first to see it
        assert w.lc.c["e3_evals"] == 1 and w.lc.c["e3_lost_added"] == 1, w.lc.c
        assert ("d" in ctl.lost) is shared, (gatef, ctl.lost)
        assert ("d" in w.lc._lost_own) is (not shared)


# ================================================================================================ mutants (lesson 53)
class TestMutants(unittest.TestCase):
    """Every check above has a mutant of layerchunk.py (or of the prior generator / the World) it must FAIL on."""

    def test_config_mutants(self):
        must_fail(self, check_config_refusals, mutant(
            '            if force is not None:\n                raise ValueError(f"{ENV_DECODE_GATE}=1 and {ENV_FORCE} are exclusive',
            '            if False:\n                raise ValueError(f"{ENV_DECODE_GATE}=1 and {ENV_FORCE} are exclusive'))
        must_fail(self, check_config_refusals, mutant("            if lead is None or lead > 1:", "            if False:"))
        must_fail(self, check_config_refusals, mutant("        elif e3_path:", "        elif False:"))
        must_fail(self, check_config_keys_required, mutant(
            "    if missing or unknown:\n", "    if False:\n"))
        must_fail(self, check_config_keys_required, mutant(
            '    if v != v or v in (float("inf"), float("-inf")):', '    if False:'))
        must_fail(self, check_config_keys_required, mutant(
            '        if st not in E3_STATUSES:', '        if False:'))
        must_fail(self, check_preempt_env_rules, mutant("        if bad_pe:", "        if False:"))
        must_fail(self, check_preempt_env_rules, mutant("        if on_pe and force is not None:", "        if False:"))

    def test_boot_mutants(self):
        must_fail(self, check_boot_refusals, mutant("pat != e3.layer_types,", "False,"))
        must_fail(self, check_boot_refusals, mutant("float(pb.cfg.tpot) != e3.tpot,", "False,"))
        must_fail(self, check_boot_refusals, mutant("not s_max < e3.tpot,", "False,"))
        must_fail(self, check_boot_refusals, mutant("            chk(bool(envs), f\"preempt_pb flag(s)", "            chk(False, f\"preempt_pb flag(s)"))
        must_fail(self, check_boot_refusals, mutant("self._lost_shared = bool(pb.cfg.gate)", "self._lost_shared = True"))

    def test_decision_mutants(self):
        must_fail(self, check_cell_time, mutant("lam=model.lambda_A * n_attn", "lam=model.lambda_A"))
        must_fail(self, check_cell_time, mutant("kappa=sum(kap[t] for t in lt)", "kappa=kap[lt[0]] * len(lt)"))
        must_fail(self, check_terms, mutant("rho = rho_time(model, inp.reqs) if inp.dirty else 0.0",
                                            "rho = rho_time(model, inp.reqs)"))
        must_fail(self, check_terms, mutant("final_next = inp.k == inp.K - 1", "final_next = True"))
        must_fail(self, check_terms, mutant("    if lead == 0 or dirty:", "    if lead == 0:"))
        must_fail(self, check_terms, mutant("    B = inp.q_s + rho + T_k + model.omega", "    B = rho + T_k + model.omega"))
        must_fail(self, check_decide, mutant("urgent = pp.decode_urgent(slack_cfg, views, now, lost, theta_g=terms[\"theta_L\"])",
                                             "urgent = pp.decode_urgent(slack_cfg, views, now, set(lost), theta_g=terms[\"theta_L\"])"))
        must_fail(self, check_decide, mutant("    if not 1 <= inp.k <= inp.K - 1:", "    if False:"))
        must_fail(self, check_reduction_k1, lc, prior_mutant('"lambda_A_s_per_tok2": b2 / n_A', '"lambda_A_s_per_tok2": b2'))
        must_fail(self, check_reduction_k1, lc, prior_mutant('    n_A = pattern.count("*")\n',
                                                             '    n_A = pattern.count("*") + 1\n'))
        must_fail(self, check_reduction_k1, mutant("    return cc.eta + cc.kappa * lin + cc.lam * quad",
                                                   "    return cc.eta + cc.kappa * lin + cc.lam * quad * 1.01"))

    @unittest.skipUnless(TL.HAVE_ENGINE and PARENT_MOD is not None, "no local engine tree or no git history")
    def test_off_mutants(self):
        must_fail(self, check_off_equals_parent, mutant('"pause_downgraded": 0}', '"pause_downgraded": 0, "e3_evals": 0}'))
        must_fail(self, check_off_equals_parent, mutant(
            "        if self.e3 is not None:\n            return self._e3_between(s, a)\n",
            "        return self._e3_between(s, a) if a.idx == 99 else a.batch\n"))

    @unittest.skipUnless(TP.HAVE_ENGINE, "no local SGLang tree / torch")
    def test_combined_mutants(self):
        # plan-56 identity: the same comparison with an interior boundary (plan 28 + E3) must differ somewhere
        def plan28(m):
            for seed in range(12):
                for pbf, gatef in MODES:
                    ref, _, rrec = run_combined(seed, pbf, gatef)
                    w, _, wrec = run_combined(seed, pbf, gatef, lc_mod=m, plan="28")
                    assert w.log == ref.log and _decisions(wrec) == _decisions(rrec) and w.lc.c["e3_evals"] == 0
        must_fail(self, plan28, lc)
        # E3 deciding at a chunk boundary (formation) would break the identity at plan 56
        must_fail(self, check_plan56_identical_to_preempt_only, mutant(
            "        if self.e3 is not None:\n            self._e3_formed(self.active, batch)\n",
            "        if self.e3 is not None:\n            self._e3_formed(self.active, batch)\n"
            "            self._e3_points = frozenset({0}) | self._e3_points\n"
            "            if s.running_batch.reqs:\n                self.c[\"e3_evals\"] += 1\n"), range(4))
        # head hook gone: preempt admission between cells
        def admit_between(m):
            for seed in range(6):
                for pbf, gatef in MODES:
                    w, c, rec = run_combined(seed, pbf, gatef, lc_mod=m, plan="14,28,42", mut_admit_between=True)
                    assert all(h is None for h in w.hook_log)
        must_fail(self, admit_between, lc)
        # reinit after an E3 interleave dropped (dirty never reaches run_cell)
        must_fail(self, check_e3_cuts_combined, mutant("        reinit = a.dirty and not self.cfg.mut_no_reinit",
                                                       "        reinit = False"), range(6))
        # E3 decisions not recorded
        must_fail(self, check_e3_cuts_combined, mutant('        self._emit("e3", ord=a.ordinal, now=now,',
                                                       '        (lambda *a, **k: None)("e3", ord=a.ordinal, now=now,'),
                  range(6))
        # lost isolated from the gate
        must_fail(self, check_lost_shared, mutant("self._lost_shared = bool(pb.cfg.gate)", "self._lost_shared = False"))


if __name__ == "__main__":
    unittest.main()
