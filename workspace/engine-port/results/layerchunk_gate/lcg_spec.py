"""Registered values of the layerchunk correctness GPU gate (collection side), in ONE place.  PREREG_LCGATE rev1.3 (results/layerchunk_gate/PREREG_LCGATE_rev1.3_2026-12-21.html (rev1.2 is superseded);
section numbers below are that file's; rev1.1 DRAFT is superseded).  Engine = src/multiplex/layerchunk.py @4f94a494.  CPU only; nothing here is a verdict.

Rules of this file
  * every registered number / string lives here; lcg_runner.py and lcg_job.sh read it (the job script through `lcg_runner.py`), nothing is retyped;
  * the engine's env-variable NAMES are imported from layerchunk.py (loaded by path), never typed;
  * an OPEN placeholder (a PREREG that is still a DRAFT, or missing / not unique) makes `seal_problems()` non-empty, which makes `lcg_runner.py seal-check` fail
    (rc 16 in lcg_job.sh) and `lcg_mkseal.sh` refuse.  A harness-time decision that is made here is marked [CPU] with its derivation in
    NOTE_lcg_harness_cpu_decisions_2026-12-21.txt.
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent   # NOT resolve(): job_entry.sh symlinks results/ to the run volume (Job 2026-12-20 rc 16)
ENG = HERE.parents[1]                                  # workspace/engine-port
JOB = "layerchunk_gate"
CAMPAIGN = "layerchunk_gate"


# ------------------------------------------------------------------ engine constants (imported, never retyped)
def _load_engine():
    p = ENG / "src" / "multiplex" / "layerchunk.py"
    spec = importlib.util.spec_from_file_location("layerchunk_lcg", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["layerchunk_lcg"] = m
    spec.loader.exec_module(m)
    return m


LC = _load_engine()
ENV_ON, ENV_PLAN, ENV_FORCE, ENV_LOG = LC.ENV_ON, LC.ENV_PLAN, LC.ENV_FORCE, LC.ENV_LOG
ENV_MUT_NO_REINIT, ENV_MUT_NO_STASH_SKIP, ENV_MUT_GATE = LC.ENV_MUT_NO_REINIT, LC.ENV_MUT_NO_STASH_SKIP, LC.ENV_MUT_GATE
ENV_PREFIX, ENV_BUILD = LC.ENV_PREFIX, LC.ENV_BUILD
PREEMPT_ENVS = tuple(LC.PREEMPT_RUNTIME_ENVS)
RUNTIME_ENVS = tuple(LC.RUNTIME_ENVS)
REJECT_EV, REFUSE_FLUSH_EV, REFUSE_INFLIGHT_EV, ABORT_EV = "reject_request", "refuse_flush", "refuse_inflight", "abort_inflight"

# ------------------------------------------------------------------ engine / trees (sec 2, 0-rev1 R)
ENGINE_COMMIT = "4f94a494"
DIGEST_U = "8d8f67201199bd181f64aae043b6a8ec5c6772799dbf964081584684e9e9c858"    # tree U: PDMUX_LAYERCHUNK_ENGINE unset
DIGEST_A = "8102d7cb22a947b68c97f121a6cfb1a8532968fa2dc37be7cf5ce64b89424bfb"    # tree A: PDMUX_LAYERCHUNK_ENGINE=1, no preempt build
SIDECAR_NAME_SUFFIX = ".layerchunk_engine"                                     # <manifest>.layerchunk_engine written by sync_engine_tree.sh ONLY for tree A
# sidecar label of tree A (sync_engine_tree.sh:421-428).  First three = tracked files (also pinned in ENGINE_FILES_SHA256, a test compares
# them with the files); tp_worker_sha256 = the installed (patched) tp_worker.py [CPU: derived by building tree A in a scratch copy of the
# dev tree with the real sync script; ENGINE_DIGEST of that build == DIGEST_A].
SIDECAR_A = {
    "layerchunk_engine": "1",
    "scheduler_patch_sha256": "7d11a2bac7ac23164b3902c793fa6b394006788d094c26c6422c7def3960ea63",
    "tp_worker_patch_sha256": "878fd75e591b0f5f44e461e6ccc194b725f7c8e759877fa98b0ee30cc956352c",
    "layerchunk_sha256": "a83e270a9def9ff057471e11a424e28c8eb2999e96e42cf65bdd5f41ff8df757",
    "tp_worker_sha256": "0ecc016ddadfc9c5af861046fa958fa19cf5e6dfdd7b365e06aafe9b779bf68e",
}
ENGINE_FILES_SHA256 = {          # relative to workspace/engine-port; seal_problems() compares with the files
    "src/multiplex/layerchunk.py": SIDECAR_A["layerchunk_sha256"],
    "src/patches/layerchunk_scheduler.patch": SIDECAR_A["scheduler_patch_sha256"],
    "src/patches/layerchunk_tp_worker.patch": SIDECAR_A["tp_worker_patch_sha256"],
}

# ------------------------------------------------------------------ model / server (sec 0, 2)
MODEL_ID = "nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base"            # same id + revision every earlier Nano Job used (xt_spec.NANO_ID / NANO_REV; a test pins equality)
MODEL_REV = "dc0661c829b14e5b9246c05cfa89094a0875e052"
HOST, PORT = "127.0.0.1", 30000
READY_MARK = "The server is fired up and ready to roll!"
NUM_LAYERS = 56
HYBRID_PATTERN = "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"   # config.json hybrid_override_pattern of the snapshot (make_variant.py:68)
VOCAB_SIZE = 131072
CHUNK = 8192
SERVER_FLAGS = ["--trust-remote-code", "--dtype", "bfloat16", "--attention-backend", "flashinfer", "--random-seed", "1",
                "--disable-piecewise-cuda-graph", "--disable-overlap-schedule", "--chunked-prefill-size", str(CHUNK)]
# registered values of the post-processed ServerArgs (checked on EVERY boot, sec 2 "고정 인자 검증"); the rest of PIN_KEYS only has to be equal across boots
EXPECT_SERVER_ARGS = {"attention_backend": "flashinfer", "disable_piecewise_cuda_graph": True, "chunked_prefill_size": CHUNK,
                      "disable_overlap_schedule": True, "enable_mixed_chunk": False, "random_seed": 1,
                      "disable_cuda_graph": False, "disable_radix_cache": False}
PIN_KEYS = ("attention_backend", "prefill_attention_backend", "decode_attention_backend", "disable_piecewise_cuda_graph", "chunked_prefill_size",
            "disable_overlap_schedule", "enable_mixed_chunk", "page_size", "random_seed", "max_total_tokens")     # + every key containing "mamba"
# env of every server (R1 / R3 / sec 2).  TZ=UTC: R3 converts the server.log ms stamp "with the server process's TZ"; the harness fixes it [CPU, as pf_spec.LOG_ENV].
SERVER_ENV_REGISTERED = {"SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0", "SGLANG_LOG_MS": "1", "TZ": "UTC"}
ENV_SCRUB_PREFIX = ("PDMUX_",)                                   # ALL PDMUX_* of the Job env are removed (incl. PDMUX_PREEMPT_*); the boot's own are added back
ENV_SCRUB_NAMES = ("SGLANG_TEST_RETRACT", "SGLANG_TEST_RETRACT_INTERVAL", "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY",   # the engine refuses these at boot
                   "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE",          # rev1.3 R-3: removed so the stock default (True) applies; the idle leak check of G7 / G9 must run
                   "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "SGLANG_LOG_MS", "TZ")                                  # re-set from SERVER_ENV_REGISTERED
SECRET_RX = r"(TOKEN|SECRET|PASSWORD|CREDENTIAL|API_?KEY|^VESSL|^HF_TOKEN|^HUGGING)"
ENV_RECORD_PREFIXES = ("PDMUX_LAYERCHUNK", "SGLANG_", "TZ", "PYTHONPATH", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")   # the env dump keeps ONLY these names
BOOT_TIMEOUT_S = 900.0
REQUEST_TIMEOUT_S = 1800.0
STOP_GRACE_S = 30.0
IDLE_SETTLE_S = 1.0                                              # sec 3 head: idle = /get_load == 0, then >= 1 s
IDLE_TIMEOUT_S = 600.0
POLL_S = 0.002                                                   # JSONL follower poll period (engine cells of plan 14,28,42 last ~200 ms, every:1 ~16 ms)

# ------------------------------------------------------------------ prompts (sec 0, 12) [CPU]
PROMPT_SEED = 20261220
ID_LO, ID_HI = 1000, VOCAB_SIZE        # [CPU] the tokenizer's 1000 special tokens are ids 0..999 (tokenizer.json added_tokens, all special), vocab 131072: no special id is generated


def prompt_ids(tag: str, n: int) -> list:
    """Prompt token ids of (tag, n): uniform in [ID_LO, ID_HI) from random.Random(f"{PROMPT_SEED}:{tag}:{n}") (str seeding is version-2 sha512, stable across Pythons).  No two tags share a prefix
    (a shared prefix would make radix cached_tokens > 0 where the registration expects 0)."""
    rng = random.Random(f"{PROMPT_SEED}:{tag}:{n}")
    return [rng.randrange(ID_LO, ID_HI) for _ in range(n)]


# ------------------------------------------------------------------ scenes (sec 3)
G6_LEN = 20480
S_LENGTHS = (512, 8192, 32768, 65536)
S_REPS = 3
S_EXTRA = (8193, 12345)                                # sec 3-1 MINOR: last chunk 1 token; Mamba SSD internal chunk not aligned
M_SHORT_LEN, M_SHORT_N, M_LONG_LEN, M_REPS = 512, 3, 20480, 3
I_A_LEN, I_B_LEN, I_B_OUT = 512, 32768, 64
I_LADDER = ((8, 16), (24, 32), (48, 64))               # (n_A, D), R7 / sec 3-2; every candidate has n_A <= D
I_A1_CELLS = ((0, 13), (2, 14), (3, 15), (0, 15), (2, 13), (3, 14))       # (k, l) for plan every:1
I_A3_CELLS = ((0, 14), (3, 42), (2, 42), (3, 14))                          # (k, l) for plan 14,28,42
FORCE_ORD0 = 2                                          # warmup = ordinal 0, A = 1, B's chunk k = 2 + k (R1)
B_CHUNKS = I_B_LEN // CHUNK                             # 4
IAB = {"k": 2, "l": 14, "cand": (8, 16)}               # abort (b): A1, (k, l) = (2, 14), FIRST candidate only (sec 3-4)  -> FORCE 4:14:16
VR = {"k": 1, "l": 14}                                  # V1: FORCE 3:14:<D>, candidates I_LADDER
ABORT_A_LEN = 65536
ABORT_A_CELL_AT = 0                                     # [CPU] abort (a) fires right after the FIRST cell record of the request's second chunk
POST_ABORT_LEN = 8192
# G8 (retract) and its AR boot are DROPPED from the gate by user decision 2026-12-21 (PREREG rev1.2 sec 0-rev1.2 (a)); no retract / KV-squeeze constant exists here.
G9_KINDS = ("logprob", "max_new_tokens0", "regex", "return_hidden_states", "input_embeds")
G9_ENGINE_KINDS = ("logprob", "max_new_tokens0", "regex")                       # R6: engine request_refusal; the other two are refused by the tokenizer first
G9_SUPPORTED_LEN, G9_UNSUPPORTED_LEN = 32768, 512
G9_WEIGHT_UPDATE_PAUSE_BRACKET = True   # [CPU] see NOTE: without /pause_generation(in_place) the HTTP update blocks on tokenizer_manager.model_update_lock until the generation ends
                                        # (tokenizer_manager.py:513, :1419-1425), so the engine's in-flight refusal could never be reached; flush_cache has no such lock.
G9_PAUSE_BODY = {"mode": "in_place"}
G9_FLUSH_EXPECT_STATUS = 400
ON_LINE_RX = r"PDMUX layerchunk ON plan=(\S+) cells="


# ------------------------------------------------------------------ prompt registry
def _registry() -> dict:
    d = {"G6P": G6_LEN}
    for L in S_LENGTHS:
        for j in range(S_REPS):
            d[f"S{L}_{j}"] = L
    for L in S_EXTRA:
        d[f"S{L}"] = L
    for r in range(M_REPS):
        for i in range(M_SHORT_N):
            d[f"M{r}_{i}"] = M_SHORT_LEN
        d[f"M{r}_L"] = M_LONG_LEN
    for nA, _ in I_LADDER:
        d[f"IA{nA}"] = I_A_LEN
    d["IB"] = I_B_LEN
    d["ABA"] = ABORT_A_LEN
    d["PA"] = POST_ABORT_LEN
    d["PB"] = POST_ABORT_LEN
    for kd in G9_KINDS:
        d[f"G9S_{kd}"] = G9_SUPPORTED_LEN
        d[f"G9U_{kd}"] = G9_UNSUPPORTED_LEN
    d["G9F"] = G9_SUPPORTED_LEN
    return d


PROMPTS = _registry()


def prompt_len(tag: str) -> int:
    return PROMPTS[tag]


def ids_for(tag: str) -> list:
    return prompt_ids(tag, PROMPTS[tag])


def prompt_sha(ids) -> str:
    return hashlib.sha256((",".join(map(str, ids))).encode()).hexdigest()


# ------------------------------------------------------------------ plan (sec 3-7)
RUNTIME_PLAN = {"A0": None, "A56": "56", "A3": "14,28,42", "A1": "every:1"}


def _boot(row, bid, tree, runtime, scenes, force=None, mut=None, ladder=None, params=None, death_is_evidence=False):
    return {"id": bid, "row": row, "tree": tree, "runtime": runtime, "force": force, "mut": mut, "scenes": list(scenes),
            "ladder": ladder, "cand": 0, "params": params or {}, "death_is_evidence": death_is_evidence}


def i_candidate(boot: dict, i: int) -> dict:
    """Candidate i of an I-type boot: same boot, (n_A, D) = I_LADDER[i], FORCE D replaced; id suffix _c<i> for i > 0."""
    nA, D = boot["ladder"][i]
    b = json.loads(json.dumps(boot))
    k = b["params"]["k"]
    b["params"]["nA"], b["params"]["D"] = nA, D
    b["force"] = f"{FORCE_ORD0 + k}:{b['params']['l']}:{D}"
    b["cand"] = i
    if i:
        b["id"] = f"{boot['id'].split('_c')[0]}_c{i}"
    return b


def make_plan() -> dict:
    """The 19 registered boots (rev1.2: no AR boot), first candidate of every laddered boot.  Retry boots (candidates 1, 2) are generated by the runner from `ladder`."""
    base_scenes = ["G6", "S", "M"]
    boots = [
        _boot(1, "U1", "U", None, base_scenes + ["REF"]),
        _boot(2, "A0", "A", None, base_scenes),
        _boot(3, "A56", "A", "56", base_scenes),
        _boot(4, "A3", "A", "14,28,42", base_scenes + ["G9"]),
        _boot(5, "A1", "A", "every:1", base_scenes + ["ABORT_A"]),
    ]
    row = 6
    for k, l in I_A1_CELLS:
        boots.append(i_candidate(_boot(row, f"IA1_k{k}_l{l}", "A", "every:1", ["I"], ladder=I_LADDER, params={"k": k, "l": l}), 0))
        row += 1
    for k, l in I_A3_CELLS:
        boots.append(i_candidate(_boot(row, f"IA3_k{k}_l{l}", "A", "14,28,42", ["I"], ladder=I_LADDER, params={"k": k, "l": l}), 0))
        row += 1
    nA, D = IAB["cand"]
    b = _boot(16, "IAB", "A", "every:1", ["ABORT_B"], params={"k": IAB["k"], "l": IAB["l"], "nA": nA, "D": D})
    b["force"] = f"{FORCE_ORD0 + IAB['k']}:{IAB['l']}:{D}"
    boots.append(b)
    boots.append(_boot(17, "U2", "U", None, base_scenes + ["REF"]))
    boots.append(i_candidate(_boot(18, "VR", "A", "14,28,42", ["I"], mut="no_reinit", ladder=I_LADDER, params=dict(VR), death_is_evidence=True), 0))
    boots.append(_boot(19, "VS", "A", "14,28,42", ["G6"], mut="no_stash_skip", death_is_evidence=True))
    return {"job": JOB, "prereg": "rev1.3", "boots": boots}


# G7(a) addendum (PREREG_LCGATE_G7a_addendum_rev1, 2026-12-21): a sealed Job selects the plan variant through the registered env PDMUX_LCG_PLAN; absent / empty = the original 19-boot plan above (bytes unchanged).
ENV_PLAN_VARIANT = "PDMUX_LCG_PLAN"
PLAN_VARIANTS = ("", "g7a")
G7A_BOOT_IDS = ("U1", "A1")


def make_plan_g7a() -> dict:
    """The addendum plan: exactly the U1 and A1 entries of make_plan() (byte-identical entries, same order); only the wrapper names the variant."""
    base = make_plan()
    boots = [b for b in base["boots"] if b["id"] in G7A_BOOT_IDS]
    return {"job": JOB, "prereg": "rev1.3+G7a_addendum_rev1", "plan_variant": "g7a", "boots": boots}


def plan_for(variant: str = "") -> dict:
    """Plan of a variant ('' = the original 19 boots).  ValueError on an unregistered variant name."""
    if variant == "":
        return make_plan()
    if variant == "g7a":
        return make_plan_g7a()
    raise ValueError(f"unregistered plan variant {variant!r} (registered: {PLAN_VARIANTS})")


PLAN_SHA_REGISTERED = "b44d6ec48d5c5e7617e41ed2f63ddfdfdeef32d604e4cd3e841fe12a9717e322"      # plan_sha of the 19-boot plan (PREREG rev1.3; = PLAN.json of Job pdmux-layerchunk-gate-0a0800c-20261220190243); pinned in seal_problems (G7a audit r1 Also)


def plan_sha(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def boot_server_env(boot: dict, log_path=None) -> dict:
    """The boot's OWN server env additions (the Job env is scrubbed by the runner).  A0 / U boots carry NO PDMUX_LAYERCHUNK_* variable at all (the engine refuses a knob without PDMUX_LAYERCHUNK=1)."""
    env = dict(SERVER_ENV_REGISTERED)
    if boot["runtime"] is None:
        return env
    env[ENV_ON] = "1"
    env[ENV_PLAN] = boot["runtime"]
    if boot["force"]:
        env[ENV_FORCE] = boot["force"]
    if boot["mut"] == "no_reinit":
        env[ENV_MUT_NO_REINIT] = "1"
        env[ENV_MUT_GATE] = "1"
    elif boot["mut"] == "no_stash_skip":
        env[ENV_MUT_NO_STASH_SKIP] = "1"
        env[ENV_MUT_GATE] = "1"
    if log_path:
        env[ENV_LOG] = str(log_path)
    return env


def server_argv(boot: dict) -> list:
    a = ["-m", "sglang.launch_server", "--model-path", MODEL_ID, "--revision", MODEL_REV] + list(SERVER_FLAGS) + ["--host", HOST, "--port", str(PORT)]
    return a


def n_cells(runtime) -> int:
    return len(LC.LayerPlan.parse(runtime).cells(NUM_LAYERS)) if runtime is not None else 0


def u_reference_requests() -> list:
    """Solo reference requests of the U boots beyond G6 / S / M (scene REF): [(key, tag, max_new)] in run order."""
    out = [(f"IA{nA}", f"IA{nA}", nA) for nA, _ in I_LADDER]
    out.append(("IB", "IB", I_B_OUT))
    out.append(("ABA", "ABA", I_B_OUT))
    out.append(("PA", "PA", I_B_OUT))
    out.append(("PB", "PB", I_B_OUT))
    out += [(f"G9S_{kd}", f"G9S_{kd}", I_B_OUT) for kd in G9_KINDS]
    out.append(("G9F", "G9F", I_B_OUT))
    return out


# ------------------------------------------------------------------ seal
LCG_SEAL_FILES = (
    "results/layerchunk_gate/lcg_spec.py", "results/layerchunk_gate/lcg_runner.py", "results/layerchunk_gate/lcg_job.sh",
    "tests/test_lcg_harness.py",
    "src/multiplex/layerchunk.py", "src/patches/layerchunk_scheduler.patch", "src/patches/layerchunk_tp_worker.patch",
    "scripts/bootstrap/sync_engine_tree.sh", "scripts/bootstrap/engine_digest.py", "scripts/vessl/install_runtime.sh", "scripts/vessl/engine_tree.py",
    "env/devtree_manual_edits.patch", "env/sglang_v0.5.10_python_tree.sha256",
)
LCG_SEAL_PREREG_GLOB = str(ENG / "results" / "layerchunk_gate" / "PREREG_LCGATE_rev1.3_*.html")      # exactly one match; a name containing DRAFT is an open placeholder
LCG_SEAL_PREREG_GLOB_G7A = str(ENG / "results" / "layerchunk_gate" / "PREREG_LCGATE_G7a_addendum_rev1.1_*.html")   # the addendum rev1.1 (rev1 is SUPERSEDED, not matched): exactly one match as well, sealed in BOTH plan variants


EXPECTED_BOOT_IDS = ("U1", "A0", "A56", "A3", "A1", "IA1_k0_l13", "IA1_k2_l14", "IA1_k3_l15", "IA1_k0_l15", "IA1_k2_l13", "IA1_k3_l14",
                     "IA3_k0_l14", "IA3_k3_l42", "IA3_k2_l42", "IA3_k3_l14", "IAB", "U2", "VR", "VS")      # PREREG rev1.2 sec 3-7: 19 boots, no AR (G8 dropped, user decision 2026-12-21)


def seal_problems(plan_variant: str = "") -> list:
    """Open placeholders / drift.  Non-empty = the harness is not sealable and a sealed Job refuses (rc 16).  Empty when nothing is open.
    plan_variant '' = the original 19-boot plan; 'g7a' = the addendum plan (U1 + A1 entries equal to make_plan()'s).  The 19-id check of the registered base plan runs in both."""
    p = []
    plan = make_plan()
    ids = tuple(b["id"] for b in plan["boots"])
    if ids != EXPECTED_BOOT_IDS:
        p.append(f"plan boots {ids} != the 19 registered in PREREG rev1.2 sec 3-7 (an AR / retract boot must not be reintroduced without a new registration)")
    if plan_sha(plan) != PLAN_SHA_REGISTERED:
        p.append(f"make_plan() plan_sha {plan_sha(plan)[:12]} != registered {PLAN_SHA_REGISTERED[:12]} (the 19-boot plan bytes must not change)")
    if plan_variant not in PLAN_VARIANTS:
        p.append(f"plan variant {plan_variant!r} is not registered (registered: {PLAN_VARIANTS})")
        vplan = plan
    elif plan_variant == "g7a":
        vplan = make_plan_g7a()
        vids = tuple(b["id"] for b in vplan["boots"])
        if vids != G7A_BOOT_IDS:
            p.append(f"g7a plan boots {vids} != {G7A_BOOT_IDS} (G7a addendum sec 4)")
        base = {b["id"]: b for b in plan["boots"]}
        for b in vplan["boots"]:
            if json.dumps(b, sort_keys=True) != json.dumps(base.get(b["id"]), sort_keys=True):
                p.append(f"g7a plan entry {b['id']} differs from make_plan()'s entry (G7a addendum sec 4: registered values byte-identical)")
    else:
        vplan = plan
    if any("R" in b["scenes"] or b.get("max_total_tokens") for b in plan["boots"]):
        p.append("plan carries a retract scene or a max_total_tokens lever (G8 is dropped in rev1.2)")
    for g in (LCG_SEAL_PREREG_GLOB, LCG_SEAL_PREREG_GLOB_G7A):
        pre = sorted(glob.glob(g))
        if len(pre) != 1:
            p.append(f"{len(pre)} PREREG files match {Path(g).name} (need exactly one)")
        elif "DRAFT" in Path(pre[0]).name:
            p.append(f"PREREG {Path(pre[0]).name} is still a DRAFT")
    for rel, want in ENGINE_FILES_SHA256.items():
        f = ENG / rel
        got = hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None
        if got != want:
            p.append(f"{rel} sha256 {str(got)[:12]} != pinned {want[:12]}")
    for b in vplan["boots"]:
        if b["force"] and b["runtime"] is not None:
            try:
                cells = LC.LayerPlan.parse(b["runtime"]).cells(NUM_LAYERS)
                layer = LC.ForceSpec.parse(b["force"]).layer
                if layer not in {e for _, e in cells[:-1]}:
                    p.append(f"{b['id']}: FORCE layer {layer} is not an interior cut of plan {b['runtime']}")
            except Exception as e:  # noqa: BLE001
                p.append(f"{b['id']}: {type(e).__name__}: {e}")
    return p
