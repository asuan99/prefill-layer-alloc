#!/usr/bin/env python3
"""Instrumented launcher (REFERENCE ONLY, probe 2026-11-22).  Wraps -- does not edit -- SGLang's tokenizer-manager methods in the HTTP/tokenizer
manager process with perf_counter_ns timers, records an asyncio event-loop lag monitor (1 ms sleep, logs lag > 3 ms) and then runs
`sglang.launch_server` unchanged.  Output: JSONL at $STALL_INSTR_OUT (clock = CLOCK_MONOTONIC, same as the client's perf_counter_ns)."""
import asyncio, json, os, runpy, sys, time


def install():
    out = open(os.environ["STALL_INSTR_OUT"], "a", buffering=1)
    pc = time.perf_counter_ns

    def log(**kw):
        out.write(json.dumps(kw) + "\n")

    import sglang.srt.managers.tokenizer_manager as tm
    import sglang.srt.managers.io_struct as io
    TM = tm.TokenizerManager
    state = {"mon": False}

    def wrap_sync(owner, name, min_ms=0.3):
        orig = getattr(owner, name)

        def w(*a, **k):
            t = pc()
            try:
                return orig(*a, **k)
            finally:
                d = (pc() - t) / 1e6
                if d >= min_ms:
                    log(ev="fn", fn=f"{owner.__name__}.{name}", t=t, ms=d)
        w.__name__ = name
        setattr(owner, name, w)

    for nm in ("_validate_one_request", "_create_tokenized_object", "_send_one_request", "_req_stats_init", "_set_default_priority",
               "_validate_rid_not_in_flight"):
        wrap_sync(TM, nm)
    wrap_sync(io.GenerateReqInput, "normalize_batch_and_arguments")
    for nm in ("_handle_batch_output",):
        if hasattr(TM, nm):
            wrap_sync(TM, nm, 1.0)

    # FastAPI/Starlette intake (before the route handler runs): body read, json.loads, pydantic validation of the dataclass body
    try:
        import fastapi._compat.v2 as fv2
        wrap_sync(fv2.ModelField, "validate", 0.3)
    except Exception as e:  # noqa: BLE001
        log(ev="warn", msg=f"ModelField.validate not wrapped: {e!r}")
    try:
        import starlette.requests as sr
        orig_body, orig_json = sr.Request.body, sr.Request.json

        async def body(self):
            t = pc()
            try:
                return await orig_body(self)
            finally:
                d = (pc() - t) / 1e6
                if d >= 0.3:
                    log(ev="fn", fn="starlette.Request.body(wall)", t=t, ms=d)

        async def json_(self):
            t = pc()
            try:
                return await orig_json(self)
            finally:
                d = (pc() - t) / 1e6
                if d >= 0.3:
                    log(ev="fn", fn="starlette.Request.json(wall, incl. body)", t=t, ms=d)
        sr.Request.body, sr.Request.json = body, json_
    except Exception as e:  # noqa: BLE001
        log(ev="warn", msg=f"Request.body/json not wrapped: {e!r}")

    orig_tok = TM._tokenize_one_request

    async def tok(self, obj):
        t = pc()
        try:
            return await orig_tok(self, obj)
        finally:
            log(ev="fn", fn="TokenizerManager._tokenize_one_request(wall)", t=t, ms=(pc() - t) / 1e6)
    TM._tokenize_one_request = tok

    async def lagmon():
        last = pc()
        while True:
            await asyncio.sleep(0.001)
            now = pc()
            lag = (now - last) / 1e6 - 1.0
            last = now
            if lag > 3.0:
                log(ev="lag", t=now, lag_ms=lag)

    orig_gr = TM.generate_request

    async def gr(self, obj, request=None):
        t = pc()
        if not state["mon"]:
            state["mon"] = True
            asyncio.get_running_loop().create_task(lagmon())
        ids = getattr(obj, "input_ids", None)
        n = len(ids) if isinstance(ids, list) else None
        txt = getattr(obj, "text", None)
        log(ev="enter", t=t, rid=str(obj.rid)[:24], n_ids=n, n_text=(len(txt) if isinstance(txt, str) else None))
        try:
            async for x in orig_gr(self, obj, request):
                yield x
        finally:
            log(ev="exit", t=pc(), rid=str(obj.rid)[:24])
    TM.generate_request = gr


if __name__ == "__main__":
    if os.environ.get("STALL_INSTR_OUT"):
        install()
    sys.argv = ["sglang.launch_server"] + sys.argv[1:]
    runpy.run_module("sglang.launch_server", run_name="__main__")
