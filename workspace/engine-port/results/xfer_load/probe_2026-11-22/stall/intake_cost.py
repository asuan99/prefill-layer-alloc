import json, time, sys, statistics as st
from dataclasses import dataclass
from typing import List, Optional, Union, Dict, Any
import pydantic
print("pydantic", pydantic.VERSION, "python", sys.version.split()[0])
@dataclass
class Mini:                       # same field types as GenerateReqInput's first fields (io_struct.py:133-139)
    text: Optional[Union[List[str], str]] = None
    input_ids: Optional[Union[List[List[int]], List[int]]] = None
    input_embeds: Optional[Union[List[List[List[float]]], List[List[float]]]] = None
    sampling_params: Optional[Union[List[Dict], Dict]] = None
    stream: bool = False
    rid: Optional[Union[List[str], str]] = None
@dataclass
class MiniList:                   # variant: input_ids typed List[int] only (no Union) -- shows what the Union[List[List[int]], List[int]] costs
    text: Optional[Union[List[str], str]] = None
    input_ids: Optional[List[int]] = None
    sampling_params: Optional[Union[List[Dict], Dict]] = None
    stream: bool = False
    rid: Optional[Union[List[str], str]] = None
ta = pydantic.TypeAdapter(Mini)
tl = pydantic.TypeAdapter(MiniList)
real = None
try:
    sys.path.insert(0, "/opt/pdmux/sglang_engine_dev/python")
    from sglang.srt.managers.io_struct import GenerateReqInput
    real = pydantic.TypeAdapter(GenerateReqInput)
    print("real GenerateReqInput importable")
except Exception as e:
    print("real GenerateReqInput not importable here:", type(e).__name__, str(e)[:120])
def med(f, n=15):
    xs = []
    for _ in range(n):
        t = time.perf_counter(); f(); xs.append((time.perf_counter() - t) * 1e3)
    return st.median(xs), max(xs)
for L in (128, 1024, 4096, 8192, 16384, 32768, 65536, 100000, 200000):
    body = {"input_ids": [(i * 7919) % 131072 for i in range(L)], "sampling_params": {"temperature": 0, "max_new_tokens": 8}, "stream": True, "rid": "x"}
    raw = json.dumps(body).encode(); js = json.loads(raw)
    row = [f"L={L:6d} body={len(raw)/1e3:7.1f} kB", "json.loads %.2f ms" % med(lambda: json.loads(raw))[0],
           "validate(mini) med %.2f max %.2f ms" % med(lambda: ta.validate_python(json.loads(raw))),
           "validate(mini List[int] only) med %.2f ms" % med(lambda: tl.validate_python(json.loads(raw)))[0]]
    if real is not None:
        row.append("validate(real, as FastAPI: from_attributes) med %.2f max %.2f ms" % med(lambda: real.validate_python(json.loads(raw), from_attributes=True)))
        row.append("validate(real) only, no json: med %.2f ms" % med(lambda: real.validate_python(js, from_attributes=True))[0])
    print("  ".join(row))
