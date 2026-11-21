# bring-up only (not a measurement). usage: mooncake_xfer_test.py {recv|send} <size_MiB> <tag>
import sys, os, time, json, torch
from mooncake.engine import TransferEngine
role, mib, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]
n = mib << 20
d = f"/root/xfer_{tag}"; os.makedirs(d, exist_ok=True)
gpu = 1 if role == "recv" else 0
torch.cuda.set_device(gpu)
buf = torch.empty(n, dtype=torch.uint8, device=f"cuda:{gpu}")
torch.cuda.manual_seed(1234)
exp = torch.randint(0, 256, (n,), dtype=torch.uint8, device=f"cuda:{gpu}")
if role == "send": buf.copy_(exp)
else: buf.zero_()
torch.cuda.synchronize()
host = os.popen("hostname -i").read().split()[0]
eng = TransferEngine()
r = eng.initialize(host, "P2PHANDSHAKE", "rdma", "")
assert r == 0, f"init {r}"
sid = f"{host}:{eng.get_rpc_port()}"
r = eng.register_memory(buf.data_ptr(), n); print("register", r, flush=True)
def wait(p, to=120):
    t = time.time()
    while not os.path.exists(p):
        time.sleep(0.2); assert time.time() - t < to, "timeout " + p
if role == "recv":
    json.dump({"sid": sid, "ptr": buf.data_ptr()}, open(d + "/recv.tmp", "w")); os.rename(d + "/recv.tmp", d + "/recv.json")
    wait(d + "/done")
    ok = bool(torch.equal(buf, exp))
    print("RECV checksum_equal", ok, "sum", int(buf.to(torch.int64).sum()), "exp", int(exp.to(torch.int64).sum()))
else:
    wait(d + "/recv.json"); info = json.load(open(d + "/recv.json"))
    ts = []
    for i in range(2):
        t = time.perf_counter()
        ret = eng.transfer_sync_write(info["sid"], buf.data_ptr(), info["ptr"], n)
        ts.append(time.perf_counter() - t); print("transfer ret", ret, "sec", ts[-1], flush=True)
        if i == 0: open(d + "/done", "w").close() if False else None
    open(d + "/done", "w").close()
    print("SEND times_s", ts, "GiB/s(2nd)", n / 2**30 / ts[-1])
