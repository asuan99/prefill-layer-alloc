"""봉인 밖 보조 계산 (2026-11-23). meta/clk.csv(GPU별 SM 클럭·전력·clocks_event_reasons)를 부팅 구간(clk_snapshots의 ready → end)에
나눠 붙인다. 비트: 0x1 GpuIdle, 0x4 SwPowerCap, 0x8 HW slowdown, 0x20/0x40 열. 판정 입력이 아니다."""
import csv, json, sys, datetime as dt
from pathlib import Path
meta = Path(sys.argv[1]); boots = Path(sys.argv[2]); out = Path(sys.argv[3])
rows = list(csv.reader((meta / "clk.csv").open()))[1:]
samp = {"0": [], "1": []}
for r in rows:
    try:
        t = dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
        samp[r[5].strip()].append((t, float(r[1].split()[0]), float(r[2].split()[0]), int(r[4].strip(), 16)))
    except Exception:
        pass
def stats(v):
    n = len(v)
    if not n:
        return {"n": 0}
    busy = [x for x in v if not (x[3] & 0x1)]
    bits = {}
    for x in v:
        for bname, m in (("SwPowerCap_0x4", 0x4), ("HWslowdown_0x8", 0x8), ("thermal_0x20", 0x20), ("thermal_0x40", 0x40), ("other_non_idle", ~(0x1 | 0x4 | 0x8 | 0x20 | 0x40) & 0xFFFF)):
            if x[3] & m:
                bits[bname] = bits.get(bname, 0) + 1
    return {"n": n, "frac_any_non_idle_reason": sum(1 for x in v if x[3] & ~0x1) / n, "bits": bits,
            "frac_swpowercap": sum(1 for x in v if x[3] & 0x4) / n,
            "busy_sm_mhz_mean": (sum(x[1] for x in busy) / len(busy)) if busy else None, "max_power_w": max(x[2] for x in v),
            "min_busy_sm_mhz": min((x[1] for x in busy), default=None)}
res = {"whole_job": {g: stats(v) for g, v in samp.items()}, "boots": {}}
for d in sorted(boots.iterdir()):
    s = json.loads((d / "clk_snapshots.json").read_text()) if (d / "clk_snapshots.json").exists() else []
    at = {x["at"]: dt.datetime.strptime(x["utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp() for x in s}
    if "ready" in at and "end" in at:
        t0, t1 = at["ready"], at["end"]
        res["boots"][d.name] = {"ready_utc": t0, "end_utc": t1, **{f"gpu{g}": stats([x for x in v if t0 <= x[0] <= t1]) for g, v in samp.items()}}
out.write_text(json.dumps(res, indent=1) + "\n")
for k, v in res["boots"].items():
    print(k, "gpu0 cap %.2f busyMHz %s" % (v["gpu0"].get("frac_swpowercap", 0), v["gpu0"].get("busy_sm_mhz_mean") and round(v["gpu0"]["busy_sm_mhz_mean"])),
          "gpu1 any %.3f" % v["gpu1"].get("frac_any_non_idle_reason", 0), v["gpu0"].get("bits"), v["gpu1"].get("bits"))
print(res["whole_job"])
