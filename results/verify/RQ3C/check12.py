"""Verifier checks 1 (provenance) and 2 (files) for RQ3C. Read-only on the repo."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
JOB = "arch-20261203-170450-rq3c-etth1-mig"
SHA = "40a6d054708df4cfd55aceb40204dc1646748c09"
GPU = "NVIDIA A100-SXM4-40GB MIG 1g.5gb"
H = [96, 192, 336, 720]
SEEDS = list(range(2021, 2031))
ARMS = ["patchtst42_bridge", "patchtst42_revin_off"]

fails = []


def fail(msg):
    fails.append(msg)
    print("FAIL:", msg)


ledger = [json.loads(l) for l in open(ROOT / "results/ledger.jsonl")]
rq = [r for r in ledger if r.get("item") == "RQ3C"]
zr = [json.loads(l) for l in open(ROOT / "results/zaratan" / JOB / "ledger_rows.jsonl")]
print("ledger RQ3C rows", len(rq), "zaratan rows", len(zr))

# 1a. row-for-row equality (order and content)
if len(rq) != len(zr):
    fail("row counts differ")
# leaguetst.ledger.append_rows adds "appended_at" (line 108); every ledger row carries it, so it is set aside here
strip = lambda r: {k: v for k, v in r.items() if k != "appended_at"}
print("fields only in ledger rows:", sorted(set().union(*rq) - set().union(*zr)), "| appended_at values:", sorted({r.get("appended_at") for r in rq}))
rq = [strip(r) for r in rq]
same_order = all(a == b for a, b in zip(rq, zr))
by_id_l = {r["row_id"]: r for r in rq}
by_id_z = {r["row_id"]: r for r in zr}
same_set = by_id_l.keys() == by_id_z.keys() and all(by_id_l[k] == by_id_z[k] for k in by_id_l)
print("row-for-row equal in order:", same_order, "; equal as sets by row_id:", same_set,
      "; distinct row_ids:", len(by_id_l))
if not (same_order and same_set):
    fail("ledger RQ3C rows differ from zaratan ledger_rows.jsonl")
# are the RQ3C rows contiguous in the ledger?
idx = [i for i, r in enumerate(ledger) if r.get("item") == "RQ3C"]
print("ledger line range of RQ3C rows:", idx[0] + 1, "to", idx[-1] + 1, "contiguous:", idx[-1] - idx[0] + 1 == len(idx))

# 1b. git hash, source, gpu, item, dataset
for r in rq:
    if r["git_hash"] != SHA:
        fail(f"{r['row_id']} git_hash {r['git_hash']}")
    if r["gpu"] != GPU:
        fail(f"{r['row_id']} gpu {r['gpu']}")
    if r["dataset"] != "ETTh1" or r["input_len"] != 336:
        fail(f"{r['row_id']} dataset/input_len")
    src = r["source"]
    if "job24405724_" not in src:
        fail(f"{r['row_id']} source {src}")
    task = int(src.split("job24405724_")[1].split(":")[0])
    exp_h = H[task % 4]
    exp_seeds = SEEDS[:5] if task // 4 == 0 else SEEDS[5:]
    if r["horizon"] != exp_h or r["seed"] not in exp_seeds or not src.endswith(f"/task_{task}"):
        fail(f"{r['row_id']} task {task} does not match T={r['horizon']} s={r['seed']} ({src})")
print("sources:", sorted(Counter(r["source"] for r in rq).items()))

# 1c. training equals E6 ETTh1 training dict
e6 = [r for r in ledger if r.get("item") == "E6" and r["dataset"] == "ETTh1"]
e6_train = {json.dumps(r["training"], sort_keys=True) for r in e6}
print("E6 ETTh1 distinct training dicts:", len(e6_train), e6_train)
rq_train = {json.dumps(r["training"], sort_keys=True) for r in rq}
print("RQ3C distinct training dicts:", len(rq_train))
if rq_train != e6_train or len(e6_train) != 1:
    fail("training differs from E6's ETTh1 training dict")

# 1d. model configs
e6p = {json.dumps(r["model_config"], sort_keys=True) for r in e6 if r["config_id"] == "patchtst42"}
print("E6 patchtst42 ETTh1 distinct model_configs:", len(e6p))
br = {json.dumps(r["model_config"], sort_keys=True) for r in rq if r["config_id"] == "patchtst42_bridge"}
ro = {json.dumps(r["model_config"], sort_keys=True) for r in rq if r["config_id"] == "patchtst42_revin_off"}
if br != e6p or len(br) != 1:
    fail(f"bridge model_config differs from E6 patchtst42: {br} vs {e6p}")
mb = json.loads(next(iter(br)))
mo = json.loads(next(iter(ro)))
diff = {k for k in set(mb) | set(mo) if mb.get(k) != mo.get(k)}
print("revin_off vs bridge differing keys:", diff, "| revin_off instance_norm:", mo.get("instance_norm"), "| configs in revin_off:", len(ro))
if len(ro) != 1 or diff != {"instance_norm"} or mo["instance_norm"] is not False:
    fail("revin_off model_config differs beyond instance_norm")
arms_file = json.loads((ROOT / "configs/rq3_control_etth1.json").read_text())
for arm in arms_file["arms"]:
    got = {json.dumps(r["model_config"], sort_keys=True) for r in rq if r["config_id"] == arm["name"]}
    if got != {json.dumps(arm["model_config"], sort_keys=True)}:
        fail(f"{arm['name']} model_config differs from configs/rq3_control_etth1.json")

# 1e. seeds x horizons x arms each once
cnt = Counter((r["config_id"], r["horizon"], r["seed"]) for r in rq)
want = {(a, h, s) for a in ARMS for h in H for s in SEEDS}
if set(cnt) != want or any(v != 1 for v in cnt.values()):
    fail("arm x horizon x seed grid not complete or duplicated")
print("grid cells:", len(cnt), "all once:", all(v == 1 for v in cnt.values()) and set(cnt) == want)
print("epochs_charged/run:", Counter((r["epochs_charged"], r["epochs_run"]) for r in rq), "diverged:", sum(r["diverged"] for r in rq))

# 2. files
max_gap_val = 0.0
max_gap_best = 0.0
max_val_vs_best = 0.0
nfiles = 0
for r in rq:
    d = ROOT / "results/runs/RQ3C" / f"ETTh1_T{r['horizon']}_s{r['seed']}"
    a = r["config_id"]
    rec, ck, pw = d / "records" / f"{a}.json", d / "ckpt" / f"{a}.pt", d / "perwindow" / f"{a}.npy"
    for p in (rec, ck, pw):
        if not p.exists():
            fail(f"missing {p}")
    if hashlib.sha256(ck.read_bytes()).hexdigest() != r["checkpoint_sha256"]:
        fail(f"ckpt sha {ck}")
    if hashlib.sha256(pw.read_bytes()).hexdigest() != r["perwindow_sha256"]:
        fail(f"perwindow sha {pw}")
    record = json.loads(rec.read_text())
    if abs(record["val"]["mse"] - r["val"]["mse"]) > 0 or record["best_val_mse"] != r["best_val_mse"] or record["checkpoint_sha256"] != r["checkpoint_sha256"]:
        fail(f"record {rec} disagrees with ledger row")
    arr = np.load(pw)
    if arr.shape != (r["val"]["n_samples"],):
        fail(f"{pw} shape {arr.shape} vs n_samples {r['val']['n_samples']}")
    m = float(arr.astype(np.float64).mean())
    max_gap_val = max(max_gap_val, abs(m - r["val"]["mse"]))
    max_gap_best = max(max_gap_best, abs(m - r["best_val_mse"]))
    max_val_vs_best = max(max_val_vs_best, abs(r["val"]["mse"] - r["best_val_mse"]))
    nfiles += 3
print("files checked:", nfiles, "| max |perwindow mean - val.mse|:", max_gap_val,
      "| max |perwindow mean - best_val_mse|:", max_gap_best,
      "| max |val.mse - best_val_mse|:", max_val_vs_best,
      "| n_samples:", sorted(Counter((r["horizon"], r["val"]["n_samples"]) for r in rq).items()))
if max_gap_val > 1e-6:
    fail("perwindow mean vs val.mse above 1e-6")
v = json.loads((ROOT / "results/zaratan" / JOB / "zaratan_verify.json").read_text())
print("zaratan_verify verdict:", v["verdict"], "| checks:", [c["result"] for c in v["checks"]])
if v["verdict"] != "PASS":
    fail("zaratan_verify not PASS")
print("FAILS:", len(fails))
sys.exit(1 if fails else 0)
