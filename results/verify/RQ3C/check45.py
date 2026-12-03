"""Verifier checks 4 and 5: recompute the RQ3C report section and the E6 arms-table RQ3C rows from the ledger."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
H = [96, 192, 336, 720]
SEEDS = list(range(2021, 2031))
L = [json.loads(l) for l in open(ROOT / "results/ledger.jsonl")]


def pick(item, arm, field="val"):
    out = {}
    for r in L:
        if r.get("item") == item and r["dataset"] == "ETTh1" and r["config_id"] == arm:
            key = (r["horizon"], r["seed"])
            assert key not in out, (item, arm, key)
            out[key] = r["val"]["mse"] if field == "val" else r["best_val_mse"]
    assert set(out) == {(h, s) for h in H for s in SEEDS}, (item, arm, len(out))
    return out


arms = {"bridge": ("RQ3C", "patchtst42_bridge"), "e6": ("E6", "patchtst42"), "off": ("RQ3C", "patchtst42_revin_off"),
        "best": ("E6", "table_best")}
V = {k: pick(*v) for k, v in arms.items()}
B = {k: pick(*v, field="best") for k, v in arms.items()}
for k in arms:
    d = max(abs(V[k][x] - B[k][x]) for x in V[k])
    n = sum(V[k][x] != B[k][x] for x in V[k])
    print(f"{arms[k]}: max |val.mse - best_val_mse| = {d:.3g}, rows differing = {n} of 40")

mine = {}
print("\nPer-horizon (val.mse):")
for h in H:
    m = {k: np.mean([V[k][(h, s)] for s in SEEDS]) for k in arms}
    lower = sum(V["off"][(h, s)] < V["bridge"][(h, s)] for s in SEEDS)
    row = [f"{m['bridge']:.4f}", f"{m['e6']:.4f}", f"{m['bridge'] - m['e6']:+.5f}", f"{m['off']:.4f}",
           f"{m['off'] - m['bridge']:+.4f}", f"{lower} of 10", f"{m['best']:.4f}"]
    mine[h] = row
    print(h, row, "| unrounded diffs:", m["bridge"] - m["e6"], m["off"] - m["bridge"])

end = {k: {s: np.mean([V[k][(h, s)] for h in H]) for s in SEEDS} for k in arms}
endm = {k: np.mean(list(end[k].values())) for k in arms}
d = np.array([end["off"][s] - end["bridge"][s] for s in SEEDS])
end_text = (f"bridge {endm['bridge']:.4f}, E6 PatchTST/42 {endm['e6']:.4f}, RevIN-off {endm['off']:.4f}, "
            f"table_best (E6) {endm['best']:.4f}. RevIN-off minus bridge per seed: mean {d.mean():.4f}, "
            f"{int((d < 0).sum())} of 10 seeds lower, range {d.min():.4f} to {d.max():.4f}")
print("\nEndpoint:", end_text)

# card counts
cards = Counter(r["gpu"] for r in L if r.get("item") == "RQ3C" and r["config_id"] == "patchtst42_bridge")
e6cards = Counter(r["gpu"] for r in L if r.get("item") == "E6" and r["dataset"] == "ETTh1" and r["config_id"] == "patchtst42")
perh = {h: Counter(r["gpu"] for r in L if r.get("item") == "E6" and r["dataset"] == "ETTh1" and r["config_id"] == "patchtst42" and r["horizon"] == h) for h in H}
print("bridge cards:", dict(cards), "| E6 patchtst42 cards:", dict(e6cards))
print("E6 patchtst42 A10/A10G per horizon:", {h: (c["NVIDIA A10"], c["NVIDIA A10G"]) for h, c in perh.items()})

# compare to the report
text = (ROOT / "docs/REPORT_DRAFT.md").read_text()
sec = text.split("## RQ3C (A35): PatchTST/42 with instance norm off, validation only, before the test")[1].split("\n## ")[0]
mism = []
for h in H:
    m = re.search(rf"^\| {h} \| (.+) \|$", sec, re.M)
    got = [c.strip() for c in m.group(1).split("|")]
    if got != mine[h]:
        mism.append((h, got, mine[h]))
    print("report", h, got, "match" if got == mine[h] else "MISMATCH")
if end_text not in sec:
    mism.append(("endpoint", end_text))
    print("endpoint MISMATCH")
else:
    print("endpoint text matches")
card_text = (f"40 on NVIDIA A100-SXM4-40GB MIG 1g.5gb); E6's PatchTST/42 ran 25 on NVIDIA A10, 15 on NVIDIA A10G")
ok_cards = (card_text in sec and cards == Counter({"NVIDIA A100-SXM4-40GB MIG 1g.5gb": 40})
            and e6cards == Counter({"NVIDIA A10": 25, "NVIDIA A10G": 15}))
print("caption card counts match:", ok_cards)
if not ok_cards:
    mism.append("cards")
print("uses val.mse wording in caption:", "val.mse" in sec)

# check 5: E6 arms table RQ3C rows (best_val_mse mean and sample SD; also the epoch-30 columns)
e6sec = text.split("## E6: final training, validation MSE by arm (test split not opened)")[1].split("\n## ")[0]
print("\nE6 table RQ3C rows:")
for arm in ("patchtst42_bridge", "patchtst42_revin_off"):
    for h in H:
        rs = [r for r in L if r.get("item") == "RQ3C" and r["config_id"] == arm and r["horizon"] == h]
        b = np.array([r["best_val_mse"] for r in rs])
        e30 = np.array([r["val_curve"][29] for r in rs])
        b30 = np.array([min(r["val_curve"][:30]) for r in rs])
        assert all(abs(min(r["val_curve"]) - r["best_val_mse"]) == 0 for r in rs)
        exp = ["ETTh1", str(h), f"{arm} (RQ3C, NVIDIA A100-SXM4-40GB MIG 1g.5gb)", str(len(rs)), f"{b.mean():.4f}",
               f"{b.std(ddof=1):.4f}", f"{e30.mean():.4f}", f"{b30.mean():.4f}"]
        m = re.search(rf"^\| ETTh1 \| {h} \| {re.escape(arm)} \(RQ3C[^|]*\|.*$", e6sec, re.M)
        got = [c.strip() for c in m.group(0).strip("|").split("|")] if m else None
        flag = "match" if got == exp else "MISMATCH"
        if got != exp:
            mism.append((arm, h, got, exp))
        print(arm, h, exp[4:], flag)
print("\nMISMATCHES:", mism)
