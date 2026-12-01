import json
from pathlib import Path
import safe_ledger
REPO = Path(safe_ledger.LEDGER).parents[1]
mine = json.load(open("verify_out.json"))
com = json.load(open(REPO / "results/ablations/AB7-headroom.json"))
worst = 0.0
for t, h in (("ETTh1", 336), ("ILI", 24)):
    c = com["tables"][f"{t}_T{h}"]
    m = mine[t]
    # picks
    for b in ("25", "50"):
        assert c["random_search"]["picks"][b] == {s: m["picks"][s][b] for s in m["picks"]}, (t, b, "picks differ")
        d = max(abs(a - x) for a, x in zip(c["random_search"]["values"][b], m["pick_fresh_values"][b]))
        worst = max(worst, d)
    # near oracle
    pc = [x["config_id"] for x in c["near_oracle"]["primary"]["configs"]]
    assert pc == m["primary"]["configs"], (t, pc, m["primary"]["configs"])
    print(t, "primary keys", list(c["near_oracle"]["primary"].keys()))
    print(t, "sensitivity", {k: v for k, v in c["near_oracle"]["sensitivity"].items() if k not in ("rows",)})
    # X
    for rd in ("primary", "sensitivity"):
        for e in ("25", "50", "mean_25_50"):
            cx = c["x"][rd][e]["sd_units"]
            mx = m["readings"][rd][e]
            diffs = (abs(cx["x"] - mx["X"]), abs(cx["low"] - mx["ci95"][0]), abs(cx["high"] - mx["ci95"][1]))
            worst = max(worst, *diffs)
            print(f"{t} {rd:11s} @{e:10s} committed {cx['x']:.6f} [{cx['low']:.6f}, {cx['high']:.6f}] mine {mx['X']:.6f} [{mx['ci95'][0]:.6f}, {mx['ci95'][1]:.6f}] maxdiff {max(diffs):.2e}")
    for e in ("25", "50", "mean_25_50"):
        cy = c["y"][e]
        my = m["Y"][e]
        worst = max(worst, abs(cy["low"] - my[0]), abs(cy["high"] - my[1]))
        names_c = sorted(cy["rows"])
        print(f"{t} Y @{e}: committed [{cy['low']:.6f}, {cy['high']:.6f}] mine [{my[0]:.6f}, {my[1]:.6f}] rows {len(names_c)}")
        assert c["class"][e]["class"] == m["classes"][e]["class"]
        assert c["class"][e]["primary"] == m["classes"][e]["per_reading"]["primary"]
        assert c["class"][e]["sensitivity"] == m["classes"][e]["per_reading"]["sensitivity"]
    # Y row sets
    for b in ("25", "50"):
        cr = {k.split(": ")[1].split(" vs")[0] for k in c["y"][b]["rows"]}
        assert cr == set(m["Y_rows"][b]), (t, b, cr ^ set(m["Y_rows"][b]))
print("worst abs diff", worst)
