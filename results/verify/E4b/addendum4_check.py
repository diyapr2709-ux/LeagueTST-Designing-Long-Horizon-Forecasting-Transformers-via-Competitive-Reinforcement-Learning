"""Addendum 4: old (0723545c) and new (a84a4f86) mechanism() agree on every arm with full lookups; the old one
crashes only on arms whose runs lack full lookups (asha). Also: the committed analysis.json mechanism blocks equal
the old function's output."""
import importlib.util, json, sys
from pathlib import Path
WT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning/.claude/worktrees/agent-a9239ab6172aeee2a")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(WT))

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

old = load("old_analysis", HERE / "add4" / "old_analysis.py")
new = load("new_analysis", HERE / "add4" / "new_analysis.py")
sys.path.insert(0, str(WT))
from leaguetst.search.replay import Table, Space
from leaguetst.search.e4b_endpoint import load_runs_tree, method_runs
reg = json.loads((WT / "docs/e4b_registration.json").read_text())
rows = [json.loads(l) for l in open(WT / "results/ledger.jsonl") if l.strip()]
analysis = json.loads((WT / "results/e4b/analysis.json").read_text())
out = {}
for t, spec in reg["targets"].items():
    h = spec["horizon"]
    table = Table([r for r in rows if r["item"] == "E1" and r["dataset"] == t and int(r["horizon"]) == h])
    space = Space(table.ids)
    out[t] = {}
    for m, arm in spec["arms"].items():
        runs = load_runs_tree(WT / arm["dir"])
        chosen = [r for s, r in method_runs(runs, m).items() if s in arm["seeds"]]
        no_full = sum(1 for r in chosen if not any(c[3] == "full" for c in r["charges"]))
        n = new.mechanism(table, space, chosen)
        try:
            o = old.mechanism(table, space, chosen)
            old_status = "ok"
        except Exception as e:  # noqa: BLE001
            o, old_status = None, f"{type(e).__name__}"
        committed = analysis["targets"][t]["mechanism"].get(m)
        out[t][m] = {"runs": len(chosen), "runs_without_full": no_full, "old": old_status,
                     "new_is_none": n is None, "old_equals_new": (o == n) if old_status == "ok" else None,
                     "new_equals_committed": (json.loads(json.dumps(n)) == committed) if n is not None else None,
                     "in_not_applicable": m in analysis["targets"][t].get("mechanism_not_applicable", [])}
print(json.dumps(out, indent=1))
(HERE / "addendum4_check.json").write_text(json.dumps(out, indent=1) + "\n")
