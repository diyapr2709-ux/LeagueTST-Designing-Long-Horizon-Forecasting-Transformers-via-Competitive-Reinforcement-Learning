"""Re-score every PICK_E4B checkpoint behind the ETTh1 league2 vs norelabel2 attribution test (critic, optional)."""
import json, sys
from pathlib import Path
W = Path(sys.argv[1]); DATA = Path(sys.argv[2])
sys.path.insert(0, str(W))
from leaguetst.eval.rescore import rescore_checkpoint
from leaguetst.search.e4b_endpoint import load_runs_tree, method_runs, picks_of
from leaguetst.search.replay import Table
rows = [json.loads(l) for l in open(W / "results/ledger.jsonl") if l.strip()]
table = Table([r for r in rows if r["item"] == "E1" and r["dataset"] == "ETTh1"])
runs = load_runs_tree(W / "results/e4b/search/ETTh1_T336")
ids = set()
for method in ("grpo_league2_from_ILI", "grpo_norelabel2_from_ILI"):
    for seed, run in method_runs(runs, method).items():
        if seed in range(10):
            ids.update(picks_of(run, table))
picks = [r for r in rows if r["item"] == "PICK_E4B" and r["dataset"] == "ETTh1" and r["config_id"] in ids]
worst, bad = 0.0, []
for r in picks:
    path = W / "results/runs/PICK_E4B" / f"ETTh1_T336_s{r['seed']}" / "ckpt" / f"{r['config_id']}.pt"
    res = rescore_checkpoint(r, path, DATA)
    gap = max(res["abs_gap_mse"], abs(res["mse"] - float(r["best_val_mse"])))
    worst = max(worst, gap)
    if gap > 1e-6:
        bad.append((r["config_id"], r["seed"], gap))
out = {"configs": len(ids), "rows_rescored": len(picks), "expected_rows": 2 * len(ids), "worst_gap": worst, "over_1e-6": bad}
print(json.dumps(out))
(W / "results/verify/E4b/rescore_etth1_attribution.json").write_text(json.dumps(out, indent=1) + "\n")
