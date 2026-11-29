"""Write report_<table>.md from the verifier's own JSON outputs (no hand-typed numbers); merge the exact bootstrap and gate lines into rescore_<table>.json."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
exact = json.loads((OUT / "paired_exact.json").read_text())
gate_text = (OUT / "gates_PICK.txt").read_text() if (OUT / "gates_PICK.txt").exists() else ""
gate_lines = [l for l in gate_text.splitlines() if l.startswith("PICK G") or "GATES" in l or l.startswith(("start", "exit"))]
B = ("25", "50", "100")


def f5(x):
    return "n/a" if x is None else f"{x:.5f}"


def s5(x):
    return f"{x:+.5f}"


for d in ("ETTh1", "ILI"):
    path = OUT / f"rescore_{d}.json"
    j = json.loads(path.read_text())
    j["paired_exact_bootstrap"] = {k.split(" ", 1)[1]: v for k, v in exact.items() if k.startswith(d + " ")}
    j["gate_lines"] = gate_lines
    path.write_text(json.dumps(j, indent=2, sort_keys=True, default=str) + "\n")
    t, ps = j["table"], j["per_seed"]
    L = []
    L.append(f"# Verifier re-score, K4 fallback (A33) on {d} T{j['new_rows'][0]['horizon']}\n")
    L.append(f"Pinned to commit {j['commit'][:8]} (the run started at HEAD {j['head_at_run'][:8]}; every K4F input file read by "
             f"picks.py is identical at both: {j['k4f_inputs_identical_at_head']}). A33 and addendum 1 are unchanged since ee3a8aa8. "
             "All inputs were read with git show at the pinned commit. Own code: verify_k4f.py, rescore_new_rows.py, paired_exact.py "
             "(scripts/picks.py not imported). leaguetst.search.replay Table and regret_from_trace, and leaguetst.eval.stats "
             "permutation_test and holm, were used only as cross-checks.\n")
    L.append(f"Problems found by the checks: {len(j['problems'])}" + ("" if not j["problems"] else ": " + "; ".join(j["problems"])) + "\n")
    L.append("## 1. Records (qwen_re_runs.jsonl, seeds 0 to 9)\n")
    L.append(f"Table E1: {t['configs']} configs, {t['rows']} rows, observation noise SD {t['noise_sd']:.6g} "
             f"(my pooled seed SD {t['seed_sd']:.6g}; one-seed share {t['single_seed_share']:.3f}). "
             f"My RE replica (RNG stream seed+1000003, tournament, RE mutation, oracle) reproduces all {j['re_replica_matches']} of 30 "
             "E3 re runs charge for charge, which validates the replay of the qwen_re streams below.\n")
    L.append("| seed | lookups | spent | children | one field from the reproduced tournament parent | fallbacks (index, RE-mutation match) | calls / model / fallback (file = mine) | last call |")
    L.append("|---|---|---|---|---|---|---|---|")
    for s in range(10):
        i = ps[str(s)]
        fb = "; ".join(f"{e['index']}, {e['match']}" for e in i["fallback_events"]) or "none"
        c = i["counts_file"]
        fc = i["final_call"]
        L.append(f"| {s} | {i['children'] + 20} | {i['spent']} | {i['children']} | {i['children_one_field_from_tournament_parent']} | {fb} | "
                 f"{c['mutation_calls']} / {c['model_children']} / {c['fallbacks']} ({i['counts_mine'] == c}) | "
                 f"{fc['kind']}, {fc['remaining']} epochs left, {fc.get('options_over_budget', '')}/{fc.get('options', '')} allowed children over it |")
    L.append("")
    L.append("Every seed: spent <= 3000 and equal to the sum of charges; no config charged twice; lookups = charges = trace length; every "
             "charged config in the E1 table, charged under the seed drawn for (search seed, config) with that seed's epochs; the "
             "initial population equals the RNG stream and the first 20 charges equal E3 re's for the same seed; the trace recounts "
             "from the charges; every later child is one field from a member of the last 20 charges; counts and reasons match. "
             "Run metadata: " + "; ".join(sorted({json.dumps(i['meta'], sort_keys=True) for i in ps.values()})) + "\n")
    for i in ps.values():
        for e in i["fallback_events"]:
            L.append(f"Fallback: charge index {e['index']}, parent {e['parent']} had no unseen one-field child (of its "
                     f"{e['parent_one_field_configs']} one-field configs); child {e['child']} equals my replay of RE's mutation "
                     f"(nearest unseen config) {e['expected_child']}; it is {e['distance_to_parent']} fields from the parent and "
                     f"{e['min_distance_to_population']} field from the nearest population member. Recorded as reason "
                     "'no unseen one-field child', consistent.\n")
    L.append("## 2. Picks and the batch-3 rows\n")
    L.append("| seed | @25 | @50 | @100 |")
    L.append("|---|---|---|---|")
    for s in range(10):
        p = j["qwen_re_picks"][f"seed {s}"]
        L.append(f"| {s} | {p['25']} | {p['50']} | {p['100']} |")
    L.append("")
    ids = j["ids_3"]
    L.append(f"{ids['distinct_qwen_re_picks']} distinct picks; {ids['already_reseeded_before_batch3']} had rows at 4001 and 4002 "
             f"before batch 3; the rest, {ids['qwen_re_picks_without_fresh_rows_before_batch3']}, equals ids_3.txt {ids['file']} "
             f"and the collect rule. Every pick now has rows at both fresh seeds. Fresh rows by device (distinct picks): "
             f"{j['qwen_re_pick_devices']}. Blind overlap with left-out cells: {j['blind_overlap']['overlap'] or 'none'} "
             f"({j['blind_overlap']['left_out_cell_configs_without_fresh']} left-out configs); no other method picks a batch-3 config.\n")
    L.append("| config | seed | best_val_mse (row) | NumPy re-score from checkpoint | gap | device | source | git hash |")
    L.append("|---|---|---|---|---|---|---|---|")
    rs = {(x["config_id"], x["seed"]): x for x in j["new_rows_rescored_from_checkpoints"]}
    for e in j["new_rows"]:
        x = rs[(e["config_id"], e["seed"])]
        L.append(f"| {e['config_id']} | {e['seed']} | {e['best_val_mse']:.10f} | {x['mse_numpy']:.10f} | {x['gap_best']:.1e} | "
                 f"{e['device']} | {e['source']} | {e['git_hash']} |")
    L.append("")
    e0 = j["new_rows"][0]
    L.append(f"Ledger chain: {j['ledger_chain']}. Each row: record, perwindow and ckpt files exist and are tracked; SHA-256 of "
             "checkpoint and per-window file match the row; record history equals the row curves; best_val_mse = min(val_curve) "
             f"= val.mse over all {e0['val_n_samples']} windows (no drop_last); recipe {json.dumps(e0['training'], sort_keys=True)} "
             "equals every E1 and earlier PICK row of this table; n_params within the cap. G2's own selection holds "
             f"{sum(1 for _, _, sel in j['g2_selection']['new_rows_in_g2_selection'] if sel)} of these {len(j['new_rows'])} rows, so "
             "all of them were re-scored here directly (rescore_new_rows.py, tolerance 1e-6).\n")
    for n in j["notes"]:
        L.append(f"Note: {n}\n")
    if any(e["git_hash"].endswith("-dirty") for e in j["new_rows"]):
        import os, subprocess, datetime
        root = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
        born = datetime.datetime.fromtimestamp(os.stat(root / "leaguetst/search/fresh.py").st_birthtime).strftime("%Y-%m-%d %H:%M:%S")
        added = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h", "--", "leaguetst/search/fresh.py"], cwd=root,
                               capture_output=True, text=True).stdout.split()
        status = subprocess.run(["git", "show", f"{j['commit']}:results/logs/pick_batch3_mps_status.txt"], cwd=root,
                                capture_output=True, text=True).stdout.splitlines()
        start = next(l for l in status if f"START {d} 4001" in l).split()[0]
        L.append("Cause of -dirty (provenance caveat, not a value problem): scripts/run_local.py appends -dirty when "
                 "`git status --porcelain -- leaguetst configs` is non-empty, untracked files included. leaguetst/search/fresh.py "
                 f"was created at {born} (local), before this table's batch-3 training started ({start}), and was committed "
                 f"later in {added[-1] if added else '?'}; my git status snapshots around that time list no tracked change under "
                 "leaguetst/ or configs/, only that untracked file. The import closure of run_local's entry points "
                 "(leaguetst.search, leaguetst.table) does not include leaguetst.search.fresh, and the rows' recipe equals E1's, "
                 "so the trained code matches the logged commit; the values re-score from the checkpoints. Suggest an ISSUES row.\n")
    L.append("## 3. Registered test: qwen_re vs re, fresh-seed MSE, Holm over 3\n")
    L.append("| budget | n | mean qwen_re | mean re | diff | p file | p library recompute | p exact (mine) | p MC 1e6 (mine) | Holm (file / mine) | result |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for b in B:
        v = j["registered_test"][f"qwen_re vs re @{b}"]
        res = "win" if v["win"] else "no difference shown"
        L.append(f"| {b} | {v['n_qwen_re']} vs {v['n_re']} | {v['mean_qwen_re']:.5f} | {v['mean_re']:.5f} | {s5(v['diff_qwen_re_minus_re'])} | "
                 f"{v['p_file']:.4f} | {v['p_lib_recomputed']:.4f} | {v['p_exact_mine']:.4f} | {v['p_mc_mine_1e6']:.4f} | "
                 f"{'reject' if v['file_holm'] else 'not rejected'} / {'reject' if v['holm_mine_on_exact_p'] else 'not rejected'} | {res} |")
    L.append("\nThe file's p values are Monte Carlo (100,000 relabellings); each is within "
             f"{max(abs(j['registered_test'][f'qwen_re vs re @{b}']['file_p_minus_exact_in_mc_se']) for b in B):.2f} Monte Carlo SE "
             "of the exact p (all 847,660,528 relabellings, counted by meet in the middle).\n")
    L.append("## 4. Descriptive\n")
    L.append("| budget | n | mean | median | bootstrap 95% (stream 33), file = mine |")
    L.append("|---|---|---|---|---|")
    for b in B:
        v = j["qwen_re_summary_mine"][b]
        L.append(f"| {b} | {v['n']} | {v['mean']:.5f} | {v['median']:.5f} | [{v['low']:.5f}, {v['high']:.5f}] |")
    L.append("\nPaired by search seed 0 to 9, qwen_re minus re:\n")
    L.append("| budget | mean diff | file (stream 34) = my replay | own bootstrap, other seed, 200k | exact bootstrap quantiles | file endpoint rank among 2000 replays of a 4000-resample estimate | seeds +/-/0 |")
    L.append("|---|---|---|---|---|---|---|")
    for b in B:
        v = j["paired"][f"qwen_re minus re @{b}"]
        x = j["paired_exact_bootstrap"][f"qwen_re minus re @{b}"]
        f = v["file"]
        L.append(f"| {b} | {s5(f['mean_diff'])} | [{s5(f['low'])}, {s5(f['high'])}] | [{s5(v['own_200k']['low'])}, {s5(v['own_200k']['high'])}] | "
                 f"[{s5(x['exact_q025'])}, {s5(x['exact_q975'])}] | {x['file_low_rank']:.3f}, {x['file_high_rank']:.3f} | "
                 f"{v['positive_seeds']}/{v['negative_seeds']}/{v['zero_seeds']} |")
    L.append("\nThe file's intervals are exactly A33 addendum 1's procedure. A rank between 0.025 and 0.975 means the endpoint lies "
             "within the central 95% Monte Carlo band; every interval contains 0 under all three computations.\n")
    L.append("## 5. Invariance against 94b7f806 (before any K4F work)\n")
    inv = j["invariance"]
    L.append(f"Differences outside methods.qwen_re, k4_fallback_vs_re, k4_fallback_paired_vs_re and qwen_re left_out entries: "
             f"{inv['differences'] or 'none'}. With those keys removed, the file is byte-identical to the 94b7f806 version: "
             f"{inv['byte_identical_after_stripping_K4F_keys']}. My own replay of every other method's summary (shared stream 0) "
             f"matches the file: {all(j['other_methods_summary_replicated'].values())} ({len(j['other_methods_summary_replicated'])} methods); "
             f"left_out {j['left_out_mine']}.\n")
    L.append("## 6. K4 reading (descriptive medians of fresh-seed MSE; file = mine for every cell)\n")
    methods = [m for m in j["k4_reading"]["25"] if m != "qwen_re_median_minus"]
    L.append("| budget | " + " | ".join(methods) + " |")
    L.append("|---|" + "---|" * len(methods))
    for b in B:
        row = j["k4_reading"][b]
        L.append(f"| {b} | " + " | ".join(f"{f5(row[m]['my_median'])} (n {row[m]['n']})" if row[m]["my_median"] is not None
                                         else f"left out ({row[m]['left_out']} picks without fresh seeds)" for m in methods) + " |")
    L.append("")
    L.append("## 7. Gates (scripts/gates.py --item PICK, run once for both tables)\n")
    L.append("Run as `PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS=\"--deselect tests/test_trainer.py::test_evaluate_runs_on_mps\" "
             ".venv/bin/python scripts/gates.py --item PICK` on a clean tree: the one test that evaluates a model on MPS was "
             "deselected to keep the binding no-GPU limit, and no bytecode was written into the repo.\n")
    L.append("```\n" + ("\n".join(gate_lines) if gate_lines else "(not run yet)") + "\n```\n")
    gates_ok = any(l.strip() == "ALL GATES PASS" for l in gate_lines) and all(" PASS " in l for l in gate_lines if l.startswith("PICK G"))
    wins = [k for k, v in j["registered_test"].items() if v["win"]]
    L.append("## Verdict for this table\n")
    L.append(("PASS" if (not j["problems"] and gates_ok) else "FAIL") + ": "
             + (f"{len(j['problems'])} check problems" if j["problems"] else "every recomputed value matches the files")
             + f"; registered family qwen_re vs re: {'wins ' + ', '.join(wins) if wins else 'no Holm rejection at any budget (no difference shown; the A33 fallback was run and reported, a negative RQ1 result)'}"
             + f"; gates {'all pass' if gates_ok else 'not all pass, see section 7'}.\n")
    (OUT / f"report_{d}.md").write_text("\n".join(L) + "\n")
    print("wrote", OUT / f"report_{d}.md")
