"""Why E4's league GRPO showed no advantage: measurements from E4's logs, runs and tables (no GPU, no test rows).

Reads the E4 rerun's training logs (results/runs/E4/soumitra_*/training.jsonl; the folder names the
deployment target, so soumitra_ILI_T24 holds the ETTh1-trained policies), the AB-G training logs
(results/ablations/rtx/ABL_G_*), every deployment and search run of E3, E4, K4F and the AB arms, the E1
tables from the ledger, docs/claims/E4.json and results/ablations/LLM-registered.json. Writes
results/e4b/diagnosis.json and renders docs/E4b_diagnosis.md from it, so every number in the page comes
from this script (CLAUDE.md rule 5).

    python scripts/e4b_diagnosis.py
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.architect.runner import MODEL, REVISION, table_rows  # noqa: E402
from leaguetst.search.replay import MUTABLE_FIELDS, Space, Table, load_runs, noise_offset  # noqa: E402

OUT_JSON = ROOT / "results" / "e4b" / "diagnosis.json"
OUT_MD = ROOT / "docs" / "E4b_diagnosis.md"
TRAINING = {"ETTh1": ROOT / "results/runs/E4/soumitra_ILI_T24/training.jsonl",
            "ILI": ROOT / "results/runs/E4/soumitra_ETTh1_T336/training.jsonl"}
ABLATIONS = ("ABL_G_steps30_local", "ABL_G_ref_local", "ABL_G_steps120_local", "ABL_G_beta0_local", "ABL_G_beta01_local")
HORIZON = {"ETTh1": 336, "ILI": 24}
WINDOW = 8  # steps compared per episode (D11)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def training_stats(records: list[dict]) -> dict[str, Any]:
    """D1, D2, D4, D6 for one arm: RL budget, group signal, KL, improvement over episodes."""
    logs = [s for r in records for s in r["log"]]
    # D11: compare episodes at matched positions, the first WINDOW logged steps of episode 1 against the first WINDOW
    # steps of the policy's last episode with that many, because the 60-step cut truncates the last episode and an
    # episode's early steps see a short history.
    first_reward, last_reward, first_best, last_best = [], [], [], []
    for r in records:
        episodes = defaultdict(list)
        for s in r["log"]:
            if s["reward_mean"] is not None:
                episodes[s["episode"]].append(s)
        full = [e for e in sorted(episodes) if len(episodes[e]) >= WINDOW]
        if len(full) < 2:
            continue
        a, b = episodes[full[0]][:WINDOW], episodes[full[-1]][:WINDOW]
        first_reward.append(float(np.mean([s["reward_mean"] for s in a])))
        last_reward.append(float(np.mean([s["reward_mean"] for s in b])))
        first_best.append(float(a[-1]["best_in_history"]))
        last_best.append(float(b[-1]["best_in_history"]))
    return {
        "policies": len(records), "steps_registered": int(records[0]["job"]["steps"]),
        "updates_per_policy": float(np.mean([len(r["log"]) for r in records])),
        "episodes_per_policy": float(np.mean([r["episodes"] for r in records])),
        "training_epochs_per_policy": float(np.mean([r["training_epochs"] for r in records])),
        "seconds_per_policy": float(np.mean([r["seconds"] for r in records])),
        "seconds_per_step_median": float(np.median([s["seconds"] for s in logs])),
        "zero_variance_share": float(np.mean([(s["unique_rate"] <= 1 / 8 + 1e-9) or s["repeat_rate"] >= 1 - 1e-9 for s in logs])),
        "steps_with_waste_share": float(np.mean([s["repeat_rate"] > 0 or s["invalid_rate"] > 0 or s.get("repaired_rate", 0) > 0
                                                 for s in logs])),
        "repeat_rate": float(np.mean([s["repeat_rate"] for s in logs])),
        "invalid_rate": float(np.mean([s["invalid_rate"] for s in logs])),
        "unique_rate": float(np.mean([s["unique_rate"] for s in logs])),
        "rivals_in_baseline_share": float(np.mean([s["rivals"] > 0 for s in logs])),
        "kl_first10": float(np.mean([np.mean([s["kl"] for s in r["log"][:10]]) for r in records])),
        "kl_last10": float(np.mean([np.mean([s["kl"] for s in r["log"][-10:]]) for r in records])),
        "kl_max": float(max(s["kl"] for s in logs)),
        "policies_with_two_full_windows": len(first_reward),
        "reward_first_episode": float(np.mean(first_reward)),
        "reward_last_episode": float(np.mean(last_reward)),
        "reward_gain_by_policy": [float(b - a) for a, b in zip(first_reward, last_reward)],
        "best_first_episode": float(np.mean(first_best)),
        "best_last_episode": float(np.mean(last_best)),
    }


def observed_rewards(run: dict, table: Table) -> list[float]:
    """-log of the value each full lookup of a run returned (the seed it drew, plus ETTh1's fixed offset)."""
    out = []
    for cid, seed, _epochs, kind, _read in run["charges"]:
        if kind != "full":
            continue
        value = table.obs[cid][int(seed)].best
        if run.get("noise_sd", 0.0) > 0 and len(table.obs[cid]) == 1:
            value = max(value + noise_offset(int(run["seed"]), cid, float(run["noise_sd"])), 1e-9)
        out.append(-float(np.log(value)))
    return out


def floor_compression(runs: list[dict], table: Table, group: int = 8) -> dict[str, Any]:
    """D3: how much one or two wasted proposals (floor = valid minimum - 1) shrink the spread of the valid advantages
    under per-group standard-deviation normalisation, on groups of 8 consecutive lookups of the base model; and how
    much of the within-group reward variance is lookup noise."""
    ratios = {1: [], 2: []}
    noise_share = []
    for run in runs:
        observed = observed_rewards(run, table)
        true = [-float(np.log(table.true_value(c))) for c, _s, _e, k, _r in run["charges"] if k == "full"]
        for start in range(0, len(observed) - group + 1, group):
            r = np.array(observed[start:start + group])
            t = np.array(true[start:start + group])
            if r.std() == 0:
                continue
            noise_share.append(max(0.0, 1.0 - t.var() / r.var()))
            for w in ratios:
                valid = r[: group - w]
                base = (valid - r.mean()) / r.std()
                filled = np.concatenate([valid, np.full(w, valid.min() - 1.0)])
                adv = (filled - filled.mean()) / filled.std()
                ratios[w].append(float(adv[: group - w].std() / base.std()) if base.std() > 0 else np.nan)
    return {"groups": len(noise_share), "compression_one_wasted": float(np.nanmedian(ratios[1])),
            "compression_two_wasted": float(np.nanmedian(ratios[2])),
            "within_group_sd": float(np.median([np.std(observed_rewards(r, table)[:group]) for r in runs])),
            "noise_share_of_within_group_variance": float(np.median(noise_share))}


def lookup_stats(runs: list[dict], table: Table, space: Space, good_revin: bool, arch_rank: dict) -> dict[str, Any]:
    """D7: where an arm's lookups land on the table it searched."""
    values = {c: table.true_value(c) for c in table.ids}
    rank = {c: i for i, c in enumerate(sorted(table.ids, key=values.get))}
    revin, ranks, archs = [], [], []
    for run in runs:
        for cid, _s, _e, kind, _r in run["charges"]:
            if kind == "full":
                revin.append(space.choices[cid]["instance_norm"])
                ranks.append(rank[cid])
                archs.append(arch_rank[space.architecture(cid)])
    proposals = sum(r.get("proposals", 0) for r in runs)
    wasted = sum(r.get("repeats", 0) + r.get("invalid", 0) + r.get("repaired", 0) for r in runs)
    return {"runs": len(runs), "revin_on_share": float(np.mean(revin)), "good_revin_share": float(np.mean(np.array(revin) == good_revin)),
            "median_rank": float(np.median(ranks)), "median_arch_rank": float(np.median(archs)),
            "lookups_per_run": float(len(ranks) / len(runs)),
            "wasted_share_of_proposals": (float(wasted / proposals) if proposals else None)}


def table_facts(tables: dict[str, Table], spaces: dict[str, Space]) -> dict[str, Any]:
    """Cross-table agreement and what drives each table (D7)."""
    out: dict[str, Any] = {}
    arch_scores = {}
    for d, t in tables.items():
        s = spaces[d]
        vals = np.array([np.log(t.true_value(c)) for c in t.ids])
        order = np.argsort(vals)
        revin = np.array([s.choices[c]["instance_norm"] for c in t.ids])
        good = bool(revin[order[:100]].mean() > 0.5)
        shares = {}
        for f in MUTABLE_FIELDS:
            groups = defaultdict(list)
            for c, v in zip(t.ids, vals):
                groups[s.choices[c][f]].append(v)
            shares[f] = float(sum(len(g) * (np.mean(g) - vals.mean()) ** 2 for g in groups.values()) / len(vals) / vals.var())
        archs = defaultdict(list)
        for c, v in zip(t.ids, vals):
            archs[s.architecture(c)].append(v)
        shares["architecture"] = float(sum(len(g) * (np.mean(g) - vals.mean()) ** 2 for g in archs.values()) / len(vals) / vals.var())
        good_arch = defaultdict(list)
        for c, v in zip(t.ids, vals):
            if s.choices[c]["instance_norm"] == good:
                good_arch[s.architecture(c)].append(v)
        arch_scores[d] = {a: float(np.mean(v)) for a, v in good_arch.items()}
        keys = sorted(arch_scores[d])
        near = [abs(arch_scores[d][x] - arch_scores[d][y]) for x, y in itertools.combinations(keys, 2)
                if sum(i != j for i, j in zip(x, y)) == 1]
        allp = [abs(arch_scores[d][x] - arch_scores[d][y]) for x, y in itertools.combinations(keys, 2)]
        out[d] = {"good_revin": good, "revin_on_share_top100": float(revin[order[:100]].mean()), "variance_share": shares,
                  "architectures": len(keys), "neighbour_to_random_gap_ratio": float(np.mean(near) / np.mean(allp))}
    common = sorted(set(tables["ETTh1"].ids) & set(tables["ILI"].ids))
    e = np.array([tables["ETTh1"].true_value(c) for c in common])
    i = np.array([tables["ILI"].true_value(c) for c in common])
    revin = np.array([spaces["ETTh1"].choices[c]["instance_norm"] for c in common])
    shared_archs = sorted(set(arch_scores["ETTh1"]) & set(arch_scores["ILI"]))
    out["spearman_overall"] = float(spearmanr(e, i)[0])
    out["spearman_revin_off"] = float(spearmanr(e[~revin], i[~revin])[0])
    out["spearman_revin_on"] = float(spearmanr(e[revin], i[revin])[0])
    rho, p = spearmanr([arch_scores["ETTh1"][a] for a in shared_archs], [arch_scores["ILI"][a] for a in shared_archs])
    out["spearman_architecture"] = {"rho": float(rho), "p": float(p), "n": len(shared_archs)}
    out["arch_scores"] = {d: {"|".join(map(str, a)): v for a, v in s.items()} for d, s in arch_scores.items()}
    return out


def arch_ranks(scores: dict[str, float]) -> dict[tuple, int]:
    ordered = sorted(scores, key=scores.get)
    return {tuple(_parse(k)): i + 1 for i, k in enumerate(ordered)}


def _parse(key: str) -> tuple:
    out = []
    for part in key.split("|"):
        try:
            out.append(int(part))
        except ValueError:
            out.append(part)
    return tuple(out)


def decision_tokens() -> dict[str, Any]:
    """D4: how many completion tokens carry a choice under the trie (the rest are forced), with the pinned tokenizer
    from the local cache; None when it is not cached."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    except Exception:  # not cached here
        return {"computed": False}
    from leaguetst.architect.league2 import TokenCache, UnseenTrie

    space = Space(Table(table_rows("ILI")).ids)
    cache = TokenCache(lambda text: tok.encode(text, add_special_tokens=False), space, tok.convert_tokens_to_ids("<|im_end|>"))
    trie = UnseenTrie(cache)
    lengths, choices = [], []
    for cid in space.ids:
        tokens = list(cache.tokens[cid])
        lengths.append(len(tokens))
        choices.append(sum(len(trie.allowed(tokens[:t])) > 1 for t in range(len(tokens))))
    return {"computed": True, "tokens_per_completion": float(np.mean(lengths)), "decision_tokens": float(np.mean(choices)),
            "max_tokens": int(max(lengths))}


def compute() -> dict[str, Any]:
    tables = {d: Table(table_rows(d)) for d in HORIZON}
    spaces = {d: Space(t.ids) for d, t in tables.items()}
    facts = table_facts(tables, spaces)
    result: dict[str, Any] = {"tables": {k: v for k, v in facts.items() if k != "arch_scores"}, "training": {}, "ablation_training": {},
                              "floor": {}, "lookups": {}, "dose": {}}
    for source, path in TRAINING.items():
        by_arm = defaultdict(list)
        for r in read_jsonl(path):
            by_arm[r["job"]["rivals"]].append(r)
        result["training"][source] = {arm: training_stats(recs) for arm, recs in sorted(by_arm.items())}
    for item in ABLATIONS:
        result["ablation_training"][item] = training_stats(read_jsonl(ROOT / "results/ablations/rtx" / item / "ILI_T24/training.jsonl"))
    for d, t in tables.items():
        prompted = [r for r in load_runs(ROOT / "results/search/E3" / f"{d}_T{HORIZON[d]}") if r["method"] == "qwen_prompted"]
        result["floor"][d] = floor_compression(prompted, t)
    for d, t in tables.items():
        ranks = arch_ranks(facts["arch_scores"][d])
        good = facts[d]["good_revin"]
        setting = f"{d}_T{HORIZON[d]}"
        groups: dict[str, list[dict]] = defaultdict(list)
        for item in ("E3", "E4", "K4F"):
            for r in load_runs(ROOT / "results/search" / item / setting):
                if r["method"] != "asha":
                    groups[f"{item}:{r['method']}"].append(r)
        for path in sorted((ROOT / "results/ablations/rtx").glob(f"ABL_*/{setting}")):
            for r in load_runs(path):
                groups[f"{path.parent.name}:{r['method']}"].append(r)
        result["lookups"][d] = {name: lookup_stats(runs, t, spaces[d], good, ranks) for name, runs in sorted(groups.items())}
    registered = json.loads((ROOT / "results/ablations/LLM-registered.json").read_text())
    steps = registered["families"]["AB-G"]["tests"]["step trend"]
    result["dose"] = {"ili_auc_by_steps": {k: v["mean"] for k, v in steps["levels"].items()}, "rho": steps["rho"], "p": steps["p"],
                      "reject": steps["reject"]}
    e4_claims = json.loads((ROOT / "docs/claims/E4.json").read_text())["claims"]
    result["e4_league_vs_none"] = {c["name"]: c["p"] for c in e4_claims if "vs grpo_none" in c["name"]}
    for d in HORIZON:
        result.setdefault("in_table_auc", {})[d] = {}
        for item in ("E3", "E4"):
            summary = json.loads((ROOT / "results/search" / item / f"{d}_T{HORIZON[d]}" / "summary.json").read_text())
            for method, entry in summary["methods"].items():
                result["in_table_auc"][d][f"{item}:{method}"] = entry["auc_sd"]
    result["tokens"] = decision_tokens()
    tests = better = worse = 0
    worse_methods = set()
    for d in HORIZON:
        analysis = json.loads((ROOT / "results/picks" / f"{d}_T{HORIZON[d]}_analysis.json").read_text())
        for name, entry in analysis["vs_random"].items():
            method, budget = name.split(" vs random @")
            tests += 1
            if entry["significant_after_holm"]:
                lower = analysis["methods"][method][budget]["mean"] < analysis["methods"]["random"][budget]["mean"]
                better += lower
                worse += not lower
                if not lower:
                    worse_methods.add(method)
    result["ceiling"] = {"tests": tests, "better_than_random": better, "worse_than_random": worse,
                         "worse_methods": sorted(worse_methods)}
    result["sigma"] = {dset: t.seed_sd() for dset, t in tables.items()}
    result["onpolicy_mean_max"] = float(max(s["onpolicy_mean"] for path in TRAINING.values() for r in read_jsonl(path)
                                            for s in r["log"] if s.get("onpolicy_mean") is not None))
    from leaguetst.architect.league2 import pooled_rank_scores, rank_advantages

    result["rank_advantage_sd"] = float(rank_advantages(pooled_rank_scores(list(range(8)), [])).std())
    return result


def f(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}"


def render(d: dict[str, Any]) -> str:
    t, tr, ab, fl, lk = d["tables"], d["training"], d["ablation_training"], d["floor"], d["lookups"]
    e_src, i_src = tr["ETTh1"], tr["ILI"]
    li, le = lk["ILI"], lk["ETTh1"]
    tok = d["tokens"]
    kl_note = (f"A completion has {f(tok['tokens_per_completion'], 1)} tokens on average, of which "
               f"{f(tok['decision_tokens'], 1)} carry a choice (the trie forces the rest, where the KL is 0), so per "
               f"decision token the last-10-step KL is about {f(e_src['league']['kl_last10'] * tok['tokens_per_completion'] / tok['decision_tokens'], 3)} "
               f"(ETTh1-trained league) and {f(i_src['league']['kl_last10'] * tok['tokens_per_completion'] / tok['decision_tokens'], 3)} (ILI-trained league)."
               if tok.get("computed") else "The decision-token count needs the pinned tokenizer, which is not cached here.")

    def row(name: str, s: dict) -> str:
        waste = "" if s["wasted_share_of_proposals"] is None else f(s["wasted_share_of_proposals"])
        return (f"| {name} | {s['runs']} | {f(s['revin_on_share'])} | {s['median_rank']:.0f} | {s['median_arch_rank']:.0f} | "
                f"{f(s['lookups_per_run'], 0)} | {waste} |")

    def lookup_table(stats: dict, names: list[tuple[str, str]]) -> list[str]:
        lines = ["| arm | runs | instance-norm on, share of lookups | median table rank of lookups (of 2,368) | "
                 "median architecture rank (of 74) | lookups per run | wasted share of proposals |",
                 "|---|---|---|---|---|---|---|"]
        return lines + [row(label, stats[key]) for key, label in names if key in stats]

    ili_names = [("E3:random", "random search (E3)"), ("E3:re", "RE (E3)"), ("E3:tpe", "TPE (E3)"),
                 ("E3:qwen_prompted", "prompted Qwen (E3)"), ("ABL_P_ref_local:qwen_prompted_1.5b_local", "prompted Qwen (AB-P, RTX)"),
                 ("E4:grpo_league_from_ETTh1", "league GRPO from ETTh1 (E4)"), ("E4:grpo_none_from_ETTh1", "no-league GRPO from ETTh1 (E4)"),
                 ("ABL_G_steps30_local:grpo_league_from_ETTh1", "league GRPO, 30 steps (AB-G)"),
                 ("ABL_G_steps120_local:grpo_league_from_ETTh1", "league GRPO, 120 steps (AB-G)"),
                 ("E4:portfolio_from_ETTh1", "ETTh1 portfolio (E4)"), ("E4:tpe_warm_from_ETTh1", "warm-started TPE (E4)")]
    ett_names = [("E3:random", "random search (E3)"), ("E3:re", "RE (E3)"), ("E3:tpe", "TPE (E3)"),
                 ("E3:qwen_prompted", "prompted Qwen (E3)"), ("E4:grpo_league_from_ILI", "league GRPO from ILI (E4)"),
                 ("E4:grpo_none_from_ILI", "no-league GRPO from ILI (E4)"), ("E4:grpo_uniform_from_ILI", "uniform-rival GRPO from ILI (E4)"),
                 ("E4:portfolio_from_ILI", "ILI portfolio (E4)"), ("E4:tpe_warm_from_ILI", "warm-started TPE (E4)")]
    auc = d["in_table_auc"]
    dose = d["dose"]["ili_auc_by_steps"]
    grpo_waste = [s["wasted_share_of_proposals"] for dset in lk.values() for k, s in dset.items()
                  if k.startswith("E4:grpo_") and s["wasted_share_of_proposals"] is not None]
    all_arms = [s for source in tr.values() for s in source.values()]
    sigma = {"ETTh1": d["sigma"]["ETTh1"], "ILI": d["sigma"]["ILI"]}
    best_moves = [abs(s["best_last_episode"] - s["best_first_episode"]) / sigma[src] for src, a in tr.items() for s in a.values()]
    spreads = [s["within_group_sd"] for s in fl.values()]
    rank_sd = d["rank_advantage_sd"]
    lines = [
        "# E4b diagnosis: why E4's league GRPO showed no advantage",
        "",
        "Generated by scripts/e4b_diagnosis.py from E4's training logs, E3, E4, K4F and AB run files, the E1 tables in",
        "results/ledger.jsonl, docs/claims/E4.json and results/ablations/LLM-registered.json (values in",
        "results/e4b/diagnosis.json). No GPU, no test row. E4's registered result is unchanged by anything here; this",
        "page only motivates E4b (docs/prereg_E4b.md).",
        "",
        "Folder names: results/runs/E4/soumitra_ILI_T24/training.jsonl holds the policies trained on ETTh1 (deployed on",
        "ILI), and soumitra_ETTh1_T336 the policies trained on ILI.",
        "",
        "## Summary: hypotheses, not established causes",
        "",
        "The five items below are hypotheses from E4's logs, chosen after E4's result was known; E4b tests the first one",
        "directly (the norelabel2 arm) and the others only as part of a bundle. Two limits come first.",
        "",
        f"- Ceiling: on fresh-seed picks no method has beaten random search. In the registered pick reseeds, "
        f"{d['ceiling']['better_than_random']} of {d['ceiling']['tests']} tests against random search reject in favour of the "
        f"method after Holm, and {d['ceiling']['worse_than_random']} reject against it ({', '.join(d['ceiling']['worse_methods'])}; "
        "results/picks/*_analysis.json), so even a repaired GRPO has little room to show an advantage on this endpoint.",
        "- Two observations cut against the account below: the trained policies repeated evaluated configs more often than "
        "the untrained model (D7), so the floor penalty did not stop repeats; and D3 is measured on the untrained model's "
        "lookups, not on the trained policies' groups, which E4 did not log.",
        "",
        "1. The RL worked on the source table and learned the wrong thing for the target. Trained policies put their",
        "   lookups on the source table's preferred instance-norm value and architectures, which the target table ranks",
        "   low: on ILI the ETTh1-trained league policies looked up instance-norm-on configs in "
        f"{f(li['E4:grpo_league_from_ETTh1']['revin_on_share'])} of lookups (prompted Qwen {f(li['E3:qwen_prompted']['revin_on_share'])}, "
        f"TPE {f(li['E3:tpe']['revin_on_share'])}), and their lookups' median table rank was "
        f"{li['E4:grpo_league_from_ETTh1']['median_rank']:.0f}, worse than random search's {li['E3:random']['median_rank']:.0f}.",
        "2. The two tables disagree, so a fixed preference cannot transfer: Spearman between their rankings is "
        f"{f(t['spearman_overall'])} overall, {f(t['spearman_revin_off'])} and {f(t['spearman_revin_on'])} within each instance-norm "
        f"value, and {f(t['spearman_architecture']['rho'])} over the {t['spearman_architecture']['n']} architectures "
        f"(p {t['spearman_architecture']['p']:.1g}).",
        f"3. Wasted proposals cost signal: {f(min(grpo_waste))} to {f(max(grpo_waste))} of deployed E4 GRPO proposals "
        "repeated an evaluated config, and in training "
        f"{f(e_src['league']['steps_with_waste_share'])} (ETTh1) and {f(i_src['league']['steps_with_waste_share'])} (ILI) of league "
        "updates had at least one, whose floor reward shrinks the spread of the valid proposals' advantages to a median "
        f"{f(fl['ETTh1']['compression_one_wasted'])} (ETTh1) and {f(fl['ILI']['compression_one_wasted'])} (ILI) of its size without it.",
        "4. The league could hardly matter: rivals entered only the group mean and standard deviation, which leaves the "
        "expected update approximately unchanged when each reward depends only on its own proposal (exactly for the mean, "
        "Gao et al. 2026, below); league and no-league training curves and deployments do not differ.",
        "5. No implementation bug was found in the reward sign, advantage, sampling, masking, KL or LoRA update. "
        "Zero-variance groups were rare and the policies did move, so more steps or a larger group are not supported "
        "by the evidence; the AB-G arms show more training made transfer worse.",
        "",
        "## D1. How much RL the budget allowed",
        "",
        "| policies trained on | arm | policies | updates per policy (of 60 steps) | episodes per policy | training epochs per policy | median seconds per step |",
        "|---|---|---|---|---|---|---|",
    ]
    for source, arms in tr.items():
        for arm, s in arms.items():
            lines.append(f"| {source} | {arm} | {s['policies']} | {f(s['updates_per_policy'], 1)} | {f(s['episodes_per_policy'], 1)} | "
                         f"{s['training_epochs_per_policy']:.0f} | {f(s['seconds_per_step_median'], 1)} |")
    lines += [
        "",
        "A step that ran out of the episode's budget mid-group made no update (llm.py `train`), so each episode boundary",
        f"cost one update. Each policy made {f(min(s['updates_per_policy'] for s in all_arms), 1)} to "
        f"{f(max(s['updates_per_policy'] for s in all_arms), 1)} updates of 8 proposals over {f(min(s['episodes_per_policy'] for s in all_arms), 1)} "
        f"to {f(max(s['episodes_per_policy'] for s in all_arms), 1)} search episodes of 100 full-run equivalents; only the first half of "
        "each episode falls in the headline budgets 25 and 50.",
        "",
        "## D2. Signal inside each GRPO group",
        "",
        "| policies trained on | arm | zero-variance groups | updates with a wasted proposal | repeat rate | invalid rate | distinct configs per group | updates with rivals in the baseline |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for source, arms in tr.items():
        for arm, s in arms.items():
            lines.append(f"| {source} | {arm} | {f(s['zero_variance_share'], 3)} | {f(s['steps_with_waste_share'])} | {f(s['repeat_rate'])} | "
                         f"{f(s['invalid_rate'])} | {f(s['unique_rate'])} | {f(s['rivals_in_baseline_share'])} |")
    lines += [
        "",
        "Zero variance is counted as for the no-rival arm: every proposal the same config, or every proposal a repeat.",
        "Constrained decoding made every proposal a feasible config (invalid rate 0), so K3 held; repeats were the",
        "only waste. E4 logged no per-proposal rewards, so the within-group spread is measured on prompted Qwen's",
        "lookups (D3).",
        "",
        "## D3. The floor reward and the noise in the advantage",
        "",
        "A wasted proposal scored the group's valid minimum minus 1 (episode.py `fill_wasted`); advantages were then",
        "divided by the group's standard deviation. On groups of 8 consecutive lookups of the base model:",
        "",
        "| table | groups | median within-group SD of -log MSE | share of that variance that is lookup noise | valid-advantage spread left with 1 wasted | with 2 wasted |",
        "|---|---|---|---|---|---|",
    ]
    for dset, s in fl.items():
        lines.append(f"| {dset} | {s['groups']} | {f(s['within_group_sd'], 4)} | {f(s['noise_share_of_within_group_variance'])} | "
                     f"{f(s['compression_one_wasted'], 3)} | {f(s['compression_two_wasted'], 3)} |")
    lines += [
        "",
        "A floor one full unit of -log MSE below the group sits far outside a median within-group spread of "
        f"{f(min(spreads), 3)} to {f(max(spreads), 3)},",
        "so whenever a group held a repeat, the per-group standard deviation was set by the floor and the valid",
        "proposals got nearly equal advantages: the update mostly said \"do not repeat\", not \"prefer the better",
        "config\". Where no floor is present, the per-group normalisation scales lookup noise up to unit size,",
        "which Dr. GRPO identifies as a difficulty bias of dividing by the group standard deviation.",
        "",
        "## D4. How far the policies moved (KL)",
        "",
        "| policies trained on | arm | KL per token, first 10 steps | last 10 steps | largest |",
        "|---|---|---|---|---|",
    ]
    for source, arms in tr.items():
        for arm, s in arms.items():
            lines.append(f"| {source} | {arm} | {f(s['kl_first10'], 4)} | {f(s['kl_last10'], 4)} | {f(s['kl_max'], 3)} |")
    lines += [
        "",
        kl_note,
        "E4 did not log the policy's entropy; distinct configs per group (D2) stayed near 1, so there was no collapse",
        "inside a group. Small as the KL is, it was enough to move the one decision that dominates each table (D7).",
        "",
        "## D5. What the league did",
        "",
        f"Rivals entered the baseline in {f(e_src['league']['rivals_in_baseline_share'])} (ETTh1-trained) and "
        f"{f(i_src['league']['rivals_in_baseline_share'])} (ILI-trained) of league updates (every step but the first of an",
        "episode). They were configs the same episode had evaluated, drawn by a past snapshot's probability, and they",
        "entered only the mean and standard deviation of the advantage. When a proposal's reward depends only on",
        "itself, subtracting a mean of other rewards lowers variance without changing the expected update (Gao et al.",
        "2026). E4 also divided by a standard deviation that includes the group's own rewards, so for E4 this holds only",
        "approximately: the league could change little beyond the step size. The data agree:",
        "",
        "| policies trained on | arm | mean reward, first 8 steps of episode 1 | first 8 steps of the last episode with 8 | best MSE after 8 steps, episode 1 | last episode with 8 |",
        "|---|---|---|---|---|---|",
    ]
    for source, arms in tr.items():
        for arm, s in arms.items():
            lines.append(f"| {source} | {arm} | {f(s['reward_first_episode'], 4)} | {f(s['reward_last_episode'], 4)} | "
                         f"{f(s['best_first_episode'], 4)} | {f(s['best_last_episode'], 4)} |")
    lines += ["", "E4's registered league-against-none tests (docs/claims/E4.json):", ""]
    lines += [f"- {name}: p {p:.3g}" for name, p in d["e4_league_vs_none"].items()]
    lines += [
        "",
        "## D6. Did the policy improve on its own table",
        "",
        "On the mean, not on the best (compared over the first 8 steps of each episode, because the 60-step cut",
        "truncates the last episode and early steps see a short history): the mean reward of proposals rose from the",
        "first to the last such episode for every arm of the D5 table, while the best MSE after 8 steps moved by at most "
        f"{f(max(best_moves))} pooled seed SD, in both directions. The training objective",
        "(mean -log MSE of proposals) and the endpoint (the incumbent, a minimum) disagree; learned black-box optimisers",
        "trained on observed improvement over the best so far beat those trained on the sum of observed values",
        "(Chen et al. 2017). AB-G arms trained on ETTh1 longer or with another KL weight:",
        "",
        "| AB-G arm | updates per policy | mean reward, first 8 steps of episode 1 | last episode with 8 | best after 8 steps, episode 1 | last |",
        "|---|---|---|---|---|---|",
    ]
    for item, s in ab.items():
        lines.append(f"| {item} | {f(s['updates_per_policy'], 1)} | {f(s['reward_first_episode'], 4)} | {f(s['reward_last_episode'], 4)} | "
                     f"{f(s['best_first_episode'], 4)} | {f(s['best_last_episode'], 4)} |")
    lines += [
        "",
        "## D7. Why it does not transfer",
        "",
        "| table | instance-norm on among its top 100 | variance share: instance norm | architecture | one-field architecture neighbours' gap / random pairs' gap |",
        "|---|---|---|---|---|",
    ]
    for dset in ("ETTh1", "ILI"):
        s = t[dset]
        lines.append(f"| {dset} | {f(s['revin_on_share_top100'])} | {f(s['variance_share']['instance_norm'])} | "
                     f"{f(s['variance_share']['architecture'])} | {f(s['neighbour_to_random_gap_ratio'])} |")
    lines += [
        "",
        f"Rankings across tables: Spearman {f(t['spearman_overall'])} over all configs, {f(t['spearman_revin_off'])} among "
        f"instance-norm-off configs, {f(t['spearman_revin_on'])} among instance-norm-on configs, and {f(t['spearman_architecture']['rho'])} "
        "over architectures (each table's architecture score is its mean -log MSE with the table's better instance-norm value).",
        "",
        "Where each arm's lookups land, ILI table (target of the ETTh1-trained policies):",
        "",
        *lookup_table(li, ili_names),
        "",
        "ETTh1 table (target of the ILI-trained policies):",
        "",
        *lookup_table(le, ett_names),
        "",
        "In-table AUC of regret in pooled seed-SD units (summary.json files; ILI held out, ETTh1 in-sample; descriptive):",
        f"on ILI, league GRPO {f(auc['ILI']['E4:grpo_league_from_ETTh1'])}, prompted Qwen {f(auc['ILI']['E3:qwen_prompted'])}, "
        f"RE {f(auc['ILI']['E3:re'])}, TPE {f(auc['ILI']['E3:tpe'])}, random {f(auc['ILI']['E3:random'])}; on ETTh1, league GRPO "
        f"{f(auc['ETTh1']['E4:grpo_league_from_ILI'])}, prompted Qwen {f(auc['ETTh1']['E3:qwen_prompted'])}, RE {f(auc['ETTh1']['E3:re'])}, "
        f"TPE {f(auc['ETTh1']['E3:tpe'])}, random {f(auc['ETTh1']['E3:random'])}.",
        "",
        "On the target the trained policies kept the source's instance-norm value and architectures. With so few lookups",
        "on the other instance-norm value, their prompt rarely held evidence against the learned preference, so the",
        "evaluated configs in context could not correct it. Their lookups landed below random search's and below those",
        "of the untrained model they started from.",
        "",
        "## D8. More training, worse transfer",
        "",
        "AB-G (registered, results/ablations/LLM-registered.json): ILI AUC by GRPO steps on ETTh1 (0 is the untrained",
        "prompted reference): " + ", ".join(f"{k} steps {f(v)}" for k, v in sorted(dose.items(), key=lambda kv: int(kv[0]))) +
        f"; Spearman trend {f(d['dose']['rho'])}, p {d['dose']['p']:.2g}, rejected {d['dose']['reject']} (AB4 nesting caveat applies).",
        "The jump is between 0 and 30 steps: a short training run already fixes the source's preference.",
        "",
        "## D9. Code checks (leaguetst/architect/llm.py, episode.py, prompt.py, constrained.py)",
        "",
        "- Reward sign: -log(val MSE), higher is better; wasted proposals score below every valid one. Correct.",
        "- Advantage: (own - mean(own + rivals)) / std(own + rivals), rivals included as registered (A19, A20); free",
        "  rivals come only from configs evaluated before the step. As registered; see D3 and D5 for its effects.",
        "- Sampling: plain ancestral sampling at temperature 1 with the trie mask, scored under the same mask; the",
        f"  largest per-token mean gap in any logged step of the rerun was {f(d['onpolicy_mean_max'], 4)} (limit 0.05, A22). Correct.",
        "- Log-probabilities: the slice `logits_to_keep = completion + 1` then `[:, :-1]` aligns each logit with the",
        "  token it predicts; padded positions are masked before the -inf can reach the loss. Correct.",
        "- KL: k3 estimator against the base model with the adapter disabled, under the same mask. Correct.",
        "- LoRA: the optimiser holds the default adapter's parameters only; the KL grows from 0 at step 1 (D4), so the",
        "  adapter is updated. The league's rival adapter is restored to the default in a `finally`. Correct.",
        "- Within-group duplicates of a new config are looked up once and both copies get its reward (no extra",
        "  charge). Unbiased; kept in version 2.",
        "- Prompt: lists every field with its allowed values and the best 24 evaluated configs; the feasible set (the",
        "  parameter cap) is enforced by the trie, not stated. It does not show all evaluated configs, so a policy",
        "  cannot see which unshown configs are repeats (part of D2's waste). The sentence about over-cap configs is",
        "  stale under trie decoding (A23, disclosed). No leak: the prompt holds only validation values the search paid for.",
        "",
        "## Fixes: supported, rejected",
        "",
        "Adopted in version 2 (leaguetst/architect/league2.py, llm2.py; registered in docs/prereg_E4b.md):",
        "",
        "- Relabelled training episodes (from D7, D8): each training episode permutes the 74 architectures and the",
        "  values of n_heads, dropout and instance_norm (every architecture holds all 32 combinations, so this is a",
        "  bijection of the feasible set). No fixed preference pays across episodes; reading the evaluated configs in",
        "  the prompt does. The idea is that of domain randomisation (Tobin et al. 2017: vary the training environment",
        "  until the real one is one more variation) and of learned optimisers trained over many functions or tasks",
        "  (Chen et al. 2017, OptFormer 2022). Cost: architecture neighbours are partly alike on the real tables (D7 gap",
        "  ratio), and relabelled episodes do not keep that local structure.",
        "- Decoding onto unseen configs (from D2, D3): the trie holds only configs the episode has not evaluated, so no",
        "  proposal is wasted and no floor reward is needed.",
        "- Rivals in the reward, with rank advantages (from D3, D5, D6): each proposal's reward is its rank among the",
        "  group and up to 4 earlier configs of the episode, drawn with weight (strength)^2, strength being the share of",
        "  the episode's configs a rival beats or ties. A proposal is paid for beating strong earlier configs, which",
        "  moves the objective toward improving the incumbent. Opponents in the reward rather than only the baseline",
        "  follow Elo-Evolve (Zhao et al. 2026), which draws opponents of similar rating; version 2 favours strong ones",
        "  because the endpoint is the incumbent. The centred ranks are multiplied by a constant (sqrt 12) with no",
        "  per-group standard deviation (Dr. GRPO), so lookup noise is not scaled up; 8 distinct rewards without rivals",
        f"  give advantages with SD {f(rank_sd)}, close to E4's 1, next to the unchanged KL weight. The loss sums over",
        "  tokens and divides by a constant, the longest canonical config in tokens (Dr. GRPO).",
        "- Training episodes of 50 full-run equivalents instead of 100 (from D1): the headline budgets are 25 and 50,",
        "  and relabelling needs many distinct episodes; the same 60 steps give about twice as many.",
        "",
        "Rejected:",
        "",
        "- A novelty or dedup bonus in the reward: unseen decoding removes repeats outright, so a bonus has nothing left",
        "  to correct.",
        "- Prioritised rival choice as a baseline-only change: with rivals only in the baseline, no way of choosing them",
        "  changes the expected update (D5); rival choice matters only once rivals are in the reward, as adopted.",
        "- More steps or a larger group: zero-variance groups were rare (D2), the policies moved (D4), and more steps",
        "  made transfer worse (D8). Steps stay at 60 and the group at 8.",
        "- Prompt changes: the prompt already lists the fields and values; unseen decoding makes the full history",
        "  unnecessary; changing it would confound the comparison with prompted Qwen. Unchanged (same digest).",
        "- Temperature or KL schedule: no entropy collapse inside groups (D2); the AB-G KL levels 0, 0.04 and 0.1 did",
        "  not differ (LLM-registered.json, KL trend not rejected). Unchanged.",
        "",
        "## Papers (opened by the lit-scout this session, 30 Nov 2026)",
        "",
        "- Gao et al. 2026, When Rewards Depend on the Group, GRPO Plays a Tournament, arXiv 2611.02404, https://arxiv.org/abs/2611.02404",
        "- Liu et al. 2025, Understanding R1-Zero-Like Training (Dr. GRPO), arXiv 2503.20783, https://arxiv.org/abs/2503.20783",
        "- Yu et al. 2025, DAPO, arXiv 2503.14476, https://arxiv.org/abs/2503.14476",
        "- Shao et al. 2024, DeepSeekMath (GRPO), arXiv 2402.03300, https://arxiv.org/abs/2402.03300",
        "- Tobin et al. 2017, Domain Randomization, arXiv 1703.06907, https://arxiv.org/abs/1703.06907",
        "- Chen et al. 2017, Learning to Learn without Gradient Descent by Gradient Descent, arXiv 1611.03824, https://arxiv.org/abs/1611.03824",
        "- Chen et al. 2022, Towards Learning Universal Hyperparameter Optimizers with Transformers (OptFormer), arXiv 2205.13320, https://arxiv.org/abs/2205.13320",
        "- Zhao et al. 2026, Elo-Evolve, arXiv 2602.13575, https://arxiv.org/abs/2602.13575",
        "",
        "Not opened this session, so not cited: the AlphaStar paper's definition of prioritised fictitious self-play",
        "(the Nature page redirected to a login) and the centred-rank fitness shaping of Salimans et al. 2017 (the PDF",
        "text could not be extracted). Version 2's rival weighting and rank scores are defined in league2.py on their own terms.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    result = compute()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    OUT_MD.write_text(render(result))
    print(f"wrote {OUT_JSON.relative_to(ROOT)} and {OUT_MD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
