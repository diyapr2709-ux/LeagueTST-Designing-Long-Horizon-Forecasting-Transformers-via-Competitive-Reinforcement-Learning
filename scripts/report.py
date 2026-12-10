"""Regenerate docs/REPORT_DRAFT.md from results/ledger.jsonl.

Every number in the draft comes from the ledger through this script, so a
table in the report can always be rebuilt and checked.

Example:
    python scripts/report.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.ledger import read_rows  # noqa: E402

OUT = ROOT / "docs" / "REPORT_DRAFT.md"


def table_section(rows: list[dict]) -> list[str]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row["item"] in ("E1", "E3b", "PICK"):
            groups[(row["item"], row["dataset"], row["horizon"], row["seed"])].append(row)
    lines = [
        "## Tabular benchmark",
        "",
        "| item | dataset | T | seed | configs | best val MSE | median val MSE | mean epochs run | mean best epoch | GPU hours |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(groups):
        group = groups[key]
        vals = [r["best_val_mse"] for r in group]
        hours = sum(r.get("wall_seconds") or 0 for r in group) / 3600
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {len(group)} | {min(vals):.4f} | {median(vals):.4f} | "
            f"{mean(r['epochs_run'] for r in group):.1f} | {mean(r['best_epoch'] for r in group):.1f} | {hours:.2f} |"
        )
    return lines


def seed_section(rows: list[dict]) -> list[str]:
    by_config: dict[tuple, dict[int, float]] = defaultdict(dict)
    for row in rows:
        by_config[(row["item"], row["dataset"], row["horizon"], row["config_id"])][row["seed"]] = row["best_val_mse"]
    lines = ["", "## Seed spread of table entries", "",
             "Configs (or, for E6 and RQ3C, named arms) with at least 3 seeds; each arm counts once.", "",
             "| item | dataset | T | configs or arms with 3+ seeds | median seed SD | median SD / mean |", "|---|---|---|---|---|---|"]
    summary: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    for (item, dataset, horizon, _), seeds in by_config.items():
        if len(seeds) >= 3:
            values = list(seeds.values())
            summary[(item, dataset, horizon)].append((stdev(values), stdev(values) / mean(values)))
    for key in sorted(summary):
        sds = summary[key]
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {len(sds)} | {median(s for s, _ in sds):.4f} | {median(r for _, r in sds):.3f} |")
    return lines


E6_VERIFY = ROOT / "results" / "verify" / "E6"

# Caption of the E6 table, verbatim from the E6 critic (docs/verdicts/E6.md, fix 4).
E6_CAPTION = [
    "Validation only (the selection split), descriptive: mean and SD over seeds, no interval and no statistic. Arms: "
    "PatchTST/42 and table_best (the E1 table's best config by multi-seed mean at the selection setting, ETTh1 T=336 "
    "and ILI T=24) on both datasets, and table_best's RevIN-on twin on ETTh1 (A23); seeds 2021 to 2030, 100 epochs, "
    "patience 100, the dataset's audited recipe. Best-epoch: the lowest validation MSE in the 100 epochs, whose "
    "checkpoint is kept; the epoch is chosen on these same windows. Epoch 30: the value at epoch 30 and the best value "
    "in epochs 1 to 30 without early stopping (A23; selection used a 30-epoch cap and patience 10). GPU: runs per card, "
    "from the ledger; E6's comparisons are cross-device inside Modal on both datasets (on ETTh1, table_best and its "
    "twin on A10G only, PatchTST/42 on A10 and A10G; no run was on the L4 the plan named, K5).",
    "",
    "Selection: table_best was chosen on these validation windows, and at every horizon of both datasets the windows "
    "lie in the same validation period, so its values here carry that selection. At its selection horizon its seeds "
    "2021 to 2023 are the seeds it was chosen on, rerun with the same recipe, so their first 30 epochs repeat the E1 "
    "selection runs up to the GPU card. The seed-level part is measured by A39 (A39 table below); the "
    "window-level part is not measured. On ETTh1 a model without RevIN (DLinear) has had lower validation and higher "
    "test MSE than PatchTST/42 (PLAN A7). On ILI, table_best's seeds 2026 to 2030 were added under A23 after seeds "
    "2021 to 2025 had been read, and E6's ILI validation values are not cited as evidence (A23): every ILI horizon's "
    "validation windows lie in the weeks on which table_best was selected.",
    "",
    "What this table cannot show: whether table_best beats PatchTST/42. That is E6's registered primary, read once on "
    "the test split: per dataset, a seed-level permutation test on the four-horizon mean of exact test MSE, Holm over "
    "the two datasets (A8, A23, A31); the twin against table_best is a one-sided secondary (A23 item 2). No arm was "
    "chosen by a search method (no LeagueTST-winner arm, credit arena 23 Nov item 4; A7's random-search-winner arm was "
    "not run), so E6 bears on no RQ1 question. The three ETTh1 arms are not a factorial design (the twin is a copy of "
    "the selected config; PatchTST/42's shape is outside the table's grid), and no normalisation or shape effect is "
    "formed from them, alone or with RQ3C's arms. RQ3C's arms (A35) are reported in their own section and are not set "
    "beside table_best before the test (A35 addendum 1, outcomes (a) and (b)).",
]


def arms_section(rows: list[dict], verify_dir: Path | None = None) -> list[str]:
    """E6 arms only; RQ3C's arms are reported in rq3c_section and never set beside table_best (docs/verdicts/E6.md)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row["item"] == "E6":
            groups[(row["dataset"], int(row["horizon"]), row["config_id"])].append(row)
    if not groups:
        return []
    # A23: every E6 arm reports its epoch-30 validation MSE beside its best-epoch value, because selection used
    # 30 epochs (patience 10) and E6 trains 100. Both readings of "epoch-30" are given: the value at epoch 30
    # and the best value in epochs 1 to 30.
    lines = ["", "## E6: final training, validation MSE by arm (validation only, descriptive; test split not opened)", ""]
    lines += E6_CAPTION
    lines += ["", "| dataset | T | arm | seeds | best-epoch val MSE, mean | SD | at epoch 30 | best in epochs 1-30 | "
                  "GPU (runs) | validation windows |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for (dataset, horizon, arm), group in sorted(groups.items()):
        cards: dict[str, int] = defaultdict(int)
        for r in group:
            cards[r.get("gpu") or r.get("device") or "unknown"] += 1
        gpu = ", ".join(f"{n} on {g}" for g, n in sorted(cards.items()))
        windows = sorted({int(r["val"]["n_samples"]) for r in group if (r.get("val") or {}).get("n_samples") is not None})
        win = ", ".join(str(w) for w in windows) if windows else "n/a"
        values = [r["best_val_mse"] for r in group]
        sd = stdev(values) if len(values) > 1 else 0.0
        curves = [r.get("val_curve") or [] for r in group]
        at30 = [c[29] for c in curves if len(c) >= 30]
        best30 = [min(c[:30]) for c in curves if c]
        cell30 = f"{mean(at30):.4f}" if len(at30) == len(group) else "n/a"
        cellb30 = f"{mean(best30):.4f}" if len(best30) == len(group) else "n/a"
        lines.append(f"| {dataset} | {horizon} | {arm} | {len(values)} | {mean(values):.4f} | {sd:.4f} | {cell30} | "
                     f"{cellb30} | {gpu} | {win} |")
    # E6 critic re-review, new item 2: the line keys on the verifier's PASS marker, not on the folder.
    verify_dir = E6_VERIFY if verify_dir is None else verify_dir
    if (verify_dir / "table_verified").exists():
        lines += ["", "Verifier re-score: results/verify/E6/ (PASS)."]
    else:
        lines += ["", "Verifier re-score: pending (results/verify/E6/verdict.txt)."]
    return lines


def selection_optimism_section(path: Path | None = None, verify_dir: Path | None = None) -> list[str]:
    """A39: table_best's seed-level selection optimism at its selection horizons (results/optimism/), under E6."""
    o = load(path or ROOT / "results" / "optimism" / "selection_seeds.json")
    if not o:
        return []
    verify_dir = verify_dir or ROOT / "results" / "verify"
    sel, fresh, epochs = o["selection_seeds"], o["fresh_seeds"], o["epochs"]
    sel_label, fresh_label = f"{sel[0]} to {sel[-1]}", f"{fresh[0]} to {fresh[-1]}"
    level = f"{100 * o['level']:.0f}%"
    ci = lambda w: f"{w['diff']:+.4f} [{w['low']:+.4f}, {w['high']:+.4f}]"
    lines = ["", f"A39, seed-level selection optimism at the selection horizons (scripts/selection_optimism.py; "
                 f"results/optimism/selection_seeds.json). Value: each E6 run's best validation MSE in epochs 1 to {epochs} "
                 f"(the A23 column; selection used a {epochs}-epoch cap), with the best-epoch value (best over the 100 epochs) beside "
                 f"it as a reference; the registered value, interval and sentences use the epochs 1 to {epochs} column only. "
                 f"Per arm, the mean over seeds {fresh_label} minus the mean over seeds {sel_label}, with a Welch {level} "
                 "interval (Welch-Satterthwaite df); patchtst42 and the twin are controls for any seed-block effect. Stated "
                 "with A39 before any value: E6's PatchTST/42 ETTh1 runs are split between A10 and A10G (A35 addendum 1; GPUs "
                 "per arm below), so its control mixes a small device term; the window-level part of selection optimism "
                 "(table_best was chosen on these same windows) is not measured; other horizons are not read. Descriptive, "
                 "validation only; " + verified_note(verify_dir / "E6" / "optimism_verified", "results/verify/E6/") + ".", "",
             f"| dataset | T | arm | GPUs | best in epochs 1-{epochs}: seeds {sel_label} | seeds {fresh_label} | difference "
             f"[Welch {level}] | best-epoch (reference, A39 registers no interval on it): seeds {sel_label} | "
             f"seeds {fresh_label} | difference |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    references, sentences = [], []
    for _, setting in sorted(o["settings"].items()):
        arms = setting["arms"]
        for arm, e in arms.items():
            gpus: dict[str, int] = defaultdict(int)
            for run in e["seeds"].values():
                gpus[run["gpu"]] += 1
            b, f = e["best_in_epochs_1_30"], e["final"]
            lines.append(f"| {setting['dataset']} | {setting['horizon']} | {arm} | "
                         + ", ".join(f"{g} x{c}" for g, c in sorted(gpus.items())) + " | "
                         f"{b['selection_mean']:.4f} | {b['fresh_mean']:.4f} | {ci(b)} | "
                         f"{f['selection_mean']:.4f} | {f['fresh_mean']:.4f} | {f['diff']:+.4f} |")
        selected = next(arm for arm, e in arms.items() if e["selected"])
        ref = arms[selected]["e1_reference"]
        values = ", ".join(f"{v:.4f}" if v is not None else "n/a" for v in ref["values"].values())
        references.append(f"{setting['dataset']} T={setting['horizon']} ({ref['config_id']}): {values}"
                          + (f" (mean {ref['mean']:.4f})" if ref["mean"] is not None else ""))
        w = arms[selected]["best_in_epochs_1_30"]
        controls = [(arm, e["best_in_epochs_1_30"]["diff"]) for arm, e in arms.items() if not e["selected"]]
        moved = " and ".join(f"{d:+.4f} ({arm})" for arm, d in controls)
        sentences.append(f"At its selection horizon ({setting['dataset']} T={setting['horizon']}), {selected}'s validation "
                         f"value on seeds {fresh_label} was {abs(w['diff']):.4f} (Welch {level} interval of the difference "
                         f"[{w['low']:+.4f}, {w['high']:+.4f}]) {'above' if w['diff'] >= 0 else 'below'} its value on its "
                         f"three selection seeds; the unselected arm{'s' if len(controls) > 1 else ''} moved {moved}. "
                         "Seed-level only.")
    lines += ["", f"table_best's E1 table values (best_val_mse) at seeds {', '.join(map(str, sel))}, for reference: "
                  + "; ".join(references) + "."]
    # E6 critic re-review, new item 1(b), and RQ23 critic item 2: the verifier's marker and the critic's ACCEPT both first.
    if not sentences_released(verify_dir, verify_dir / "E6" / "optimism_verified"):
        return lines + ["", withheld_note("results/verify/E6/optimism_verified")]
    return lines + [""] + sentences


def rq3c_section(rows: list[dict]) -> list[str]:
    """A35 (RQ3 control arm): the descriptive validation-only reading, before the test; wording per docs/verdicts/RQ3C.md.

    Per horizon: the same-device bridge (PatchTST/42 on the cluster) against E6's PatchTST/42 (the backend offset, with
    each E6 run's card), and the RevIN-off arm against the bridge as a difference of means; then the four-horizon
    endpoint. No statistic and no per-seed count: the registered statistic is unpaired and on the test split, once
    (A35 addendum 1). table_best is not set beside these arms before the test (outcomes (a) and (b)).
    """
    val = defaultdict(dict)
    gpus = defaultdict(lambda: defaultdict(int))
    wanted = {("RQ3C", "patchtst42_revin_off"), ("RQ3C", "patchtst42_bridge"), ("E6", "patchtst42")}
    for r in rows:
        if r["dataset"] == "ETTh1" and (r["item"], r["config_id"]) in wanted:
            key = (r["item"], r["config_id"])
            val[key][(int(r["horizon"]), int(r["seed"]))] = float(r["val"]["mse"])
            gpus[key][r.get("gpu") or r.get("device") or "unknown"] += 1
    off, bridge, e6 = (val.get(k, {}) for k in (("RQ3C", "patchtst42_revin_off"), ("RQ3C", "patchtst42_bridge"),
                                               ("E6", "patchtst42")))
    if not off or not bridge:
        return []
    horizons = sorted({h for h, _ in bridge})
    seeds = sorted({s for _, s in bridge} & {s for _, s in off})
    card = lambda key: ", ".join(f"{n} on {g}" for g, n in sorted(gpus[key].items()))
    stats = lambda vals: (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
    cell = lambda d, h: stats([d[(h, s)] for s in seeds if (h, s) in d]) if any((h, s) in d for s in seeds) else None
    ms = lambda v: "n/a" if v is None else f"{v[0]:.4f} ({v[1]:.4f})"
    lines = ["", "## RQ3C (A35): PatchTST/42 with instance norm off, validation only, before the test", "",
             "Validation MSE (the selection split, val.mse), mean (SD) over seeds 2021 to 2030. The bridge is PatchTST/42 "
             f"itself retrained on the same device as the RevIN-off arm ({card(('RQ3C', 'patchtst42_bridge'))}); E6's "
             f"PatchTST/42 ran {card(('E6', 'patchtst42'))}, so 'bridge minus E6' is the backend offset, which mixes device and "
             "job type (E6: three concurrent workers, one thread each; RQ3C: one process, four threads). 'RevIN-off minus "
             "bridge' is a difference of means on one device. No statistic is computed on validation; the registered "
             "statistic is unpaired and on the test split (A35 addendum 1). Neither RQ3C arm was chosen among configs on "
             "these windows, but the RevIN-off hypothesis was formed on them (E1, E8, the A23 twin), each run's checkpoint "
             "is the best of its 100 validation epochs (as in E6), and on ETTh1 a model without RevIN (DLinear) has had lower "
             "validation and higher test MSE than PatchTST/42 (PLAN A7). Here instance normalisation on is RevIN without affine "
             "parameters and off is global z-scoring with training-split statistics. Published ablations on the public ETTh1 test "
             "split report the opposite direction for PatchTST/42: lower test MSE with instance normalisation at all four "
             "horizons, under the authors' recipe (Nie et al., arXiv 2211.14730, Table 11, https://arxiv.org/abs/2211.14730). "
             "These validation values do not anticipate the registered test reading. table_best is not set beside these arms here: table_best minus RevIN-off decides "
             "between outcomes (a) and (b) of A35 addendum 1 and is read on the test split only; on validation it would "
             "carry table_best's selection on these windows and a device difference (A10G against MIG).", "",
             "| T | bridge, mean (SD) | E6 PatchTST/42, mean (SD) | bridge minus E6 | RevIN-off, mean (SD) | RevIN-off minus bridge |",
             "|---|---|---|---|---|---|"]
    for h in horizons:
        b, e, o = cell(bridge, h), cell(e6, h), cell(off, h)
        lines.append(f"| {h} | {ms(b)} | {ms(e)} | {'n/a' if e is None else f'{b[0] - e[0]:+.5f}'} | {ms(o)} | "
                     f"{o[0] - b[0]:+.4f} |")
    endpoint = lambda d: [float(np.mean([d[(h, s)] for h in horizons])) for s in seeds if all((h, s) in d for h in horizons)]
    eb, ee, eo = stats(endpoint(bridge)), (stats(endpoint(e6)) if endpoint(e6) else None), stats(endpoint(off))
    lines += ["", f"Four-horizon endpoint (per seed, the mean over T = {', '.join(str(h) for h in horizons)}; then mean (SD) "
                  f"over seeds): bridge {ms(eb)}, E6 PatchTST/42 {ms(ee)}, RevIN-off {ms(eo)}; RevIN-off minus bridge "
                  f"{eo[0] - eb[0]:+.4f} (difference of means). Validation only."]
    return lines


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def resolution_section() -> list[str]:
    stats = load(ROOT / "results" / "table_stats.json")
    if not stats:
        return []
    lines = ["", "## Resolution of the tables", "",
             "| dataset | configs | pooled seed SD | within 1 SD of best | within 2 SD | one-seed winner's rank on other seeds |",
             "|---|---|---|---|---|---|"]
    for name, t in sorted(stats["tables"].items()):
        ranks = ", ".join(str(r) for r in t.get("one_seed_winner_rank_on_others", [])) or "n/a"
        lines.append(f"| {name} | {t['configs']} | {t['pooled_sd']:.4f} | {t['within_1sd']} | {t['within_2sd']} | {ranks} |")
    between = stats.get("between")
    if between:
        lines += ["", f"Spearman between the ETTh1 and ILI rankings over {between['configs']} configs: "
                      f"{between['spearman']:.3f}; top-100 overlap {between['top_k_overlap']['100']}."]
    return lines


def fidelity_section() -> list[str]:
    lines = []
    for path in sorted((ROOT / "results" / "fidelity").glob("*.json")):
        f = load(path)
        if not lines:
            lines = ["", "## E2: screening epoch and referee", "",
                     "| setting | k | tau epoch-k vs final | tau referee vs final | referee kept | K1 |", "|---|---|---|---|---|---|"]
        for k, v in sorted(f["k"].items()):
            lines.append(f"| {f['dataset']} T={f['horizon']} | {k}{' (chosen)' if int(k) == f['chosen_k'] else ''} | "
                         f"{v['tau_epoch_k_vs_final']:.3f} | {v['tau_referee_vs_final']:.3f} | "
                         f"{'yes' if f['referee_beats_epoch_k'] else 'no'} | {'pass' if f['k1_referee_tau_at_least_0_5'] else 'fail'} |")
    return lines


def e3b_section() -> list[str]:
    lines = []
    for path in sorted((ROOT / "results" / "e3b").glob("*_T*.json")):
        e = load(path)
        if not lines:
            lines = ["", "## E3b: table validity (live retrain, seed 3001)", "",
                     "| setting | mean signed gap | 95% interval | median abs gap (SD) | threshold | Spearman all / top 20 | K7 |",
                     "|---|---|---|---|---|---|---|"]
        lines.append(f"| {e['dataset']} T={e['horizon']} | {e['mean_signed_gap']:+.4f} | [{e['gap_ci95'][0]:+.4f}, {e['gap_ci95'][1]:+.4f}] | "
                     f"{e['median_abs_gap_sd']:.2f} | {e['threshold_sd']} | {e['spearman_all']:.2f} / {e['spearman_top20']:.2f} | "
                     f"{'pass' if e['k7_pass'] else 'fail'} |")
    return lines


def replay_sections() -> list[str]:
    lines = []
    for path in sorted((ROOT / "results" / "search").glob("*/*/summary.md")):
        lines += ["", f"## {path.parent.parent.name} {path.parent.name}", ""]
        if path.parent.parent.name == "K4F":
            lines += ["K4 fallback (A33), in-table and descriptive; mixed backend: search on MPS.", ""]
        lines += path.read_text().splitlines()[2:]
    return lines


def cap_rates(rows: list[dict], dataset: str, horizon: int, seeds_used: int) -> dict:
    """E1 runs whose best epoch is the table's epoch cap: share of all runs and by instance_norm (critic E8 item 3)."""
    e1 = [r for r in rows if r["item"] == "E1" and r["dataset"] == dataset and int(r["horizon"]) == int(horizon)]
    if seeds_used == 1 and e1:  # the rows E8 used: one seed per config, the first appended (seed 2021 on ETTh1)
        first = min(int(r["seed"]) for r in e1)
        e1 = [r for r in e1 if int(r["seed"]) == first]
    at_cap = lambda r: int(r["best_epoch"]) >= int(r["training"]["epochs"])
    out = {"cap": sorted({int(r["training"]["epochs"]) for r in e1}), "all": None, "on": None, "off": None}
    if e1:
        out["all"] = sum(map(at_cap, e1)) / len(e1)
        for key, flag in (("on", True), ("off", False)):
            group = [r for r in e1 if bool(r["model_config"]["instance_norm"]) is flag]
            out[key] = sum(map(at_cap, group)) / len(group) if group else None
    return out


def anova_section(rows: list[dict]) -> list[str]:
    """E8: two-way ANOVA sum-of-squares shares of each table (scripts/anova.py); wording per docs/verdicts/E8.md."""
    files = [load(p) for p in sorted((ROOT / "results" / "anova").glob("*.json")) if is_whole_table_anova(p.name)]
    lens: dict[str, set] = defaultdict(set)
    for r in rows:
        if r["item"] == "E1":
            lens[r["dataset"]].add(int(r["input_len"]))
    lookbacks = " and ".join(f"{'/'.join(str(x) for x in sorted(v))} on {d}" for d, v in sorted(lens.items())) + " (input_len in the ledger)"
    files = [a for a in files if a]
    if not files:
        return []
    pct = lambda v: f"{100 * v:.1f}%" if v is not None else "n/a"
    lines = ["", "## E8: where the variance is (two-way ANOVA sum-of-squares shares, descriptive)", "",
             "Each table's validation MSE is split by a balanced two-way ANOVA into the architecture factor (patch length, "
             "stride, depth, width, feed-forward ratio), the training-setting factor (heads, dropout, instance_norm) and "
             "their interaction; with one seed per config the interaction column is interaction plus seed noise and the "
             "two cannot be separated. The instance_norm column is that field's main-effect share (variance of its two "
             "marginal means over the total) and the direction of the lower mean. Instance normalisation on is RevIN without "
             "affine parameters; off is global z-scoring with training-split statistics. 'Runs at the cap' are E1 runs whose "
             "best epoch is the table's 30-epoch cap, over the runs E8 used (one seed per config where seeds = 1), all runs and by instance_norm. Scope: the A10 grid (widths 16 and "
             "32, channel-independent only; width and channel handling are fixed by the parameter cap), one horizon per "
             f"table, lookback {lookbacks}, one training recipe, validation MSE of the selection split; a window-block interval over validation windows for ETTh1 raw only "
             "(A36, below; one seed, block count stated there), no seed interval, no test implication. Verifier re-score: "
             "results/verify/E8/. ETTh1 uses one seed per config (seed 2021, the first row appended; the 200 extra "
             "top-100 rows are unused). Raw is the selection metric's scale; the log rows are shown beside it.", "",
             "| setting | scale | seeds | architecture | training setting | interaction (+ seed noise where seeds = 1) | "
             "seed noise | instance_norm main effect, lower mean | runs at the cap: all / RevIN on / RevIN off |",
             "|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: f"{v:.2f}" if v is not None else "n/a"
    for a in files:
        share = a["share"]
        inter = share["interaction"] if share["interaction"] is not None else share["interaction_plus_noise"]
        norm = a["main_effects"]["instance_norm"]
        lower = "off" if norm["means"]["False"] < norm["means"]["True"] else "on"
        caps = cap_rates(rows, a["dataset"], a["horizon"], int(a["seeds_used"]))
        lines.append(f"| {a['dataset']} T={a['horizon']} | {'log' if a['log_scale'] else 'raw'} | {a['seeds_used']} | "
                     f"{fmt(share['architecture'])} | {fmt(share['training_setting'])} | {fmt(inter)} | "
                     f"{fmt(share['seed_noise'])} | {pct(norm['share'])}, {lower} | "
                     f"{pct(caps['all'])} / {pct(caps['on'])} / {pct(caps['off'])} |")
    for path in sorted((ROOT / "results" / "anova").glob("*_blockboot.json")):
        b = load(path)
        iv = b["interval"]
        n_blocks = math.ceil(b["windows"] / b["block"])
        last = b["windows"] - (n_blocks - 1) * b["block"]
        # The marker is written by the verifier agent after it records its own re-score, never by the experimenter.
        verified = (ROOT / "results" / "verify" / "E8" / "blockboot_verified").exists()
        lines += ["", f"Window-block bootstrap (A36) on {b['dataset']} T={b['horizon']}, seed {b['seed']}, raw scale: "
                      f"{b['resamples']} circular block resamples of the {b['windows']} validation windows, block {b['block']} = L + T, "
                      f"so {n_blocks} blocks per resample ({n_blocks - 1} full and one of {last} windows), one index for all "
                      f"{b['configs']} configs; 95% percentile intervals, uncorrected: instance_norm main effect "
                      f"{b['point']['instance_norm']:.3f} [{iv['instance_norm']['low']:.3f}, {iv['instance_norm']['high']:.3f}]; "
                      f"architecture {b['point']['architecture']:.3f} [{iv['architecture']['low']:.3f}, {iv['architecture']['high']:.3f}]; "
                      f"training setting {b['point']['training_setting']:.3f} [{iv['training_setting']['low']:.3f}, "
                      f"{iv['training_setting']['high']:.3f}]; interaction plus noise {b['point']['interaction_plus_noise']:.3f} "
                      f"[{iv['interaction_plus_noise']['low']:.3f}, {iv['interaction_plus_noise']['high']:.3f}]. The interval covers "
                      f"window-sampling variation only, at {n_blocks}-block granularity, and is coarse (block-bootstrap accuracy depends "
                      "on block length; Nordman and Lahiri 2014, arXiv 1403.3275); it does not cover seed noise "
                      "(one seed), the best-epoch selection made on these same windows, or the 30-epoch cap confound shown in the "
                      "table; descriptive, no comparison, no test implication"
                      + ("; verifier re-score in results/verify/E8/" if verified else "; pending verifier re-score")
                      + f" (results/anova/{path.name})."]
    lines += ["", "E8 measures the normalisation effect inside the table's grid at one horizon and one seed; the E6 twin (A23) "
                  "measures it for one config at 10 seeds and 100 epochs on validation; RQ3C (A35) tests whether it transfers to "
                  "PatchTST/42's own shape, which is outside the grid. Only RQ3C's registered test reading, under A35 addendum 1 "
                  "outcomes (a) to (c), speaks to test, and none of them licenses 'the architecture contributes'. The five "
                  "architecture fields are not crossed under the A10 cap, so their per-field shares are not an orthogonal split "
                  "of the architecture share; the three setting fields are fully crossed."]
    lines += ["", "All RQ3 statements hold at these lookbacks under one recipe; lookback and recipe can change rankings "
                  "(Abdelmalak et al. 2025, arXiv 2502.09683; Brigato et al. 2025, arXiv 2502.14045). E8's shares are global "
                  "over the A10 grid at one horizon per table; importance among the best configurations can differ from global "
                  "importance (Watanabe et al. 2023, arXiv 2304.10255; Biedenkapp et al. 2018, CAVE, "
                  "https://ml.informatik.uni-freiburg.de/wp-content/uploads/papers/18-LION12-CAVE.pdf), and importance depends "
                  "on the dataset (van Rijn and Hutter 2018, arXiv 1710.04725); with two datasets no general statement is made.",
              "", "Published ablations on the public ETTh1 test split favour instance normalisation for PatchTST/42 (Nie et al., "
                  "arXiv 2211.14730, Table 11); the RevIN-off result here is validation-only, and the registered A23 and RQ3C "
                  "readings test it once on this project's test split."]
    return lines


def is_whole_table_anova(name: str) -> bool:
    """A results/anova/ file of a whole table (E8), not the A36 bootstrap or an A37 instance_norm half."""
    return not name.endswith(("_blockboot.json", "_in_on.json", "_in_off.json"))


ANOVA_FIELDS = ("patch_len", "stride", "n_layers", "d_model", "ff_ratio", "n_heads", "dropout", "instance_norm")


def verified_note(marker: Path, where: str) -> str:
    """The verifier writes ``marker`` after its own re-score; until then the value is labelled pending."""
    return f"verifier re-score in {where}" if marker.exists() else "pending verifier re-score"


CRITIC_MARKER = Path("RQ23") / "critic_accept"
"""Written by the owner only after a verdict ending "Verdict: ACCEPT" is appended to docs/verdicts/RQ23_sections.md."""


def sentences_released(verify_dir: Path, marker: Path, critic: Path = CRITIC_MARKER) -> bool:
    """Registered answer sentences of A24 addendum 4, A37 to A39 (critic marker RQ23/critic_accept) and A41
    (RQ2LCB/critic_accept) print only after the verifier and the critic."""
    return marker.exists() and (verify_dir / critic).exists()


def withheld_note(marker_path: str, critic: Path = CRITIC_MARKER) -> str:
    """What prints in place of the registered sentences until both markers exist (RQ23 critic, item 2)."""
    return (f"Sentences withheld until the verifier's re-score ({marker_path}) and the critic's ACCEPT "
            f"(results/verify/{critic.as_posix()}) both exist.")


def whole_table_in_share(folder: Path, dataset: str, horizon) -> float | None:
    """The instance_norm main-effect share of the whole table in E8's raw-scale file, or None when it cannot be read."""
    try:
        whole = load(folder / f"{dataset}_T{horizon}.json")
        return float(whole["main_effects"]["instance_norm"]["share"]) if whole else None
    except (ValueError, KeyError, TypeError):
        return None


def anova_halves_lines(rows: list[dict], folder: Path | None = None, verify_dir: Path | None = None) -> list[str]:
    """A37: E8 within each instance_norm half (results/anova/<setting>_in_<off|on>.json), raw scale, under E8."""
    folder = folder or ROOT / "results" / "anova"
    verify_dir = verify_dir or ROOT / "results" / "verify"
    halves = [load(p) for p in sorted(folder.glob("*_in_off.json")) + sorted(folder.glob("*_in_on.json"))]
    halves = sorted((a for a in halves if a and not a["log_scale"]),
                    key=lambda a: (a["dataset"], int(a["horizon"]), a["instance_norm_half"]))
    if not halves:
        return []
    fmt = lambda v: f"{v:.3f}" if v is not None else "n/a"
    lowest = lambda means: min(means, key=means.get)
    excluded = []
    for dataset, horizon in sorted({(a["dataset"], int(a["horizon"])) for a in halves}):
        x = whole_table_in_share(folder, dataset, horizon)
        excluded.append(f"{100 * x:.1f}% of the whole {dataset} T={horizon} table's sum of squares in E8" if x is not None
                        else f"the {dataset} T={horizon} table's instance_norm share in E8")
    # RQ23 critic item 4: within-half shares have another denominator than E8's whole-table shares.
    denominator = ("shares are of each half's own total sum of squares, which excludes the instance_norm main effect ("
                   + "; ".join(excluded) + ") and every interaction with instance_norm, so a within-half share is not "
                   "comparable with E8's whole-table share for the same factor and the two are not read against each other; ")
    lines = ["", "### A37 (descriptive, under E8)", "",
             "A37, E8 within each instance_norm half (scripts/anova.py --instance-norm; results/anova/<setting>_in_off.json "
             "and _in_on.json): the rows E8 used, split by instance_norm, raw scale, the same computation; " + denominator
             + "each half is the "
             "table's architectures by the 16 settings of heads and dropout, and the halves are design levels, not selected "
             "on values. The interaction column is interaction plus seed noise where seeds = 1 (ETTh1); with several seeds "
             "(ILI) seed noise is separate. A field's main-effect share is the variance of its marginal means over the half's "
             "total, shown with the value at its lowest marginal mean; instance_norm has one level inside a half, so it has "
             "no main effect there. The five architecture fields are not crossed under the A10 cap: their marginal means are "
             "not balanced over the other fields, so their per-field shares are not an orthogonal split of the architecture "
             "share; heads and dropout are fully crossed. Descriptive: validation, one horizon per table, one seed and the "
             "table's epoch cap on ETTh1 (named in each sentence below), no interval; " + verified_note(verify_dir / "E8" / "halves_verified", "results/verify/E8/")
             + ".", "",
             "| setting | half | seeds | configs (architectures x settings) | architecture | training setting (heads, dropout) | "
             "interaction (+ seed noise where seeds = 1) | seed noise |", "|---|---|---|---|---|---|---|---|"]
    effects = ["", "Main-effect share of each field within the half (value at its lowest marginal mean):", "",
               "| setting | half | " + " | ".join(ANOVA_FIELDS) + " |", "|---|---|" + "---|" * len(ANOVA_FIELDS)]
    sentences = []
    for a in halves:
        share = a["share"]
        inter = share["interaction"] if share["interaction"] is not None else share["interaction_plus_noise"]
        setting = f"{a['dataset']} T={a['horizon']}"
        half = "RevIN-on" if a["instance_norm_half"] else "RevIN-off"
        lines.append(f"| {setting} | {half} | {a['seeds_used']} | {a['configs']} ({a['architectures']} x {a['settings']}) | "
                     f"{fmt(share['architecture'])} | {fmt(share['training_setting'])} | {fmt(inter)} | "
                     f"{fmt(share['seed_noise'])} |")
        effect = a["main_effects"]
        effects.append(f"| {setting} | {half} | " + " | ".join(
            f"one level ({lowest(effect[f]['means'])})" if len(effect[f]["means"]) == 1
            else f"{effect[f]['share']:.3f} ({lowest(effect[f]['means'])})" for f in ANOVA_FIELDS) + " |")
        varied = {f: e for f, e in effect.items() if len(e["means"]) > 1}
        top = max(varied, key=lambda f: varied[f]["share"])
        seeds = int(a["seeds_used"])
        caps = cap_rates(rows, a["dataset"], a["horizon"], seeds)["cap"]
        cap = (f"{caps[0]}-epoch cap" if len(caps) == 1 else "epoch caps " + ", ".join(map(str, caps))) if caps else "cap n/a"
        sentences.append(f"Within the {half} half of the {setting} table (validation, "
                         f"{'one seed' if seeds == 1 else f'{seeds} seeds'}, {cap}, A10 grid), the architecture factor's "
                         f"share is {fmt(share['architecture'])} and the field with the largest main-effect share is {top} "
                         f"(lowest marginal mean at {lowest(varied[top]['means'])}); per-field architecture shares are not an "
                         "orthogonal split.")
    if not sentences_released(verify_dir, verify_dir / "E8" / "halves_verified"):
        return lines + effects + ["", withheld_note("results/verify/E8/halves_verified")]
    return lines + effects + [""] + sentences


def split_half_lines(path: Path | None = None, verify_dir: Path | None = None) -> list[str]:
    """A38: split-half Spearman of the ETTh1 T=336 table over the validation period, under E8."""
    s = load(path or ROOT / "results" / "temporal" / "ETTh1_T336_splithalf.json")
    if not s:
        return []
    verify_dir = verify_dir or ROOT / "results" / "verify"
    o, off, on = s["overall"], s["within_instance_norm"]["off"], s["within_instance_norm"]["on"]
    n, h = s["windows"], s["h"]
    sentence = (f"Between two halves of the {s['dataset']} validation period that share no hour, the table's per-config means "
                f"have Spearman {o['spearman']:.3f} overall and {off['spearman']:.3f} and {on['spearman']:.3f} within the "
                "RevIN-off and RevIN-on halves (one seed, validation).")
    lines = ["", "### A38 (descriptive, under E8)", "",
             f"A38, split halves of the validation period (scripts/split_half.py; results/temporal/{s['dataset']}_T"
                 f"{s['horizon']}_splithalf.json): the {o['configs']} seed-{s['seed']} per-window files of E1 {s['dataset']} "
                 f"T={s['horizon']}, each checked against the ledger's digest and recorded mean (largest gap "
                 f"{s['worst_mean_gap']:.1e}); {n} windows in time order, h = floor((N - (L + T)) / 2) = floor(({n} - "
                 f"{s['gap']}) / 2) = {h}; first half windows {s['first_half'][0]} to {s['first_half'][1]}, second half windows "
                 f"{s['second_half'][0]} to {s['second_half'][1]}, so the halves share no input or target hour; per config, the "
                 "mean over each half. Ranks are 1 plus the number of configs with a strictly lower half-mean; an exact tie "
                 "at a half's best would refuse the output, and none occurred. The overall Spearman includes the separation "
                 "between the two instance_norm groups; the within-half values do not.", "",
             "| configs | Spearman between half-means | rank in the second half of the first half's best | "
             "rank in the first half of the second half's best |", "|---|---|---|---|"]
    for label, part in ((f"all ({o['configs']})", o), (f"RevIN-off ({off['configs']})", off),
                        (f"RevIN-on ({on['configs']})", on)):
        lines.append(f"| {label} | {part['spearman']:.3f} | {part['best_in_first']['rank_in_second']} of {part['configs']} | "
                     f"{part['best_in_second']['rank_in_first']} of {part['configs']} |")
    lines += ["", "Descriptive, validation only, one seed, no interval; every run's best epoch was chosen on all validation "
                  "windows, so the halves are not independent of that choice; not a prediction of test values and not the A7 "
                  "rank check; ILI is not covered (no E1 ILI per-window files in this checkout); "
                  + verified_note(verify_dir / "E8" / "splithalf_verified", "results/verify/E8/") + "."]
    if not sentences_released(verify_dir, verify_dir / "E8" / "splithalf_verified"):
        return lines + ["", withheld_note("results/verify/E8/splithalf_verified")]
    return lines + ["", sentence]


def revin_section(rows: list[dict]) -> list[str]:
    """A23 item 1: the 30-epoch cap check, item REVIN (20 twin pairs retrained to 100 epochs, seed 2021, validation)."""
    revin = [r for r in rows if r["item"] == "REVIN"]
    if not revin:
        return []
    dataset, horizon = revin[0]["dataset"], int(revin[0]["horizon"])
    e1 = {(r["config_id"], int(r["seed"])): r for r in rows
          if r["item"] == "E1" and r["dataset"] == dataset and int(r["horizon"]) == horizon}
    pairs: dict[tuple, dict] = {}
    for r in revin:
        key = tuple(sorted((k, v) for k, v in r["model_config"].items() if k != "instance_norm")) + (int(r["seed"]),)
        pairs.setdefault(key, {})["on" if r["model_config"]["instance_norm"] else "off"] = r
    cap = sorted({int(r["training"]["epochs"]) for r in e1.values()}) or ["?"]
    lines = ["", f"## A23 item 1: the {cap[0]}-epoch cap check (item REVIN, {dataset} T={horizon}, validation)", "",
             f"{len(pairs)} twin pairs (the same config with instance_norm off and on) retrained for 100 epochs with patience "
             f"100 at seed {', '.join(str(x) for x in sorted({int(r['seed']) for r in revin}))}, against their E1 values at the "
             f"{cap[0]}-epoch cap. On "
             "minus off: positive means the RevIN-off twin is lower. Descriptive; registered 23 Nov (A23) before any test "
             "evaluation; no interval.", "",
             "| pair (off config) | on minus off at the cap (E1) | on minus off at 100 epochs (REVIN) | best epoch off / on at 100 |",
             "|---|---|---|---|"]
    d30, d100, best_on, best_off = [], [], [], []
    for key in sorted(pairs, key=lambda k: pairs[k]["off"]["config_id"]):
        pair = pairs[key]
        if "on" not in pair or "off" not in pair:
            continue
        off, on = pair["off"], pair["on"]
        seed = int(off["seed"])
        e_off, e_on = e1.get((off["config_id"], seed)), e1.get((on["config_id"], seed))
        at_cap = (e_on["best_val_mse"] - e_off["best_val_mse"]) if e_off and e_on else None
        at100 = on["best_val_mse"] - off["best_val_mse"]
        if at_cap is not None:
            d30.append(at_cap)
        d100.append(at100); best_on.append(int(on["best_epoch"])); best_off.append(int(off["best_epoch"]))
        lines.append(f"| {off['config_id']} | {fmt_signed(at_cap)} | {at100:+.4f} | {off['best_epoch']} / {on['best_epoch']} |")
    if d100:
        lines += ["", f"Mean on minus off: {mean(d30):+.4f} at the cap ({sum(v > 0 for v in d30)} of {len(d30)} pairs with off lower), "
                      f"{mean(d100):+.4f} at 100 epochs ({sum(v > 0 for v in d100)} of {len(d100)} with off lower). RevIN-on best "
                      f"epochs at 100: median {median(best_on):.0f}, {sum(b > cap[0] for b in best_on)} of {len(best_on)} beyond the "
                      f"cap; RevIN-off: median {median(best_off):.0f}, {sum(b > cap[0] for b in best_off)} of {len(best_off)} beyond."
                      + (" The on-minus-off gap did not shrink when both twins trained to 100 epochs."
                         if d30 and mean(d100) >= mean(d30) else
                         " The on-minus-off gap shrank when both twins trained to 100 epochs.")]
    return lines


def fmt_signed(v) -> str:
    return f"{v:+.4f}" if v is not None else "n/a"


def picks_section() -> list[str]:
    """Pick reseeds (A3, A32): each method's incumbents retrained on fresh seeds, validation MSE."""
    lines = []
    for path in sorted((ROOT / "results" / "picks").glob("*_analysis.json")):
        a = load(path)
        budgets = sorted({b for m in a["methods"].values() for b in m}, key=int)
        lines += ["", f"## Pick reseeds: {a['dataset']} T={a['horizon']} (fresh seeds {', '.join(str(s) for s in a['fresh_seeds'])})", "",
                  "Validation MSE of each method's incumbent on fresh seeds: median, then mean with its 95% interval.", "",
                  "| method | " + " | ".join(f"@{b}" for b in budgets) + " |", "|---|" + "---|" * len(budgets)]
        order = sorted(a["methods"], key=lambda m: a["methods"][m].get(budgets[-1], {}).get("median", float("inf")))
        for method in order:
            cells = []
            for b in budgets:
                e = a["methods"][method].get(b)
                cells.append(f"{e['median']:.4f}; {e['mean']:.4f} [{e['low']:.4f}, {e['high']:.4f}] (n {e['n']})" if e else "n/a")
            label = f"{method} (mixed backend: search on MPS)" if method == "qwen_re" else method
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        rejected = [name for name, v in sorted(a["vs_random"].items()) if v["significant_after_holm"]]
        lines += ["", f"Comparisons against random search: {len(a['vs_random'])}, rejected after Holm: "
                      f"{', '.join(rejected) if rejected else 'none'}."]
        fallback = a.get("k4_fallback_vs_re", {})
        if fallback:
            held = [name for name, v in sorted(fallback.items()) if v["significant_after_holm"]]
            lines += ["", "K4 fallback (A33; mixed backend: search on MPS), qwen_re against re, its own family (Holm over "
                          f"{len(fallback)}): " + ", ".join(f"{k} p {v['p']:.4f}" for k, v in sorted(fallback.items()))
                      + f"; rejected after Holm: {', '.join(held) if held else 'none'}."]
            for name, v in sorted(a.get("k4_fallback_paired_vs_re", {}).items()):
                lines.append(f"- {name} (mixed backend: search on MPS), paired by search seed ({len(v['seeds'])} seeds): {v['mean_diff']:+.4f} "
                             f"[{v['low']:+.4f}, {v['high']:+.4f}]")
        bridge = (load(ROOT / "results" / "picks" / "mps_bridge.json") or {}).get(a["dataset"])
        if bridge:
            lines += ["", f"Mixed backend (A32, A33): picks of batches 2 and 3 and every qwen_re search ran on the Mac "
                          f"(MPS). Bridge, MPS minus Modal on {bridge['pairs']} retrained pairs: "
                          f"{bridge['mean_diff']:+.5f} [{bridge['low']:+.5f}, {bridge['high']:+.5f}] validation MSE, "
                          f"{bridge['mean_diff_sd_units']:+.3f} seed SD (results/picks/mps_bridge.json)."]
    return lines


def e5_section() -> list[str]:
    """E5 referee audits on architect proposals (RQ2); wording per docs/verdicts/E5_e4b.md."""
    files = [load(p) for p in sorted((ROOT / "results" / "e5").glob("*.json"))
             if "_epochk_" not in p.name and "_readability" not in p.name]
    files = [e for e in files if e]
    if not files:
        return []
    readable = e5_readability_files(ROOT / "results" / "e5")
    ks = ", ".join(str(len(e["methods"])) for e in files)
    etth1_plain = [v["summary"]["tau_true"]["plain"]["diff"] for e in files if e["dataset"] == "ETTh1"
                   for v in e["methods"].values()]
    plain_note = (f"On ETTh1 the plain differences are negative for {sum(d < 0 for d in etth1_plain)} of {len(etth1_plain)} "
                  "arms. This is consistent with range restriction: a predictor's rank correlation falls on any set narrowed "
                  "toward good configs (Zela et al. 2020, arXiv 2008.09777; Abdelfattah et al. 2021, arXiv 2101.08134; Ying et "
                  "al. 2019, arXiv 1902.09635; Klein and Hutter 2019, arXiv 1905.04970), and the matched comparison holds the "
                  "quality band and the instance-norm mix fixed. ") if etth1_plain else ""
    # A refused file has no R value, so only a file that reproduced E5 switches the caption.
    readability = [r for r in readable.values() if r["reproduced"]]
    regret_clause = ("is read only against the expected regret of a random pair from the same set, with the sign conventions "
                     "in the next paragraph (A24 addendum 4)." if readability
                     else "until a random-pair baseline is shown, is not read as skill.")
    halves = [(v["summary"]["tau_true"]["matched"]["high"] - v["summary"]["tau_true"]["matched"]["low"]) / 2
              for e in files for v in e["methods"].values() if v["summary"]["runs"] == 10]
    ten = (f"The 10-run arms' matched half-widths are {min(halves):.3f} to {max(halves):.3f}, so a 10-run arm can "
           "show non-inferiority only when its mean drop is near zero. ") if halves else ""
    lines = ["", "## E5: does the referee's ranking hold on the architect's proposals", "",
             "Kendall tau (referee vs true table mean) on each run's proposals; the difference against quality-matched "
             "random configs (A24's registered test) and against plain random configs (the comparison PLAN first "
             "specified), each with its t interval over runs at level 1 - 0.05/k. 'Non-inferiority shown' is yes when "
             "the matched interval's lower end is above the registered -0.05 margin; 'no' means not shown at that "
             "margin, it is not a finding of inferiority. " + ten + "Runs are search seeds; a method's proposals overlap "
             "across runs. The t intervals are conditional on the one fitted referee and the recorded table values; they do "
             "not include variance from the referee's 300-config training draw or from the labels' seed noise (Bouthillier "
             "et al. 2021, arXiv 2103.03098, https://arxiv.org/abs/2103.03098). A t interval rather than a bootstrap follows "
             "Colas et al. (2019, arXiv 1904.06979, https://ar5iv.labs.arxiv.org/html/1904.06979) at these run counts. "
             f"{len(files)} files, {len(files)} Bonferroni families (k = {ks}); no correction across files; "
             "the E4 arms' rows are shown as recorded on 27 Nov and are not re-read (A24 addendum 2). The 0.05 margin "
             "was set on 24 Nov after prompted Qwen's E4-era intervals were seen (A24 addendum); the GRPO arms of E4 "
             "and E4b were scored after it; qwen_prompted_v2 is the same untrained model with new decoding, so its "
             "pass is weaker evidence than the GRPO arms' and is reported, not credited. The E4b run files were "
             "committed 1 Dec; the E5 extension (A24 addendum 2, 62bf1346) was committed 3 Dec about two minutes "
             "before the scoring (1b06d72c), which takes about 30 s per table; the files reproduce byte for byte (critic's "
             "re-run) and bit for bit under the verifier's independent implementation (results/verify/E5_e4b/). "
             "Proposals among the referee's 300 training configs are left out before scoring, so the scored set is a "
             "subset chosen by the training draw; on ETTh1 nearly every pool config has one seed, so tau_true there is "
             "tau against the seed-2021 value except for the three-seed top 100. The "
             "matched test asks whether the proposals' quality band and instance-norm mix explain the referee's "
             "accuracy on them, not whether the referee ranks the proposals as well as random configs; read the plain "
             "column for the latter. " + plain_note + "An interval above zero is not a superiority finding (A24 registers "
             "non-inferiority only). Top-2 regret (A24's secondary metric): the best true value among the referee's top two "
             "picks minus the best in the set, in pooled seed SD units, on the proposals and as the difference against the "
             "matched sets with its interval; descriptive. Tau over a whole set and the quality of the top picks can diverge "
             "on sets narrowed toward good configs (Zela et al. 2020, arXiv 2008.09777; Ning et al. 2020, arXiv 2008.03064), "
             "so top-2 regret is shown beside tau; it has no test and " + regret_clause + " The referee was not used inside "
             "the league (GRPO's reward is the full table lookup; only E3's referee replay arm used it), so E5 audits a "
             "component of a design that was not run. E5 scores proposals from architects trained on table lookups, not "
             "against the referee; a policy optimized against a learned scorer moves toward configs the scorer over-rates "
             "(Gao et al. 2022, arXiv 2210.10760, https://ar5iv.labs.arxiv.org/html/2210.10760), so E5 is a necessary check "
             "for a referee-scored design, not evidence that one would work. "
             + e5_duplicates_note(files), ""]
    if readable:
        lines += [random_pair_caption(readable, files), ""]
    lines += ["| setting | method | runs | tau on proposals | diff vs matched [interval] | diff vs plain [interval] | "
              "non-inferiority shown | top-2 regret (seed SD): proposals, diff vs matched [interval] |"
              + (" random-pair regret R (seed SD): proposals; top-2 minus R [interval]; that difference vs matched "
                 "[interval]; vs plain [interval] |" if readable else ""),
              "|---|---|---|---|---|---|---|---|" + ("---|" if readable else "")]
    for e in files:
        tag = e.get("tag")
        setting = f"{e['dataset']} T={e['horizon']} " + (f"({tag} arms, A24 addendum 2)" if tag else
                                                      "(E4 arms, as recorded 27 Nov)")
        for method, v in sorted(e["methods"].items()):
            s = v["summary"]
            m, q, t2 = s["tau_true"]["matched"], s["tau_true"]["plain"], s["top2_regret_sd"]
            label = method + (" (post hoc margin)" if method == "qwen_prompted" and not tag else "")
            r2 = (f" {random_pair_cell(readable.get((e['dataset'], int(e['horizon']), tag or 'e4')), method)} |"
                  if readable else "")
            lines.append(f"| {setting} | {label} | {s['runs']} | {s['tau_true']['proposals']:.3f} | "
                         f"{m['diff']:+.3f} [{m['low']:+.3f}, {m['high']:+.3f}] | "
                         f"{q['diff']:+.3f} [{q['low']:+.3f}, {q['high']:+.3f}] | {'yes' if s['non_inferior'] else 'no'} | "
                         f"{t2['proposals']:.2f}, {t2['matched']['diff']:+.2f} [{t2['matched']['low']:+.2f}, {t2['matched']['high']:+.2f}] |"
                         + r2)
    return lines + e5_spread_lines(readable, files)


E5_ETTH1_CAVEAT = ("on ETTh1, s comes from the RevIN-off top 100 at seeds 2022 and 2023 and the RevIN-on seed SD is not "
                   "measured in E1, so the near-tie share overstates ties among RevIN-on pairs and the plain comparison mixes "
                   "band and instance-norm mix; on ETTh1 the label is the seed-2021 value for most configs.")


def e5_readability_files(e5_dir: Path) -> dict[tuple, dict]:
    """A24 addendum 4 files (scripts/e5_readability.py) keyed by (dataset, horizon, tag); tag e4 is an E4-era file."""
    out = {}
    for path in sorted(e5_dir.glob("*_readability*.json")):
        data = load(path)
        if data:
            out[(data["dataset"], int(data["horizon"]), data["tag"])] = dict(data, file=path.name)
    return out


def etth1_plain_sentence(files: list[dict]) -> str:
    """The sentence A24 addendum 4 requires beside every use of its values, computed from E5's ETTh1 plain column."""
    plain = [v["summary"]["tau_true"]["plain"]["diff"] for e in files if e["dataset"] == "ETTh1"
             for v in e["methods"].values()]
    if not plain:
        return "E5 has no ETTh1 file, so its ETTh1 plain column cannot be stated."
    span = f"(E5 plain column, {min(plain):+.2f} to {max(plain):+.2f} over {len(plain)} arms)"
    if all(d < 0 for d in plain):
        return f"On ETTh1 the referee ranks every arm's proposals worse than plain random configs {span}."
    return (f"On ETTh1 the referee ranks {sum(d < 0 for d in plain)} of {len(plain)} arms' proposals worse than plain random "
            f"configs {span}.")


def readability_status(readable: dict[tuple, dict]) -> str:
    """Which A24 addendum 4 files reproduced E5 and which were refused, and the verifier state."""
    kept = [r for r in readable.values() if r["reproduced"]]
    refused = [r for r in readable.values() if not r["reproduced"]]
    text = ("Each file replays E5's per-run loop with the same referee, pool, run files and generator stream and is used only "
            "when every recorded E5 per-run value (tau_true, tau_final, top2_regret_sd on proposals, matched and plain) is "
            "reproduced within 1e-12" + (": " + ", ".join(f"{r['recorded']} reproduced ({r['values_compared']} values)"
                                                       for r in kept) if kept else "") + ". ")
    if refused:
        text += "Refused and left out: " + "; ".join(
            f"{r['file']}, replaying {r['recorded']} ({r['mismatches']} problems, first: {(r['refusal'] or ['none'])[0]})"
            for r in refused) + ". "
    skipped = [f"{r['dataset']} {r['tag']}: " + ", ".join(f"{n} runs of {m}" for m, n in sorted(r["skipped_methods"].items()))
               for r in kept if r.get("skipped_methods")]
    if skipped:
        text += ("Runs of methods E5's file does not list were skipped before they touch the generator (" + "; ".join(skipped)
                 + "). ")
    # The verifier writes this marker only on PASS; a README alone may hold a FAIL.
    verified = (ROOT / "results" / "verify" / "E5_readability" / "readability_verified").exists()
    return text + ("Verifier re-score: results/verify/E5_readability/." if verified else "Verifier re-score pending.")


def random_pair_caption(readable: dict[tuple, dict], files: list[dict]) -> str:
    """Caption of the A24 addendum 4 column beside E5's top-2 regret."""
    return ("Last column (A24 addendum 4, scripts/e5_readability.py; results/e5/<setting>_readability.json for the E4-era "
            "files and <setting>_readability_e4b.json): R is the expected regret of a pair drawn uniformly from the same set, "
            "exactly sum over i = 1 to n-1 of (n - i)(v(i) - v(1)) / (C(n,2) s), with v(1) to v(n) the set's true table "
            "values in ascending order (E5's regret target) and s the E5 file's seed SD. The cell gives R on the proposals, "
            "the referee's top-2 regret minus R on the proposals, and that difference on the proposals minus its mean over "
            "the same 200 matched and 200 plain draws; a negative 'top-2 minus R' means the referee's two top picks have "
            "lower regret than a pair drawn uniformly from the same set, the weakest baseline; the distance of those picks "
            "from the set's best is the top-2 regret itself, printed in the previous column; a positive 'vs matched' or "
            "'vs plain' value means that advantage over a random pair is smaller on the proposals than on the comparison "
            "sets. No reading beyond these differences is made. Means over search seeds, t intervals over search seeds at the E5 "
            "file's level 1 - 0.05/k, identical sets counted once per search seed as above. "
            + etth1_plain_sentence(files) + " Stated with the addendum before any value: " + E5_ETTH1_CAVEAT
            + " Descriptive: no margin, no flag; no E5 row, flag, margin or family changes. " + readability_status(readable))


def random_pair_cell(r: dict | None, method: str) -> str:
    """R on the proposals; top-2 regret minus R [interval]; that difference vs matched and vs plain [interval]."""
    if r is None:
        return "n/a"
    if not r["reproduced"]:
        return "refused (E5 not reproduced)"
    v = r["methods"].get(method)
    if v is None:
        return "n/a"
    s = v["summary"]
    x = s["excess_sd"]
    iv = lambda d: f"{d['diff']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]"
    return (f"{s['random_pair_regret_sd']['proposals']:.2f}; {x['proposals']:+.2f} [{x['proposals_low']:+.2f}, "
            f"{x['proposals_high']:+.2f}]; {iv(x['matched'])}; {iv(x['plain'])}")


SEED_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def e1_seed_counts(dataset: str, horizon: int) -> tuple[int, int, int] | None:
    """(modal seeds per config, configs at that count, configs) of the E1 table in the ledger, or None without rows."""
    path = ROOT / "results" / "ledger.jsonl"
    if not path.exists():
        return None
    seeds: dict[str, set] = defaultdict(set)
    for r in read_rows(path):
        if r.get("item") == "E1" and r.get("dataset") == dataset and int(r.get("horizon", -1)) == int(horizon):
            seeds[r["config_id"]].add(r.get("seed"))
    if not seeds:
        return None
    counts = defaultdict(int)
    for s in seeds.values():
        counts[len(s)] += 1
    modal = max(counts, key=lambda k: (counts[k], -k))
    return modal, counts[modal], len(seeds)


def separation_clause(spread: list[dict]) -> str:
    """The lit-scout's definition clause about the registered threshold s, as the RQ23 critic allowed it, from the ledger."""
    parts, ts = [], []
    for r in spread:
        c = e1_seed_counts(r["dataset"], int(r["horizon"]))
        if c is None:
            return ""
        modal, at_modal, total = c
        f = math.sqrt(2 / modal)
        word = SEED_WORDS.get(modal, str(modal))
        where = (f"one seed for {at_modal} of {total} pool configs" if modal == 1
                 else f"{word}-seed means" + ("" if at_modal == total else f" for {at_modal} of {total} configs"))
        parts.append(f"{f:.2f} s on {r['dataset']} ({where})")
        ts.append(f"{1 / f:.2f}")
    if not parts:
        return ""
    return ("The threshold s is one seed SD of a single label; the SD of the difference between two labels is about "
            + " and ".join(parts) + ", so 'separated' means at least " + " and ".join(ts) + " difference-SDs apart"
            + (" respectively" if len(ts) > 1 else "") + "; the registered threshold is kept and no pair is re-labelled. ")


def spread_duplicates_clause(files: list[dict], spread: list[dict]) -> str:
    """The registered identical-set clause for the rows of the spread table (RQ23 critic item 3), from the E5 files."""
    settings = {(r["dataset"], int(r["horizon"])) for r in spread}
    notes = []
    for e in files:
        if e.get("tag") != "e4b" or (e["dataset"], int(e["horizon"])) not in settings:
            continue
        for method, v in sorted(e["methods"].items()):
            key = lambda r: (r["n"], round(r["proposals"]["tau_true"], 12), round(r["proposals"]["tau_final"], 12),
                             round(r["proposals"]["top2_regret_sd"], 12))
            for seeds in duplicate_sets(v["runs"], key):
                notes.append(f"{e['dataset']} {method} search seeds {seeds} proposed one identical set, so its row's t "
                             "intervals count that set twice")
    if not notes:
        return ""
    return "Identical proposal sets are counted once per search seed: " + "; ".join(notes) + ", as in the E5 caption. "


def e5_spread_lines(readable: dict[tuple, dict], files: list[dict]) -> list[str]:
    """A24 addendum 4 (2) and (3): one table under E5 for the E4b files that reproduced."""
    spread = [readable[k] for k in sorted(readable) if k[2] == "e4b" and readable[k]["reproduced"]]
    if not spread:
        return []
    iv = lambda d: f"{d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"
    seen = "".join(
        f"In the last column the label removes the referee's seed (2021), not the seed each search saw (recorded in each "
        f"charge), which is in the label for {r['seen_seed_in_label_share']:.0%} of the scored {r['dataset']} E4b proposals "
        f"({sum(v['summary']['seen_seed_in_label'] for v in r['methods'].values())} of "
        f"{sum(v['summary']['proposals_scored'] for v in r['methods'].values())}, counted per search seed). "
        for r in spread if "seen_seed_in_label_share" in r)
    lines = ["", "A24 addendum 4, spread of the E4b proposal sets and separated pairs (results/e5/<setting>_readability_e4b.json; "
             "the same replayed sets as the column above). Per set: the SD of the true values (ddof 1); the near-tie share, "
             "the share of pairs whose true values differ by less than s; the separated-pair tau, Kendall tau of the "
             "referee's prediction against the true values over the pairs that differ by at least s, as (concordant - "
             "discordant) / pairs, a pair the prediction ties counting as neither. " + separation_clause(spread)
             + "Proposals are means over search seeds, "
             "matched and plain the means over the same 200 draws; differences are proposals minus each, with t intervals "
             "over search seeds at the E5 file's level. " + spread_duplicates_clause(files, spread)
             + "Last column, ILI only and exploratory: Kendall tau-b (as E5) of the "
             "referee's prediction against the mean of seeds 2022 and 2023, on E5's same draws (matched on the three-seed "
             "mean, not re-drawn), with E5's proposals-minus-matched tau against the three-seed mean beside it; the 0.05 "
             "margin does not apply to it. " + seen + etth1_plain_sentence(files) + " Stated with the addendum before any "
             "value: " + E5_ETTH1_CAVEAT + " Descriptive: no margin, no flag; no E5 row, flag, margin or family changes. "
             + readability_status({k: v for k, v in readable.items() if k[2] == "e4b"}), "",
             "| setting (level) | method | search seeds | SD of true values: proposals; matched; plain | near-tie share: "
             "proposals; matched; plain | separated-pair tau: proposals; minus matched [interval]; minus plain [interval] | "
             "tau against the seed 2022 and 2023 mean (ILI, exploratory): proposals; minus matched [interval]; minus plain "
             "[interval]; E5's minus matched [interval] |", "|---|---|---|---|---|---|---|"]
    for r in spread:
        for method, v in sorted(r["methods"].items()):
            s = v["summary"]
            sd, near, t = s["sd_true"], s["near_tie_share"], s["tau_separated"]
            h = s.get("tau_heldout_label")
            last = (f"{h['proposals']:.3f}; {iv(h['matched'])}; {iv(h['plain'])}; {iv(s['tau_true']['matched'])}"
                    if h else "n/a")
            lines.append(f"| {r['dataset']} T={r['horizon']} ({r['interval_level']:.4f}) | {method} | {s['runs']} | "
                         f"{sd['proposals']:.4f}; {sd['matched']['mean']:.4f}; {sd['plain']['mean']:.4f} | "
                         f"{near['proposals']:.3f}; {near['matched']['mean']:.3f}; {near['plain']['mean']:.3f} | "
                         f"{t['proposals']:.3f}; {iv(t['matched'])}; {iv(t['plain'])} | {last} |")
    return lines


def adapter_note(dataset: str, method: str, seeds: str) -> str:
    """Whether the runs that proposed one identical set came from distinct trained adapters (results/is1/adopted.json).

    E4b's grpo_<arm>_from_<source> runs deployed on <dataset> used the policy trained on <source> at policy seed 100 + s;
    IS1's adoption record holds each such adapter's sha256 for the league2 and norelabel2 arms.
    """
    record = load(ROOT / "results" / "is1" / "adopted.json") or {}
    if not method.startswith("grpo_") or "_from_" not in method:
        return ""
    arm, source = method[len("grpo_"):].split("_from_")
    hashes = {int(e["seed"]): e["adapter_sha256"] for e in record.get("entries", [])
              if e.get("arm") == arm and e.get("table") == source}
    wanted = [int(x) for x in seeds.split(", ")]
    if not all(s in hashes for s in wanted):
        return " (adapters not in results/is1/adopted.json)"
    distinct = len({hashes[s] for s in wanted}) == len(wanted)
    return (" from distinct trained adapters (sha256 in results/is1/adopted.json); the t interval counts that set twice, "
            "once per search seed" if distinct else " from the same adapter, so the t interval counts one policy twice")


def duplicate_sets(entries: list[dict], key) -> list[str]:
    """Search seeds whose per-run values are identical, which happens when two seeds proposed the same set."""
    groups: dict[tuple, list] = defaultdict(list)
    for e in entries:
        groups[key(e)].append(e["seed"])
    return [", ".join(str(x) for x in sorted(v)) for v in groups.values() if len(v) > 1]


def e5_duplicates_note(files: list[dict]) -> str:
    """One clause per method whose E5 runs contain identical proposal sets (critic A24 addendum 3, item 5)."""
    notes = []
    for e in files:
        for method, v in sorted(e["methods"].items()):
            key = lambda r: (r["n"], round(r["proposals"]["tau_true"], 12), round(r["proposals"]["tau_final"], 12),
                             round(r["proposals"]["top2_regret_sd"], 12))
            for seeds in duplicate_sets(v["runs"], key):
                notes.append(f"{e['dataset']} T={e['horizon']}{' (' + e['tag'] + ')' if e.get('tag') else ''} {method}: search "
                             f"seeds {seeds} proposed the identical set" + adapter_note(e["dataset"], method, seeds))
    return ("Identical proposal sets: " + "; ".join(notes) + ". ") if notes else ""


def e5_epochk_section(e5_dir: Path | None = None) -> list[str]:
    """A24 addendum 3: the referee against plain epoch-k ranking on the same proposal sets (RQ2); descriptive.

    Wording per docs/verdicts/E5_epochk.md; every number in the caption is computed from the files it names.
    """
    e5_dir = e5_dir or ROOT / "results" / "e5"
    files = [load(p) for p in sorted(e5_dir.glob("*_epochk_*.json"))]
    files = [e for e in files if e]
    if not files:
        return []
    verified = (ROOT / "results" / "verify" / "E5_epochk" / "README.md").exists()
    rows = [(e, m, v["summary"], v["runs"]) for e in files for m, v in sorted(e["methods"].items())]
    diffs = [s["diff"] for _, _, s, _ in rows]
    ek = [s["epochk_tau"] for _, _, s, _ in rows]
    flags = sum(1 for _, _, s, _ in rows if s["referee_above_epochk"])
    family_notes, extra_methods = [], set()
    for e in files:
        if e.get("tag") == "e4":
            base = load(e5_dir / f"{e['dataset']}_T{e['horizon']}.json") or {"methods": {}}
            extra = sorted(set(e["methods"]) - set(base["methods"]))
            extra_methods |= set(extra)
            lows = [v["summary"]["low"] for v in e["methods"].values()]
            family_notes.append(f"{e['dataset']} {len(e['methods'])} methods against E5's {len(base['methods'])}"
                                + (f" (extra: {', '.join(extra)})" if extra else "") + f", smallest lower end {min(lows):+.3f}")
    fid_notes, fid_adv = [], {}
    for e in files:
        if e.get("tag") != "e4":
            continue
        f = load(ROOT / "results" / "fidelity" / f"{e['dataset']}_T{e['horizon']}.json")
        if f:
            at = f["k"][str(f["chosen_k"])]
            fid_adv[e["dataset"]] = at["tau_referee_vs_true"] - at["tau_epoch_k_vs_true"]
            fid_notes.append(f"{e['dataset']} k = {f['chosen_k']}: epoch-k tau {at['tau_epoch_k_vs_true']:.3f}, referee "
                             f"{at['tau_referee_vs_true']:.3f}, advantage {at['tau_referee_vs_true'] - at['tau_epoch_k_vs_true']:.3f} "
                             f"on {f.get('n_eval', 'the')} random configs")
    no_notes = []
    for e, m, s, runs in rows:
        if not s["referee_above_epochk"]:
            d = [r["diff"] for r in runs]
            t = [r["epochk_tau"] for r in runs]
            no_notes.append(f"{e['dataset']} {m} ({e['tag']}): {sum(x > 0 for x in d)} of {len(d)} per-run differences positive "
                            f"({min(d):+.3f} to {max(d):+.3f}); its epoch-k tau ranges from {min(t):+.3f} to {max(t):+.3f} across seeds")
    dup_notes = []
    for e in files:
        for m, v in sorted(e["methods"].items()):
            key = lambda r: (r["n"], round(r["referee_tau"], 12), round(r["epochk_tau"], 12))
            for seeds in duplicate_sets(v["runs"], key):
                dup_notes.append(f"{e['dataset']} {m} ({e['tag']}): search seeds {seeds} proposed the identical set"
                                 + adapter_note(e["dataset"], m, seeds))
    etth1_e4b = [load(e5_dir / f"{e['dataset']}_T{e['horizon']}_e4b.json") for e in files
                 if e.get("tag") == "e4b" and e["dataset"] == "ETTh1"]
    plain = [v["summary"]["tau_true"]["plain"]["diff"] for d in etth1_e4b if d for v in d["methods"].values()]
    below = {ds: (sum(1 for e, _, s_, _ in rows if e["dataset"] == ds and s_["diff"] < adv),
                  sum(1 for e, _, _, _ in rows if e["dataset"] == ds)) for ds, adv in fid_adv.items()}
    below_text = " and ".join(f"{b} of {n} arms on {ds}" for ds, (b, n) in sorted(below.items()))
    lines = ["", "## A24 addendum 3: the referee against epoch-k ranking on the same proposals", "",
             "On each run's proposals (the same proposal sets, referee and pool as E5), Kendall tau against the table "
             "value of the referee's prediction and of the epoch-k value (best validation MSE in epochs 1 to k of the "
             "seed-2021 curve, k the table's chosen screening epoch), with the mean difference referee minus epoch-k over "
             "search seeds and its t interval at level 1 - 0.05/k, k the methods in the file; 'referee above epoch-k' is "
             "yes when that interval lies above 0, no margin, no claim beyond the interval; 'no' means the difference was "
             "not shown above 0 at the file's level, not that epoch-k matches the referee. The referee's features are the "
             "config fields and the first k validation and training values (replay._features), and it was fitted on the "
             "final values of 300 fully trained random configs; the epoch-k value uses neither, and on ILI (k = 1) it is "
             "the validation MSE after one epoch at the recipe's first-epoch rate eta/25, so 'above' is a cheap bar. On "
             f"random configs (A9, results/fidelity/): {'; '.join(fid_notes)}. On the proposals the mean epoch-k tau per arm "
             f"is {min(ek):.3f} to {max(ek):.3f} and the advantage {min(diffs):+.3f} to {max(diffs):+.3f}, above 0 for {flags} "
             f"of {len(rows)} arms; the advantage is smaller on the proposals than on random configs for {below_text} (tau against "
             "the table value; A24 cited the tau-vs-final figures 0.40 and 0.57), the 0.05 margin A24 derived from the "
             "random-config advantage was not re-derived, and no E5 flag depends on it. "
             f"The e4 files hold every run file under results/search today, so they count {'; '.join(family_notes)}"
             + (f"; the extra method{'s' if len(extra_methods) > 1 else ''} ({', '.join(sorted(extra_methods))}) "
                "was not scored by E5 and ran on a mixed backend (search on MPS, A33)" if extra_methods else "") + ". "
             + ("Rows not above 0: " + "; ".join(no_notes) + ". " if no_notes else "")
             + ("Identical proposal sets: " + "; ".join(dup_notes) + ". " if dup_notes else "")
             + (f"Relation to E5: on ETTh1 the referee ranks every E4b arm's proposals worse than plain random configs "
                f"(E5 plain column, {min(plain):+.2f} to {max(plain):+.2f}) and better than those proposals' own epoch-k value; "
                "both hold at once because epoch-k is a weak ranker on either set. " if plain else "")
             + "This table is descriptive and changes no E5 non-inferiority row. "
             + ("Verifier re-score: results/verify/E5_epochk/." if verified else "Verifier re-score pending."), "",
             "| setting (tag) | method | search seeds | referee tau | epoch-k tau | diff [interval] | referee above epoch-k |",
             "|---|---|---|---|---|---|---|"]
    for e, m, s, _ in rows:
        label = m + (" (not scored by E5; mixed backend, A33)" if m in extra_methods and e.get("tag") == "e4" else "")
        lines.append(f"| {e['dataset']} T={e['horizon']} ({e['tag']}, k={e['k']}) | {label} | {s['runs']} | {s['referee_tau']:.3f} | "
                     f"{s['epochk_tau']:.3f} | {s['diff']:+.3f} [{s['low']:+.3f}, {s['high']:+.3f}] | "
                     f"{'yes' if s['referee_above_epochk'] else 'no'} |")
    return lines


RQ2LCB_VERIFIED = Path("RQ2LCB") / "rq2lcb_verified"
RQ2LCB_CRITIC = Path("RQ2LCB") / "critic_accept"
"""A41's markers: the verifier's after its independent re-score, the owner's after the critic's ACCEPT is committed."""
RQ2LCB_NAMES = {"regularized_evolution": "RE", "tpe": "TPE"}
RQ2LCB_END = "A check of the referee mechanism on another benchmark; not RQ2's answer."
RQ2LCB_METRIC_LABELS = {
    "tau_true": "referee tau vs label", "tau_final": "referee tau vs lw epoch-50 value",
    "top2_regret_sd": "top-2 regret (s_t)", "random_pair_regret_sd": "random-pair regret R (s_t)",
    "excess_sd": "top-2 minus R (s_t)", "label_sd": "label SD", "near_tie_share": "share of pairs closer than s_t",
    "tau_separated": "tau over pairs at least s_t apart", "tau_epoch_k": "epoch-k tau vs label",
    "tau_config_only": "config-only model tau vs label", "tau_param_count": "parameter-count tau vs label",
    "referee_minus_epoch_k": "referee minus epoch-k tau"}


def fmt_interval(hl: dict, digits: int = 3) -> str:
    return f"{hl['estimate']:+.{digits}f} [{hl['low']:+.{digits}f}, {hl['high']:+.{digits}f}]"


def fmt_p(p: float) -> str:
    return f"{p:.4g}"


RQ2LCB_BULLET_NAMES = {
    "plain_drop_with_matched_non_inferiority": "plain drop with matched non-inferiority",
    "plain_drop_unresolved": "plain drop without matched non-inferiority",
    "matched_drop": "matched drop",
    "no_plain_rejection": "no plain rejection"}
"""The caption's names for summary.json's reading bullets (critic, RQ2-LCB report section, C1)."""
RQ2LCB_UNLISTED_NOTE = ("A41 note 1's list of readings that can hold together does not name this combination; its "
                           "rule 1 covers every matched rejection and was applied as written.")


def rq2lcb_bullet_name(bullet: str) -> str:
    if bullet.startswith("rejection_search_higher_"):
        return f"rejection of {bullet.rsplit('_', 1)[1]} with the search-like value higher"
    return RQ2LCB_BULLET_NAMES[bullet]


def rq2lcb_readings_caption(s: dict) -> str:
    """C1: every reading whose conditions held (summary.json "holding"), the one the precedence selected, and the
    disclosure when a plain drop held together with a matched "higher" rejection."""
    held, chosen, unlisted = [], [], False
    for method, name in RQ2LCB_NAMES.items():
        r = s["readings"][method]
        held.append(f"{name}: " + (", ".join(rq2lcb_bullet_name(b) for b in r["holding"]) or "none"))
        chosen.append(f"{name}: {rq2lcb_bullet_name(r['selected'])}")
        plain_drop = any(b.startswith("plain_drop") for b in r["holding"])
        if plain_drop and f"rejection_search_higher_{r['matched_test']}" in r["holding"]:
            unlisted = True
    text = (f"Readings whose conditions held (summary.json \"holding\"): {'; '.join(held)}. The precedence selected "
            f"{'; '.join(chosen)}.")
    return text + (" " + RQ2LCB_UNLISTED_NOTE if unlisted else "")


def rq2lcb_matching_caption(s: dict) -> str:
    """C2: the matching is not exact (descriptive rows of summary.json, search-chosen minus matched)."""
    def hl(method: str, metric: str):
        return s["descriptive"][method][metric]["matched"]["hl95"]

    def pair(metric: str, digits: int) -> str:
        return " and ".join(f"{name} " + (fmt_interval(hl(m, metric), digits) if hl(m, metric) else "n/a")
                            for m, name in RQ2LCB_NAMES.items())

    sds = [hl(m, "label_sd") for m in RQ2LCB_NAMES]
    clause = ""
    if all(x and x["low"] > 0 for x in sds):
        clause = (", so the matched sets were slightly narrower than the search-chosen sets, which by itself favours a "
                  "higher tau on the search-chosen sets")
    elif all(x and x["high"] < 0 for x in sds):
        clause = (", so the matched sets were slightly wider than the search-chosen sets, which by itself favours a "
                  "lower tau on the search-chosen sets")
    return (f"Matching is not exact (descriptive, no test): search-chosen minus matched sets, label SD "
            f"{pair('label_sd', 4)}, share of pairs closer than s_t {pair('near_tie_share', 4)}{clause}; over pairs at "
            f"least s_t apart, search-chosen minus matched tau was {pair('tau_separated', 3)}.")


def rq2lcb_alignment_shares(s: dict) -> tuple[float, float] | None:
    """C4: the smallest and largest per-task equal_share in alignment.json, read only when its sha256 matches the
    one summary.json records."""
    a = s.get("alignment", {})
    if not a.get("path"):
        return None
    path = Path(a["path"]) if Path(a["path"]).is_absolute() else ROOT / a["path"]
    if not path.exists():
        return None
    import hashlib
    if a.get("sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != a["sha256"]:
        return None
    shares = [t["equal_share"] for t in json.loads(path.read_text())["tasks"].values()]
    return (min(shares), max(shares)) if shares else None


def rq2lcb_word(test: dict) -> str:
    """The registered word for a test, decided by the Holm-adjusted test and its direction (critic 2.1, item 2)."""
    if not test["reject"]:
        return "not shown to differ from"
    return "lower than" if test["direction"] < 0 else "higher than"


def rq2lcb_sentences(s: dict) -> list[str]:
    """A41's "May write" sentences and the one reading per method that the rule selects (summary.json's
    readings[method]["selected"]; precedence and the narrowness rule as the dated note fixes them)."""
    caveat = "; registered after LCBench summary values were seen" if s["prior_exposure"] == "seen" else ""

    def end(text: str) -> str:
        return text.rstrip(".") + caveat + ". " + RQ2LCB_END

    out = []
    power = s["power_planning"]
    for method, name in RQ2LCB_NAMES.items():
        r = s["readings"][method]
        q, p = s["tests"][r["matched_test"]], s["tests"][r["plain_test"]]
        ni, sp = s["non_inferiority"][method], s["spread"][method]
        hl975 = ni["hl"]
        plain_fields = (f"Hodges-Lehmann {p['hl95']['estimate']:+.3f}, 95% interval [{p['hl95']['low']:+.3f}, "
                        f"{p['hl95']['high']:+.3f}], Wilcoxon p {fmt_p(p['wilcoxon']['p'])}, Holm-adjusted "
                        f"{fmt_p(p['p_holm'])}" + (f"; {p['n_tasks']} tasks" if p["n_tasks"] != q["n_tasks"] else ""))
        out.append(end(
            f"On LCBench's {q['n_tasks']} tasks (a different benchmark, a referee refitted per task on 300 of its "
            f"configs, sets chosen by {name} at 100 lookups, not by the architect), the referee's Kendall tau on "
            f"search-chosen sets was {rq2lcb_word(q)} that on quality-matched random sets (Hodges-Lehmann "
            f"{q['hl95']['estimate']:+.3f}, 95% interval [{q['hl95']['low']:+.3f}, {q['hl95']['high']:+.3f}], Wilcoxon p "
            f"{fmt_p(q['wilcoxon']['p'])}, Holm-adjusted {fmt_p(q['p_holm'])}; non-inferiority at E5's margin 0.05 "
            f"{'shown' if ni['shown'] else 'not shown'}, 97.5% lower end {hl975['low']:+.3f}) and {rq2lcb_word(p)} that "
            f"on plain random sets ({plain_fields})."))
        word = sp["word"]  # A41 note 1, D2: narrower than | wider than | not shown to be narrower than
        ratio = f"{sp['median_label_sd_ratio']:.3f}"
        ratio_lo, ratio_hi = (f"{x:.3f}" for x in sp["ratio_interval"]) if sp["ratio_interval"] else ("n/a", "n/a")
        out.append(end(f"Search-chosen sets ({name}) were {word} plain random sets: median ratio of label SD "
                       f"{ratio} across tasks (95% interval of the ratio [{ratio_lo}, {ratio_hi}])."))
        below = s["descriptive"][method]["tau_true"]["matched"]
        n_below = below["quantiles"]["n"] if below["quantiles"] else 0
        out.append(end(f"On {below['n_below_zero']} of {n_below} tasks the referee's tau on search-chosen sets ({name}) "
                       "was below its tau on matched sets."))
        for bullet in [r["selected"]]:  # one reading per method (dated note): r["holding"] lists every bullet that holds
            ni_fields = (f"Hodges-Lehmann {hl975['estimate']:+.3f}, 97.5% interval [{hl975['low']:+.3f}, "
                         f"{hl975['high']:+.3f}]")
            if bullet == "plain_drop_with_matched_non_inferiority" and word == "narrower than":
                # A41 note 1, D2: "consistent with range restriction" only when the word is "narrower than"
                text = ("consistent with range restriction on these tasks: search-chosen sets were narrower than plain "
                        f"random sets (median label-SD ratio {ratio}, 95% interval of the ratio [{ratio_lo}, "
                        f"{ratio_hi}]), and against random sets of the same label range the referee's tau was "
                        f"non-inferior at E5's margin 0.05 ({ni_fields})")
            elif bullet == "plain_drop_with_matched_non_inferiority":
                text = ("a drop on search-chosen sets; against random sets of the same label range the referee's tau "
                        f"was non-inferior at E5's margin 0.05 ({ni_fields}); search-chosen sets were {word} plain "
                        f"random sets (median label-SD ratio {ratio}, 95% interval of the ratio [{ratio_lo}, "
                        f"{ratio_hi}]), so a narrower label SD is not shown to explain the drop")
            elif bullet == "plain_drop_unresolved":
                text = ("a drop on search-chosen sets; whether it goes beyond range restriction is not resolved at E5's "
                        f"margin (matched Hodges-Lehmann {hl975['estimate']:+.3f}, 97.5% interval [{hl975['low']:+.3f}, "
                        f"{hl975['high']:+.3f}])")
            elif bullet == "matched_drop":
                # A41 note 1, D1: a matched drop that is also non-inferior says so; the epoch-k clause follows it
                text = ("on these tasks the referee ranks search-chosen configs worse than random configs of the same "
                        "label range"
                        + (f"; the drop lies within E5's margin 0.05 (non-inferiority shown, {ni_fields})"
                           if ni["shown"] else "")
                        + ("; epoch-k ranking shows the same on these sets, so the drop is not specific to the learned "
                           "referee" if r["epoch_k_matched_interval_below_zero"] else ""))
            elif bullet == "no_plain_rejection":
                text = (f"no evidence of a drop on search-chosen sets on LCBench (Hodges-Lehmann "
                        f"{p['hl95']['estimate']:+.3f}, 95% interval [{p['hl95']['low']:+.3f}, {p['hl95']['high']:+.3f}]; "
                        f"{power['n']} tasks detect about {power['detectable_sd_at_0_05']:.2f} SD of the per-task "
                        "differences with 80% power); E5's ETTh1 pattern was not reproduced here")
            else:  # rejection_search_higher_T<n>, A41 note 1, D1's fixed text
                test = s["tests"][bullet.rsplit("_", 1)[1]]
                kind = "quality-matched" if test["comparison"] == "matched" else "plain"
                text = (f"the referee's tau on search-chosen sets was higher than on {kind} random sets "
                        f"(Hodges-Lehmann {test['hl95']['estimate']:+.3f}, 95% interval [{test['hl95']['low']:+.3f}, "
                        f"{test['hl95']['high']:+.3f}], Holm-adjusted {fmt_p(test['p_holm'])})")
            out.append(end(f"Reading for {name} ({r['plain_test']}, {r['matched_test']}): {text}."))
    return out


def rq2lcb_section(path: Path | None = None, verify_dir: Path | None = None) -> list[str]:
    """A41 (RQ2-LCB): E5's matched-set design on LCBench, after E5; the registered sentences only after both markers."""
    s = load(path or ROOT / "results" / "rq2lcb" / "summary.json")
    if not s:
        return []
    verify_dir = verify_dir or ROOT / "results" / "verify"
    marker = verify_dir / RQ2LCB_VERIFIED
    ks: dict[int, int] = defaultdict(int)
    for k in s["k"].values():
        if k is not None:
            ks[k] += 1
    coincide = [v for v in s["lw_3seed_coincidence_share"].values() if v is not None]
    refusals = "; ".join(f"{t}: {why}" for t, why in s["refusals"].items()) or "none"
    missing = "; ".join(f"{k}: {why}" for k, why in s["missing_method_values"].items()) or "none"
    aligned = s["alignment"]["branch"] == "three_seed_mean"
    shares = None if aligned else rq2lcb_alignment_shares(s)
    agree = (f"lw and 3seed config blocks agree on {shares[0] * 100:.2f}% to {shares[1] * 100:.2f}% of ids per task, "
             "below the registered 99%" if shares else "not every task reached the registered 99% agreement")
    label_text = ("the mean over LCBench's three budget-50 seeds of the final validation cross-entropy (alignment.json: "
                  "every task's lw and 3seed config blocks agree on at least 99% of ids)" if aligned else
                  f"lw's epoch-50 validation cross-entropy (alignment.json: {agree}, so the 3seed file holds other "
                  "configurations), so tau_true equals tau_final and the label shares the referee's run")
    independence = ("" if aligned else "; in this branch an id names different configurations in the two files, so "
                    "the share says nothing about run independence")
    lines = ["", "## RQ2 mechanism check on LCBench (not RQ2's answer)", "",
             f"A41 (scripts/rq2lcb.py; results/rq2lcb/summary.json, code {s['git_hash'][:8]}). A different benchmark "
             "(tabular classification MLPs trained with SGD and a cosine schedule, a continuous space sampled at 2,000 "
             f"points) and a different referee: on each of LCBench's {s['n_tasks']} tasks ({s['n_scored']} scored; "
             f"refused: {refusals}) a referee built by E2's recipe and refitted on 300 of the task's configs (k chosen "
             "per task: " + ", ".join(f"k = {k} on {n}" for k, n in sorted(ks.items())) + ") ranks the configs that "
             "regularised evolution (RE) and TPE looked up at 100 lookups (search seeds 0 to 9 each; sets chosen by RE "
             "and TPE, not by the architect), against 200 quality-matched and 200 plain random sets per run, as E5. "
             f"Label: {label_text}. Seed SD s_t: LCBench's three budget-50 seeds. Share of eligible ids whose lw "
             "epoch-50 value equals one of their three 3seed values within 1e-9: "
             + (f"{min(coincide):.3f} to {max(coincide):.3f} across tasks (reported; selects nothing){independence}. "
                if coincide else "not available. ")
             + "Unit = task. Registered tests T1 to T4 on tau_true (referee vs label): exact two-sided Wilcoxon "
             "signed-rank on the per-task differences (zero differences dropped and counted), Holm at 0.05, with the "
             "Hodges-Lehmann estimate and its distribution-free 95% interval; beside each, a paired percentile bootstrap "
             "over tasks of the mean difference, printed and used by no reading. Matched non-inferiority: E5's margin "
             "0.05 on the 97.5% Hodges-Lehmann interval (A24's Bonferroni over the two methods). "
             + rq2lcb_matching_caption(s) + " Method values missing "
             f"(fewer than five scored runs): {missing}. Per-task values appear only as distributions. One reading "
             "sentence per method, selected by the precedence of A41 note 1 (a Holm rejection of the matched test "
             "first, then one of the plain test, then no rejection). " + rq2lcb_readings_caption(s) + " The narrowness "
             "word (A41 note 1) is 'narrower than' when the 95% Hodges-Lehmann interval of the per-task log label-SD "
             "ratio (search-like over plain) lies below 0, 'wider than' when it lies above 0, otherwise 'not shown to "
             "be narrower than'; the sentence prints that interval exponentiated, as a ratio, beside the median ratio "
             "over tasks; the interval is uncorrected and descriptive (no p, no Holm). "
             + ("Registered after LCBench summary values were seen. " if s["prior_exposure"] == "seen" else "")
             + verified_note(marker, "results/verify/RQ2LCB/") + ".", "",
             "| test | method | search-like minus | tasks (zero differences) | Hodges-Lehmann [95%] | Wilcoxon p | "
             "Holm-adjusted | rejects at 0.05 | task bootstrap of the mean [95%] (used by no reading) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, t in sorted(s["tests"].items()):
        b = t["bootstrap_mean"]
        lines.append(f"| {name} | {RQ2LCB_NAMES[t['method']]} | {t['comparison']} | {t['n_tasks']} "
                     f"({t['wilcoxon']['n_zero']}) | {fmt_interval(t['hl95'])} | {fmt_p(t['wilcoxon']['p'])} | "
                     f"{fmt_p(t['p_holm'])} | {'yes' if t['reject'] else 'no'} | "
                     f"{b['mean']:+.3f} [{b['low']:+.3f}, {b['high']:+.3f}] |")
    lines += ["", "| method | search-like minus matched, Hodges-Lehmann [97.5%] | lower end above -0.05 "
                  "(non-inferiority shown) |", "|---|---|---|"]
    for method, name in RQ2LCB_NAMES.items():
        ni = s["non_inferiority"][method]
        lines.append(f"| {name} | {fmt_interval(ni['hl'])} | {'yes' if ni['shown'] else 'no'} |")
    lines += ["", "Descriptive (no test, no p): per method and metric, the median over tasks of the per-task mean on "
                  "search-like sets, and the Hodges-Lehmann estimate with its 95% interval of search-like minus matched "
                  "and minus plain; the per-task distribution as minimum, quartiles and maximum.", "",
              "| method | metric | search-like: median over tasks | minus matched [95%] | minus matched: min, q1, "
              "median, q3, max | minus plain [95%] | minus plain: min, q1, median, q3, max |",
              "|---|---|---|---|---|---|---|"]

    def quart(q):
        return ", ".join(f"{q[k]:+.3f}" for k in ("min", "q1", "median", "q3", "max")) if q else "n/a"

    for method, name in RQ2LCB_NAMES.items():
        for metric, label in RQ2LCB_METRIC_LABELS.items():
            d = s["descriptive"][method][metric]
            own = d["search_quantiles"]
            lines.append(f"| {name} | {label} | {own['median']:.3f} | " if own else f"| {name} | {label} | n/a | ")
            lines[-1] += (f"{fmt_interval(d['matched']['hl95'])} | {quart(d['matched']['quantiles'])} | "
                          f"{fmt_interval(d['plain']['hl95'])} | {quart(d['plain']['quantiles'])} |")
    if not sentences_released(verify_dir, marker, RQ2LCB_CRITIC):
        return lines + ["", withheld_note("results/verify/RQ2LCB/rq2lcb_verified", RQ2LCB_CRITIC)]
    return lines + [""] + rq2lcb_sentences(s)


def bridge_lines(datasets: tuple[str, ...]) -> list[str]:
    """The A32 bridge (MPS minus Modal on retrained batch-1 configs) with the configs it covers."""
    bridge = load(ROOT / "results" / "picks" / "mps_bridge.json") or {}
    lines = []
    for dataset in datasets:
        b = bridge.get(dataset)
        if not b:
            continue
        ids = sorted({d["config_id"] for d in b.get("pairs_detail", [])})
        revin_on = sum("n1i" in c for c in ids)
        one_layer = sum("l1h" in c for c in ids)
        lines.append(f"- Mixed backend (A32): {dataset} bridge, MPS minus Modal over {b['pairs']} pairs of {len(ids)} configs "
                     f"({revin_on} RevIN-on, {len(ids) - revin_on} RevIN-off; {one_layer} single-layer): "
                     f"{b['mean_diff']:+.5f} [{b['low']:+.5f}, {b['high']:+.5f}] validation MSE, largest gap "
                     f"{b['max_abs_diff']:.5f} (results/picks/mps_bridge.json).")
    return lines


def e4_interpretation(claims: list[dict]) -> list[str]:
    """The interpretation docs/prereg_E4.md fixed in advance, per deployment target, with and without the worst case.

    A transfer win needs the league to beat both the portfolio and warm-started TPE after Holm (family 1);
    "competitive" needs it to beat both none and uniform rivals (family 2). A not-run test is not a win.
    """
    lines = ["", "Registered interpretation (docs/prereg_E4.md): a transfer win needs the league policy to beat both "
                 "the portfolio and warm-started TPE after Holm; \"competitive\" needs it to beat both none and uniform "
                 "rivals. A test that was not run is not a win."]
    targets = sorted({c["source"]["dataset"] for c in claims})
    for target in targets:
        cells = []
        for label, family in (("transfer win", "E4 family 1 transfer"), ("competitive", "E4 family 2 league")):
            members = [c for c in claims if c["family"] == family and c["source"]["dataset"] == target]
            if not members:
                continue
            primary = all(c["claims_win"] for c in members)
            worst = all(c.get("worst_case", {}).get("win", False) for c in members)
            cells.append(f"{label}: {'yes' if primary else 'no'} (worst case: {'yes' if worst else 'no'})")
        lines.append(f"- {target} as deployment target: " + "; ".join(cells) + ".")
    lines.append("- Cost: budgets count target-table epochs only; the policy's source-table training is not charged to "
                 "the budget (A12) and is reported separately as cost (A6). This is not an equal-compute comparison.")
    return lines


def claims_section() -> list[str]:
    """Every recorded comparison in docs/claims/, with Holm, the K7 fallback (A31) and E4's worst case (A26, A29)."""
    lines = []
    for path in sorted((ROOT / "docs" / "claims").glob("*.json")):
        if path.stem == "E4b":
            continue  # paired tests on its own endpoint: rendered by e4b_section
        claims = load(path)["claims"]
        lines += ["", f"## Recorded comparisons: {path.stem}", "",
                  "p is the registered permutation test (primary). For E4, beside it: the A26/A29 worst case (the "
                  "registered sensitivity analysis), and two descriptive columns: the mean difference a minus b paired "
                  "by search seed with a 95% bootstrap interval (seed as block; it uses only the seeds both arms ran, "
                  "0 to 9 on 10-against-30 rows, so it estimates a different quantity from p and Welch) and Welch's p "
                  "for unequal variances.", "",
                  "| comparison | family | seeds a / b | p | claimed win | paired diff [95%] | Welch p | worst-case p (win) | note |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for c in claims:
            notes = []
            if c.get("k7_fallback"):
                notes.append("K7 fallback: table only")
            if c.get("not_run"):
                notes.append("not run: p 1 in Holm (A30)")
            if str(c["source"].get("metric", "")).startswith("fresh@"):
                notes.append("fresh-seed picks, mixed backend (A25, A32)")
            wc = c.get("worst_case")
            worst = f"{wc['p']:.4f} ({'yes' if wc.get('win') else 'no'})" if wc and "diff" in wc else ""
            pi = c.get("paired_interval")
            paired = f"{pi['mean_diff']:+.4f} [{pi['low']:+.4f}, {pi['high']:+.4f}] ({len(pi['seeds'])} pairs)" if pi else ""
            welch = f"{c['welch_p']:.4f}" if "welch_p" in c else ""
            lines.append(f"| {c['name']} | {c['family']} | {len(c['a_values'])} / {len(c['b_values'])} | {c['p']:.4f} | "
                         f"{'yes' if c['claims_win'] else 'no'} | {paired} | {welch} | {worst} | {'; '.join(notes)} |")
        if path.stem == "E4":
            lines += e4_interpretation(claims)
            lines += bridge_lines(("ETTh1",))
    return lines


def e4b_section() -> list[str]:
    """E4b beside E4 (docs/prereg_E4b.md): the diagnosis, the simulated pre-run power, and the registered tests once run."""
    lines = ["", "## E4b: league GRPO version 2 (registered in docs/prereg_E4b.md; designed after E4's result was known; "
                 "E4 above is unchanged)", "",
             "Third attempt at RQ1 (E4, K4F, E4b), with no adjustment across attempts. Version 2 has no league: its "
             "rivals are the policy's own earlier proposals in the episode. Equal target epochs, source training not "
             "charged (A12); not equal compute (A6).", "",
             "The framing rule (docs/novelty_plan_2026-12-01.md section 5, final at b402985b, 17:32 ET) was committed after "
             "the E4b search records (e62beff9), from which the lookup shares behind M and the NR share are computed, and "
             "after zrun had fetched and parsed the ILI pick records (16:51 ET; no value printed, and the session states "
             "none was read), but before the ETTh1 pick records were fetched (17:42 to 17:49 ET) and before any PICK_E4B row "
             "entered the ledger (0723545c, 17:50 ET); AB7 (0fb867ba) reads no PICK_E4B record; the predicted signs and "
             "N14's classes were registered on 30 Nov (9a98b347, 56783363). Two targets give two chances to reach N-MECH.",
             ""]
    diagnosis = load(ROOT / "results" / "e4b" / "diagnosis.json")
    if diagnosis:
        t = diagnosis["tables"]
        li = diagnosis["lookups"]["ILI"]
        lines += [f"Diagnosis hypotheses (docs/E4b_diagnosis.md): on ILI, E4's ETTh1-trained league policies looked up "
                  f"instance-norm-on configs in {li['E4:grpo_league_from_ETTh1']['revin_on_share']:.2f} of lookups against "
                  f"prompted Qwen's {li['E3:qwen_prompted']['revin_on_share']:.2f}; the tables' rankings correlate at Spearman "
                  f"{t['spearman_overall']:.2f} overall and {t['spearman_architecture']['rho']:.2f} over architectures.", ""]
    power = load(ROOT / "results" / "e4b" / "power.json")
    if power:
        parts = []
        for dataset in ("ILI", "ETTh1"):
            entry = power.get(dataset)
            if entry:
                detectable = [v["detectable_primary_n20_sd_units"] for v in entry["pairs"].values()]
                parts.append(f"{dataset}: detectable paired difference {min(detectable):.2f} to {max(detectable):.2f} pooled "
                             f"seed SD at 20 pairs, by pair SD (simulated, 80% power, first Holm level), against a largest "
                             f"observed gap of {entry['largest_observed_gap_random_re_tpe_sd_units']:.2f} among random search, "
                             "RE and TPE")
        lines += ["Before any run (results/e4b/power.json): " + "; ".join(parts) + ". E4b cannot detect a difference of "
                  "the size that separates random search, RE and TPE on this endpoint; a non-rejection against RE or TPE "
                  "is expected whatever the method's merit and is not evidence of equivalence.", ""]
    analysis = load(ROOT / "results" / "e4b" / "analysis.json")
    if not analysis:
        lines.append("Not run yet.")
        return lines
    lines += ["Endpoint: mean over budgets 25 and 50 of the pick's validation MSE at fresh seeds 4001 and 4002 (item "
              "PICK_E4B, one backend for every arm). Paired by search seed: sign-flip p, 95% bootstrap interval over seeds, "
              "Holm within each registered family; a win needs a rejection, a lower mean and an interval below 0. An ILI-only "
              "rejection is a rejection on the robustness table (A11).", "",
              "| comparison | family | pairs | mean diff [95%] | p | Holm | win | Wilcoxon p | negative pairs | worst-case p | "
              "random vs same comparator | detectable, own pair SD (seed SD) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in analysis["claims"]:
        if c.get("not_run"):
            lines.append(f"| {c['name']} | {c['family']} | {len(c['seeds'])} | not run | 1 | no | no | | | | | |")
            continue
        iv, rr = c["paired_interval"], c.get("random_row")
        random_cell = f"{rr['mean_diff']:+.4f} [{rr['low']:+.4f}, {rr['high']:+.4f}]" if rr else ""
        detectable = f"{c['detectable_sd_units']:.2f}" if "detectable_sd_units" in c else ""
        lines.append(f"| {c['name']} | {c['family']} | {len(c['seeds'])} | {iv['mean_diff']:+.4f} [{iv['low']:+.4f}, "
                     f"{iv['high']:+.4f}] | {c['p']:.4g} | {'reject' if c['rejected_after_holm'] else 'no'} | "
                     f"{'yes' if c['claims_win'] else 'no'} | {c['wilcoxon_p']:.3g} | {c['negative_pairs']} | "
                     f"{c['worst_case']['p']:.4g} | {random_cell} | {detectable} |")
    return lines


def test_section(final_dir: Path | None = None, prereg_id: str = "final_v1") -> list[str]:
    """The single test evaluation (scripts/eval_test.py), from its committed summary only; written before it ran.

    Primary: each registered comparison's endpoint (mean over horizons of exact test MSE) difference, its
    seed-level permutation p and the Holm decision over the registered comparisons; beside it the supporting
    two-level bootstrap interval. Then the validation-to-test rank checks and A23's secondary RevIN-twin test.
    """
    final_dir = final_dir or ROOT / "results" / "final"
    result = load(final_dir / f"test_{prereg_id}.json")
    lines = ["", f"## Test evaluation (prereg/{prereg_id}.json)", ""]
    if not result:
        return lines + ["Not run yet: the owner runs it once (scripts/owner_test_run.sh)."]
    lines += ["Endpoint: the mean over horizons of exact test MSE, per seed. p: seed-level permutation test (primary), "
              "Holm over the registered comparisons. Interval: the supporting two-level bootstrap (seeds, then window "
              "blocks).", "",
              "| comparison | a | b | seeds a / b | endpoint a minus b | supporting 95% interval | p | significant after Holm |",
              "|---|---|---|---|---|---|---|---|"]
    for name, c in result.get("comparisons", {}).items():
        support = c.get("bootstrap_supporting", {})
        interval = f"[{support['low']:+.4f}, {support['high']:+.4f}]" if "low" in support else ""
        lines.append(f"| {name} | {c['a']} | {c['b']} | {len(c['seeds_a'])} / {len(c['seeds_b'])} | {c['endpoint_diff']:+.4f} | "
                     f"{interval} | {c['endpoint_p']:.4g} | {'yes' if c.get('significant_after_holm') else 'no'} |")
    for name, c in result.get("comparisons", {}).items():
        per = c.get("per_horizon", {})
        if per:
            lines += ["", f"{name}, mean test MSE per horizon:", "", "| horizon | a | b |", "|---|---|---|"]
            for h, v in sorted(per.items(), key=lambda kv: int(kv[0])):
                lines.append(f"| {h} | {v['a']:.4f} | {v['b']:.4f} |")
    checks = result.get("rank_checks", {})
    if checks:
        lines += ["", "Validation-to-test rank checks (Spearman between registered validation MSE and test MSE):", ""]
        for name, v in checks.items():
            lines.append(f"- {name}: {v['spearman']:.3f} over {v['n']} runs (p {v['p']:.3g})")
    twin = load(final_dir / f"test_{prereg_id}_revin_twin.json")
    if twin:
        lines += ["", f"A23 secondary test ({twin['twin']} against {twin['table_best']}, one-sided seed permutation, "
                      f"{twin['method']}): endpoint difference {twin['endpoint_diff_twin_minus_table_best']:+.4f}, "
                      f"p {twin['p_one_sided']:.4g}; the twin beats the table-best: "
                      f"{'yes' if twin['twin_beats_table_best'] else 'no'}. The primary comparison is unchanged."]
    return lines


RQ3X_MARKERS = {"train": ("rq3x_train_verified", "critic_accept_train"),
                "heldout": ("rq3x_heldout_verified", "critic_accept_heldout")}
RQ3X_SCOPE = "external datasets, {what}; says nothing about ETTh1's test period"


def rq3x_state(verify_dir: Path, stage: str) -> tuple[bool, bool]:
    """(verified, released) for an RQ3X stage: its verifier marker, and that marker plus the critic's ACCEPT marker."""
    verifier, critic = RQ3X_MARKERS[stage]
    folder = verify_dir / "RQ3X"
    verified = (folder / verifier).exists()
    return verified, verified and (folder / critic).exists()


def _span(values: list, fmt: str = "{}") -> str:
    values = sorted(values)
    if not values:
        return "n/a"
    return fmt.format(values[0]) if values[0] == values[-1] else f"{fmt.format(values[0])} to {fmt.format(values[-1])}"


def _num(value, digits: int = 3, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def rq3x_table(doc: dict) -> list[str]:
    """The full per-family table of one stage (the only place per-family values appear; A40, May not write)."""
    lines = ["| group | task | role | PatchTST/42 pairs | d (on - off) | r | 95% interval | rotation | sign-flip p | "
             "twin share off lower | instance_norm share | later rows | sign agreement | Spearman val to later | "
             "top-10% overlap | later rank of val-best | split-half Spearman | shift | refusals |",
             "|" + "---|" * 19]
    for group, f in sorted(doc["families"].items()):
        pt, twin, later = f.get("pt42", {}), f.get("twin", {}), f.get("later", {})
        whole = (later.get("table") or {}).get("whole") if "refused" not in later else None
        lpt = later.get("pt42", {}) if "refused" not in later else {}
        lines.append(" | ".join([
            f"| {group}", f["task"], f["role"], str(pt.get("pairs", "refused")), _num(pt.get("d"), 4, True),
            _num(pt.get("r"), 3, True),
            f"[{_num(pt.get('low'), 4, True)}, {_num(pt.get('high'), 4, True)}]" if "low" in pt else "n/a",
            "yes" if pt.get("rotation") else ("no" if "low" in pt else "n/a"), _num(pt.get("sign_flip_p"), 4),
            _num(twin.get("share_off_lower")), _num(twin.get("anova_instance_norm_share")),
            str(later.get("rows", "refused")),
            ("yes" if lpt.get("agreement") else "no") if "agreement" in lpt else "n/a",
            _num(whole["spearman"]) if whole else "n/a", _num(whole["top_overlap"]) if whole else "n/a",
            f"{whole['validation_best']['rank']} of {whole['validation_best']['of']}" if whole else "n/a",
            _num(f.get("split_half", {}).get("spearman")), _num(f.get("shift")),
            "; ".join(f.get("refusals", [])) or "none"]) + " |")
    for group, reason in sorted(doc.get("refused_families", {}).items()):
        lines.append(f"| {group} | refused | | | | | | | | | | | | | | | | | {reason} |")
    return lines


def rq3x_sentences(doc: dict, label: str, earlier: dict | None = None) -> list[str]:
    """A40's "May write" sentences, filled from one stage's output only (stage H's across-family statistics cover the
    training-side families too, whose per-family values are stage T's committed output, ``earlier``)."""
    across = doc["across"]
    sec, prim = across["secondary"], across["primary_a"]
    families = {**((earlier or {}).get("families") or {}), **doc["families"]}
    counted = {g: f for g, f in families.items() if f.get("counted")}
    out = []
    n = sec["n"]
    if n:
        test = f"needs {n} of {n}" if 2 / 2 ** n < 0.05 else "cannot reach 0.05"
        pairs = _span([f["pt42"]["pairs"] for f in counted.values()])
        out.append(f"In {sec['d_above_0']} of {n} external source families (one task per family by a rule fixed before "
                   f"any value; validation; PatchTST/42's shape and recipe for the family's horizon, {pairs} seed pairs), "
                   "PatchTST/42 had lower validation MSE without instance normalisation (RevIN without affine) than with "
                   f"it; {sec['intervals_above_0']} intervals of on minus off lay above 0 (off lower), "
                   f"{sec['intervals_below_0']} below 0 and {sec['intervals_include_0']} included 0. Descriptive; at {n} "
                   f"families a two-sided sign test {test}. ({label}; {RQ3X_SCOPE.format(what='validation')}.)")
    if prim["n_l"]:
        rows = _span([counted[g]["later"]["rows"] for g in prim["families"]])
        lo, hi = prim["clopper_pearson_95"]
        out.append(f"In {prim['a']} of {prim['n_l']} families, the sign of PatchTST/42's instance-normalisation contrast "
                   f"on validation was the same on the segment that follows validation ({rows} rows; inference on saved "
                   f"checkpoints; never used for training, selection or RL); Clopper-Pearson 95% interval [{lo:.2f}, "
                   f"{hi:.2f}]. A base rate on other datasets, not a statement about ETTh1's test period. ({label}; "
                   f"{RQ3X_SCOPE.format(what='validation and the segment that follows validation')}.)")
    twins = [f for f in counted.values() if "share_off_lower" in f.get("twin", {})]
    if twins:
        k = sum(f["twin"]["share_off_lower"] > 0.5 for f in twins)
        out.append(f"In {k} of {len(twins)} external families, the RevIN-off twin had the lower validation MSE in more "
                   "than half of the 148 twin pairs (validation, one seed, 30-epoch cap, the A10 grid's widths, s296 "
                   f"sub-grid). ({label}; {RQ3X_SCOPE.format(what='validation')}.)")
    wholes = [f["later"]["table"]["whole"] for f in counted.values()
              if "refused" not in f["later"] and "whole" in (f["later"].get("table") or {})]
    if wholes:
        rhos = sorted(w["spearman"] for w in wholes)
        of = _span([w["validation_best"]["of"] for w in wholes])
        out.append(f"From validation to the later segment, the 296-config tables had Spearman from {rhos[0]:.2f} to "
                   f"{rhos[-1]:.2f} across families (median {float(np.median(rhos)):.2f}; one seed, 30-epoch cap); the "
                   f"validation-best config ranked {_span([w['validation_best']['rank'] for w in wholes])} of {of} on "
                   f"the later segment. ({label}; "
                   f"{RQ3X_SCOPE.format(what='validation and the segment that follows validation')}.)")
    traffic = doc["families"].get("caltrans_pems")
    if traffic and traffic["task"] in ("traffic_long", "traffic_daily_short") and "d" in traffic.get("pt42", {}):
        pt = traffic["pt42"]
        word = {"above 0": "lower", "below 0": "higher"}.get(pt["interval"], "not different")
        out.append(f"On a seven-sensor Traffic task, this project's recipe gave PatchTST/42 {word} validation MSE without "
                   f"instance normalisation ({pt['d']:+.4f} [{pt['low']:+.4f}, {pt['high']:+.4f}], {pt['pairs']} seeds); "
                   "the published direction on the public Traffic test split favours instance normalisation (Nie et al., "
                   "arXiv 2211.14730, Table 11); the protocols differ. "
                   f"({RQ3X_SCOPE.format(what='validation')}.)")
    return out


def rq3x_section(folder: Path | None = None, verify_dir: Path | None = None) -> list[str]:
    """A40 (RQ3X), under RQ3 generality after the test section; no reference to A23 or RQ3C outcomes.

    A stage's values print only after its verifier marker, and its registered sentences only after the verifier's
    and the critic's markers (results/verify/RQ3X/); until then the stage carries "pending verifier re-score".
    """
    folder = folder or ROOT / "results" / "rq3x"
    verify_dir = verify_dir or ROOT / "results" / "verify"
    docs = {stage: load(folder / f"rq3x_{stage}.json") for stage in RQ3X_MARKERS}
    lines = ["", "## RQ3 generality: RQ3X (A40)", "",
             "External source families, one task per family by a rule fixed before any value; PatchTST/42's instance-"
             "normalisation contrast (RevIN without affine, on minus off) on validation and on the segment that follows "
             "validation (never used for training, selection or RL). Descriptive throughout; "
             + RQ3X_SCOPE.format(what="validation and the segment that follows validation") + "."]
    for stage, label in (("train", "training-side families only (interim)"), ("heldout", "all counted families")):
        doc = docs[stage]
        if not doc:
            lines += ["", f"Stage {'T' if stage == 'train' else 'H'}: not run."]
            continue
        verified, released = rq3x_state(verify_dir, stage)
        lines += ["", f"### Stage {'T' if stage == 'train' else 'H'} ({label})", ""]
        if not verified:
            lines.append(f"Pending verifier re-score (results/verify/RQ3X/{RQ3X_MARKERS[stage][0]}); no value or sentence "
                         "is shown.")
            continue
        lines += rq3x_table(doc)
        if not released:
            lines += ["", f"Sentences withheld until the verifier's re-score (results/verify/RQ3X/{RQ3X_MARKERS[stage][0]}) "
                          f"and the critic's ACCEPT (results/verify/RQ3X/{RQ3X_MARKERS[stage][1]}) both exist."]
            continue
        lines += [""] + rq3x_sentences(doc, label, docs["train"] if stage == "heldout" else None)
    return lines


def main() -> int:
    rows = list(read_rows(ROOT / "results" / "ledger.jsonl"))
    lines = ["# Report draft (generated)", "", "Generated by scripts/report.py from results/ledger.jsonl and the result files the",
             "analysis scripts derive from it. Do not edit by hand.", ""]
    if not rows:
        lines.append("The ledger is empty.")
    else:
        lines += table_section(rows) + seed_section(rows)
        lines += resolution_section() + fidelity_section() + e3b_section() + replay_sections() + claims_section()
        lines += picks_section() + e4b_section() + e5_section() + e5_epochk_section() + rq2lcb_section()
        e8 = anova_section(rows)
        lines += e8 + (anova_halves_lines(rows) + split_half_lines() if e8 else []) + revin_section(rows)
        e6 = arms_section(rows)
        lines += e6 + (selection_optimism_section() if e6 else []) + rq3c_section(rows)
        lines += test_section()
        rq3x = rq3x_section()
        lines += rq3x if any((ROOT / "results" / "rq3x" / f"rq3x_{s}.json").exists() for s in RQ3X_MARKERS) else []
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} from {len(rows)} ledger rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
