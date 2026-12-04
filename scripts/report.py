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


ARM_ITEMS = ("E6", "RQ3C")  # E6: the Modal arms; RQ3C: the A35 control arms trained on the cluster (labelled by GPU)


def arms_section(rows: list[dict]) -> list[str]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row["item"] in ARM_ITEMS:
            groups[(row["dataset"], int(row["horizon"]), row["config_id"], row["item"])].append(row)
    if not groups:
        return []
    # A23: every E6 arm reports its epoch-30 validation MSE beside its final value, because selection used
    # 30 epochs (patience 10) and E6 trains 100. Both readings of "epoch-30" are given: the value at epoch 30
    # and the best value in epochs 1 to 30.
    lines = ["", "## E6: final training, validation MSE by arm (test split not opened)", "",
             "Final: best validation MSE over the E6 run (100 epochs). Epoch 30: the value at epoch 30, and the best "
             "value in epochs 1 to 30 (A23), means over seeds. RQ3C arms (A35) were trained outside Modal and carry "
             "their item and GPU; compare them with PatchTST/42 only through patchtst42_bridge, the same-device re-run. "
             "RQ3C's RevIN-off arm is not compared with table_best before the test (A35 addendum 1, outcomes (a) and (b)).", "",
             "| dataset | T | arm | seeds | final val MSE mean | SD | at epoch 30 | best in epochs 1-30 |",
             "|---|---|---|---|---|---|---|---|"]
    for (dataset, horizon, arm, item), group in sorted(groups.items()):
        gpus = sorted({r.get("gpu") or r.get("device") or "unknown" for r in group})
        label = arm if item == "E6" else f"{arm} ({item}, {', '.join(gpus)})"
        values = [r["best_val_mse"] for r in group]
        sd = stdev(values) if len(values) > 1 else 0.0
        curves = [r.get("val_curve") or [] for r in group]
        at30 = [c[29] for c in curves if len(c) >= 30]
        best30 = [min(c[:30]) for c in curves if c]
        cell30 = f"{mean(at30):.4f}" if len(at30) == len(group) else "n/a"
        cellb30 = f"{mean(best30):.4f}" if len(best30) == len(group) else "n/a"
        lines.append(f"| {dataset} | {horizon} | {label} | {len(values)} | {mean(values):.4f} | {sd:.4f} | {cell30} | {cellb30} |")
    return lines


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
    files = [load(p) for p in sorted((ROOT / "results" / "anova").glob("*.json")) if not p.name.endswith("_blockboot.json")]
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
    files = [load(p) for p in sorted((ROOT / "results" / "e5").glob("*.json")) if "_epochk_" not in p.name]
    files = [e for e in files if e]
    if not files:
        return []
    ks = ", ".join(str(len(e["methods"])) for e in files)
    etth1_plain = [v["summary"]["tau_true"]["plain"]["diff"] for e in files if e["dataset"] == "ETTh1"
                   for v in e["methods"].values()]
    plain_note = (f"On ETTh1 the plain differences are negative for {sum(d < 0 for d in etth1_plain)} of {len(etth1_plain)} "
                  "arms. This is consistent with range restriction: a predictor's rank correlation falls on any set narrowed "
                  "toward good configs (Zela et al. 2020, arXiv 2008.09777; Abdelfattah et al. 2021, arXiv 2101.08134; Ying et "
                  "al. 2019, arXiv 1902.09635; Klein and Hutter 2019, arXiv 1905.04970), and the matched comparison holds the "
                  "quality band and the instance-norm mix fixed. ") if etth1_plain else ""
    readability = sorted((ROOT / "results" / "e5").glob("*_readability*.json"))
    regret_clause = ("is read against the expected regret of a random pair from the same set (A24 addendum 4)." if readability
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
             + e5_duplicates_note(files), "",
             "| setting | method | runs | tau on proposals | diff vs matched [interval] | diff vs plain [interval] | "
             "non-inferiority shown | top-2 regret (seed SD): proposals, diff vs matched [interval] |", "|---|---|---|---|---|---|---|---|"]
    for e in files:
        tag = e.get("tag")
        setting = f"{e['dataset']} T={e['horizon']} " + (f"({tag} arms, A24 addendum 2)" if tag else
                                                      "(E4 arms, as recorded 27 Nov)")
        for method, v in sorted(e["methods"].items()):
            s = v["summary"]
            m, q, t2 = s["tau_true"]["matched"], s["tau_true"]["plain"], s["top2_regret_sd"]
            label = method + (" (post hoc margin)" if method == "qwen_prompted" and not tag else "")
            lines.append(f"| {setting} | {label} | {s['runs']} | {s['tau_true']['proposals']:.3f} | "
                         f"{m['diff']:+.3f} [{m['low']:+.3f}, {m['high']:+.3f}] | "
                         f"{q['diff']:+.3f} [{q['low']:+.3f}, {q['high']:+.3f}] | {'yes' if s['non_inferior'] else 'no'} | "
                         f"{t2['proposals']:.2f}, {t2['matched']['diff']:+.2f} [{t2['matched']['low']:+.2f}, {t2['matched']['high']:+.2f}] |")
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


def main() -> int:
    rows = list(read_rows(ROOT / "results" / "ledger.jsonl"))
    lines = ["# Report draft (generated)", "", "Generated by scripts/report.py from results/ledger.jsonl and the result files the",
             "analysis scripts derive from it. Do not edit by hand.", ""]
    if not rows:
        lines.append("The ledger is empty.")
    else:
        lines += table_section(rows) + seed_section(rows)
        lines += resolution_section() + fidelity_section() + e3b_section() + replay_sections() + claims_section()
        lines += picks_section() + e4b_section() + e5_section() + e5_epochk_section()
        lines += anova_section(rows) + revin_section(rows)
        lines += arms_section(rows) + rq3c_section(rows)
        lines += test_section()
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} from {len(rows)} ledger rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
