"""scripts/rq3x_analysis.py and report.py's RQ3X section (A40) on synthetic values and fabricated records only.

The sign test, Wilcoxon and Clopper-Pearson are checked against exact enumeration; every registered number is
recomputed here from the per-config values.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from leaguetst.eval.stats import endpoint_bootstrap
from leaguetst.external import rq3x_config as rc
from leaguetst.ledger import read_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))

import report  # noqa: E402
import rq3x_analysis as ra  # noqa: E402
import rq3x_fixtures as fx  # noqa: E402
import rq3x_later  # noqa: E402
from test_external_tasks import External, reference_dir  # noqa: E402,F401 (a fixture)


# --------------------------------------------------------------------------------- exact tests against enumeration

def binom_pmf(k: int, n: int, p: float) -> float:
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


@pytest.mark.parametrize("n", range(1, 11))
def test_sign_test_against_enumeration(n):
    for k in range(n + 1):
        outcomes = list(itertools.product((0, 1), repeat=n))
        lower = sum(sum(o) <= k for o in outcomes) / 2 ** n
        upper = sum(sum(o) >= k for o in outcomes) / 2 ** n
        assert ra.sign_test(k, n) == pytest.approx(min(1.0, 2 * min(lower, upper)), abs=1e-15)


def test_sign_test_power_numbers_registered_in_a40():
    assert ra.sign_test(8, 8) == pytest.approx(2 / 256) and ra.sign_test(7, 8) == pytest.approx(18 / 256)
    assert ra.sign_test(7, 7) == pytest.approx(2 / 128) and ra.sign_test(6, 6) == pytest.approx(2 / 64)
    assert ra.sign_test(5, 5) == pytest.approx(0.0625) and ra.sign_test(6, 7) >= 0.05 and ra.sign_test(5, 6) >= 0.05
    assert "only 8 of 8" in ra.power_statement(8) and "only 7 of 7" in ra.power_statement(7)
    assert "only 6 of 6" in ra.power_statement(6) and "no outcome reaches 0.05" in ra.power_statement(5)


def cp_by_bisection(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    alpha = 1 - level

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2

    low = 0.0 if k == 0 else solve(lambda p: sum(binom_pmf(i, n, p) for i in range(k, n + 1)) < alpha / 2)
    high = 1.0 if k == n else solve(lambda p: sum(binom_pmf(i, n, p) for i in range(0, k + 1)) > alpha / 2)
    return low, high


@pytest.mark.parametrize("n", [1, 3, 5, 8, 9])
def test_clopper_pearson_against_exact_binomial_tails(n):
    for k in range(n + 1):
        low, high = ra.clopper_pearson(k, n)
        ref_low, ref_high = cp_by_bisection(k, n)
        assert low == pytest.approx(ref_low, abs=1e-9) and high == pytest.approx(ref_high, abs=1e-9)
    assert ra.clopper_pearson(8, 8)[0] == pytest.approx(0.025 ** (1 / 8))


def wilcoxon_by_enumeration(x: list[float]) -> float:
    values = [v for v in x if v != 0]
    abs_sorted = sorted(abs(v) for v in values)
    ranks = {}
    for v in set(abs_sorted):
        positions = [i + 1 for i, a in enumerate(abs_sorted) if a == v]
        ranks[v] = sum(positions) / len(positions)
    r = [ranks[abs(v)] for v in values]
    w = sum(ri for ri, v in zip(r, values) if v > 0)
    dist = [sum(ri for ri, s in zip(r, signs) if s) for signs in itertools.product((0, 1), repeat=len(r))]
    lower = sum(d <= w + 1e-9 for d in dist) / len(dist)
    upper = sum(d >= w - 1e-9 for d in dist) / len(dist)
    return min(1.0, 2 * min(lower, upper))


@pytest.mark.parametrize("x", [[0.3, -0.1, 0.2, 0.5, 0.05], [1, 2, 3, 4, 5, 6, 7, 8], [-1, 2, -3, 4, 5, 6, 7, 8],
                               [0.1, 0.1, -0.1, 0.2, 0.0, 0.3], [-0.2, -0.3, -0.1, -0.4, 0.05, -0.6, -0.7]])
def test_wilcoxon_exact_against_enumeration_and_scipy(x):
    out = ra.wilcoxon_exact(x)
    assert out["p"] == pytest.approx(wilcoxon_by_enumeration(x), abs=1e-12)
    values = [v for v in x if v != 0]
    if len(set(abs(v) for v in values)) == len(values):
        from scipy.stats import wilcoxon

        assert out["p"] == pytest.approx(wilcoxon(values, method="exact").pvalue, abs=1e-12)


def test_wilcoxon_minimums_registered_in_a40():
    assert ra.wilcoxon_exact([1, 2, 3, 4, 5, 6, 7, 8])["p"] == pytest.approx(2 / 256)
    assert ra.wilcoxon_exact([-1, -2, 3, 4, 5, 6, 7, 8])["p"] == pytest.approx(10 / 256)  # W = 3
    assert ra.wilcoxon_exact([-1, 2, -3, 4, 5, 6, 7, 8])["p"] == pytest.approx(14 / 256)  # W = 4
    assert ra.wilcoxon_exact([1, 2, 3, 4, 5])["p"] == pytest.approx(0.0625)
    assert ra.wilcoxon_exact([0.0, 1.0])["zeros"] == 1


def test_sign_flip_against_enumeration():
    d = [0.3, -0.1, 0.2, 0.4, 0.15, 0.05, 0.22, -0.02, 0.31, 0.11]
    stats = [abs(np.mean([s * v for s, v in zip(signs, d)])) for signs in itertools.product((1, -1), repeat=10)]
    assert ra.sign_flip(d) == pytest.approx(np.mean([t >= abs(np.mean(d)) - 1e-12 for t in stats]))
    assert ra.sign_flip([1.0] * 10) == pytest.approx(2 / 1024)


def test_spearman_exact_against_enumeration():
    x, y = [0.3, 0.1, 0.5, 0.2, 0.9], [1.0, 0.2, 0.4, 0.3, 2.0]
    rho = ra.spearman(np.array(x), np.array(y))
    from scipy.stats import spearmanr

    assert rho == pytest.approx(spearmanr(x, y).statistic)
    perms = [ra.spearman(np.array(x), np.array(y)[list(p)]) for p in itertools.permutations(range(5))]
    assert ra.spearman_exact(x, y)["p"] == pytest.approx(np.mean([abs(r) >= abs(rho) - 1e-12 for r in perms]))


# ------------------------------------------------------------------------------------------ per-family functions

def test_contrast_matches_endpoint_bootstrap_and_flags_rotation():
    rng = np.random.default_rng(0)
    seeds = [2021, 2022, 2023, 2024, 2025]
    on_pw = {s: rng.random(200) + 0.1 for s in seeds}
    off_pw = {s: rng.random(200) for s in seeds}
    on = {s: float(on_pw[s].mean()) for s in seeds}
    off = {s: float(off_pw[s].mean()) for s in seeds}
    stats = {"n_resamples": 500, "level": 0.95, "seed": 0}
    out = ra.contrast(on, off, on_pw, off_pw, 104, 24, stats)
    boot = endpoint_bootstrap({24: np.stack([on_pw[s] for s in seeds])}, {24: np.stack([off_pw[s] for s in seeds])},
                              {24: 128}, n_resamples=500, level=0.95, seed=0)
    assert out["low"] == boot["low"] and out["high"] == boot["high"] and out["windows"] == 200 and not out["rotation"]
    d = np.mean([on[s] - off[s] for s in seeds])
    assert out["d"] == pytest.approx(d) and out["r"] == pytest.approx(d / np.mean(list(off.values())))
    assert out["sign"] == 1 and out["off_lower"] and out["pairs"] == 5
    short = ra.contrast(on, off, {s: v[:100] for s, v in on_pw.items()}, {s: v[:100] for s, v in off_pw.items()},
                        104, 24, stats)
    assert short["rotation"] and "seed variance only" in short["rotation_note"]
    del off[2025]
    assert ra.contrast(on, off, on_pw, off_pw, 104, 24, stats)["pairs"] == 4  # seeds complete in both arms only


def test_yardstick_pooled_sd_by_hand():
    values = {("a", 1): 1.0, ("a", 2): 2.0, ("a", 3): 3.0, ("b", 1): 1.0, ("b", 2): 1.5, ("b", 3): 2.5}
    out = ra.yardstick_item(values, [("a", "b")], [1, 2, 3])
    assert out["pooled_sd"] == pytest.approx(math.sqrt((np.var([1, 2, 3], ddof=1) + np.var([1, 1.5, 2.5], ddof=1)) / 2))
    assert out["pooled_sd_twin_diff"] == pytest.approx(np.std([0.0, 0.5, 0.5], ddof=1))


def test_table_later_spearman_top_overlap_ties_by_id_and_best_rank():
    val = {"c1": 0.1, "c2": 0.2, "c3": 0.3, "c4": 0.4}
    later = {"c1": 0.5, "c2": 0.1, "c3": 0.1, "c4": 0.6}
    norm = {"c1": True, "c2": False, "c3": True, "c4": False}
    out = ra.table_later(val, later, norm, [("c1", "c2"), ("c3", "c4")], 2)
    assert out["spearman"] == pytest.approx(ra.spearman(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.5, 0.1, 0.1, 0.6])))
    assert out["top_overlap"] == 0.5  # val {c1, c2}; later lowest {c2, c3} (tie at 0.1 broken by id)
    assert out["validation_best"] == {"config_id": "c1", "rank": 3, "of": 4}
    assert out["within"]["on"]["validation_best"]["rank"] == 2 and out["share_off_lower"] == 0.5


def test_shift_statistic_by_hand():
    train = np.zeros((10, 2))
    train[8:, 0] = 1.0
    sd = train.std(axis=0)
    sd[sd == 0] = 1.0
    assert ra.shift_statistic(train) == pytest.approx((1.0 / sd[0] + 0.0) / 2)


def test_split_half_follows_a38_and_refuses_short_validation():
    rng = np.random.default_rng(1)
    matrix = rng.random((6, 300))
    norm = np.array([True, False] * 3)
    out = ra.split_half_item(matrix, [f"c{i}" for i in range(6)], norm, 128)
    h = (300 - 128) // 2
    assert out["h"] == h
    assert out["spearman"] == pytest.approx(ra.spearman(matrix[:, :h].mean(1), matrix[:, 300 - h:].mean(1)))
    assert "refused" in ra.split_half_item(matrix[:, :100], [f"c{i}" for i in range(6)], norm, 128)


def fam(d, low, high, r, p, agreement=None, counted=True, role="counted", later_rows=140):
    f = {"task": "t", "role": role, "counted": counted, "shift": 0.1, "split_half": {},
         "pt42": {"d": d, "low": low, "high": high, "interval": ra.interval_class(low, high), "r": r, "sign_flip_p": p,
                  "pairs": 10},
         "twin": {"share_off_lower": 0.7, "anova_instance_norm_share": 0.2}}
    f["later"] = {"refused": "x"} if agreement is None else {"rows": later_rows, "pt42": {"agreement": agreement}, "table": {}}
    return f


def test_across_families_counts_only_counted_families():
    per = {"g1": fam(0.2, 0.1, 0.3, 0.1, 0.002, True), "g2": fam(-0.1, -0.2, 0.05, -0.05, 0.3, False),
           "g3": fam(0.3, 0.2, 0.4, 0.2, 0.01, True), "g4": fam(0.1, -0.1, 0.2, 0.02, 0.4, None),
           "fx": fam(5.0, 4.0, 6.0, 3.0, 0.001, True, counted=False, role="control")}
    out = ra.across(per, "label", 0.05)
    prim, sec = out["primary_a"], out["secondary"]
    assert prim["a"] == 2 and prim["n_l"] == 3 and prim["families"] == ["g1", "g2", "g3"]
    assert prim["sign_test_p"] == ra.sign_test(2, 3) and prim["clopper_pearson_95"] == list(ra.clopper_pearson(2, 3))
    assert prim["beside_a"]["strong"] == 2 and prim["beside_a"]["agree_among_strong"] == 2
    assert prim["beside_a"]["others"] == 1 and prim["beside_a"]["agree_among_others"] == 0
    assert sec["n"] == 4 and sec["d_above_0"] == 3 and (sec["intervals_above_0"], sec["intervals_below_0"],
                                                       sec["intervals_include_0"]) == (2, 0, 2)
    assert sec["wilcoxon_r"]["p"] == ra.wilcoxon_exact([0.1, -0.05, 0.2, 0.02])["p"]
    assert "fx" not in out["points"] and out["no_pooled_mse"]


# ---------------------------------------------------------------------------------- end to end on fabricated runs

@pytest.fixture
def analysed(tmp_path, reference_dir, monkeypatch):
    sw = fx.scored_world(tmp_path, External, reference_dir, monkeypatch)
    assert rq3x_later.main(["--stage", "train", "--root", str(sw["root"]), "--runs", *sw["runs_args"]]) == 0
    assert ra.main(["--stage", "train", "--root", str(sw["root"]), "--runs", *sw["runs_args"]]) == 0
    sw["doc"] = json.loads((sw["root"] / "results" / "rq3x" / "rq3x_train.json").read_text())
    return sw


def test_end_to_end_numbers_recompute_from_the_records(analysed):
    sw, doc = analysed, analysed["doc"]
    f = doc["families"][sw["split"]["train"][0]]
    rows = {(r["item"], r["config_id"], r["seed"]): r for r in read_rows(sw["root"] / rc.EXTERNAL_LEDGER)}
    # 1. PatchTST/42 on validation, records.
    seeds = fx.PT42_SEEDS
    on = {s: rows[("RQ3X_PT42", "patchtst42_short_in1", s)]["best_val_mse"] for s in seeds}
    off = {s: rows[("RQ3X_PT42", "patchtst42_short_in0", s)]["best_val_mse"] for s in seeds}
    diffs = [on[s] - off[s] for s in seeds]
    assert f["pt42"]["pairs"] == 6 and f["pt42"]["d"] == pytest.approx(np.mean(diffs))
    assert f["pt42"]["r"] == pytest.approx(np.mean(diffs) / np.mean(list(off.values())))
    assert f["pt42"]["sign_flip_p"] == pytest.approx(ra.sign_flip(diffs))
    task = sw["train_task"]
    pw = lambda key, s: np.load(sw["runs"] / "RQ3X_PT42" / f"{task}_T24_s{s}" / "perwindow" / f"{key}.npy").astype(float)  # noqa: E731
    boot = endpoint_bootstrap({24: np.stack([pw("patchtst42_short_in1", s) for s in seeds])},
                              {24: np.stack([pw("patchtst42_short_in0", s) for s in seeds])}, {24: 128},
                              n_resamples=4000, level=0.95, seed=0)
    assert (f["pt42"]["low"], f["pt42"]["high"]) == (boot["low"], boot["high"]) and f["pt42"]["rotation"]
    # 3. Yardstick: seed 2021 from the twin table, 2022 and 2023 from RQ3X_Y16.
    yard = sw["yard"]
    vals = {(c, s): rows[("XT" if s == 2021 else "RQ3X_Y16", c, s)]["best_val_mse"] for c in yard for s in (2021, 2022, 2023)}
    sd = math.sqrt(np.mean([np.var([vals[(c, s)] for s in (2021, 2022, 2023)], ddof=1) for c in yard]))
    assert f["yardstick"]["pooled_sd"] == pytest.approx(sd)
    # 2. Twin table.
    from leaguetst.external import rq3x_records as rr

    table = {c: rows[("XT", c, 2021)] for c in sw["small"]}
    pairs = rr.twin_pairs(sw["small"])
    d = np.array([table[a]["best_val_mse"] - table[b]["best_val_mse"] for a, b in pairs])
    assert f["twin"]["twin_pairs"] == 4 and f["twin"]["share_off_lower"] == pytest.approx(np.mean(d > 0))
    assert f["twin"]["median_on_minus_off"] == pytest.approx(np.median(d))
    assert f["twin"]["share_above_threshold"] == pytest.approx(np.mean(np.abs(d) > math.sqrt(2) * sd))
    on_half = [r for r in table.values() if r["model_config"]["instance_norm"]]
    assert f["twin"]["cap_share_on"] == pytest.approx(np.mean([r["best_epoch"] == 30 for r in on_half]))
    assert f["twin"]["cap_share_on"] == 0.5
    assert f["twin"]["cap_share_off"] == 0.0
    # 4. Later: two table checkpoints leave the later items; five PatchTST/42 pairs pass.
    later_doc = json.loads((sw["root"] / rc.LATER_JSON / f"{task}.json").read_text())
    assert f["later"]["table_checkpoints_failing_item4"] == 2
    passing = {c["config_id"]: c for c in later_doc["checkpoints"] if c["kind"] == "table" and "later_mse" in c}
    assert f["later"]["table"]["whole"]["configs"] == 6
    ids = sorted(passing)
    assert f["later"]["table"]["whole"]["spearman"] == pytest.approx(
        ra.spearman(np.array([passing[c]["cpu_val_mse"] for c in ids]), np.array([passing[c]["later_mse"] for c in ids])))
    lpt = f["later"]["pt42"]
    assert lpt["pairs"] == 5 and lpt["later"]["seeds"] == fx.PT42_SEEDS[:5]
    lp = {(c["config_id"], c["seed"]): c for c in later_doc["checkpoints"] if c["kind"] == "pt42"}
    ld = np.mean([lp[("patchtst42_short_in1", s)]["later_mse"] - lp[("patchtst42_short_in0", s)]["later_mse"]
                  for s in fx.PT42_SEEDS[:5]])
    vd = np.mean([lp[("patchtst42_short_in1", s)]["cpu_val_mse"] - lp[("patchtst42_short_in0", s)]["cpu_val_mse"]
                  for s in fx.PT42_SEEDS[:5]])
    assert lpt["later"]["d"] == pytest.approx(ld) and lpt["validation_cpu"]["d"] == pytest.approx(vd)
    assert lpt["agreement"] == (np.sign(vd) == np.sign(ld) != 0)
    assert lpt["validation_record_sign"] == f["pt42"]["sign"]
    assert lpt["record_and_cpu_signs_differ"] == (f["pt42"]["sign"] != lpt["validation_cpu"]["sign"])
    assert set(lpt["halves"]) == {"later_1", "later_2"} and lpt["halves"]["later_1"]["windows"] == 47
    # F11: each half carries the PatchTST/42 interval and sign agreement (descriptive), on that half's window columns.
    first, last = later_doc["later"]["halves"]["later_1"]
    seeds5 = fx.PT42_SEEDS[:5]
    arr = lambda key, s: np.load(lp[(key, s)]["later_array"]["path"])[first:last + 1]  # noqa: E731
    half_boot = endpoint_bootstrap({24: np.stack([arr("patchtst42_short_in1", s) for s in seeds5])},
                                   {24: np.stack([arr("patchtst42_short_in0", s) for s in seeds5])}, {24: 128},
                                   n_resamples=4000, level=0.95, seed=0)
    h1 = lpt["halves"]["later_1"]
    assert (h1["low"], h1["high"]) == (half_boot["low"], half_boot["high"]) and h1["descriptive"]
    assert h1["agreement"] == (lpt["validation_cpu"]["sign"] != 0 and lpt["validation_cpu"]["sign"] == h1["sign"])
    # 5 and 6.
    assert f["shift"] >= 0 and "refused" in f["split_half"]
    # Across: one counted training-side family, interim label.
    prim = doc["across"]["primary_a"]
    assert prim["n_l"] == 1 and prim["a"] == int(lpt["agreement"]) and prim["label"].startswith("training-side families only")
    assert doc["git_hash"] == fx.git(sw["root"], "rev-parse", "HEAD").strip()
    assert ra.main(["--stage", "train", "--root", str(sw["root"]), "--runs", *sw["runs_args"]]) == 1  # once per stage


def test_analysis_refuses_when_a_per_window_file_differs_from_its_ledger_row(tmp_path, reference_dir, monkeypatch):
    sw = fx.scored_world(tmp_path, External, reference_dir, monkeypatch)
    assert rq3x_later.main(["--stage", "train", "--root", str(sw["root"]), "--runs", *sw["runs_args"]]) == 0
    path = sw["runs"] / "RQ3X_PT42" / f"{sw['train_task']}_T24_s2021" / "perwindow" / "patchtst42_short_in0.npy"
    np.save(path, np.load(path) * 2)
    with pytest.raises(SystemExit, match="nothing written"):
        ra.main(["--stage", "train", "--root", str(sw["root"]), "--runs", *sw["runs_args"]])
    assert not (sw["root"] / "results" / "rq3x" / "rq3x_train.json").exists()


def test_analysis_refuses_without_every_scorer_output(tmp_path, reference_dir, monkeypatch, capsys):
    sw = fx.scored_world(tmp_path, External, reference_dir, monkeypatch)
    assert ra.main(["--stage", "train", "--root", str(sw["root"]), "--runs", *sw["runs_args"]]) == 1
    assert "no scorer output" in capsys.readouterr().err
    assert not (sw["root"] / "results" / "rq3x" / "rq3x_train.json").exists()


def test_analysis_refuses_when_a_spec_or_a_record_changed_since_scoring(tmp_path, reference_dir, monkeypatch):
    sw = fx.scored_world(tmp_path, External, reference_dir, monkeypatch)
    argv = ["--stage", "train", "--root", str(sw["root"]), "--runs", *sw["runs_args"]]
    assert rq3x_later.main(argv) == 0
    spec = sw["specs"][sw["train_task"]]
    original = spec.read_text()
    spec.write_text(original.replace('"seed": 2021', '"seed": 2021, "note": "edited"'))
    fx.commit_all(sw["root"], "spec edited after scoring")
    with pytest.raises(SystemExit, match="specs changed since scoring"):
        ra.main(argv)
    spec.write_text(original)
    fx.commit_all(sw["root"], "spec restored")
    doc_path = sw["root"] / rc.LATER_JSON / f"{sw['train_task']}.json"
    doc = json.loads(doc_path.read_text())
    row = next(c for c in doc["checkpoints"] if c["kind"] == "pt42" and c.get("usable"))
    row["best_val_mse"] += 1e-3
    doc_path.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="differs from the current one"):
        ra.main(argv)
    assert not (sw["root"] / "results" / "rq3x" / "rq3x_train.json").exists()


def test_held_out_stage_merges_the_committed_training_stage(analysed):
    sw = analysed
    argv = ["--stage", "heldout", "--root", str(sw["root"]), "--runs", *sw["runs_args"]]
    assert ra.main(argv) == 1  # no release file
    (sw["root"] / rc.RELEASE).write_text(json.dumps({"decision": "fixture"}))
    fx.commit_all(sw["root"], "release and stage T")
    assert rq3x_later.main(argv) == 0
    assert ra.main(argv) == 0
    doc = json.loads((sw["root"] / "results" / "rq3x" / "rq3x_heldout.json").read_text())
    held = doc["families"][sw["split"]["held_out"][0]]
    assert not held["counted"] and "fewer than 5" in held["pt42"]["refused"] and "refused" in held["twin"]
    assert doc["across"]["primary_a"]["families"] == sw["split"]["train"]
    assert doc["across"]["primary_a"]["label"] == "all counted families (registered primary)"


# --------------------------------------------------------------------------------------------- report section

FORBIDDEN = ("held out", "held-out", "RevIN hurts", "instance normalisation helps", "with and without normalisation",
             "dataset-specific", "recipe-driven", "generalises", "robust", "confirmed", "consistently", "significant",
             "independent families", "no effect", "no difference")


def test_report_section_waits_for_the_verifier_and_the_critic(analysed, tmp_path):
    folder = analysed["root"] / "results" / "rq3x"
    verify = tmp_path / "verify"
    text = "\n".join(report.rq3x_section(folder, verify))
    assert "Pending verifier re-score" in text and "| group |" not in text and "In 1 of" not in text
    assert "A23" not in text and "RQ3C" not in text
    (verify / "RQ3X").mkdir(parents=True)
    (verify / "RQ3X" / "rq3x_train_verified").write_text("x")
    text = "\n".join(report.rq3x_section(folder, verify))
    assert "| group |" in text and "Sentences withheld" in text and "external source families (one task" not in text
    (verify / "RQ3X" / "critic_accept_train").write_text("x")
    lines = report.rq3x_section(folder, verify)
    sentences = [s for s in lines if s.startswith(("In ", "From validation", "On a seven-sensor"))]
    assert sentences, lines
    for s in sentences:
        assert "says nothing about ETTh1's test period" in s and "training-side families only" in s
        assert not any(word.lower() in s.lower() for word in FORBIDDEN), s
    twin = [s for s in sentences if "twin" in s or "296-config" in s]
    assert twin and all("one seed, 30-epoch cap" in s for s in twin)
    a_sentence = next(s for s in sentences if "Clopper-Pearson" in s)
    prim = analysed["doc"]["across"]["primary_a"]
    assert a_sentence.startswith(f"In {prim['a']} of {prim['n_l']} families")
    assert "140 rows" in a_sentence and "Stage H: not run." in "\n".join(lines)


def test_report_places_rq3x_after_the_test_section_only_when_an_output_exists():
    source = (ROOT / "scripts" / "report.py").read_text()
    main = source[source.index("def main()"):]
    assert main.index("test_section()") < main.index("rq3x_section()")
