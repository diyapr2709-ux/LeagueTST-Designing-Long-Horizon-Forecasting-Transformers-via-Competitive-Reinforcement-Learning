"""IS1 analysis as registered in docs/prereg_IS1.md and docs/is1_registration.json.

    power     before any IS1 run: LQ25 and LQ50 of every existing method, random search replayed at seeds 0 to 499,
              the pair SDs, the detectable difference of every registered row, the demotion rule (rule 2), the SU unit
              costs from E4b's job records and the blocks that run under the shared-pool reading: results/is1/power.json
    status    registered IS1 runs present, failed and missing, from method and seed only (no value is read), and the
              provenance check (login, host and Slurm job id in every record; seeds inside the login's shard)
    collect   configs to retrain at seeds 4001 and 4002 (picks of MEM's and IS's runs, mapped from a copy's label to
              the config it showed) that have no row in PICK_E4B or PICK_IS1: results/is1/picks/<setting>_ids_<n>.txt
    parts     split a pick list for a MIG array (one part and one fresh seed per array task)
    analyze   the registered family and the descriptive rows: results/is1/analysis.json, results/is1/claims.json,
              results/is1/summary.md, results/is1/search/<setting>/budget.json (real-table runs, gate G5's format)
    smoke     the smoke check on one login's smoke folder (no error, invalid 0, on-policy mean gap at most 0.05)
    launch    the sbatch scripts of docs/IS1_launch.md, per login and block

Seeds, arms, endpoints, tests and the family come only from docs/is1_registration.json. collect and analyze refuse an
interim look: every registered IS1 run must exist or have failed, unless the registered deadline has passed.

Examples:
    python scripts/is1_analysis.py power
    python scripts/is1_analysis.py status
    python scripts/is1_analysis.py collect
    python scripts/is1_analysis.py analyze
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import e4b_analysis as e4b  # noqa: E402
from leaguetst.architect import is1_plans  # noqa: E402
from leaguetst.eval.paired import paired_bootstrap, paired_permutation_test  # noqa: E402
from leaguetst.eval.stats import holm, permutation_test  # noqa: E402
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search import is1_registry  # noqa: E402
from leaguetst.search.e4b_endpoint import BUDGETS, load_runs_tree, method_runs  # noqa: E402
from leaguetst.search.fresh import fresh_means, run_pick  # noqa: E402
from leaguetst.search.replay import METHODS, Space, Table, run_method  # noqa: E402
from leaguetst.sensitivity import worst_case  # noqa: E402

OUT = ROOT / "results" / "is1"
MIN_VALUES = 5  # CLAUDE.md rule 6
N_PERMUTATIONS = 100_000
ONPOLICY_LIMIT = 0.05
LQ_BUDGETS = {"lq25": 750, "lq50": 1500}
KEEP = ("config_id", "seed", "val_curve", "train_curve", "best_val_mse", "epochs_run", "model_config")
HORIZON = dict(is1_registry.TABLES)
E4B_POLICY_JOBS = ("rl-20261130-135124-e4b-w1-ILI", "rl-20261130-135218-e4b-w1-ETTh1",
                   "rl-20261130-135237-e4b-w2-ILI", "rl-20261130-135239-e4b-w2-ETTh1")
E4B_SMOKE_JOB = "rl-20261130-134316-e4b-smoke"
E4B_PICK_JOBS = {"ILI": "rl-20261201-162618-pick-ILI", "ETTh1": "rl-20261201-161944-pick-ETTh1"}


def registration() -> dict[str, Any]:
    return is1_registry.load(ROOT / "docs" / "is1_registration.json")


# ---------------------------------------------------------------------------------------------- data and endpoints


class Data:
    """Everything one command reads, loaded once: the ledger, the tables, the copies, the runs and fresh values."""

    def __init__(self, reg: dict[str, Any]):
        self.reg = reg
        self.ledger = list(read_rows(ROOT / "results" / "ledger.jsonl"))
        self.rows, self.tables, self.spaces, self.sigma, self.noise = {}, {}, {}, {}, {}
        for d, h in HORIZON.items():
            rows = [{k: r[k] for k in KEEP} for r in self.ledger if r["item"] == "E1" and r["dataset"] == d
                    and int(r["horizon"]) == h]
            self.rows[d], self.tables[d] = rows, Table(rows)
            self.spaces[d], self.sigma[d] = Space(self.tables[d].ids), self.tables[d].seed_sd()
            sys.path.insert(0, str(ROOT / "scripts"))
            from replay import observation_noise

            self.noise[d] = observation_noise(self.tables[d])
        self._copies: dict[tuple, dict] = {}
        self._dirs: dict[str, list[dict]] = {}
        self._replay: dict[str, dict[int, dict]] = {}
        self._reference: dict[tuple, float] = {}

    def copy(self, d: str, seed: int, copy: str) -> dict[str, Any]:
        """The searched table of a copy at a search seed: mapping, Table, hash and instance-norm map."""
        if copy == "real":
            return {"mapping": None, "table": self.tables[d], "sha256": None, "instance_norm_swapped": False}
        key = (d, seed)
        if key not in self._copies:
            built = is1_plans.copies_of(self.rows[d], d, seed)
            self._copies[key] = {c: {**v, "table": Table(v["rows"])} for c, v in built.items() if c != "real"}
        return self._copies[key][copy]

    def dir_runs(self, folder: str) -> list[dict]:
        if folder not in self._dirs:
            path = ROOT / folder
            self._dirs[folder] = load_runs_tree(path) if path.exists() else []
        return self._dirs[folder]

    def replay(self, d: str) -> dict[int, dict]:
        """Random search replayed on CPU at seeds 0 to 499 on the real table (E3's settings)."""
        if d not in self._replay:
            n = self.reg["random_replay"]["seeds"][1] + 1
            self._replay[d] = {}
            for s in range(n):
                oracle = run_method(METHODS["random"](), self.tables[d], self.spaces[d], 3000, s, self.noise[d])
                self._replay[d][s] = {"method": "random_replay", "seed": s, "spent": oracle.spent,
                                      "trace": oracle.trace, "charges": [list(c) for c in oracle.charges]}
        return self._replay[d]

    def runs(self, d: str, method: str) -> dict[int, dict]:
        arm = self.reg["tables"][d]["arms"][method]
        if arm["kind"] == "replay":
            return self.replay(d)
        return {s: r for s, r in method_runs(self.dir_runs(arm["dir"]), method).items() if s in arm["seeds"]}

    def fresh(self, d: str) -> dict[str, float]:
        return fresh_union(self.ledger, d, HORIZON[d])

    def lq(self, run: dict, d: str, copy: str, budget: int) -> float | None:
        """LQ (docs/is1_registration.json "lq"): mean regret, in pooled seed SDs of the real table, of the distinct
        configs a run looked up at full fidelity within ``budget`` epochs, on the table it searched."""
        seed = int(run["seed"])
        table = self.copy(d, seed, copy)["table"]
        if d == "ETTh1":
            def value(c):
                return table.obs[c][2021].best
            key = (d, copy, seed if copy != "real" else -1)
        else:
            def value(c):
                return table.heldout_value(c, seed)[0]
            key = (d, copy, seed)
        if key not in self._reference:
            self._reference[key] = min(value(c) for c in table.ids)
        seen, spent, regrets = set(), 0, []
        for cid, _, epochs, kind, _ in run["charges"]:
            if spent + int(epochs) > budget:
                break
            spent += int(epochs)
            if kind != "full" or cid in seen:
                continue
            seen.add(cid)
            regrets.append((value(cid) - self._reference[key]) / self.sigma[d])
        return float(np.mean(regrets)) if regrets else None

    def fresh_value(self, run: dict, d: str, copy: str, fresh: dict[str, float]) -> float | None:
        """E4b's endpoint; a pick on a copy is scored by the config whose observations it showed."""
        info = self.copy(d, int(run["seed"]), copy)
        values = []
        for budget in BUDGETS:
            label = run_pick(run, info["table"], budget)
            cid = label if info["mapping"] is None or label is None else info["mapping"][label]
            if cid is None or cid not in fresh:
                return None
            values.append(fresh[cid])
        return float(np.mean(values))

    def picks(self, run: dict, d: str, copy: str) -> list[str]:
        info = self.copy(d, int(run["seed"]), copy)
        labels = [run_pick(run, info["table"], b) for b in BUDGETS]
        return [c if info["mapping"] is None else info["mapping"][c] for c in labels if c is not None]


def fresh_union(ledger: list[dict], dataset: str, horizon: int) -> dict[str, float]:
    """Fresh-seed means from PICK_E4B and PICK_IS1 rows (PICK_E4B kept for a (config, seed) in both). Refuses a
    PICK_IS1 row from any device other than the registered MIG slice."""
    device = is1_registry.PICK_DEVICE
    chosen: dict[tuple, dict] = {}
    for item in is1_registry.PICK_ITEMS:
        for r in ledger:
            if r["item"] != item or r["dataset"] != dataset or int(r["horizon"]) != horizon:
                continue
            if item == is1_registry.PICK_ITEM and (r.get("device") != device["device"] or r.get("gpu") != device["gpu"]):
                raise SystemExit(f"{item} row {r['config_id']} seed {r['seed']} ran on {r.get('device')} "
                                 f"{r.get('gpu')}, not {device['gpu']}: refused")
            chosen.setdefault((r["config_id"], int(r["seed"])), r)
    return fresh_means(chosen.values())


def method_info(reg: dict, d: str, method: str) -> dict[str, Any]:
    return reg["tables"][d]["arms"][method]


def values(data: Data, d: str, method: str, endpoint: str, copies: list[str] | None, seeds: list[int],
           fresh: dict[str, float] | None = None) -> dict[int, float]:
    """Per registered seed, the endpoint of ``method`` (the mean over ``copies`` when given)."""
    arm = method_info(data.reg, d, method)
    names = [is1_registry.is1_method(arm["arm"], d, c) for c in copies] if copies else [method]
    per_copy = []
    for name in names:
        copy = method_info(data.reg, d, name)["copy"]
        runs = data.runs(d, name)
        out = {}
        for s in seeds:
            if s not in runs:
                continue
            v = (data.fresh_value(runs[s], d, copy, fresh) if endpoint.startswith("fresh")
                 else data.lq(runs[s], d, copy, LQ_BUDGETS[endpoint]))
            if v is not None:
                out[s] = v
        per_copy.append(out)
    common = set.intersection(*(set(x) for x in per_copy)) if per_copy else set()
    return {s: float(np.mean([x[s] for x in per_copy])) for s in sorted(common)}


# ---------------------------------------------------------------------------------------------------- statistics


def two_sample_interval(a, b, resamples: int = 4000, seed: int = 0) -> dict[str, float]:
    """Percentile interval of mean(a) - mean(b), each group resampled on its own."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = a[rng.integers(0, len(a), (resamples, len(a)))].mean(1) - b[rng.integers(0, len(b), (resamples, len(b)))].mean(1)
    low, high = np.quantile(boots, [0.025, 0.975])
    return {"mean_diff": float(a.mean() - b.mean()), "low": float(low), "high": float(high), "resamples": resamples,
            "rng_seed": seed, "n_a": len(a), "n_b": len(b)}


def summary(a: dict[int, float], b: dict[int, float], design: str) -> dict[str, Any] | None:
    """Interval only (for LQ25 and the fresh-seed incumbent beside a row)."""
    if design == "paired":
        common = sorted(set(a) & set(b))
        if len(common) < 2:
            return None
        return {**paired_bootstrap([a[s] for s in common], [b[s] for s in common]), "seeds": len(common)}
    if len(a) < 2 or len(b) < 2:
        return None
    return two_sample_interval(list(a.values()), list(b.values()))


def failed_seeds(reg: dict, d: str) -> dict[str, set[int]]:
    """Per IS1 method on table d: seeds whose policy failed (training error) or whose deployment failed, and seeds
    whose policy started training twice (retried, A29)."""
    base = OUT / "search" / f"{d}_T{HORIZON[d]}"
    errors = [json.loads(x) for p in sorted(base.rglob("errors.jsonl")) for x in p.read_text().splitlines() if x.strip()] \
        if base.exists() else []
    starts: dict[str, int] = defaultdict(int)
    for p in sorted(base.rglob("starts.jsonl")) if base.exists() else []:
        for x in p.read_text().splitlines():
            entry = json.loads(x) if x.strip() else None
            if entry and entry["kind"] == "train":
                starts[entry["run_name"]] += 1
    out: dict[str, set[int]] = defaultdict(set)
    arms = {m: a for m, a in reg["tables"][d]["arms"].items() if a["kind"] == "is1"}
    for method, arm in arms.items():
        for s in arm["seeds"]:
            name = is1_plans.run_name(arm["arm"], d, s) if arm["arm"] != "prompted" else None
            if name and starts.get(name, 0) > 1:
                out[method].add(s)
            for error in errors:
                if (name and name in error.get("run_names", [])) or f"{method}:{s}" in error.get("run_names", []):
                    out[method].add(s)
    return out


def onpolicy_stops(reg: dict, d: str) -> dict[str, Any]:
    """K-E4b-2 for IS1: at most 2 of an arm's policies per table stop on the on-policy check."""
    base = OUT / "search" / f"{d}_T{HORIZON[d]}"
    errors = [json.loads(x) for p in sorted(base.rglob("errors.jsonl")) for x in p.read_text().splitlines() if x.strip()] \
        if base.exists() else []
    out = {}
    for arm in is1_plans.ARMS:
        stops = sorted({s for e in errors if "log-probabilities differ" in e.get("error", "") for s in range(20)
                        if is1_plans.run_name(arm, d, s) in e.get("run_names", [])})
        out[arm] = {"stops": stops, "passes": len(stops) <= 2}
    return out


def missing_runs(reg: dict, tables: list[str] | None = None) -> list[str]:
    missing = []
    for d in HORIZON:
        if tables and d not in tables:
            continue
        failed = failed_seeds(reg, d)
        data_dirs: dict[str, list] = {}
        for method, arm in reg["tables"][d]["arms"].items():
            if arm["kind"] != "is1":
                continue
            folder = arm["dir"]
            if folder not in data_dirs:
                data_dirs[folder] = load_runs_tree(ROOT / folder) if (ROOT / folder).exists() else []
            present = set(method_runs(data_dirs[folder], method)) | failed.get(method, set())
            missing += [f"{d} {method} seed {s}" for s in arm["seeds"] if s not in present]
    return missing


def refuse_interim_look(reg: dict, now: datetime | None, step: str, tables: list[str] | None = None) -> None:
    missing = missing_runs(reg, tables)
    now = now or datetime.now(timezone.utc)
    if missing and now < is1_registry.deadline(reg):
        raise SystemExit(f"{step} refused: {len(missing)} registered IS1 runs neither finished nor failed (first: "
                         f"{missing[0]}); wait until every shard is done or {reg['deadline']} has passed")


def test_row(data: Data, row: dict, failed: dict[str, set[int]], fresh: dict[str, float]) -> dict[str, Any]:
    """One registered row: values, the registered statistic, the worst case (D5), LQ25 and the fresh incumbent."""
    d, design = row["table"], row["design"]
    out: dict[str, Any] = {k: row[k] for k in ("name", "table", "method", "baseline", "endpoint", "design", "copies")}
    out.update({"role": row.get("role"), "predicted": row.get("predicted"), "registered_seeds": row["seeds"],
                "lower_is_better": True})
    if row.get("family"):
        out["family"] = row["family"]
    baseline_copies = row.get("baseline_copies")
    if "recency" in (row.get("role") or ""):
        a, b = recency_values(data, d, row["seeds"])
    else:
        a = values(data, d, row["method"], row["endpoint"], row["copies"], row["seeds"], fresh)
        b_seeds = row["baseline_seeds"]
        b = values(data, d, row["baseline"], row["endpoint"], baseline_copies, b_seeds, fresh)
    if design == "paired":
        common = sorted(set(a) & set(b))
        a_list, b_list = [a[s] for s in common], [b[s] for s in common]
        out["seeds"] = common
    else:
        a_list, b_list = list(a.values()), list(b.values())
        out["seeds"], out["baseline_n"] = sorted(a), len(b)
    if min(len(a_list), len(b_list)) < MIN_VALUES:
        return {**out, "a_values": [], "b_values": [], "p": 1.0, "not_run": True,
                "reason": f"{min(len(a_list), len(b_list))} values, fewer than {MIN_VALUES}"}
    out.update({"a_values": a_list, "b_values": b_list})
    if design == "paired":
        stats = e4b.paired_stats(a_list, b_list)
        out.update({"p": stats["test"]["p"], "test": "paired sign-flip", "interval": stats["interval"],
                    "wilcoxon_p": stats["wilcoxon_p"], "negative_pairs": stats["negative_pairs"]})
    else:
        out.update({"p": permutation_test(np.array(a_list), np.array(b_list), n_permutations=N_PERMUTATIONS)["p"],
                    "test": "two-sample permutation", "interval": two_sample_interval(a_list, b_list)})
    if row.get("family"):
        # D5: a registered seed the arm under test lacks, failed or retried takes the worst value observed in either
        # group; such a seed of a paired comparator the best.
        bad = set()
        for c in row["copies"] or [None]:
            name = is1_registry.is1_method(method_info(data.reg, d, row["method"])["arm"], d, c) if c else row["method"]
            bad |= failed.get(name, set())
        test_values = {s: (None if s in bad else a.get(s)) for s in row["seeds"]}
        if design == "paired":
            comp_values = {s: b.get(s) for s in row["seeds"]}
            wa, wb = worst_case(test_values, comp_values)
            p_worst = paired_permutation_test(wa, wb)["p"]
        else:
            worst = max([v for v in test_values.values() if v is not None] + b_list)
            wa = np.array([worst if v is None else v for v in test_values.values()])
            wb = np.array(b_list)
            p_worst = permutation_test(wa, wb, n_permutations=N_PERMUTATIONS)["p"]
        out["worst_case"] = {"failed_or_missing": sorted(s for s, v in test_values.items() if v is None),
                             "diff": float(wa.mean() - wb.mean()), "p": p_worst}
    if row["endpoint"] == "lq50" and "recency" not in (row.get("role") or ""):
        a25 = values(data, d, row["method"], "lq25", row["copies"], row["seeds"])
        b25 = values(data, d, row["baseline"], "lq25", baseline_copies, row["baseline_seeds"])
        out["lq25"] = summary(a25, b25, design)
        # The fresh-seed incumbent beside LQ: the replay has no picks, so random's E3 runs (seeds 0 to 19) stand in.
        fb_name = "random" if row["baseline"] == "random_replay" else row["baseline"]
        fa = values(data, d, row["method"], "fresh@25+50", row["copies"], row["seeds"], fresh)
        fb = values(data, d, fb_name, "fresh@25+50", baseline_copies if fb_name == row["baseline"] else None,
                    method_info(data.reg, d, fb_name)["seeds"], fresh)
        out["fresh_incumbent"] = summary(fa, fb, design)
    return out


def recency_values(data: Data, d: str, seeds: list[int]) -> tuple[dict[int, float], dict[int, float]]:
    """Per IS policy: LQ50 on the copy whose instance-norm map equals its last training episode's map, and on the
    other copy (the recency hypothesis, stratified)."""
    method = is1_registry.is1_method("league2", d)
    training = {r["job"]["run_name"]: r for p in sorted((OUT / "search" / f"{d}_T{HORIZON[d]}").rglob("training.jsonl"))
                for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())} \
        if (OUT / "search").exists() else {}
    held, twin = data.runs(d, method + "_heldout"), data.runs(d, method + "_heldtwin")
    a, b = {}, {}
    for s in seeds:
        record = training.get(is1_plans.run_name("league2", d, s))
        if not record or not record.get("log") or s not in held or s not in twin:
            continue
        last_swapped = record["log"][-1]["relabelling"]["instance_norm"].get("False") == "True"
        held_swapped = data.copy(d, s, "heldout")["instance_norm_swapped"]
        match, other = (("heldout", held), ("heldtwin", twin)) if held_swapped == last_swapped else (("heldtwin", twin), ("heldout", held))
        a[s] = data.lq(match[1][s], d, match[0], LQ_BUDGETS["lq50"])
        b[s] = data.lq(other[1][s], d, other[0], LQ_BUDGETS["lq50"])
    return a, b


def assign(claims: list[dict]) -> None:
    """Holm over the registered family (a not-run test enters at p 1). A rejection in the predicted direction needs
    a Holm rejection, a lower mean and an interval entirely below 0; the sign is recorded either way."""
    rejected = holm({c["name"]: c["p"] for c in claims})
    worst = holm({c["name"]: c.get("worst_case", {}).get("p", 1.0) for c in claims})
    for c in claims:
        c["rejected_after_holm"] = bool(rejected[c["name"]]) and not c.get("not_run")
        if c.get("not_run"):
            c["reading"] = "not run"
            continue
        iv = c["interval"]
        c["sign"] = "-" if iv["mean_diff"] < 0 else "+" if iv["mean_diff"] > 0 else "0"
        c["in_predicted_direction"] = bool(c["rejected_after_holm"] and iv["mean_diff"] < 0 and iv["high"] < 0)
        c["reading"] = ("Holm rejection in the predicted direction" if c["in_predicted_direction"] else
                        "Holm rejection against the prediction" if c["rejected_after_holm"] and iv["low"] > 0 else
                        "no difference shown")
        c["worst_case"]["rejected_after_holm"] = bool(worst[c["name"]])


def decision(claims: list[dict], descriptive: list[dict]) -> dict[str, Any]:
    """The registered decision rule (docs/prereg_IS1.md), applied mechanically."""
    by_role = {c.get("role"): c for c in claims}
    is_row, mem_row = by_role.get("IS"), by_role.get("MEM")
    check = [r for r in descriptive if r.get("role") == "manipulation check" and r["table"] == "ETTh1"]
    check_failed = bool(check and not check[0].get("not_run") and check[0]["interval"]["high"] < 0)
    out: dict[str, Any] = {"manipulation_check_ETTh1": "not run" if not check or check[0].get("not_run") else
                           ("failed: the copies do not hide the table; the IS reading is void" if check_failed else
                            "passed: memorised knowledge did not survive relabelling")}
    if check_failed or not is_row or is_row.get("not_run"):
        out["IS"] = "void or not run"
    elif is_row["in_predicted_direction"]:
        out["IS"] = "IS rejects on ETTh1: the failure is transfer; NAS-Bench-201 uses version 2 with antithetic pairs"
    elif is_row["interval"]["low"] > is1_registry.PREDICTED["IS"]["ETTh1"]:
        out["IS"] = ("IS not rejected and its interval excludes the predicted effect: version 2 cannot learn even "
                     "in-sample")
    else:
        out["IS"] = "IS not rejected and its interval includes the predicted effect: undecided"
    if not mem_row or mem_row.get("not_run"):
        out["MEM"] = "not run"
    elif mem_row["in_predicted_direction"]:
        out["MEM"] = "MEM rejects on ETTh1: the endpoint sees a policy that knows the table"
    else:
        out["MEM"] = "MEM not rejected on ETTh1: stop and audit the endpoint before any NAS-Bench-201 GPU work"
    return out


# --------------------------------------------------------------------------------------------- provenance, training


def _jsonl(base: Path, name: str) -> list[dict]:
    return [json.loads(x) for p in sorted(base.rglob(name)) for x in p.read_text().splitlines() if x.strip()] \
        if base.exists() else []


def provenance(data: Data, d: str) -> dict[str, Any]:
    """Every IS1 record names a registered login (env.backend), a host and a Slurm job id, and its seed lies in that
    login's shard; copies.jsonl hashes match the registered copies; every deployment has its training record."""
    reg, base = data.reg, OUT / "search" / f"{d}_T{HORIZON[d]}"
    login_of = {v: k for k, v in reg["accounts"].items()}
    training = _jsonl(base, "training.jsonl")
    trained = {r["job"]["run_name"] for r in training}
    problems, accounts = [], defaultdict(set)
    seen = {"gpu": set(), "git_hash": set(), "versions": set()}

    def check(name: str, seed: int, record: dict) -> None:
        env = record.get("env") or {}
        login = login_of.get(env.get("backend"))
        if login is None or not env.get("host") or not env.get("slurm_job_id"):
            problems.append(f"{name}: no registered login, host or Slurm job id")
        elif not reg["shards"][login][0] <= seed <= reg["shards"][login][1]:
            problems.append(f"{name}: seed {seed} outside {login}'s shard {reg['shards'][login]}")
        accounts[name.split(":")[0]].add(login)
        seen["gpu"].add(env.get("gpu_name"))
        seen["git_hash"].add(env.get("git_hash"))
        seen["versions"].add(json.dumps(env.get("versions"), sort_keys=True))

    for r in training:
        check(r["job"]["run_name"], int(r["job"]["seed"]) - is1_plans.POLICY_SEED_BASE, r)
    for method, arm in reg["tables"][d]["arms"].items():
        if arm["kind"] != "is1":
            continue
        for s, run in data.runs(d, method).items():
            check(f"{method}:{s}", s, run)
            if arm["arm"] != "prompted" and is1_plans.run_name(arm["arm"], d, s) not in trained:
                problems.append(f"{method}:{s}: deployed without a training record")
    for entry in _jsonl(base, "copies.jsonl"):
        if entry["copy"] != "real" and data.copy(d, entry["seed"], entry["copy"])["sha256"] != entry["sha256"]:
            problems.append(f"copy {entry['copy']} of seed {entry['seed']}: logged hash differs from the registered copy")
    preflights = [json.loads(p.read_text()) for p in sorted(base.rglob("preflight.json"))] if base.exists() else []
    problems += [f"preflight failed on {p.get('host')}: {p.get('problems')}" for p in preflights if not p.get("ok")]
    seen["env_tarball"] = {(p.get("env_tarball") or {}).get("sha256") for p in preflights}
    seen["git_hash"] |= {p.get("git_hash") for p in preflights}
    for key, found in seen.items():
        if len(found) > 1:
            problems.append(f"more than one {key}: {sorted(str(v) for v in found)[:3]}")
    return {"preflights": len(preflights), "logins_per_method": {m: sorted(str(x) for x in v) for m, v in accounts.items()}, "problems": problems}


def training_summary(d: str) -> dict[str, Any]:
    records = _jsonl(OUT / "search" / f"{d}_T{HORIZON[d]}", "training.jsonl")
    out = {}
    for arm in is1_plans.ARMS:
        recs = [r for r in records if r["job"]["run_name"].startswith(f"is1_{arm}_{d}_seed")]
        logs = [s for r in recs for s in r["log"]]
        if not recs:
            continue
        swapped = [r["log"][-1]["relabelling"]["instance_norm"].get("False") == "True" for r in recs if r["log"]]
        out[arm] = {"policies": len(recs), "updates_per_policy": float(np.mean([len(r["log"]) for r in recs])),
                    "episodes_per_policy": float(np.mean([r["episodes"] for r in recs])),
                    "training_epochs_per_policy": float(np.mean([r["training_epochs"] for r in recs])),
                    "invalid": int(sum(s.get("invalid", 0) for s in logs)),
                    "largest_onpolicy_mean": float(max((s.get("onpolicy_mean", 0.0) for s in logs), default=0.0)),
                    "last_episode_swapped_share": float(np.mean(swapped)) if swapped else None}
    return out


def write_budget(data: Data, d: str) -> None:
    """Gate G5's log for the IS1 runs on the real table (copies are recounted by scripts/is1_gates.py)."""
    runs = []
    for method, arm in data.reg["tables"][d]["arms"].items():
        if arm["kind"] == "is1" and arm["copy"] == "real":
            runs += [{"method": method, "seed": s, "spent": r["spent"], "charges": r["charges"]}
                     for s, r in data.runs(d, method).items()]
    if runs:
        path = OUT / "search" / f"{d}_T{HORIZON[d]}" / "budget.json"
        path.write_text(json.dumps({"table_item": "E1", "dataset": d, "horizon": HORIZON[d], "budget_epochs": 3000,
                                    "runs": runs}) + "\n")


# ------------------------------------------------------------------------------------------------------ commands


def collect(now: datetime | None = None, table_only: str | None = None) -> int:
    reg = registration()
    refuse_interim_look(reg, now, "collect", [table_only] if table_only else None)
    data = Data(reg)
    for d in HORIZON:
        if table_only and d != table_only:
            continue
        fresh = data.fresh(d)
        wanted = set()
        for method, arm in reg["tables"][d]["arms"].items():
            if arm["kind"] == "is1" and arm["arm"] != "prompted" and (arm["arm"] == "league2" or arm["copy"] == "real"):
                for s, run in data.runs(d, method).items():
                    wanted |= set(data.picks(run, d, arm["copy"]))
        folder = OUT / "picks"
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{d}_T{HORIZON[d]}"
        listed = {c for p in folder.glob(f"{name}_ids_*.txt") for c in p.read_text().split()}
        new = sorted(wanted - set(fresh) - listed)
        if new:
            path = folder / f"{name}_ids_{len(list(folder.glob(f'{name}_ids_*.txt'))) + 1}.txt"
            path.write_text("\n".join(new) + "\n")
            print(f"{d}: {len(new)} picks to train in {path}")
        else:
            print(f"{d}: no new picks")
    return 0


def pick_command(dataset: str, batch: int) -> str:
    setting = f"{dataset}_T{HORIZON[dataset]}"
    return (f"P=$((SLURM_ARRAY_TASK_ID / 2)); SEED=$((4001 + SLURM_ARRAY_TASK_ID % 2)); python scripts/run_local.py "
            f"--item {is1_registry.PICK_ITEM} --dataset {dataset} --horizon {HORIZON[dataset]} --seed $SEED --device cuda "
            f"--ids-file results/is1/picks/parts/{setting}_b{batch}_part$P.txt")


def parts(dataset: str, batch: int, n_parts: int) -> int:
    from e4b_pick_parts import split

    setting = f"{dataset}_T{HORIZON[dataset]}"
    ids = (OUT / "picks" / f"{setting}_ids_{batch}.txt").read_text().split()
    folder = OUT / "picks" / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    chunks = split(ids, n_parts)
    for k, chunk in enumerate(chunks):
        (folder / f"{setting}_b{batch}_part{k}.txt").write_text("\n".join(chunk) + "\n")
    print(f"{len(ids)} configs in {len(chunks)} parts; array 0-{2 * len(chunks) - 1}%10")
    print(pick_command(dataset, batch))
    return 0


def analyze(now: datetime | None = None) -> int:
    reg = registration()
    refuse_interim_look(reg, now, "analyze")
    data = Data(reg)
    fresh = {d: data.fresh(d) for d in HORIZON}
    lacking = []
    for claim in [c for c in reg["claims"] if c["endpoint"].startswith("fresh")]:
        d = claim["table"]
        for s, run in data.runs(d, claim["method"]).items():
            if data.fresh_value(run, d, "real", fresh[d]) is None:
                lacking.append(f"{d} {claim['method']} seed {s}")
    if lacking and (now or datetime.now(timezone.utc)) < is1_registry.deadline(reg):
        raise SystemExit(f"analyze refused: {len(lacking)} registered MEM runs have picks without fresh seeds (first: "
                         f"{lacking[0]}); train them or wait until {reg['deadline']}")
    failed = {d: failed_seeds(reg, d) for d in HORIZON}
    claims = [test_row(data, c, failed[c["table"]], fresh[c["table"]]) for c in reg["claims"]]
    assign(claims)
    descriptive = [test_row(data, r, failed[r["table"]], fresh[r["table"]]) for r in reg["descriptive"]]
    result: dict[str, Any] = {"registration": "docs/is1_registration.json", "claims": claims, "descriptive": descriptive,
                              "decision": decision(claims, descriptive), "lacking_fresh": lacking, "tables": {}}
    for d in HORIZON:
        result["tables"][d] = {"training": training_summary(d), "k_e4b_2_onpolicy_stops": onpolicy_stops(reg, d),
                               "provenance": provenance(data, d),
                               "failed_or_retried": {m: sorted(v) for m, v in failed[d].items()}}
        mech = {}
        for method in (is1_registry.is1_method("league2", d), is1_registry.is1_method("norelabel2", d)):
            runs = list(data.runs(d, method).values())
            described = e4b.mechanism(data.tables[d], data.spaces[d], runs) if runs else None
            if described:
                mech[method] = {k: v for k, v in described.items() if k != "per_seed"}
        result["tables"][d]["mechanism_real_table"] = mech
        write_budget(data, d)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    (OUT / "claims.json").write_text(json.dumps({"claims": claims}, indent=1) + "\n")
    (OUT / "summary.md").write_text("\n".join(summary_lines(result)) + "\n")
    print("\n".join(summary_lines(result)))
    return 0


def _cell(iv: dict | None) -> str:
    return f"{iv['mean_diff']:+.3f} [{iv['low']:+.3f}, {iv['high']:+.3f}]" if iv else ""


def summary_lines(result: dict[str, Any]) -> list[str]:
    lines = ["# IS1 (docs/prereg_IS1.md): in-sample control and memoriser of E4b's version 2", "",
             "LQ: mean regret of a run's distinct full lookups within 50 (LQ25: 25) full-run equivalents on the table it "
             "searched, in pooled seed SDs (ETTh1 seed 2021, in-sample; ILI held-out seeds). Lower is better. Family IS1: "
             "Holm over 2. Never pooled with E4b; no RQ1 sentence.", "",
             "| row | design | n | mean diff [95% interval] | p | Holm | reading | LQ25 | fresh-seed incumbent |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in result["claims"] + result["descriptive"]:
        if c.get("not_run"):
            lines.append(f"| {c['name']} | {c['design']} | | not run ({c.get('reason', '')}) | 1 | | not run | | |")
            continue
        holm_cell = ("reject" if c.get("rejected_after_holm") else "no") if "family" in c else "descriptive"
        lines.append(f"| {c['name']} | {c['design']} | {len(c['a_values'])}/{len(c['b_values'])} | {_cell(c['interval'])} | "
                     f"{c['p']:.3g} | {holm_cell} | {c.get('reading', '')} | {_cell(c.get('lq25'))} | "
                     f"{_cell(c.get('fresh_incumbent'))} |")
    lines += ["", "Decision rule: " + "; ".join(f"{k}: {v}" for k, v in result["decision"].items())]
    for d, entry in result["tables"].items():
        problems = entry["provenance"]["problems"]
        lines.append(f"{d} provenance: " + ("; ".join(problems[:5]) if problems else "every record names a registered "
                                            "login in its shard, a host and a Slurm job id; copies match"))
    return lines


# --------------------------------------------------------------------------------------------------------- power


def normal_detectable(s_effect_se: float, alpha: float, power: float = 0.8) -> float:
    from scipy.stats import norm

    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * s_effect_se)


def normal_power(effect: float, se: float, alpha: float) -> float:
    from scipy.stats import norm

    z = norm.ppf(1 - alpha / 2)
    return float(norm.cdf(abs(effect) / se - z) + norm.cdf(-abs(effect) / se - z))


def su_units(zaratan: Path | None = None) -> dict[str, Any] | None:
    """SU unit costs from E4b's verified job records (su_used)."""
    zaratan = zaratan or ROOT / "results" / "zaratan"
    jobs = (*E4B_POLICY_JOBS, E4B_SMOKE_JOB, *E4B_PICK_JOBS.values())
    if not all((zaratan / j / "zaratan_verify.json").exists() for j in jobs):
        return None

    def su(job: str) -> float:
        return float(json.loads((zaratan / job / "zaratan_verify.json").read_text())["su_used"])

    policies = sum(len([x for x in p.read_text().splitlines() if x.strip()])
                   for j in E4B_POLICY_JOBS for p in (zaratan / j).rglob("training.jsonl"))
    return {"policy": sum(su(j) for j in E4B_POLICY_JOBS) / policies,
            "smoke": su(E4B_SMOKE_JOB) / int((zaratan / E4B_SMOKE_JOB / "ntasks").read_text().strip()),
            "pick_training": {d: su(j) / len(list((zaratan / j).rglob("records/*.json"))) for d, j in E4B_PICK_JOBS.items()},
            "policies": policies, "source": "results/zaratan/<job>/zaratan_verify.json (su_used)"}


def power(sims: int = 1000, n_perm: int = 4000) -> int:
    """Planning before any IS1 run, from records that existed on 3 Dec (disclosed in docs/prereg_IS1.md)."""
    reg = registration()
    data = Data(reg)
    alpha = 0.05 / reg["families"][is1_registry.FAMILY]
    out: dict[str, Any] = {"alpha_first_holm_level": alpha, "target_power": 0.8, "tables": {},
                           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    sim = e4b.simulated_power(20, alpha, np.round(np.arange(0.3, 1.31, 0.05), 2), sims, n_perm, seed=20)
    detect_sim = e4b.detectable(np.round(np.arange(0.3, 1.31, 0.05), 2), sim)
    out["paired_signflip_n20"] = {"simulated_detectable_sd_diff": detect_sim, "sims": sims, "sign_flips": n_perm}
    rows = []
    for d in HORIZON:
        other, sigma = is1_registry.OTHER[d], data.sigma[d]
        e4b_dir, e3_dir = f"results/e4b/search/{d}_T{HORIZON[d]}", f"results/search/E3/{d}_T{HORIZON[d]}"
        arms = {**{m: e4b_dir for m in (f"grpo_league2_from_{other}", f"grpo_norelabel2_from_{other}",
                                         f"grpo_league_e4_from_{other}", f"grpo_none2_from_{other}", "qwen_prompted_v2")},
                **{m: e3_dir for m in ("random", "re", "tpe")}}
        entry: dict[str, Any] = {"pooled_seed_sd": sigma, "lq": {}, "fresh_pairs_vs_random": {}}
        fresh = data.fresh(d)
        lq = {}
        for name, folder in arms.items():
            runs = method_runs(data.dir_runs(folder), name)
            lq[name] = {b: {s: data.lq(r, d, "real", LQ_BUDGETS[b]) for s, r in runs.items()} for b in LQ_BUDGETS}
        lq["random_replay"] = {b: {s: data.lq(r, d, "real", LQ_BUDGETS[b]) for s, r in data.replay(d).items()}
                               for b in LQ_BUDGETS}
        for name, by in lq.items():
            entry["lq"][name] = {b: {"n": len(v), "mean": float(np.mean(list(v.values()))),
                                     "sd": float(np.std(list(v.values()), ddof=1))} for b, v in by.items()}
        replay = entry["lq"]["random_replay"]["lq50"]
        gaps = {m: entry["lq"][m]["lq50"]["mean"] - replay["mean"] for m in ("re", "tpe", "qwen_prompted_v2",
                                                                              f"grpo_league2_from_{other}")}
        entry["lq50_gap_vs_replay"] = gaps
        random_runs = method_runs(data.dir_runs(e3_dir), "random")
        for name in (f"grpo_norelabel2_from_{other}", f"grpo_league2_from_{other}", f"grpo_league_e4_from_{other}",
                     f"grpo_none2_from_{other}", "qwen_prompted_v2", "re", "tpe"):
            runs = method_runs(data.dir_runs(arms[name]), name)
            pairs = [(data.fresh_value(runs[s], d, "real", fresh), data.fresh_value(random_runs[s], d, "real", fresh))
                     for s in range(20) if s in runs and s in random_runs]
            diffs = np.array([(x - y) / sigma for x, y in pairs if x is not None and y is not None])
            entry["fresh_pairs_vs_random"][name] = {"n": len(diffs), "mean_sd": float(diffs.mean()),
                                                    "pair_sd": float(diffs.std(ddof=1))}
        # Registered inputs: IS predicted at half of RE's LQ50 gap (TPE's is the ceiling); its SD unmeasured, proxied
        # by league2_from_<other>'s LQ50 SD on this table; MEM predicted at minus AB7's sensitivity X with a stated,
        # unmeasured pair SD of 1.0 (the measured transfer analogues are listed beside it).
        ab7 = json.loads((ROOT / "results" / "ablations" / "AB7-headroom.json").read_text())
        x_sens = ab7["tables"][f"{d}_T{HORIZON[d]}"]["x"]["sensitivity"]["mean_25_50"]["sd_units"]["x"]
        s_is = entry["lq"][f"grpo_league2_from_{other}"]["lq50"]["sd"]
        se_is = math.sqrt(s_is ** 2 / 20 + replay["sd"] ** 2 / replay["n"])
        predicted_is, predicted_mem = 0.5 * gaps["re"], -x_sens
        analogue = entry["fresh_pairs_vs_random"][f"grpo_norelabel2_from_{other}"]["pair_sd"]
        for role, predicted, se, basis in (
                ("IS", predicted_is, se_is, f"two-sample: IS SD {s_is:.3f} (proxy: grpo_league2_from_{other}, "
                                            f"unmeasured for IS), replay SD {replay['sd']:.3f}, n 20 and 500"),
                ("MEM", predicted_mem, 1.0 / math.sqrt(20), "paired sign-flip: stated pair SD 1.0 (unmeasured for a "
                                                             "trained arm), n 20")):
            detect_normal = normal_detectable(se, alpha)
            detect = detect_normal if role == "IS" else detect_sim * 1.0
            row = {"table": d, "role": role, "predicted_sd": predicted, "basis": basis, "se": se,
                   "detectable_normal": detect_normal, "detectable_registered_test": detect,
                   "power_at_predicted": normal_power(predicted, se, alpha),
                   "power_at_half": normal_power(predicted / 2, se, alpha),
                   "passes_rule_2": bool(detect <= abs(predicted))}
            if role == "MEM":
                row["sensitivity_measured_analogue"] = {
                    "pair_sd": analogue, "source": f"grpo_norelabel2_from_{other} minus random, fresh-seed, E4b (n 10)",
                    "detectable": detect_sim * analogue, "power_at_predicted": normal_power(predicted, analogue / math.sqrt(20), alpha),
                    "passes_rule_2": bool(detect_sim * analogue <= abs(predicted))}
            rows.append(row)
        entry["ab7_sensitivity_x"] = x_sens
        out["tables"][d] = entry
    out["rows"] = rows
    registered = {f"{r['table']} {r['role']}" for r in rows if r["table"] == "ETTh1"}
    out["demoted"] = sorted(f"{r['table']} {r['role']}" for r in rows if f"{r['table']} {r['role']}" in registered
                            and not r["passes_rule_2"])
    out["predicted"] = {"IS": {r["table"]: round(r["predicted_sd"], 3) for r in rows if r["role"] == "IS"},
                        "MEM": {r["table"]: round(r["predicted_sd"], 3) for r in rows if r["role"] == "MEM"}}
    units = su_units()
    out["su_units_measured"] = units
    out["su_registered"] = {"blocks": reg["blocks"], "total_with_smokes": reg["su_total_with_smokes"],
                            "R2_at_578": {"remaining": 578.0, "ceiling": is1_registry.CEILING * 578.0,
                                          "blocks": is1_registry.launched(578.0, "R2")}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "power.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("| table | row | predicted (SD) | detectable | power at predicted | at half | rule 2 |")
    for r in rows:
        print(f"| {r['table']} | {r['role']} | {r['predicted_sd']:+.3f} | {r['detectable_registered_test']:.3f} | "
              f"{r['power_at_predicted']:.2f} | {r['power_at_half']:.2f} | {'passes' if r['passes_rule_2'] else 'fails'} |")
        if "sensitivity_measured_analogue" in r:
            m = r["sensitivity_measured_analogue"]
            print(f"|   (measured analogue pair SD {m['pair_sd']:.2f}) | | | {m['detectable']:.3f} | {m['power_at_predicted']:.2f} | | "
                  f"{'passes' if m['passes_rule_2'] else 'fails'} |")
    print("demoted:", out["demoted"], "units:", units and {k: units[k] for k in ("policy", "smoke", "pick_training")})
    return 0


# ---------------------------------------------------------------------------------------------- operations


def status() -> int:
    reg = registration()
    data = Data(reg)
    for d in HORIZON:
        failed = failed_seeds(reg, d)
        for method, arm in reg["tables"][d]["arms"].items():
            if arm["kind"] != "is1":
                continue
            present = set(data.runs(d, method))
            missing = sorted(set(arm["seeds"]) - present - failed.get(method, set()))
            print(f"{d} {method}: {len(present)} of {len(arm['seeds'])} present, {len(failed.get(method, set()))} failed or "
                  f"retried, {len(missing)} missing" + (f" (first {missing[0]})" if missing else ""))
        for problem in provenance(data, d)["problems"]:
            print(f"{d} provenance: {problem}")
    return 0


def smoke(path: Path) -> int:
    errors, training = _jsonl(path, "errors.jsonl"), _jsonl(path, "training.jsonl")
    deployments = [json.loads(x) for p in sorted(path.rglob("*_runs.jsonl")) for x in p.read_text().splitlines() if x.strip()]
    problems = [f"error: {e.get('run_names')} {str(e.get('error', ''))[:120]}" for e in errors]
    gaps = [s["onpolicy_mean"] for r in training for s in r.get("log", []) if "onpolicy_mean" in s]
    invalid = sum(s.get("invalid", 0) for r in training for s in r.get("log", [])) + sum(r.get("invalid", 0) for r in deployments)
    if invalid:
        problems.append(f"{invalid} invalid proposals")
    if gaps and max(gaps) > ONPOLICY_LIMIT:
        problems.append(f"on-policy mean gap {max(gaps):.4f} above {ONPOLICY_LIMIT}")
    methods = {r["method"] for r in deployments}
    if len(training) < 2 or len(methods) < 8:
        problems.append(f"{len(training)} policies and {len(methods)} deployment methods (expected 2 and 8)")
    print(f"{path}: {len(training)} policies, {len(deployments)} searches, largest on-policy mean gap "
          f"{max(gaps) if gaps else float('nan'):.4f}")
    print("smoke " + ("PASS" if not problems else "FAIL: " + "; ".join(problems[:5])))
    return 0 if not problems else 1


SBATCH_A100 = """#!/bin/bash
#SBATCH --account=msai635-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time={time}
#SBATCH --array={array}
#SBATCH --job-name=is1-{name}
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source "$IS1_SETUP"   # cd to the clean checkout, activate the environment, offline Qwen cache (docs/IS1_launch.md)
python scripts/is1_preflight.py --out "logs/preflight_${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}.json"
{command}"""


def launch_blocks(reg: dict) -> list[dict[str, Any]]:
    """Per login and launched block: the sbatch array and the command of array task $SLURM_ARRAY_TASK_ID."""
    out = []
    for block in reg["blocks"]:
        if block["block"] not in reg["launched_blocks"]:
            continue
        for login, (first, last) in reg["shards"].items():
            n = math.ceil((last - first + 1) / 2)
            backend = reg["accounts"][login]
            tag = block["block"].replace(" ", "-")
            command = (f"S=$(({first} + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > {last} ? {last} : S + 1)); "
                       f"python scripts/is1_run.py run --table {block['table']} --seeds $S-$E --arms {block['arm']}"
                       f"{' --prompted' if block['prompted'] else ''} --backend {backend} --per-gpu 2 --root results/is1 "
                       f"--adapters \"$IS1_ADAPTERS\" --preflight \"logs/preflight_${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}.json\"")
            task_su = 2 * is1_registry.SU["policy"] + 2 * 2 * is1_registry.SU["deployment"] + \
                (2 * 2 * is1_registry.SU["prompted"] if block["prompted"] else 0)
            minutes = max(45, 5 * math.ceil(1.5 * task_su / 48 * 60 / 5))  # 1.5 x projection, at least 45 min
            out.append({"login": login, "block": block["block"], "table": block["table"], "array": f"0-{n - 1}",
                        "seeds": [first, last], "time": f"{minutes // 60:02d}:{minutes % 60:02d}:00", "command": command,
                        "sbatch": SBATCH_A100.format(time=f"{minutes // 60:02d}:{minutes % 60:02d}:00", array=f"0-{n - 1}",
                                                     name=f"{tag}-{login}", command=command)})
    return out


def smoke_command(login: str, reg: dict) -> str:
    return (f"python scripts/is1_run.py smoke --table ETTh1 --backend {reg['accounts'][login]} --per-gpu 2 "
            f"--root results/is1 --adapters \"$IS1_ADAPTERS\"")


def launch() -> int:
    reg = registration()
    for login in reg["shards"]:
        print(f"## {login}: smoke\n{smoke_command(login, reg)}\n")
    for block in launch_blocks(reg):
        print(f"## {block['login']}: {block['block']}, seeds {block['seeds'][0]}-{block['seeds'][1]}, array {block['array']}, "
              f"time {block['time']}\n{block['sbatch']}\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("power", "status", "collect", "parts", "analyze", "smoke", "launch"))
    parser.add_argument("--table", choices=sorted(HORIZON), help="collect: one table; parts: the table")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--parts", type=int)
    parser.add_argument("--path", help="smoke: the smoke folder")
    args = parser.parse_args()
    if args.command == "collect":
        return collect(table_only=args.table)
    if args.command == "parts":
        if not (args.table and args.batch and args.parts):
            parser.error("parts needs --table, --batch and --parts")
        return parts(args.table, args.batch, args.parts)
    if args.command == "smoke":
        if not args.path:
            parser.error("smoke needs --path")
        return smoke(Path(args.path))
    return {"power": power, "status": status, "analyze": analyze, "launch": launch}[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
