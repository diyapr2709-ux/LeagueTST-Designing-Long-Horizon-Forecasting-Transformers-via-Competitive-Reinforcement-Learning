"""IS1's registered arms, endpoints, tests, descriptive rows, adoption, running login and SU budget (docs/prereg_IS1.md).

The committed file docs/is1_registration.json is the registration that scripts/is1_analysis.py, scripts/is1_adopt.py
and scripts/is1_gates.py read; ``build()`` writes the same content and a test checks that the two agree. Planning
numbers (predicted effects, pair SDs, SU unit costs) are fixed here from records that existed on 3 Dec;
``scripts/is1_analysis.py power`` recomputes them into results/is1/power.json and a test checks that the two agree.

Every IS1 job (adoption copies, smoke, the four blocks, the picks) runs from one login. "run_by" in
docs/is1_registration.json is the one field that may be edited by hand: "login-a" (the default) or "login-b" (the registered
alternative). Logins are labels; which person holds which login is kept out of the repository. ``build()`` reads it back, so the edit needs nothing else in the registration; it is fixed before the first
IS1 job, and the analysis checks every record's login against it.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "docs" / "is1_registration.json"
OUT = "results/is1"
SEARCH = ROOT / OUT / "search"
TABLES = {"ETTh1": 336, "ILI": 24}  # ETTh1 first: it carries the family
OTHER = {"ETTh1": "ILI", "ILI": "ETTh1"}
SEEDS = list(range(20))
REPLAY_SEEDS = 500
FAMILY = "IS1"
PICK_ITEM = "PICK_IS1"
PICK_ITEMS = ("PICK_E4B", "PICK_IS1")  # fresh values: the union, PICK_E4B first for a (config, seed) in both
PICK_DEVICE = {"device": "cuda", "gpu": "NVIDIA A100-SXM4-40GB MIG 1g.5gb"}
DEADLINE = "2026-12-07T23:59:00-05:00"
ACCOUNTS = {"login-a": "hpc:login-a", "login-b": "hpc:login-b"}  # the registered logins (nothing runs from Anirudh's)
# The running login bills msai635-class, a class-wide shared allocation (Anirudh's sbalance of 3 Dec: limit 49.75 kSU,
# unused 23.13 kSU; docs/is1_sbalance_2026-12-03.txt; the running login's own sbalance confirms its membership before
# its first job). IS1's own budget is BUDGET_SU: no new block is submitted if the measured spend (sacct) plus that block's
# projection would exceed it.
SLURM_ACCOUNT = "msai635-class"
BUDGET_SU = 1000.0
RUN_BY = "login-a"  # the default running login; "login-b" is the registered alternative
# E4b's launch commit: every adopted policy's training record carries it.
E4B_COMMIT = "e7d4e3f46caeb3d873cd10dad52fb735ba6a12a2"
# Unit costs from E4b's verified job records (scripts/is1_analysis.py power recomputes them): SU per policy is the job
# average over E4b's 120 policies (its deployment and the prompted searches of those tasks included); an extra
# deployment (90 s + 20 s) / 2 at 48 SU per A100-hour; a prompted search as registered for E4b; a pick training per
# table from E4b's two MIG pick jobs; a smoke per table from E4b's smoke job.
SU = {"policy": 6.15, "deployment": 0.73, "prompted": 0.7, "pick_training": {"ETTh1": 0.161, "ILI": 0.035}, "smoke": 3.49}
# Pair SD of MEM against random on the fresh-seed endpoint (pooled seed SD units): E4b's closest measured analogue,
# grpo_norelabel2_from_<other> minus random on the same table, 10 pairs (results/is1/power.json recomputes it).
MEM_PAIR_SD = {"ETTh1": 1.366, "ILI": 2.044}
# Predicted effects in pooled seed SD units, fixed before any IS1 run (results/is1/power.json recomputes the inputs):
# IS: half of RE's LQ50 gap over random search on that table (TPE's gap is the ceiling); MEM: minus AB7's sensitivity
# headroom X (results/ablations/AB7-headroom.json, tables.<t>.x.sensitivity.mean_25_50.sd_units.x).
PREDICTED = {"IS": {"ETTh1": -0.709, "ILI": -0.378}, "MEM": {"ETTh1": -0.865, "ILI": -0.514}}
# Tests demoted to descriptive because their detectable difference exceeds the predicted effect (rule 2), from
# results/is1/power.json with the registered inputs. None of the two family tests is demoted.
DEMOTED: list[str] = []
# Blocks in submission order. "adopted": search seeds whose policy is E4b's, trained on this table at policy seed
# 100 + s (adopted, not retrained; scripts/is1_adopt.py). Seeds run as array tasks of two seeds on the running login.
BLOCKS = ({"block": "IS ETTh1", "table": "ETTh1", "arm": "league2", "prompted": True, "seeds": [0, 19], "adopted": [0, 19]},
          {"block": "MEM ETTh1", "table": "ETTh1", "arm": "norelabel2", "prompted": False, "seeds": [0, 29], "adopted": [0, 9]},
          {"block": "IS ILI", "table": "ILI", "arm": "league2", "prompted": True, "seeds": [0, 19], "adopted": [0, 19]},
          {"block": "MEM ILI", "table": "ILI", "arm": "norelabel2", "prompted": False, "seeds": [0, 19], "adopted": [0, 9]})
# The fresh-seed comparator: E3's random runs (seeds 0 to 29 exist), as many seeds as the MEM block on that table.
RANDOM_SEEDS = {"ETTh1": 30, "ILI": 20}
ADOPTION_RULE = ("IS and part of MEM reuse E4b's trained policies: E4b's grpo_league2_from_<other> and "
                 "grpo_norelabel2_from_<other> policies were trained on table X at policy seed 100 + s, so deployed "
                 "back on X they are in-sample policies. IS1 deploys them again on X and on held-out copies of X; this is "
                 "a new deployment of existing registered artefacts, and their E4b deployments and records are "
                 "untouched. Before any IS1 deployment, scripts/is1_adopt.py record checks each adapter against E4b's "
                 "training record (run name, policy seed, table, arm, code, steps, episode budget, git hash "
                 + E4B_COMMIT[:8] + ") and writes its sha256 and the record's file, line and sha256 to "
                 "results/is1/adopted.json. An adapter that is missing, ambiguous or does not match is retrained by "
                 "IS1's own path at the same policy seed (fixed before any data).")


def block_seeds(block: dict[str, Any]) -> list[int]:
    return list(range(block["seeds"][0], block["seeds"][1] + 1))


def adopted_seeds(block: dict[str, Any]) -> list[int]:
    return list(range(block["adopted"][0], block["adopted"][1] + 1))
APPROVAL = ("IS1 cluster runs: approved verbally by the owner in the team "
            "meeting of 3 Dec 2026, recorded by Anirudh; the verbal note is a bridge. The record is the owner's written "
            "approval and her merge of the registration commit, both before the first IS1 job's Slurm start time "
            "(checked: commit time against sacct Start). Every IS1 job runs from one login (run_by) billing "
            "msai635-class; that login's sbalance output is saved before its first job. Nothing runs from Anirudh's "
            "login (his sbalance of 3 Dec, docs/is1_sbalance_2026-12-03.txt).")
ANTI_ARM = ("not built: the optional antithetic arm (grpo_league2anti_insample_ETTh1) was not built and tested before "
            "this registration, so IS1 has no antithetic arm")


def is1_method(arm: str, table: str, copy: str = "real") -> str:
    base = f"is1_qwen_prompted_v2_{table}" if arm == "prompted" else f"is1_{arm}_{table}"
    return base if copy == "real" else f"{base}_{copy}"


def seed_su(block: dict[str, Any], seed: int) -> float:
    """SU of one search seed of a block on the GPU: an adopted policy's three deployments, or a new policy (its first
    deployment included) and two more; plus the untrained model on both copies in the IS blocks."""
    if seed in adopted_seeds(block):
        su = 3 * SU["deployment"]
    else:
        su = SU["policy"] + 2 * SU["deployment"]
    return su + (2 * SU["prompted"] if block["prompted"] else 0.0)


def block_su(block: dict[str, Any]) -> dict[str, float]:
    """Projected SU of one block: GPU work per seed, and picks at most (MEM's real runs and the random comparator's
    seeds beyond E4b's 0 to 19 for the test; IS's real runs and both copies for the descriptive incumbents)."""
    seeds, table = block_seeds(block), block["table"]
    gpu = sum(seed_su(block, s) for s in seeds)
    runs = len(seeds) * 3 if block["arm"] == "league2" else len(seeds) + max(0, RANDOM_SEEDS[table] - 20)
    picks = runs * 2 * 2 * SU["pick_training"][table]
    return {"gpu": gpu, "picks_at_most": picks, "total": gpu + picks}


def su_plan() -> dict[str, Any]:
    """Pre-launch SU sum on the running login: per block, the smoke (one per table), every pick, in all, and against
    the budget."""
    per_block = {b["block"]: round(block_su(b)["total"], 1) for b in BLOCKS}
    smoke = len(TABLES) * SU["smoke"]
    total = round(sum(block_su(b)["total"] for b in BLOCKS) + smoke, 1)
    return {"per_block": per_block, "gpu": round(sum(block_su(b)["gpu"] for b in BLOCKS), 1),
            "picks_at_most": round(sum(block_su(b)["picks_at_most"] for b in BLOCKS), 1), "smoke": round(smoke, 2),
            "total": total, "budget": BUDGET_SU, "headroom": round(BUDGET_SU - total, 1)}


def read_run_by(registered: Path = PATH) -> str:
    """The running login: the committed registration's "run_by" (the one field edited by hand), else the default."""
    run_by = json.loads(Path(registered).read_text()).get("run_by", RUN_BY) if Path(registered).exists() else RUN_BY
    if run_by not in ACCOUNTS:
        raise ValueError(f"run_by must be one of the registered logins {sorted(ACCOUNTS)}, not {run_by!r}")
    return run_by


def first_record(search: Path = SEARCH) -> tuple[bool, float | None]:
    """Whether any IS1 record exists under results/is1/search/, and the earliest job start (starts.jsonl)."""
    files = sorted(Path(search).rglob("*.jsonl")) if Path(search).exists() else []
    times = [float(json.loads(line)["time"]) for p in files if p.name == "starts.jsonl"
             for line in p.read_text().splitlines() if line.strip()]
    return any(p.name != "copies.jsonl" for p in files), (min(times) if times else None)


def _arms(table: str, blocks: list[str]) -> dict[str, dict[str, Any]]:
    folder, other = f"{OUT}/search/{table}_T{TABLES[table]}", OTHER[table]
    setting = f"{table}_T{TABLES[table]}"
    arms: dict[str, dict[str, Any]] = {}
    for block in BLOCKS:
        if block["table"] != table:
            continue
        seeds = block_seeds(block) if block["block"] in blocks else []
        labels = [block["arm"]] + (["prompted"] if block["prompted"] else [])
        for label in labels:
            for copy in ("real", "heldout", "heldtwin"):
                if label == "prompted" and copy == "real":
                    continue
                arms[is1_method(label, table, copy)] = {"dir": folder, "seeds": seeds, "copy": copy, "kind": "is1",
                                                        "arm": label, "block": block["block"],
                                                        "adopted": adopted_seeds(block) if label != "prompted" else []}
    arms["qwen_prompted_v2"] = {"dir": f"results/e4b/search/{setting}", "seeds": SEEDS, "copy": "real", "kind": "existing"}
    arms[f"grpo_league2_from_{other}"] = {"dir": f"results/e4b/search/{setting}", "seeds": SEEDS, "copy": "real",
                                          "kind": "existing"}
    arms["random"] = {"dir": f"results/search/E3/{setting}", "seeds": list(range(RANDOM_SEEDS[table])), "copy": "real",
                      "kind": "existing"}
    arms["random_replay"] = {"dir": None, "seeds": list(range(REPLAY_SEEDS)), "copy": "real", "kind": "replay"}
    return arms


def _row(name: str, table: str, method: str, baseline: str, endpoint: str, design: str, arms: dict, **extra) -> dict:
    copies = extra.pop("copies", None)
    tested = [is1_method(arms[method]["arm"], table, c) for c in copies] if copies else [method]
    seeds = sorted(set.intersection(*(set(arms[m]["seeds"]) for m in tested)))
    if design == "paired":
        seeds = sorted(set(seeds) & set(arms[baseline]["seeds"]))
    return {"name": name, "table": table, "method": method, "baseline": baseline, "endpoint": endpoint, "design": design,
            "copies": copies, "seeds": seeds, "baseline_seeds": arms[baseline]["seeds"] if design == "two_sample" else seeds,
            **extra}


def build(registered: Path = PATH) -> dict[str, Any]:
    run_by = read_run_by(registered)
    blocks = [b["block"] for b in BLOCKS]
    tables, claims, descriptive = {}, [], []
    for table, horizon in TABLES.items():
        arms = _arms(table, blocks)
        tables[table] = {"horizon": horizon, "setting": f"{table}_T{horizon}", "arms": arms}
        is_, mem, other = is1_method("league2", table), is1_method("norelabel2", table), OTHER[table]
        is_vs_random = _row(f"IS1 {table} {is_} copies vs random_replay LQ50", table, is_, "random_replay", "lq50",
                            "two_sample", arms, copies=["heldout", "heldtwin"], role="IS", predicted=PREDICTED["IS"][table])
        mem_vs_random = _row(f"IS1 {table} {mem} vs random fresh@25+50", table, mem, "random", "fresh@25+50", "paired",
                             arms, role="MEM", predicted=PREDICTED["MEM"][table], pair_sd=MEM_PAIR_SD[table])
        for row in (is_vs_random, mem_vs_random):
            if table == "ETTh1" and row["name"] not in DEMOTED:
                claims.append({**row, "family": FAMILY})
            else:
                descriptive.append(row)
        prompted = is1_method("prompted", table)
        descriptive += [
            _row(f"IS1 {table} {is_} copies vs {prompted} copies LQ50", table, is_, prompted + "_heldout", "lq50", "paired",
                 arms, copies=["heldout", "heldtwin"], baseline_copies=["heldout", "heldtwin"], role="IS vs untrained"),
            _row(f"IS1 {table} {is_} vs grpo_league2_from_{other} LQ50", table, is_, f"grpo_league2_from_{other}", "lq50",
                 "paired", arms, role="IS vs transfer (reused E4b runs)"),
            _row(f"IS1 {table} {is_} vs qwen_prompted_v2 LQ50", table, is_, "qwen_prompted_v2", "lq50", "paired", arms,
                 role="IS vs untrained on the real table (reused E4b runs)"),
            _row(f"IS1 {table} {is_} copies vs {is_} LQ50", table, is_, is_, "lq50", "paired", arms,
                 copies=["heldout", "heldtwin"], role="copies against the real table"),
            _row(f"IS1 {table} {is_} recency: copy with the last training map vs the other", table, is_, is_, "lq50",
                 "paired", arms, copies=["heldout", "heldtwin"], role="recency hypothesis (stratified)"),
            _row(f"IS1 {table} {mem} copies vs random_replay LQ50", table, mem, "random_replay", "lq50", "two_sample",
                 arms, copies=["heldout", "heldtwin"], role="manipulation check",
                 prediction="not below random: the 95% interval of the difference is not entirely below 0"),
            _row(f"IS1 {table} {mem} vs random_replay LQ50", table, mem, "random_replay", "lq50", "two_sample", arms,
                 role="MEM on the real table, lookups"),
        ]
    su = {b["block"]: block_su(b) for b in BLOCKS}
    return {"note": "IS1 registration (docs/prereg_IS1.md). In-sample training and deployment of E4b's version-2 code; "
                    "records carry item IS1, run names is1_*, outputs under results/is1/. scripts/is1_analysis.py and "
                    "scripts/is1_gates.py read this file. Only run_by (the login that runs every IS1 job) "
                    "may be edited by hand, before the first IS1 job.",
            "policy_seed_rule": "policy seed 100 + s for search seed s (E4b's rule)",
            "tables": tables, "families": {FAMILY: 2}, "claims": claims, "descriptive": descriptive, "demoted": DEMOTED,
            "predicted": PREDICTED,
            "lq": {"name": "LQ50 (LQ25 beside it)", "budget_epochs": {"lq25": 750, "lq50": 1500},
                   "lookups": "distinct config ids of the run's full-fidelity charges, in charge order, up to the first "
                              "charge that would take the run's cumulative charged epochs above the budget",
                   "value": {"ETTh1": "best validation MSE at table seed 2021 on the table the run searched (in-sample, "
                                       "declared)",
                             "ILI": "Table.heldout_value(config, search seed) on the table the run searched: the mean "
                                    "over the table seeds the run did not see"},
                   "regret": "(value - minimum of the same value over every config of the searched table) / pooled "
                             "seed SD of the real table (Table.seed_sd)",
                   "run": "mean regret over the lookups; IS on copies: the mean of its two copies' LQ"},
            "fresh": {"endpoint": "E4b's: mean over budgets 25 and 50 of the pick's mean validation MSE at fresh seeds "
                                  "4001 and 4002 (scripts/picks.py's rule); a pick on a copy is scored by the config "
                                  "whose observations it showed", "items": list(PICK_ITEMS), "new_item": PICK_ITEM,
                      "device": PICK_DEVICE},
            "random_replay": {"seeds": [0, REPLAY_SEEDS - 1], "budget_epochs": 3000,
                              "how": "leaguetst.search.replay random search with E3's observation noise, on CPU; seeds "
                                     "0 to 29 reproduce E3's random runs", "label_equivariant": True},
            "blocks": [{**b, "su": su[b["block"]]} for b in BLOCKS], "su_units": SU,
            "su_plan": su_plan(), "run_by": run_by, "slurm_account": SLURM_ACCOUNT,
            "budget": {"su": BUDGET_SU, "allocation": SLURM_ACCOUNT,
                       "rule": "blocks are submitted in the registered order; no new block is submitted if the measured "
                               "spend of every IS1 job so far (sacct, results/is1/jobs/) plus that block's projection "
                               "would exceed the budget (scripts/is1_analysis.py budget)",
                       "allocation_note": "msai635-class is a class-wide shared allocation (Anirudh's sbalance of 3 Dec: "
                                          "limit 49.75 kSU, unused 23.13 kSU, used 26.62 kSU); the 1,400 SU cap of E4b "
                                          "was the run manager's internal budget, not the allocation",
                       "evidence": "docs/is1_sbalance_2026-12-03.txt"},
            "launched_blocks": blocks, "accounts": ACCOUNTS,
            "adoption": {"e4b_commit": E4B_COMMIT, "record": "results/is1/adopted.json", "rule": ADOPTION_RULE,
                         "candidates": [{"block": b["block"], "table": b["table"], "arm": b["arm"], "seeds": b["adopted"],
                                         "e4b_run_names": f"grpo_{b['arm']}_{b['table']}_seed<100 + s>",
                                         "e4b_records": f"results/e4b/search/{OTHER[b['table']]}_T{TABLES[OTHER[b['table']]]}"}
                                        for b in BLOCKS]},
            "approval": APPROVAL, "anti_arm": ANTI_ARM, "deadline": DEADLINE}


def load(path: Path = PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def deadline(registration: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(registration["deadline"])


def write(path: Path = PATH) -> None:
    Path(path).write_text(json.dumps(build(), indent=1) + "\n")


if __name__ == "__main__":
    write()
