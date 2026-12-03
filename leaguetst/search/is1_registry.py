"""IS1's registered arms, endpoints, tests, descriptive rows, SU blocks and shards (docs/prereg_IS1.md).

The committed file docs/is1_registration.json is the registration that scripts/is1_analysis.py and scripts/is1_gates.py
read; ``build()`` writes the same content and a test checks that the two agree. Planning numbers (predicted effects,
SU unit costs) are fixed here from records that existed on 3 Dec; ``scripts/is1_analysis.py power`` recomputes them
into results/is1/power.json and a test checks that the two agree.

The only change allowed after registration is the cap reading, written in docs/is1_cap.json from the sshare and
sacctmgr output (committed beside it) before the first record exists under results/is1/search/. Under the shared-pool
reading (R2) the blocks run in the registered priority order while the projected SU stays at most 85% of the SU left;
a block that does not run has no registered seeds, and a test of it is emitted as not run at p 1 (the family stays 2).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "docs" / "is1_registration.json"
CAP = ROOT / "docs" / "is1_cap.json"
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
ACCOUNTS = {"diya": "zaratan:diya", "soumitra": "zaratan:soumitra", "anirudh": "zaratan:anirudh"}
SHARDS = {"diya": [0, 6], "soumitra": [7, 13], "anirudh": [14, 19]}  # by search seed, never by arm
PICKS_LOGIN = "anirudh"
CEILING = 0.85  # R2: blocks run while the projected SU is at most 85% of the SU left
# Unit costs from E4b's verified job records (scripts/is1_analysis.py power recomputes them): SU per policy is the job
# average over E4b's 120 policies (its deployment and the prompted searches of those tasks included); an extra
# deployment (90 s + 20 s) / 2 at 48 SU per A100-hour; a prompted search as registered for E4b; a pick training per
# table from E4b's two MIG pick jobs; a smoke per table from E4b's smoke job.
SU = {"policy": 6.15, "deployment": 0.73, "prompted": 0.7, "pick_training": {"ETTh1": 0.161, "ILI": 0.035}, "smoke": 3.49}
# Predicted effects in pooled seed SD units, fixed before any IS1 run (results/is1/power.json recomputes the inputs):
# IS: half of RE's LQ50 gap over random search on that table (TPE's gap is the ceiling); MEM: minus AB7's sensitivity
# headroom X (results/ablations/AB7-headroom.json, tables.<t>.x.sensitivity.mean_25_50.sd_units.x).
PREDICTED = {"IS": {"ETTh1": -0.709, "ILI": -0.378}, "MEM": {"ETTh1": -0.865, "ILI": -0.514}}
# Tests demoted to descriptive because their detectable difference exceeds the predicted effect (rule 2), from
# results/is1/power.json with the registered inputs. None of the two family tests is demoted.
DEMOTED: list[str] = []
BLOCKS = ({"block": "IS ETTh1", "table": "ETTh1", "arm": "league2", "prompted": True},
          {"block": "MEM ETTh1", "table": "ETTh1", "arm": "norelabel2", "prompted": False},
          {"block": "IS ILI", "table": "ILI", "arm": "league2", "prompted": True},
          {"block": "MEM ILI", "table": "ILI", "arm": "norelabel2", "prompted": False})
APPROVAL = ("Cluster runs from three logins (Diya's, Soumitra's, Anirudh's): approved verbally by the owner in the team "
            "meeting of 3 Dec 2026, recorded by Anirudh; the verbal note is a bridge. The record is the owner's written "
            "approval and her merge of the registration commit, both before the first IS1 job's Slurm start time "
            "(checked: commit time against sacct Start). The sshare and sacctmgr output that decides R1 or R2 is "
            "committed before the first run.")
ANTI_ARM = ("not built: the optional antithetic arm (grpo_league2anti_insample_ETTh1) was not built and tested before "
            "this registration, so IS1 has no antithetic arm")


def is1_method(arm: str, table: str, copy: str = "real") -> str:
    base = f"is1_qwen_prompted_v2_{table}" if arm == "prompted" else f"is1_{arm}_{table}"
    return base if copy == "real" else f"{base}_{copy}"


def block_su(block: dict[str, Any]) -> dict[str, float]:
    """Projected SU of one block: policies, the two extra deployments per policy, prompted searches, picks at most."""
    n, table = len(SEEDS), block["table"]
    policies = n * SU["policy"] + n * 2 * SU["deployment"]
    prompted = n * 2 * SU["prompted"] if block["prompted"] else 0.0
    # Picks at most: MEM's real runs (the test); IS's real runs and both copies (descriptive incumbents).
    runs = n * (3 if block["arm"] == "league2" else 1)
    picks = runs * 2 * 2 * SU["pick_training"][table]
    return {"policies_and_deployments": policies, "prompted": prompted, "picks_at_most": picks,
            "total": policies + prompted + picks}


def launched(remaining: float | None, reading: str) -> list[str]:
    """R1 (each login its own cap) or a pending reading: every block. R2: the longest prefix of the priority order
    whose projected SU, with one smoke per login, stays at most CEILING times the SU left."""
    if reading != "R2":
        return [b["block"] for b in BLOCKS]
    total, out = len(ACCOUNTS) * SU["smoke"], []
    for block in BLOCKS:
        total += block_su(block)["total"]
        if total > CEILING * float(remaining):
            break
        out.append(block["block"])
    return out


def su_plan(blocks: list[str]) -> dict[str, Any]:
    """Pre-launch SU sum of the blocks that run: per block, per login (its share of the seeds, its smoke, and every
    pick on the picks login) and in all."""
    chosen = [b for b in BLOCKS if b["block"] in blocks]
    per_login = {}
    for login, (first, last) in SHARDS.items():
        share = (last - first + 1) / len(SEEDS)
        su = sum((block_su(b)["policies_and_deployments"] + block_su(b)["prompted"]) * share for b in chosen)
        su += SU["smoke"] if chosen else 0.0
        if login == PICKS_LOGIN:
            su += sum(block_su(b)["picks_at_most"] for b in chosen)
        per_login[login] = round(su, 1)
    return {"blocks": blocks, "per_login": per_login, "total": round(sum(per_login.values()), 1)}


def first_record(search: Path = SEARCH) -> tuple[bool, float | None]:
    """Whether any IS1 record exists under results/is1/search/, and the earliest job start (starts.jsonl)."""
    files = sorted(Path(search).rglob("*.jsonl")) if Path(search).exists() else []
    times = [float(json.loads(line)["time"]) for p in files if p.name == "starts.jsonl"
             for line in p.read_text().splitlines() if line.strip()]
    return any(p.name != "copies.jsonl" for p in files), (min(times) if times else None)


def load_cap(path: Path = CAP, search: Path = SEARCH, registered: Path = PATH) -> dict[str, Any]:
    """The cap reading. Refuses one without evidence, a date with an offset or (R2) the SU left, and one written or
    changed after the first IS1 record exists."""
    if not Path(path).exists():
        return {"reading": "pending"}
    cap = json.loads(Path(path).read_text())
    if cap.get("reading") not in ("R1", "R2") or not cap.get("evidence") or not cap.get("date"):
        raise ValueError("docs/is1_cap.json needs reading R1 or R2, the committed sshare/sacctmgr evidence file and a date")
    if datetime.fromisoformat(cap["date"]).tzinfo is None:
        raise ValueError(f"cap date {cap['date']} needs a time and an offset")
    if cap["reading"] == "R2" and not isinstance(cap.get("remaining_su"), (int, float)):
        raise ValueError("an R2 reading needs the SU left on the shared pool")
    exists, start = first_record(search)
    if exists:
        committed = json.loads(Path(registered).read_text()).get("cap") if Path(registered).exists() else None
        if cap != committed:
            raise ValueError("a cap reading written or changed after the first IS1 record exists is refused")
        if start is not None and datetime.fromisoformat(cap["date"]).timestamp() >= start:
            raise ValueError("the cap reading is dated at or after the first IS1 job start")
    return cap


def _arms(table: str, blocks: list[str]) -> dict[str, dict[str, Any]]:
    folder, other = f"{OUT}/search/{table}_T{TABLES[table]}", OTHER[table]
    setting = f"{table}_T{TABLES[table]}"
    arms: dict[str, dict[str, Any]] = {}
    for block in BLOCKS:
        if block["table"] != table:
            continue
        seeds = SEEDS if block["block"] in blocks else []
        labels = [block["arm"]] + (["prompted"] if block["prompted"] else [])
        for label in labels:
            for copy in ("real", "heldout", "heldtwin"):
                if label == "prompted" and copy == "real":
                    continue
                arms[is1_method(label, table, copy)] = {"dir": folder, "seeds": seeds, "copy": copy, "kind": "is1",
                                                        "arm": label, "block": block["block"]}
    arms["qwen_prompted_v2"] = {"dir": f"results/e4b/search/{setting}", "seeds": SEEDS, "copy": "real", "kind": "existing"}
    arms[f"grpo_league2_from_{other}"] = {"dir": f"results/e4b/search/{setting}", "seeds": SEEDS, "copy": "real",
                                          "kind": "existing"}
    arms["random"] = {"dir": f"results/search/E3/{setting}", "seeds": SEEDS, "copy": "real", "kind": "existing"}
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


def build(cap_path: Path = CAP, search: Path = SEARCH, registered: Path = PATH) -> dict[str, Any]:
    cap = load_cap(cap_path, search, registered)
    blocks = launched(cap.get("remaining_su"), cap["reading"])
    tables, claims, descriptive = {}, [], []
    for table, horizon in TABLES.items():
        arms = _arms(table, blocks)
        tables[table] = {"horizon": horizon, "setting": f"{table}_T{horizon}", "arms": arms}
        is_, mem, other = is1_method("league2", table), is1_method("norelabel2", table), OTHER[table]
        is_vs_random = _row(f"IS1 {table} {is_} copies vs random_replay LQ50", table, is_, "random_replay", "lq50",
                            "two_sample", arms, copies=["heldout", "heldtwin"], role="IS", predicted=PREDICTED["IS"][table])
        mem_vs_random = _row(f"IS1 {table} {mem} vs random fresh@25+50", table, mem, "random", "fresh@25+50", "paired",
                             arms, role="MEM", predicted=PREDICTED["MEM"][table])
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
                    "scripts/is1_gates.py read this file. It changes only through docs/is1_cap.json before the first "
                    "IS1 record exists.",
            "seeds": SEEDS, "policy_seed_rule": "policy seed 100 + s for search seed s (E4b's rule)",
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
            "su_total_with_smokes": sum(v["total"] for v in su.values()) + len(ACCOUNTS) * SU["smoke"],
            "su_plan": su_plan(blocks), "su_plan_R1": su_plan([b["block"] for b in BLOCKS]),
            "su_plan_R2_at_578": {"remaining": 578.0, **su_plan(launched(578.0, "R2"))},
            "ceiling": CEILING, "cap": cap, "launched_blocks": blocks, "accounts": ACCOUNTS, "shards": SHARDS,
            "picks_login": PICKS_LOGIN, "approval": APPROVAL, "anti_arm": ANTI_ARM, "deadline": DEADLINE}


def load(path: Path = PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def deadline(registration: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(registration["deadline"])


def write(path: Path = PATH) -> None:
    Path(path).write_text(json.dumps(build(), indent=1) + "\n")


if __name__ == "__main__":
    write()
