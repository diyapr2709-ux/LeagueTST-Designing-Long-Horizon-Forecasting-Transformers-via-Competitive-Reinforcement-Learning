"""Gates G1 to G6 for IS1 (docs/prereg_IS1.md). scripts/gates.py is pinned (docs/e4b.sha256) and knows neither the LQ
endpoint nor a fresh-seed value drawn from two pick items, so `scripts/gates.py --item IS1` would pass G4 and G5
vacuously (no docs/claims/IS1.json, no results/search/IS1/). This wrapper applies the gates to IS1 instead:

    G1  pytest is green (gates.g1)
    G2  PICK_IS1 rows re-score from their checkpoints (gates.g2 on item PICK_IS1)
    G3  test access and ledger integrity (gates.g3)
    G4  results/is1/claims.json holds exactly the registered family (names, seeds, family size), and every value, p,
        Holm decision and claimed direction recomputes from the run records, the ledger and the registration
    G5  every IS1 run's charges recount against the table it searched (a copy's own rows), each config charged once,
        the total within 3,000 epochs; plus gates.g5_one on results/is1/search/*/budget.json (real-table runs)
    G6  docs/verdicts/IS1.md ends with "Verdict: ACCEPT" (gates.g6)

    python scripts/is1_gates.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import gates  # noqa: E402
import is1_analysis as is1  # noqa: E402


def registered_set(claims: list[dict], reg: dict) -> list[str]:
    expected = {c["name"]: c for c in reg["claims"]}
    found = {c["name"]: c for c in claims}
    problems = []
    if len(found) != len(claims):
        problems.append("a claim name appears twice")
    if set(found) != set(expected):
        problems.append(f"claims differ from the registration: missing {sorted(set(expected) - set(found))[:2]}, "
                        f"extra {sorted(set(found) - set(expected))[:2]}")
    for name in set(found) & set(expected):
        if found[name].get("family") != expected[name]["family"] or found[name]["registered_seeds"] != expected[name]["seeds"]:
            problems.append(f"{name}: family or registered seeds differ from the registration")
    for family, size in reg["families"].items():
        if sum(c.get("family") == family for c in claims) != size:
            problems.append(f"{family}: {sum(c.get('family') == family for c in claims)} claims, registered {size}")
    return problems


def g4() -> tuple[bool, str]:
    path = is1.OUT / "claims.json"
    if not path.exists():
        return False, "results/is1/claims.json is missing"
    claims = json.loads(path.read_text())["claims"]
    reg = is1.registration()
    problems = registered_set(claims, reg)
    data = is1.Data(reg)
    fresh = {d: data.fresh(d) for d in is1.HORIZON}
    failed = {d: is1.failed_seeds(reg, d) for d in is1.HORIZON}
    recomputed = [is1.test_row(data, c, failed[c["table"]], fresh[c["table"]]) for c in reg["claims"]]
    is1.assign(recomputed)
    by_name = {c["name"]: c for c in claims}
    for new in recomputed:
        old = by_name.get(new["name"])
        if old is None:
            continue
        if bool(new.get("not_run")) != bool(old.get("not_run")):
            problems.append(f"{new['name']}: run status differs from the recomputation")
            continue
        if new.get("not_run"):
            if old.get("in_predicted_direction") or old.get("a_values"):
                problems.append(f"{new['name']}: a not-run test carries values or a reading")
            continue
        if len(new["a_values"]) != len(old["a_values"]) or not (np.allclose(new["a_values"], old["a_values"])
                                                                and np.allclose(new["b_values"], old["b_values"])):
            problems.append(f"{new['name']}: values differ from the recomputation")
            continue
        if not np.isclose(new["p"], old["p"]) or new["rejected_after_holm"] != old["rejected_after_holm"] or \
                new["in_predicted_direction"] != old["in_predicted_direction"]:
            problems.append(f"{new['name']}: p, Holm or direction differs from the recomputation")
    ran = sum(not c.get("not_run") for c in recomputed)
    return (not problems), ("; ".join(problems[:5]) if problems else f"{ran} of {len(recomputed)} registered tests "
                            "recomputed from records; Holm over the registered family")


def g5() -> tuple[bool, str]:
    reg = is1.registration()
    data = is1.Data(reg)
    problems, count = [], 0
    for d in is1.HORIZON:
        for method, arm in reg["tables"][d]["arms"].items():
            if arm["kind"] != "is1":
                continue
            for s, run in data.runs(d, method).items():
                count += 1
                table = data.copy(d, s, arm["copy"])["table"]
                totals: dict[tuple, int] = defaultdict(int)
                for cid, seed, epochs, kind, read_epoch in run["charges"]:
                    key = (cid, int(seed))
                    totals[key] += int(epochs)
                    obs = table.obs.get(cid, {}).get(int(seed))
                    if obs is None:
                        problems.append(f"{method}:{s}: {key} is not in the searched table")
                        continue
                    expected = obs.epochs_run if kind == "full" else min(int(read_epoch), obs.epochs_run)
                    if totals[key] != expected:
                        problems.append(f"{method}:{s}: {key} charged {totals[key]}, expected {expected}")
                if len({c for c, _ in totals}) != len(totals) or sum(totals.values()) != run["spent"] or run["spent"] > 3000:
                    problems.append(f"{method}:{s}: recount {sum(totals.values())}, logged {run['spent']}")
    budgets = [gates.g5_one(p) for p in sorted((is1.OUT / "search").glob("*/budget.json"))]
    problems += [detail for ok, detail in budgets if not ok]
    if not count:
        return False, "no IS1 run to recount"
    return (not problems), ("; ".join(problems[:5]) if problems else f"{count} IS1 runs recounted on the tables they "
                            f"searched; {len(budgets)} real-table budget logs pass gates.g5_one")


def run_gates(skip_pytest: bool = False) -> bool:
    results = {"G1": (True, "skipped") if skip_pytest else gates.g1(), "G2": gates.g2("PICK_IS1"), "G3": gates.g3(),
               "G4": g4(), "G5": g5(), "G6": gates.g6("IS1")}
    for gate, (ok, detail) in results.items():
        print(f"IS1 {gate} {'PASS' if ok else 'FAIL'}  {detail}", flush=True)
    return all(ok for ok, _ in results.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-pytest", action="store_true", help="G1 reported as skipped (when pytest just ran)")
    args = parser.parse_args()
    ok = run_gates(args.skip_pytest)
    print("ALL IS1 GATES PASS" if ok else "IS1 GATES FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
