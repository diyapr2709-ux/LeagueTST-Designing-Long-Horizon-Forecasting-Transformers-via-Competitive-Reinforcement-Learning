"""RevIN-on random search on ILI: the reference for R0 (AB3 addendum 6, 2026-11-28; exploratory). CPU, $0.

R0 (AB3 addendum 5) deploys AB3's 30-step adapters on ILI with a decoding trie built from the RevIN-on configs
only. That half of the ILI table holds ILI's best config, and the best RevIN-off config has regret 1.03 SD
(addendum 4), so the restriction itself uses knowledge of the target table: R0 is an oracle diagnostic whose
RevIN-off share is 0 by construction, and its unconstrained references (ABL_P_ref_mps, AB3's steps30) cannot
separate what the restriction buys from what the policies do inside it. This file runs the reference that can:
E3's random search under the same restriction.

Everything but the search space is E3's random search: leaguetst.search.replay.random_search through
run_method (common.replay), search seeds 0 to 29 (E3's seeds, which contain R0's deployment seeds p, p + 10,
p + 20), E3's budget of 100 full runs (common.MAX_EPOCHS), E3's observation-noise rule, and the Oracle on the full
ILI table, so a config's drawn seed is the one every other method run with that search seed sees. The search
samples only configs with instance_norm on (the same rule as llm_mps_repaired.revin_on_ids). Scoring is E3's:
held-out AUC over budgets 1 to 100 in pooled seed-SD units (common.by_seed), with regret against the full table's
best config. Descriptive only: no test.

Writes results/ablations/revin-on-random/ILI_T24.jsonl (one record per seed) and
results/ablations/revin-on-random.json. Refuses a dirty tree, and refuses to run until docs/prereg_ablations.md
carries this file's sha256 (addendum 6 registers it), so it cannot run before its registration is committed.

    .venv/bin/python scripts/ablations/revin_on_reference.py
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MAX_EPOCHS, OUT, ROOT, by_seed, code_hash, load_table, mean_ci, observation_noise, provenance, \
    replay, setting, sha256, write_json, write_runs  # noqa: E402
from llm_tests import revin_off_share, revin_regret  # noqa: E402

from leaguetst.search.replay import Space, Table, random_search  # noqa: E402

METHOD = "random_revin_on"
DATASET = "ILI"
SEEDS = 30                                   # E3's seeds: range(30)
RESULT = OUT / "revin-on-random.json"
RUNS = OUT / "revin-on-random" / f"{setting(DATASET)}.jsonl"
PREREG = ROOT / "docs" / "prereg_ablations.md"
LABEL = "exploratory reference for R0 (AB3 addendum 6); descriptive, no test"


def revin_on_ids(space: Space) -> list[str]:
    """Config ids of ``space`` with instance_norm on (the RevIN-on half of the table)."""
    return [c for c in space.ids if space.choices[c]["instance_norm"]]


def revin_on_space(space: Space) -> Space:
    return Space(revin_on_ids(space))


def build(dataset: str = DATASET) -> dict[str, Any]:
    """common.replay's state: the full table for the Oracle and the scoring, the RevIN-on space for the search."""
    table, space = load_table(dataset)
    return {"table": table, "space": revin_on_space(space), "noise": observation_noise(table),
            "factories": {METHOD: lambda: random_search}}


def analyze(runs: list[dict[str, Any]], table: Table, space: Space) -> dict[str, Any]:
    """Held-out AUC per seed (E3's scoring on the full table), the RevIN-off share (0 by construction) and lookups."""
    values = by_seed(runs, METHOD, table)
    return {"label": LABEL, "method": METHOD, "dataset": setting(DATASET), "seeds": len(values),
            "seed_list": sorted(values), "budget_epochs": MAX_EPOCHS, "space_configs": len(space.ids),
            "revin_on_configs": len(revin_on_ids(space)), "best_regret_by_revin": revin_regret(table),
            "auc": mean_ci(values.values()), "auc_by_seed": {str(s): v for s, v in sorted(values.items())},
            "share_off": revin_off_share(runs), "lookups": mean_ci([r["lookups"] for r in runs]),
            "spent": mean_ci([r["spent"] for r in runs])}


def registered(path: Path | None = None) -> bool:
    """True when the prereg file carries this script's sha256 (AB3 addendum 6)."""
    path = PREREG if path is None else Path(path)
    return path.exists() and sha256(Path(__file__)) in path.read_text()


def main(seeds: int = SEEDS, workers: int = 8) -> int:
    if code_hash().endswith("-dirty"):
        raise SystemExit("scripts/ or leaguetst/ has uncommitted changes; commit before writing results")
    if not registered(PREREG):
        raise SystemExit(f"{Path(__file__).name} (sha256 {sha256(Path(__file__))[:12]}) is not registered in "
                         f"{PREREG.name}: commit AB3 addendum 6 with this digest before running it")
    table, space = load_table(DATASET)
    runs = replay(functools.partial(build, DATASET), [METHOD], seeds, workers)
    write_runs(RUNS, runs)
    result = analyze(runs, table, space)
    result["provenance"] = provenance(__file__, ["results/ledger.jsonl"])
    write_json(RESULT, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
