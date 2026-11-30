"""E4b's registered arms, seeds, tests and families (docs/prereg_E4b.md, addenda 1 and 2).

The committed file docs/e4b_registration.json is the registration that scripts/e4b_analysis.py and gate G4
read; ``build()`` writes the same content, and a test checks that the two agree. After the smoke the only edit
allowed is a cut, written in docs/e4b_cuts.json (arm, seeds removed, date, SU numbers) and applied by
``build()``: a cut arm's registered seeds shrink, the families stay 8 and 6, and a test without runs is emitted as
not run at p 1 (critic B8). Nothing changes after the first deployment record exists under results/e4b/search/.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "docs" / "e4b_registration.json"
TARGETS = {"ILI": 24, "ETTh1": 336}
SOURCE = {"ILI": "ETTh1", "ETTh1": "ILI"}
TWENTY = list(range(20))
TEN = list(range(10))
PRIMARY, ATTRIBUTION = "E4b primary", "E4b attribution"
CUTS = ROOT / "docs" / "e4b_cuts.json"
CUTTABLE = ("none2", "norelabel2", "league_e4")  # the cut order of addendum 1 (N7); league2 and prompted never


def load_cuts(path: Path = CUTS) -> list[dict[str, Any]]:
    """The registered cuts; refuses a cut of an arm outside the cut order or of seeds it does not have."""
    cuts = json.loads(Path(path).read_text())["cuts"] if Path(path).exists() else []
    for cut in cuts:
        if cut["arm"] not in CUTTABLE:
            raise ValueError(f"{cut['arm']} cannot be cut (only {CUTTABLE}; league2 and qwen_prompted_v2 stay at 20 seeds)")
        allowed = TEN if cut["arm"] in ("none2", "norelabel2") else list(range(10, 20))
        if not set(cut["seeds_removed"]) <= set(allowed) or not cut.get("date") or "su" not in cut:
            raise ValueError(f"cut of {cut['arm']}: seeds {cut['seeds_removed']} outside {allowed}, or no date or SU numbers")
    return cuts


def _arms(target: str, cuts: list[dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Method on the target -> where its runs live (relative to the repository) and its registered search seeds."""
    src, setting = SOURCE[target], f"{target}_T{TARGETS[target]}"
    e4b, e3, e4 = f"results/e4b/search/{setting}", f"results/search/E3/{setting}", f"results/search/E4/{setting}"
    removed = {c["arm"]: set(c["seeds_removed"]) for c in cuts or []}
    arms = {
        f"grpo_league2_from_{src}": {"dir": e4b, "seeds": TWENTY, "e4b": True},
        f"grpo_league_e4_from_{src}": {"dir": e4b, "seeds": TWENTY, "e4b": True},
        "qwen_prompted_v2": {"dir": e4b, "seeds": TWENTY, "e4b": True},
        f"grpo_none2_from_{src}": {"dir": e4b, "seeds": TEN, "e4b": True},
        f"grpo_norelabel2_from_{src}": {"dir": e4b, "seeds": TEN, "e4b": True},
        "re": {"dir": e3, "seeds": TWENTY, "e4b": False},
        "tpe": {"dir": e3, "seeds": TWENTY, "e4b": False},
        "random": {"dir": e3, "seeds": TWENTY, "e4b": False},
        "asha": {"dir": e3, "seeds": TWENTY, "e4b": False},
        "qwen_prompted": {"dir": e3, "seeds": TEN, "e4b": False},
        f"grpo_league_from_{src}": {"dir": e4, "seeds": TEN, "e4b": False},
    }
    for arm, seeds in removed.items():
        method = f"grpo_{arm}_from_{src}"
        arms[method]["seeds"] = [s for s in arms[method]["seeds"] if s not in seeds]
    return arms


def build(cuts_path: Path = CUTS) -> dict[str, Any]:
    cuts = load_cuts(cuts_path)
    targets, claims, descriptive = {}, [], []
    for target in TARGETS:
        src = SOURCE[target]
        arms = _arms(target, cuts)
        targets[target] = {"horizon": TARGETS[target], "source": src, "arms": arms}
        test = f"grpo_league2_from_{src}"

        def add(family: str | None, method: str, baseline: str) -> None:
            seeds = sorted(set(arms[method]["seeds"]) & set(arms[baseline]["seeds"]))
            entry = {"name": f"{target} T{TARGETS[target]} {method} vs {baseline} fresh@25+50", "dataset": target,
                     "method": method, "baseline": baseline, "seeds": seeds}
            if family:
                claims.append({**entry, "family": family})
            else:
                descriptive.append(entry)

        for baseline in (f"grpo_league_e4_from_{src}", "qwen_prompted_v2", "re", "tpe"):
            add(PRIMARY, test, baseline)
        add(ATTRIBUTION, "qwen_prompted_v2", "qwen_prompted")
        add(ATTRIBUTION, test, f"grpo_none2_from_{src}")
        add(ATTRIBUTION, test, f"grpo_norelabel2_from_{src}")
        for method, baseline in ((test, "random"), (test, "asha"), (test, "qwen_prompted"),
                                 (f"grpo_league_e4_from_{src}", f"grpo_league_from_{src}"),
                                 (f"grpo_league_e4_from_{src}", "qwen_prompted_v2"),
                                 (f"grpo_norelabel2_from_{src}", "qwen_prompted_v2"),
                                 (f"grpo_norelabel2_from_{src}", f"grpo_league_e4_from_{src}"),
                                 ("random", f"grpo_league_e4_from_{src}"), ("random", "qwen_prompted_v2"),
                                 ("random", "re"), ("random", "tpe")):
            add(None, method, baseline)
    return {"note": "E4b registration (docs/prereg_E4b.md, addendum 1). scripts/e4b_analysis.py and gate G4 read this "
                    "file. It changes only by a dated addendum, never after the first E4b deployment record exists.",
            "cuts": cuts, "targets": targets, "families": {PRIMARY: 8, ATTRIBUTION: 6}, "claims": claims,
            "descriptive": descriptive,
            "deadline_deployments": "2026-12-02T08:00:00-05:00", "deadline_picks": "2026-12-02T14:00:00-05:00"}


def load(path: Path = PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def deadline(registration: dict[str, Any], key: str) -> datetime:
    return datetime.fromisoformat(registration[key])
