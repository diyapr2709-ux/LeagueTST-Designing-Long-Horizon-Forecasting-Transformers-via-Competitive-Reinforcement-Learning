"""E8 (RQ3): which design choices matter, from one table.

The 2,368 feasible configs are exactly 74 architectures (patch length,
stride, layers, width, feed-forward ratio) crossed with 32 training
settings (heads, dropout, instance normalisation), so a balanced two-way
ANOVA splits the variance of the table into architecture, training
setting and their interaction. With several seeds per config, seed noise
is separated from the interaction. Each field's share is also reported as
the variance of its marginal means (main effect) over the total.

A37: --instance-norm true|false keeps only the rows with that
instance_norm value before the unchanged computation (each half is 74
architectures by 16 settings of heads and dropout) and writes
results/anova/<setting>_in_<on|off>.json; raw scale only. The half must keep
the same number of seeds per config as the whole table, so it reads the rows
E8 used; otherwise the script refuses. Inside a half instance_norm has one
level, so its main-effect share is zero up to rounding by construction.
Without the option the output is byte for byte what it was before A37.

Example:
    python scripts/anova.py --dataset ILI --horizon 24
    python scripts/anova.py --dataset ETTh1 --horizon 336 --instance-norm false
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

from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search.replay import MUTABLE_FIELDS, Space  # noqa: E402

ARCH = ("patch_len", "stride", "n_layers", "d_model", "ff_ratio")
SETTING = ("n_heads", "dropout", "instance_norm")


def table_rows(rows, table: str, dataset: str, horizon: int) -> list[dict]:
    """The ledger rows of one table at one setting with a finite best validation MSE, in ledger order."""
    return [r for r in rows if r["item"] == table and r["dataset"] == dataset and int(r["horizon"]) == horizon
            and np.isfinite(r["best_val_mse"])]


def seeds_per_config(rows: list[dict]) -> int:
    """The number of rows of the config with the fewest rows: the seeds anova.py keeps for every config."""
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["config_id"]] += 1
    return min(counts.values())


def compute(rows: list[dict], dataset: str, horizon: int, log: bool = False,
            instance_norm: bool | None = None) -> dict:
    """The shares and main effects of one table (``rows`` from table_rows), optionally one instance_norm half."""
    if instance_norm is not None:
        whole_seeds = seeds_per_config(rows)
        rows = [r for r in rows if bool(r["model_config"]["instance_norm"]) is instance_norm]
        if not rows:
            raise SystemExit(f"no rows with instance_norm {instance_norm}")
        if seeds_per_config(rows) != whole_seeds:
            raise SystemExit(f"the instance_norm {instance_norm} half would keep {seeds_per_config(rows)} seeds per config "
                             f"against {whole_seeds} for the whole table, so it would not read the rows E8 used")
    per_config: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        per_config[row["config_id"]].append(np.log(row["best_val_mse"]) if log else row["best_val_mse"])
    space = Space(per_config)
    seeds = min(len(v) for v in per_config.values())
    # Use the same number of seeds for every config so the design stays balanced.
    values = {c: np.array(v[:seeds]) for c, v in per_config.items()}
    archs = sorted({space.architecture(c) for c in values})
    settings = sorted({tuple(space.choices[c][f] for f in SETTING) for c in values}, key=str)
    cube = np.full((len(archs), len(settings), seeds), np.nan)
    a_index = {a: i for i, a in enumerate(archs)}
    s_index = {s: i for i, s in enumerate(settings)}
    for cid, vals in values.items():
        cube[a_index[space.architecture(cid)], s_index[tuple(space.choices[cid][f] for f in SETTING)]] = vals
    if np.isnan(cube).any():
        raise SystemExit("the table is not a full architecture x setting product")

    grand = cube.mean()
    cell = cube.mean(axis=2)
    a_mean = cell.mean(axis=1)
    s_mean = cell.mean(axis=0)
    n_a, n_s, n_r = cube.shape
    ss_a = n_s * n_r * ((a_mean - grand) ** 2).sum()
    ss_s = n_a * n_r * ((s_mean - grand) ** 2).sum()
    ss_cells = n_r * ((cell - grand) ** 2).sum()
    ss_int = ss_cells - ss_a - ss_s
    ss_noise = ((cube - cell[:, :, None]) ** 2).sum()
    ss_total = ((cube - grand) ** 2).sum()
    result = {"dataset": dataset, "horizon": horizon, "log_scale": log, "configs": len(values),
              "architectures": n_a, "settings": n_s, "seeds_used": n_r,
              "share": {"architecture": ss_a / ss_total, "training_setting": ss_s / ss_total,
                        "interaction": ss_int / ss_total if n_r > 1 else None,
                        "interaction_plus_noise": (ss_int + ss_noise) / ss_total if n_r == 1 else None,
                        "seed_noise": ss_noise / ss_total if n_r > 1 else None},
              "main_effects": {}}
    if instance_norm is not None:
        result["instance_norm_half"] = instance_norm
    for field in MUTABLE_FIELDS:
        groups: dict = defaultdict(list)
        for cid, vals in values.items():
            groups[space.choices[cid][field]].append(vals.mean())
        means = {str(k): float(np.mean(v)) for k, v in groups.items()}
        weights = {str(k): len(v) for k, v in groups.items()}
        between = sum(weights[k] * n_r * (means[k] - grand) ** 2 for k in means)
        result["main_effects"][field] = {"share": float(between / ss_total), "means": means, "counts": weights}
    best_arch = archs[int(np.argmin(a_mean))]
    best_setting = settings[int(np.argmin(s_mean))]
    result["best_architecture"] = dict(zip(ARCH, best_arch))
    result["best_setting"] = dict(zip(SETTING, best_setting))
    return result


def output_name(dataset: str, horizon: int, log: bool = False, instance_norm: bool | None = None) -> str:
    """File name under results/anova/: <setting>[_log].json, or <setting>_in_<on|off>.json for an A37 half."""
    half = "" if instance_norm is None else ("_in_on" if instance_norm else "_in_off")
    return f"{dataset}_T{horizon}{'_log' if log else ''}{half}.json"


def half_stamp(table: str) -> dict:
    """An A37 half records its ledger item and the checked commit (CLAUDE.md rule 7); whole-table output is unchanged."""
    from leaguetst.utils.githash import checked_git_hash

    return {"table": table, "git_hash": checked_git_hash(ROOT, ("leaguetst", "scripts"))}


def render(result: dict) -> str:
    """The exact text written to the output file."""
    return json.dumps(result, indent=2, sort_keys=True, default=str) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", default="E1")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--log", action="store_true", help="analyse log validation MSE")
    parser.add_argument("--instance-norm", choices=("true", "false"), default=None,
                        help="A37: analyse only the rows with this instance_norm value")
    args = parser.parse_args()
    half = None if args.instance_norm is None else args.instance_norm == "true"
    if half is not None and args.log:
        parser.error("A37 registers the raw scale only; --instance-norm does not take --log")

    rows = table_rows(read_rows(ROOT / "results" / "ledger.jsonl"), args.table, args.dataset, args.horizon)
    result = compute(rows, args.dataset, args.horizon, args.log, half)
    if half is not None:
        result.update(half_stamp(args.table))
    out = ROOT / "results" / "anova" / output_name(args.dataset, args.horizon, args.log, half)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(result))
    print(json.dumps({k: v for k, v in result.items() if k != "main_effects"}, indent=2, default=str))
    for field, effect in sorted(result["main_effects"].items(), key=lambda kv: -kv[1]["share"]):
        print(f"{field:14s} share {effect['share']:.3f}  means {effect['means']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
