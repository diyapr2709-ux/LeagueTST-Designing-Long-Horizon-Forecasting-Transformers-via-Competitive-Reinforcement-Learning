"""E6 provenance check: ledger rows against the records, checkpoints and per-window files on disk.

Independent code; imports nothing from scripts/. Reads results/ledger.jsonl, results/runs/E6/, results/e6/,
configs/*.yaml and .git object files (no git command). Never opens data/ or any test material.
Output: provenance.json and provenance.txt beside this file.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gitobj import lookup  # noqa: E402

REPO = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
RUNS = REPO / "results" / "runs" / "E6"
HORIZONS = {"ETTh1": (96, 192, 336, 720), "ILI": (24, 36, 48, 60)}
INPUT_LEN = {"ETTh1": 336, "ILI": 104}
SEEDS = list(range(2021, 2031))
KEY_FIELDS = ("item", "dataset", "horizon", "seed", "config_id")

problems: list[str] = []
notes: list[str] = []
out_lines: list[str] = []


def say(s: str) -> None:
    out_lines.append(s)
    print(s)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_id(mc: dict) -> str:
    d = round(mc["dropout"] * 10)
    return (f"p{mc['patch_len']}s{mc['stride']}l{mc['n_layers']}h{mc['n_heads']}d{mc['d_model']}f{mc['ff_ratio']}"
            f"r{d}n{int(bool(mc['instance_norm']))}{'i' if mc['channel_mode'] == 'independent' else 'm'}")


# --- ledger rows -------------------------------------------------------------------------------------------
rows = []
with open(REPO / "results" / "ledger.jsonl", encoding="utf-8") as fh:
    for n, line in enumerate(fh, 1):
        if line.strip():
            r = json.loads(line)
            if r["item"] == "E6":
                rows.append((n, r))
say(f"E6 ledger rows: {len(rows)} (ledger lines {rows[0][0]} to {rows[-1][0]})")

# duplicates / completeness
keys = Counter((r["dataset"], r["horizon"], r["config_id"], r["seed"]) for _, r in rows)
dups = [k for k, v in keys.items() if v > 1]
if dups:
    problems.append(f"duplicate (dataset, horizon, arm, seed): {dups}")
arms_by_ds = defaultdict(set)
for _, r in rows:
    arms_by_ds[r["dataset"]].add(r["config_id"])
say(f"arms per dataset: { {k: sorted(v) for k, v in arms_by_ds.items()} }")
for ds, arms in arms_by_ds.items():
    for arm in sorted(arms):
        for h in HORIZONS[ds]:
            seeds = sorted(r["seed"] for _, r in rows if r["dataset"] == ds and r["config_id"] == arm and r["horizon"] == h)
            if seeds != SEEDS:
                problems.append(f"{ds} {arm} T={h}: seeds {seeds}")
    hs = {r["horizon"] for _, r in rows if r["dataset"] == ds}
    if hs != set(HORIZONS[ds]):
        problems.append(f"{ds}: horizons {sorted(hs)}")
say(f"duplicates: {len(dups)}; every (dataset, arm, horizon) has seeds 2021-2030: "
    f"{not any('seeds' in p for p in problems)}")

# --- spec files and recipe -----------------------------------------------------------------------------------
specs = {}
for f in sorted((REPO / "results" / "e6").glob("*.json")):
    specs[f.name] = json.loads(f.read_text())
spec_arm_cfg = defaultdict(dict)  # (dataset, arm) -> model_config, seeds union
spec_seeds = defaultdict(set)
for name, s in specs.items():
    for arm in s["arms"]:
        key = (s["dataset"], arm["name"])
        if key in spec_arm_cfg and spec_arm_cfg[key] != arm["model_config"]:
            problems.append(f"spec {name}: {key} model_config differs between spec files")
        spec_arm_cfg[key] = arm["model_config"]
        spec_seeds[key] |= set(arm["seeds"])
        if (s.get("epochs"), s.get("patience")) != (100, 100):
            problems.append(f"spec {name}: epochs/patience {s.get('epochs')}/{s.get('patience')}")
        if "config_id" in arm and config_id(arm["model_config"]) != arm["config_id"]:
            problems.append(f"spec {name} arm {arm['name']}: config_id {arm['config_id']} != fields {config_id(arm['model_config'])}")
for key, seeds in spec_seeds.items():
    if sorted(seeds) != SEEDS:
        problems.append(f"spec seeds for {key}: {sorted(seeds)}")
say(f"spec arms: { {f'{k[0]}/{k[1]}': config_id(v) for k, v in spec_arm_cfg.items()} }")

recipes = {}
for ds, fname in (("ETTh1", "patchtst42_etth1.yaml"), ("ILI", "patchtst42_ili.yaml")):
    y = yaml.safe_load((REPO / "configs" / fname).read_text())
    t = dict(y["training"])
    t["epochs"], t["patience"] = 100, 100
    recipes[ds] = t
    if y["model_config"] != spec_arm_cfg[(ds, "patchtst42")]:
        problems.append(f"{ds}: spec patchtst42 model_config differs from configs/{fname}")
say(f"recipes (yaml + epochs 100, patience 100): {recipes}")

# --- per-row checks ------------------------------------------------------------------------------------------
records_seen = set()
devices = Counter()
gpu_by_cell = defaultdict(Counter)
git_by_group = defaultdict(set)
started_by_git = defaultdict(list)
max_pw_gap = 0.0
max_val_vs_best = 0.0
row_report = []
for line_no, r in rows:
    ds, h, seed, arm = r["dataset"], int(r["horizon"]), int(r["seed"]), r["config_id"]
    d = RUNS / f"{ds}_T{h}_s{seed}"
    rec_path, ck_path, pw_path = d / "records" / f"{arm}.json", d / "ckpt" / f"{arm}.pt", d / "perwindow" / f"{arm}.npy"
    tag = f"line {line_no} {ds} T={h} s{seed} {arm}"
    for p in (rec_path, ck_path, pw_path):
        if not p.exists():
            problems.append(f"{tag}: missing {p.relative_to(REPO)}")
    if not rec_path.exists():
        continue
    records_seen.add(rec_path)
    rec = json.loads(rec_path.read_text())
    env = rec.get("environment", {})
    # identity and config fields
    for f in ("item", "dataset", "config_id", "model_config", "training", "best_val_mse", "best_epoch", "epochs_run",
              "diverged", "val", "checkpoint_sha256", "perwindow_sha256", "git_hash", "n_params", "input_len", "budget",
              "train_seconds", "wall_seconds"):
        if rec.get(f) != r.get(f):
            problems.append(f"{tag}: field {f} ledger {r.get(f)!r} != record {rec.get(f)!r}")
    for f in ("horizon", "seed"):
        if int(rec[f]) != int(r[f]):
            problems.append(f"{tag}: field {f} differs")
    if r["epochs_charged"] != rec["epochs_run"]:
        problems.append(f"{tag}: epochs_charged {r['epochs_charged']} != epochs_run {rec['epochs_run']}")
    for lf, ef in (("device", "device"), ("gpu", "gpu"), ("finished_at", "finished_at")):
        if r[lf] != env.get(ef, ""):
            problems.append(f"{tag}: {lf} ledger {r[lf]!r} != record {env.get(ef)!r}")
    hist = rec["history"]
    if r["val_curve"] != [x["val_mse"] for x in hist]:
        problems.append(f"{tag}: val_curve differs from record history")
    if r["train_curve"] != [x["train_loss"] for x in hist]:
        problems.append(f"{tag}: train_curve differs from record history")
    if r["epoch_seconds"] != [round(x["seconds"], 4) for x in hist]:
        problems.append(f"{tag}: epoch_seconds differ")
    # row id
    ident = {k: r[k] for k in KEY_FIELDS}
    ident["val_mse"] = r["val"]["mse"]
    ident["best_val_mse"] = r["best_val_mse"]
    ident["checkpoint_sha256"] = r["checkpoint_sha256"]
    rid = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]
    if rid != r["row_id"]:
        problems.append(f"{tag}: row_id {r['row_id']} != recomputed {rid}")
    # configuration against spec and recipe
    if r["model_config"] != spec_arm_cfg.get((ds, arm)):
        problems.append(f"{tag}: model_config differs from results/e6 spec")
    if r["training"] != recipes[ds]:
        problems.append(f"{tag}: training {r['training']} != recipe {recipes[ds]}")
    if seed not in spec_seeds[(ds, arm)]:
        problems.append(f"{tag}: seed not in spec")
    if int(r["input_len"]) != INPUT_LEN[ds]:
        problems.append(f"{tag}: input_len {r['input_len']}")
    # curve internals
    vc = r["val_curve"]
    if len(vc) != r["epochs_run"] or r["epochs_run"] != 100:
        problems.append(f"{tag}: epochs_run {r['epochs_run']}, curve length {len(vc)}")
    if r["best_val_mse"] != min(vc) or int(np.argmin(vc)) + 1 != r["best_epoch"]:
        problems.append(f"{tag}: best_val_mse/best_epoch not min/argmin of val_curve")
    max_val_vs_best = max(max_val_vs_best, abs(r["val"]["mse"] - r["best_val_mse"]))
    if r["diverged"]:
        problems.append(f"{tag}: diverged")
    # files on disk
    if ck_path.exists():
        s = sha256(ck_path)
        if s != r["checkpoint_sha256"]:
            problems.append(f"{tag}: checkpoint sha256 {s[:12]} != ledger {r['checkpoint_sha256'][:12]}")
    if pw_path.exists():
        s = sha256(pw_path)
        if s != r["perwindow_sha256"]:
            problems.append(f"{tag}: perwindow sha256 {s[:12]} != ledger {r['perwindow_sha256'][:12]}")
        pw = np.load(pw_path)
        if pw.shape != (r["val"]["n_samples"],):
            problems.append(f"{tag}: perwindow shape {pw.shape} vs n_samples {r['val']['n_samples']}")
        gap = abs(float(pw.astype(np.float64).mean()) - r["val"]["mse"])
        max_pw_gap = max(max_pw_gap, gap)
    devices[(r["device"], r["gpu"])] += 1
    gpu_by_cell[(ds, arm, h)][r["gpu"]] += 1
    git_by_group[(ds, arm, r["git_hash"])].add(seed)
    started_by_git[r["git_hash"]].append(env.get("started_at", ""))
    row_report.append({"line": line_no, "dataset": ds, "T": h, "seed": seed, "arm": arm, "gpu": r["gpu"],
                       "device": r["device"], "git": r["git_hash"][:8], "source": r["source"],
                       "started_at": env.get("started_at"), "host": env.get("host"), "torch": env.get("torch")})

expected_n = {"ETTh1": 1 + 1, "ILI": 1}  # placeholder, not used
# extra files on disk not referenced by the ledger
on_disk = set(RUNS.glob("*/records/*.json"))
extra = sorted(str(p.relative_to(REPO)) for p in on_disk - records_seen)
if extra:
    problems.append(f"records on disk without an E6 ledger row: {extra}")
other = sorted(str(p.relative_to(REPO)) for p in RUNS.rglob("*") if p.is_file()
               and p.parent.name not in ("records", "ckpt", "perwindow"))
if other:
    notes.append(f"other files under results/runs/E6: {other}")
n_files = Counter(p.parent.name for p in RUNS.rglob("*") if p.is_file())
say(f"files under results/runs/E6 by folder: {dict(n_files)}; records without a ledger row: {len(extra)}")
say(f"max |mean(perwindow) - val.mse| over rows: {max_pw_gap:.3e} (perwindow stored float32)")
say(f"max |val.mse (restored best state) - best_val_mse| over rows: {max_val_vs_best:.3e}")

# devices
say("device and GPU per (dataset, arm, T):")
for k in sorted(gpu_by_cell):
    say(f"  {k}: {dict(gpu_by_cell[k])}")
say(f"device totals: {dict(devices)}")
say("source (Modal workspace) per (dataset, arm): " + str(dict(Counter((r['dataset'], r['config_id'], r['source'].split('/')[0]) for _, r in rows))))

# git hashes
say("git hash per (dataset, arm): seeds")
for (ds, arm, g), seeds in sorted(git_by_group.items()):
    say(f"  {ds} {arm} {g[:10]}: seeds {sorted(seeds)} at all horizons")
for g, starts in sorted(started_by_git.items()):
    obj = lookup(g)
    ctime = None
    if obj.get("type") == "commit":
        for ln in obj["body"].splitlines():
            if ln.startswith("committer "):
                ctime = datetime.fromtimestamp(int(ln.split()[-2]), tz=timezone.utc).isoformat()
        subject = obj["body"].split("\n\n", 1)[1].splitlines()[0] if "\n\n" in obj["body"] else ""
    else:
        subject = ""
        problems.append(f"git hash {g} not found as a commit in .git objects")
    first = min(starts)
    say(f"  {g[:10]}: in object store {obj.get('where') is not None} ({obj.get('type')}); committed {ctime}; "
        f"first run started {first}; subject: {subject!r}")
    if ctime and first and ctime > first:
        problems.append(f"git {g[:10]} committed {ctime} after first run start {first}")
rewrite = (REPO / "docs" / "history_rewrite_2026-12-02.tsv").read_text().splitlines()
old = {ln.split("\t")[0] for ln in rewrite[1:]}
say(f"E6 git hashes listed as rewritten (old column of docs/history_rewrite_2026-12-02.tsv): "
    f"{[g[:10] for g in started_by_git if g in old]}")

json.dump({"problems": problems, "notes": notes, "rows": row_report}, open(HERE / "provenance.json", "w"), indent=1)
say("")
say(f"PROBLEMS ({len(problems)}):")
for p in problems:
    say(f"  - {p}")
for n in notes:
    say(f"note: {n}")
(HERE / "provenance.txt").write_text("\n".join(out_lines) + "\n")
