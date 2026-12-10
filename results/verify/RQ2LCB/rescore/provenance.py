# Item 1 of the RQ2-LCB re-score: provenance of results/rq2lcb/per_task.json and summary.json.
# Usage: python provenance.py OUT_JSON
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indep_core as ic  # noqa: E402

ROOT = ic.ROOT
RUN = "c51db232d0e43c946ca30698fa97df63c34caf9a"


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout


def main(out_path):
    cfg = json.loads((ROOT / "configs" / "rq2lcb.json").read_text())
    pt = json.loads((ROOT / "results" / "rq2lcb" / "per_task.json").read_text())
    sm = json.loads((ROOT / "results" / "rq2lcb" / "summary.json").read_text())
    al = json.loads((ROOT / "results" / "rq2lcb" / "alignment.json").read_text())
    checks = {}

    def ok(name, cond, detail=None):
        checks[name] = {"ok": bool(cond), "detail": detail}

    for nm, o in (("per_task", pt), ("summary", sm)):
        ok(f"{nm}.git_hash", o["git_hash"] == RUN and not o["git_hash"].endswith("-dirty"), o["git_hash"])
    ok("run_commit_is_ancestor_of_HEAD",
       subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", RUN, "HEAD"]).returncode == 0)
    code = ["leaguetst/lcbench", "scripts/rq2lcb.py", "configs/rq2lcb.json", "configs/rq2lcb_exposure.json",
            "results/rq2lcb/alignment.json", "leaguetst/search/replay.py", "scripts/e5_referee.py", "scripts/fidelity.py"]
    changed = git("diff", "--name-only", RUN, "HEAD", "--", *code).split()
    ok("code_and_inputs_unchanged_since_run_commit", not changed, changed)
    # inputs: configs, exposure file, alignment.json (bytes at the run commit and now)
    for rel, key in (("configs/rq2lcb.json", "config"), ("results/rq2lcb/alignment.json", "alignment")):
        now = ic.sha256_file(ROOT / rel)
        at_run = subprocess.run(["git", "-C", str(ROOT), "show", f"{RUN}:{rel}"], capture_output=True).stdout
        import hashlib
        at_run = hashlib.sha256(at_run).hexdigest()
        for nm, o in (("per_task", pt), ("summary", sm)):
            ok(f"{nm}.{key}.sha256", o[key]["sha256"] == now == at_run, [o[key]["sha256"], now, at_run])
    exp_now = ic.sha256_file(ROOT / "configs" / "rq2lcb_exposure.json")
    exp_json = json.loads((ROOT / "configs" / "rq2lcb_exposure.json").read_text())
    for nm, o in (("per_task", pt), ("summary", sm)):
        ok(f"{nm}.exposure.sha256", o["prior_exposure_record"]["sha256"] == exp_now, o["prior_exposure_record"])
        ok(f"{nm}.exposure.value", o["prior_exposure"] == exp_json["prior_exposure"] == "seen", o["prior_exposure"])
        ok(f"{nm}.branch", o["alignment"]["branch"] == al["branch"] == "lw_epoch50", o["alignment"]["branch"])
    ok("alignment.aligned_false_and_branch_rule",
       al["aligned"] is False and al["min_equal_share"] < cfg["alignment"]["aligned_if_share_at_least"]
       and min(t["equal_share"] for t in al["tasks"].values()) == al["min_equal_share"],
       {"aligned": al["aligned"], "min_equal_share": al["min_equal_share"]})
    ok("alignment.epoch_indices", all(t["epoch_1_index"] == 1 and t["epoch_50_index"] == 50 for t in al["tasks"].values()))
    # raw inputs against the external MANIFEST and the config (hashing bytes only; nothing parsed)
    ext = Path(cfg["inputs"]["external_root"])
    for which in ("lw", "three_seed"):
        h = ic.sha256_file(ext / cfg["inputs"][which]["path"])
        rec = [pt["inputs"][which]["sha256"], sm["inputs"][which]["sha256"], cfg["inputs"][which]["sha256"],
               al["inputs"][which]["sha256"]]
        ok(f"raw.{which}.sha256", all(x == h for x in rec), h)
    man = json.loads((ext / "MANIFEST.json").read_text())
    man_text = json.dumps(man)
    for which in ("lw", "three_seed"):
        ok(f"raw.{which}.in_external_MANIFEST", cfg["inputs"][which]["sha256"] in man_text)
    # derived arrays
    dman_path = Path(cfg["inputs"]["derived_manifest"])
    dman = json.loads(dman_path.read_text())
    ok("derived.manifest.sha256", ic.sha256_file(dman_path) == pt["derived"]["manifest_sha256"],
       pt["derived"]["manifest_sha256"])
    ok("derived.manifest.git_hash", dman["git_hash"] == RUN, dman["git_hash"])
    ok("derived.manifest.branch_and_alignment",
       dman["alignment"]["branch"] == "lw_epoch50" and dman["alignment"]["sha256"] == ic.sha256_file(
           ROOT / "results" / "rq2lcb" / "alignment.json")
       and dman["config"]["sha256"] == ic.sha256_file(ROOT / "configs" / "rq2lcb.json"))
    ok("derived.manifest.no_test_array_or_key", not any("test" in a.lower() for a in dman["arrays"])
       and "test" not in json.dumps(dman["keys"]).lower(), dman["arrays"])
    bad_files, test_names, shapes = [], [], set()
    by_task = {e["task"]: (f, e) for f, e in dman["files"].items()}
    ok("derived.task_list", list(by_task) == cfg["tasks"]["names"] == pt["task_order"] == sm["task_order"])
    for task in cfg["tasks"]["names"]:
        f, e = by_task[task]
        h = ic.sha256_file(dman_path.parent / f)
        if not (h == e["sha256"] == pt["derived"]["files"][task] == sm["derived"]["files"][task]):
            bad_files.append(task)
        with zipfile.ZipFile(dman_path.parent / f) as z:
            members = z.namelist()
        test_names += [m for m in members if "test" in m.lower()]
        zz = np.load(dman_path.parent / f, allow_pickle=False)
        if sorted(zz.files) != sorted(dman["arrays"]):
            bad_files.append(task + ":arrays")
        shapes.add((zz["val_ce"].shape[1], zz["train_ce"].shape[1], zz["hp"].shape[1]))
        for k in zz.files:
            if zz[k].dtype.kind not in "fib":  # no object, string or structured arrays that could hide fields
                bad_files.append(f"{task}:{k}:{zz[k].dtype}")
    ok("derived.files.sha256_and_arrays", not bad_files, bad_files)
    ok("derived.files.no_test_member", not test_names, test_names)
    ok("derived.files.shapes", shapes == {(50, 50, 7)}, sorted(shapes))
    # versions recorded equal the environment here
    import numpy, optuna, scipy, sklearn
    env = {"numpy": numpy.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
           "optuna": optuna.__version__}
    ok("versions_match_env", all(pt["versions"][k] == v == sm["versions"][k] for k, v in env.items()), env)
    ok("no_refusals_no_missing", sm["refusals"] == {} and sm["missing_method_values"] == {}
       and sm["n_scored"] == 35)
    # no config id list in the committed outputs (licence clause; set_ids written as digests)
    ok("per_task.no_id_lists", '"set_ids"' not in json.dumps(pt) and '"looked_ids"' not in json.dumps(pt))
    res = {"all_ok": all(c["ok"] for c in checks.values()), "checks": checks}
    Path(out_path).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v["ok"] for k, v in checks.items()}, indent=1))
    print("ALL OK" if res["all_ok"] else "SOME CHECK FAILED")


if __name__ == "__main__":
    main(sys.argv[1])
