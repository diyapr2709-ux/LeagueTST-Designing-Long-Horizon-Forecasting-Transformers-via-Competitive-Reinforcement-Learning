"""c_pick(ETTh1) and c_pick(ILI) for A42.14 (critic Addendum 5: the registered value is pooled.c_pick_all_billed): SU per pick training (one config at one fresh seed) on MIG 1g.5gb.

Reads only job records: zrun's zaratan_sacct.json and zaratan_job.json for the two PICK_E4B jobs, the .sacct and
.times files of the IS1 pick jobs, and the pick-id part files (to count configs per task). No ledger value is read.
SU per task = billing (SU per hour, from AllocTRES) x ElapsedRaw seconds / 3600, the rule zrun's fetch uses (its
su_used for the two PICK_E4B jobs is reproduced as a check). Picks per task = configs in the task's part file
(task t trains part t // 2 at seed 4001 + t % 2, from the job command).
"""

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leaguetst.utils.githash import checked_git_hash  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "attempt4" / "c_pick.json"
Z = ROOT / "results" / "zaratan"
IS1 = ROOT / "results" / "is1" / "jobs"
used_files = []


def sha(p):
    used_files.append(p)
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def part_count(path):
    sha(path)
    return sum(1 for line in Path(path).read_text().splitlines() if line.strip())


def billing(tres):
    return float(re.search(r"billing=([0-9.]+)", tres).group(1))


rows = []  # (source, target, job, task, state, elapsed_s, billing, picks)

# PICK_E4B: zrun jobs
for name, target, prefix in (("rl-20261201-161944-pick-ETTh1", "ETTh1", "ETTh1_T336"),
                             ("rl-20261201-162618-pick-ILI", "ILI", "ILI_T24")):
    job = json.loads((Z / name / "zaratan_job.json").read_text())[0]
    sha(Z / name / "zaratan_job.json")
    sacct = json.loads((Z / name / "zaratan_sacct.json").read_text())
    sha(Z / name / "zaratan_sacct.json")
    verify = json.loads((Z / name / "zaratan_verify.json").read_text())
    sha(Z / name / "zaratan_verify.json")
    assert "--item PICK_E4B" in job["command"] and job["gres"] == "gpu:a100_1g.5gb:1"
    total = 0.0
    for r in sacct[job["slurm_id"]]:
        t = int(r["JobID"].split("_")[1])
        picks = part_count(ROOT / "results" / "e4b" / "picks" / "parts" / f"{prefix}_b1_part{t // 2}.txt")
        b = billing(r["AllocTRES"])
        rows.append(("PICK_E4B", target, job["slurm_id"], t, r["State"], int(r["ElapsedRaw"]), b, picks))
        total += b * int(r["ElapsedRaw"]) / 3600
    print(f"check {name}: recomputed SU {total:.6f}, zrun su_used {verify['su_used']:.6f}")
    assert abs(total - verify["su_used"]) < 1e-9

# IS1: pick jobs (06_picks-ETTh1, 07_picks-ILI) on a100_1g.5gb; every job's main step line from .times and .sacct
for f in sorted(IS1.glob("login-a_*.sbatch")):
    text = f.read_text()
    m = re.search(r"--item PICK_IS1 --dataset (\w+) --horizon (\d+)", text)
    if not m:
        continue
    sha(f)
    assert "gpu:a100_1g.5gb:1" in text
    target = m.group(1)
    prefix = f"{target}_T{m.group(2)}"
    jid = f.stem.split("_")[1]
    sacct = (IS1 / f"login-a_{jid}.sacct").read_text().splitlines()
    sha(IS1 / f"login-a_{jid}.sacct")
    times = (IS1 / f"login-a_{jid}.times").read_text().splitlines()
    sha(IS1 / f"login-a_{jid}.times")
    states, tres = {}, {}
    for line in sacct[1:]:
        jobid, _, _, _, alloc, state = line.split("|")
        if "." not in jobid:
            states[jobid], tres[jobid] = state, alloc
    for line in times[1:]:
        jobid, _, _, _, elapsed, _, _ = line.split("|")
        if "." in jobid:
            continue
        t = int(jobid.split("_")[1])
        picks = part_count(ROOT / "results" / "is1" / "picks" / "parts" / f"{prefix}_b1_part{t // 2}.txt")
        rows.append(("PICK_IS1", target, jid, t, states[jobid], int(elapsed), billing(tres[jobid]), picks))

out = {}
print("\nper job: source target job tasks state elapsed_s SU picks_trained")
seen = {}
for r in rows:
    key = (r[0], r[1], r[2], r[4])
    s = seen.setdefault(key, [0, 0, 0.0, 0])
    s[0] += 1
    s[1] += r[5]
    s[2] += r[6] * r[5] / 3600
    s[3] += r[7] if r[4] == "COMPLETED" else 0
for k, s in seen.items():
    print(*k, s[0], s[1], f"{s[2]:.6f}", s[3])

for target in ("ETTh1", "ILI"):
    res = {}
    for label, sources in (("PICK_E4B", ("PICK_E4B",)), ("PICK_IS1", ("PICK_IS1",)), ("pooled", ("PICK_E4B", "PICK_IS1"))):
        sel = [r for r in rows if r[1] == target and r[0] in sources]
        done = [r for r in sel if r[4] == "COMPLETED"]
        su_done = sum(r[6] * r[5] / 3600 for r in done)
        su_all = sum(r[6] * r[5] / 3600 for r in sel)
        picks = sum(r[7] for r in done)
        secs = sum(r[5] for r in done)
        res[label] = {"tasks_completed": len(done), "tasks_failed": len(sel) - len(done),
                      "elapsed_s_completed": secs, "su_completed": su_done, "su_all_billed": su_all,
                      "picks_trained": picks, "c_pick_completed": su_done / picks, "c_pick_all_billed": su_all / picks}
    out[target] = res
inputs = {str(Path(p).relative_to(ROOT)): hashlib.sha256(Path(p).read_bytes()).hexdigest()
          for p in sorted(set(map(str, used_files)))}
record = {"kind": "attempt4_c_pick", "registration": "A42.14 [COMPUTE] c_pick",
          "rule": "SU per task = billing (SU per hour, from AllocTRES) x ElapsedRaw / 3600; c_pick_all_billed = SU of "
                  "every billed pick task (failed tasks included) / picks trained by completed tasks; "
                  "c_pick_completed = SU of completed tasks / their picks",
          "git_hash": checked_git_hash(ROOT, ("scripts/rl4_c_pick.py", "results/zaratan", "results/is1", "results/e4b")),
          "inputs": inputs, **out}
print(json.dumps(out, indent=1))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
print(f"wrote {OUT}")
