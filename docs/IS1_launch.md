# IS1 launch sheet (plain Slurm; no zrun)

For docs/prereg_IS1.md. Every command below is printed by `python scripts/is1_analysis.py launch` from
docs/is1_registration.json; a test checks that this sheet holds each of them. Logins are split by search seed (shards),
never by arm: each login runs every launched block for its own seeds, so a lost login drops whole seeds and the pairs
stay balanced. Nothing here uses zrun; section 6 says which of zrun's records are replaced and how.

## 0. Before anything runs (in this order)

1. Cap reading, from any login (the first launch step):

       sshare -A msai635-class -a -l
       sacctmgr show assoc where account=msai635-class format=Account,User,GrpTRESMins,MaxTRESMins -p

   Save both outputs to docs/is1_sshare_2026-12-04.txt. Slurm counts billing TRES-minutes; SU = billing minutes / 60
   (an A100 bills 48 per hour, a 1g.5gb MIG slice 7). If the three logins draw from one pool (R2), write the SU left.
   Then write docs/is1_cap.json:

       {"reading": "R2", "remaining_su": 578.0, "date": "2026-12-04T10:30:00-05:00", "evidence": "docs/is1_sshare_2026-12-04.txt"}

   ("R1" with no remaining_su when each login has its own cap), run `python -m leaguetst.search.is1_registry` (rewrites
   docs/is1_registration.json: under R2 only the blocks that fit run, in the order IS ETTh1, MEM ETTh1, IS ILI, MEM ILI,
   while the projected SU stays at most 85% of the SU left), run the tests, and commit the three files together.
2. Owner record: Diya writes her dated approval line (docs/STATE.md) and merges the registration commit. Both must
   precede the first IS1 job's Slurm start time; the check is the merge commit's time against `sacct -j <id>
   --format=JobID,Start -P` of the first job. The verbal approval of the 3 Dec team meeting is the bridge until then.
3. Every login checks out exactly that merge commit (section 1). The registration does not change after the first record
   exists under results/is1/search/.

## 1. Per-login setup checklist (Diya, Soumitra, Anirudh)

* A clean checkout of the merge commit (`git status --porcelain -- leaguetst scripts configs` empty). The GRPO tables come
  from the committed results/ledger.jsonl, so the A100 jobs read no data file.
* Picks login only (Anirudh): data/trainval/ copied from the owner's copy (never rebuilt with scripts/make_trainval.py,
  which reads the full CSVs), matching data/trainval/MANIFEST.json, made read-only (`chmod -R a-w data/trainval`).
  `python scripts/is1_preflight.py --picks --out logs/preflight_setup.json` checks both.
* The environment tarball built from requirements-llm.txt (torch 2.15.0, transformers 5.24.0, peft 0.22.0, accelerate
  1.16.0, huggingface_hub 2.4.0), the same tarball file on all three logins (preflight records its sha256; the analysis
  flags more than one), unpacked per job or once to scratch.
* Qwen/Qwen2.5-1.5B-Instruct at revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 in an offline Hugging Face cache on
  scratch (`HF_HOME`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
* A setup file sourced by every job, for example:

      # $IS1_SETUP
      cd /path/to/the/clean/checkout
      source /path/to/env/bin/activate
      export IS1_ENV_TARBALL=/path/to/the/environment/tarball
      export IS1_ADAPTERS=/scratch/path/is1_adapters
      export HF_HOME=/scratch/path/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
      mkdir -p logs

* `mkdir -p logs` in the checkout before submitting (Slurm does not create the output folder). Submit from the checkout.

## 2. Smoke, once per login (3 steps, every arm and copy, ETTh1)

One A100 task (about 3.5 SU), with the A100 header of section 3 and no array:

    python scripts/is1_run.py smoke --table ETTh1 --backend zaratan:diya --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS"
    python scripts/is1_run.py smoke --table ETTh1 --backend zaratan:soumitra --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS"
    python scripts/is1_run.py smoke --table ETTh1 --backend zaratan:anirudh --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS"

Then `python scripts/is1_analysis.py smoke --path results/is1/smoke/ETTh1_T336` must print `smoke PASS` (no error,
invalid 0, on-policy mean gap at most 0.05, 2 policies and 8 deployment methods) before that login submits anything else.
The smoke's seconds per step redo the time limits below (1.5 times the projection, at least 45 minutes).

## 3. The runs (A100, two processes per GPU)

Common header (`#SBATCH` lines as E4b's job scripts requested: one A100, 16 CPUs, 64 GB):

```
#!/bin/bash
#SBATCH --account=msai635-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=<per block>
#SBATCH --array=<per block>
#SBATCH --job-name=is1-<block>-<login>
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source "$IS1_SETUP"   # cd to the clean checkout, activate the environment, offline Qwen cache (docs/IS1_launch.md)
python scripts/is1_preflight.py --out "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"
<the block's command, below>
```

Submit the blocks in priority order: IS ETTh1, MEM ETTh1, IS ILI, MEM ILI; under R2 only the blocks listed in
docs/is1_registration.json "launched_blocks". Array task t runs seeds first + 2t and first + 2t + 1 of the login's shard.

### Diya's login (search seeds 0 to 6)

IS ETTh1 (array 0-3, time 00:45:00):

    #SBATCH --array=0-3
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-IS-ETTh1-diya
    S=$((0 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 6 ? 6 : S + 1)); python scripts/is1_run.py run --table ETTh1 --seeds $S-$E --arms league2 --prompted --backend zaratan:diya --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

MEM ETTh1 (array 0-3, time 00:45:00):

    #SBATCH --array=0-3
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-MEM-ETTh1-diya
    S=$((0 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 6 ? 6 : S + 1)); python scripts/is1_run.py run --table ETTh1 --seeds $S-$E --arms norelabel2 --backend zaratan:diya --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

IS ILI (array 0-3, time 00:45:00):

    #SBATCH --array=0-3
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-IS-ILI-diya
    S=$((0 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 6 ? 6 : S + 1)); python scripts/is1_run.py run --table ILI --seeds $S-$E --arms league2 --prompted --backend zaratan:diya --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

MEM ILI (array 0-3, time 00:45:00):

    #SBATCH --array=0-3
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-MEM-ILI-diya
    S=$((0 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 6 ? 6 : S + 1)); python scripts/is1_run.py run --table ILI --seeds $S-$E --arms norelabel2 --backend zaratan:diya --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

### Soumitra's login (search seeds 7 to 13)

IS ETTh1 (array 0-3, time 00:45:00):

    #SBATCH --array=0-3
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-IS-ETTh1-soumitra
    S=$((7 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 13 ? 13 : S + 1)); python scripts/is1_run.py run --table ETTh1 --seeds $S-$E --arms league2 --prompted --backend zaratan:soumitra --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

MEM ETTh1 (array 0-3, time 00:45:00):

    #SBATCH --array=0-3
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-MEM-ETTh1-soumitra
    S=$((7 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 13 ? 13 : S + 1)); python scripts/is1_run.py run --table ETTh1 --seeds $S-$E --arms norelabel2 --backend zaratan:soumitra --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

IS ILI (array 0-3, time 00:45:00):

    #SBATCH --array=0-3
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-IS-ILI-soumitra
    S=$((7 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 13 ? 13 : S + 1)); python scripts/is1_run.py run --table ILI --seeds $S-$E --arms league2 --prompted --backend zaratan:soumitra --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

MEM ILI (array 0-3, time 00:45:00):

    #SBATCH --array=0-3
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-MEM-ILI-soumitra
    S=$((7 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 13 ? 13 : S + 1)); python scripts/is1_run.py run --table ILI --seeds $S-$E --arms norelabel2 --backend zaratan:soumitra --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

### Anirudh's login (search seeds 14 to 19)

IS ETTh1 (array 0-2, time 00:45:00):

    #SBATCH --array=0-2
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-IS-ETTh1-anirudh
    S=$((14 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 19 ? 19 : S + 1)); python scripts/is1_run.py run --table ETTh1 --seeds $S-$E --arms league2 --prompted --backend zaratan:anirudh --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

MEM ETTh1 (array 0-2, time 00:45:00):

    #SBATCH --array=0-2
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-MEM-ETTh1-anirudh
    S=$((14 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 19 ? 19 : S + 1)); python scripts/is1_run.py run --table ETTh1 --seeds $S-$E --arms norelabel2 --backend zaratan:anirudh --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

IS ILI (array 0-2, time 00:45:00):

    #SBATCH --array=0-2
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-IS-ILI-anirudh
    S=$((14 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 19 ? 19 : S + 1)); python scripts/is1_run.py run --table ILI --seeds $S-$E --arms league2 --prompted --backend zaratan:anirudh --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

MEM ILI (array 0-2, time 00:45:00):

    #SBATCH --array=0-2
    #SBATCH --time=00:45:00
    #SBATCH --job-name=is1-MEM-ILI-anirudh
    S=$((14 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 19 ? 19 : S + 1)); python scripts/is1_run.py run --table ILI --seeds $S-$E --arms norelabel2 --backend zaratan:anirudh --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

Each task writes results/is1/search/<table>_T<h>/<arms>_s<first>-<last>/ (training.jsonl, errors.jsonl, starts.jsonl,
copies.jsonl, preflight.json, *_runs.jsonl). Folder names never repeat across blocks or logins, so the fetched folders
merge into one results/is1/search/ without overwriting. Adapters stay in $IS1_ADAPTERS on scratch (not fetched, not
committed). A lost task is resubmitted with the same array index; run_plan keeps finished adapters and deployments, and a
policy that starts training twice counts as retried (worst case, D5).

## 4. After every job: the records zrun used to write

zrun normally adds, per job: zaratan_job.json (the submit record: commit, command, GPU type, time limit, worst-case SU),
zaratan_sacct.json (sacct per array task), zaratan_verify.json (SU used and its checks), and per task task.json (host,
Slurm ids, start and end, exit code, environment pack, commit) and device.json (the GPU probe). By hand, per job, into
results/is1/jobs/ (login label instead of the user name, no scratch paths):

    cp <the submitted script> results/is1/jobs/<login>_<jobid>.sbatch
    sacct -j <jobid> --format=JobID,Account,User,Elapsed,AllocTRES,State -P > results/is1/jobs/<login>_<jobid>.sacct
    sacct -j <jobid> --format=JobID,JobIDRaw,Start,End,ElapsedRaw,NodeList,ExitCode -P > results/is1/jobs/<login>_<jobid>.times

then replace the user column with the login label. SU per task = ElapsedRaw / 3600 x the billing value in AllocTRES.
The rest is already in the records: each task's preflight.json (commit, every pinned digest, the tarball's name and
sha256, package versions, nvidia-smi -L), and llm2.py's env block in every record (commit, model revision, backend = the
login, GPU name, compute capability, CUDA and cuDNN, host, Slurm job id, package versions) and starts.jsonl (host and
Slurm job id per start). `python scripts/is1_analysis.py status` counts runs from method and seed only (no value) and
lists provenance problems (a record without login, host or Slurm id; a seed outside its login's shard; a copy hash
that differs; a deployment without its training record; more than one GPU type, commit, tarball or package set).

## 5. Picks (PICK_IS1, Anirudh's login, A100-SXM4-40GB MIG 1g.5gb only)

After every registered run has finished or failed (or after the deadline, 2026-12-07 23:59 ET):

    python scripts/is1_analysis.py collect
    python scripts/is1_analysis.py parts --table ETTh1 --batch 1 --parts <ceil(configs / 10)>
    python scripts/is1_analysis.py parts --table ILI --batch 1 --parts <ceil(configs / 40)>

collect lists only configs without a row in PICK_E4B or PICK_IS1. Part sizes come from E4b's measured pick times at
1.5x: ETTh1 p90 134 s per training, 10 configs per part, `--time=00:40:00`; ILI p90 21 s, 40 configs per part,
`--time=00:30:00`. The MIG array, at most 10 slices at once:

```
#!/bin/bash
#SBATCH --account=msai635-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --array=0-<2 x parts - 1>%10
#SBATCH --job-name=is1-picks-ETTh1
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source "$IS1_SETUP"
python scripts/is1_preflight.py --picks --out "logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"
P=$((SLURM_ARRAY_TASK_ID / 2)); SEED=$((4001 + SLURM_ARRAY_TASK_ID % 2)); python scripts/run_local.py --item PICK_IS1 --dataset ETTh1 --horizon 336 --seed $SEED --device cuda --ids-file results/is1/picks/parts/ETTh1_T336_b1_part$P.txt
```

and for ILI the same with `--time=00:30:00` and:

    P=$((SLURM_ARRAY_TASK_ID / 2)); SEED=$((4001 + SLURM_ARRAY_TASK_ID % 2)); python scripts/run_local.py --item PICK_IS1 --dataset ILI --horizon 24 --seed $SEED --device cuda --ids-file results/is1/picks/parts/ILI_T24_b1_part$P.txt

The preflight stops any task that is not on a 1g.5gb MIG slice of an A100-SXM4-40GB, and the analysis refuses a
PICK_IS1 row from any other device. Records land in results/runs/PICK_IS1/<table>_T<h>_s<seed>/records; append them:

    python scripts/collect_runs.py --no-download --profile zaratan --source zaratan:PICK_IS1 --item PICK_IS1 --dataset ETTh1 --horizon 336 --seed 4001

(and seed 4002, and ILI with horizon 24). Keep the checkpoints for gate G2.

## 6. Analysis and gates

    python scripts/is1_analysis.py analyze
    python scripts/is1_gates.py

`scripts/gates.py --item IS1` is not the gate for IS1: it is pinned, knows neither LQ nor the union of two pick items, and
would pass G4 and G5 vacuously. scripts/is1_gates.py applies G1 to G6 to IS1.

## SU (E4b's unit costs; docs/is1_registration.json)

| block | policies and deployments | prompted (copies) | picks at most | total |
|---|---|---|---|---|
| IS ETTh1 | 152.2 | 28.0 | 38.6 | 218.8 |
| MEM ETTh1 | 152.2 | 0.0 | 12.9 | 165.1 |
| IS ILI | 152.2 | 28.0 | 8.4 | 188.6 |
| MEM ILI | 152.2 | 0.0 | 2.8 | 155.0 |

| login | search seeds | R1 (all blocks) | R2 at 578 SU left |
|---|---|---|---|
| diya | 0 to 6 | 236.2 | 119.8 |
| soumitra | 7 to 13 | 236.2 | 119.8 |
| anirudh | 14 to 19 | 265.6 | 154.7 |
| all | 0 to 19 | 738.0 | 394.3 |

R2 at 578 SU left runs IS ETTh1 and MEM ETTh1 (the family) and stops before IS ILI, which would take the projection past
85% of 578 (491 SU). Picks run on Anirudh's login, so its share includes every pick.
