# IS1 launch sheet (plain Slurm, one login)

For docs/prereg_IS1.md. Every job file is generated from docs/is1_registration.json by
`python scripts/is1_analysis.py launch --write-sbatch docs/is1_sbatch` (a test checks the committed files equal the
generator's output) and needs only `$IS1_SETUP` set. One login runs everything: login-a (`run_by: "login-a"`, files in
docs/is1_sbatch/login-a/), or login-b as the registered alternative (`run_by: "login-b"`, docs/is1_sbatch/login-b/).
Logins are labels: which person holds which login is agreed in the team and kept out of the repository. Nothing runs
from Anirudh's login. Every job bills `msai635-class`.

## 0. Before anything runs

1. The owner writes her dated approval line (docs/STATE.md) and merges the registration commit. Both must precede the
   first IS1 job's Slurm start time (the merge commit's time against `sacct -j <first job> --format=JobID,Start -P`).
2. On the running login: `sbalance` and `sacctmgr show assoc user=$USER format=Account,User,Partition,QOS -p`. Paste
   both (user name replaced by the login label) below the note in docs/is1_sbalance_2026-12-03.txt. If msai635-class is
   not listed for login-a, switch to login-b: change `"run_by": "login-a"` to `"run_by": "login-b"` in
   docs/is1_registration.json (the one edit; nothing else changes), run the tests, commit, and use docs/is1_sbatch/login-b/.
3. The owner places E4b's adopted adapters where the running login can read them (skip if login-b, which holds them,
   runs). The copy must find exactly 60 folders and never overwrites:

       mkdir -p <group-readable folder>/is1_e4b_adapters
       find <E4b runs folder> -maxdepth 6 -type d -path '*/out/adapters/*' \( -name 'grpo_league2_*_seed1[01][0-9]' -o -name 'grpo_norelabel2_*_seed10[0-9]' \) > /tmp/is1_e4b_adapters.txt
       n=$(wc -l < /tmp/is1_e4b_adapters.txt); [ "$n" -eq 60 ] || { echo "expected 60 adapter folders, found $n"; exit 1; }
       while read -r d; do cp -rn "$d" <group-readable folder>/is1_e4b_adapters/; done < /tmp/is1_e4b_adapters.txt
       chmod -R g+rX <group-readable folder>/is1_e4b_adapters

   (league2 trained on ETTh1 and on ILI at policy seeds 100 to 119, norelabel2 at 100 to 109). An adapter that cannot be
   read or copied with its recorded sha256 is retrained by IS1 (the registered rule).

## 1. Setup on the running login

* A clean checkout of the merge commit (`git status --porcelain -- leaguetst scripts configs` empty). The cluster checkout
  stays at the merge commit; never pull the later adopted.json commit onto the cluster. Results are copied back and
  committed from the owner's checkout.
* The environment tarball built from requirements-llm.txt (torch 2.15.0, transformers 5.24.0, peft 0.22.0, accelerate
  1.16.0, huggingface_hub 2.4.0), unpacked on scratch; preflight records its name and sha256.
* Qwen/Qwen2.5-1.5B-Instruct at revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 in an offline cache on scratch.
* data/trainval/ for the picks, copied from the owner's copy (never rebuilt with scripts/make_trainval.py, which reads the
  full CSVs), matching data/trainval/MANIFEST.json, read-only (`chmod -R a-w data/trainval`).
* `mkdir -p logs` in the checkout (Slurm does not create the output folder). Submit every job from the checkout.
* The setup file, on scratch (paths are the login's own; never committed):

      # $IS1_SETUP
      cd <scratch>/LeagueTST                                   # the clean checkout
      source <scratch>/is1_env/bin/activate
      export IS1_ENV_TARBALL=<scratch>/<environment tarball>
      export IS1_ADAPTERS=<scratch>/is1_adapters               # outside the git tree
      export E4B_ADAPTERS=<group-readable folder>/is1_e4b_adapters
      export HF_HOME=<scratch>/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

* Check that the setup file survives the job files' strict shell (it must print ok):

      bash -c 'set -euo pipefail; set +u; source "$IS1_SETUP"; set -u; echo ok'

## 2. The sequence on the running login (login-a; for login-b replace login-a by login-b in the paths)

    export IS1_SETUP=<scratch>/is1_setup.sh
    source "$IS1_SETUP" && python scripts/is1_preflight.py --out logs/preflight_setup.json
    source "$IS1_SETUP" && python scripts/is1_preflight.py --picks --out logs/preflight_picks_setup.json
    bash docs/is1_sbatch/login-a/00_adopt.sh

Copy results/is1/adopted.json to the owner's checkout and commit it there before any job (each run folder records the
sha256 of the adopted.json it launched with; the analysis checks it against the committed one). Then:

    sbatch docs/is1_sbatch/login-a/01_smoke.sbatch          # its log must show "smoke PASS" twice (ETTh1, ILI)
    python scripts/is1_analysis.py budget --next "IS ETTh1" && sbatch docs/is1_sbatch/login-a/02_IS-ETTh1.sbatch
    python scripts/is1_analysis.py budget --next "MEM ETTh1" && sbatch docs/is1_sbatch/login-a/03_MEM-ETTh1.sbatch
    python scripts/is1_analysis.py budget --next "IS ILI" && sbatch docs/is1_sbatch/login-a/04_IS-ILI.sbatch
    python scripts/is1_analysis.py budget --next "MEM ILI" && sbatch docs/is1_sbatch/login-a/05_MEM-ILI.sbatch

`budget` refuses (exit 1, "STOP") if the measured spend plus the block's projection would pass 1,000 SU; it reads
results/is1/jobs/*.sacct, so after every job, once it has finished:

    sacct -j <jobid> --format=JobID,Account,User,Elapsed,AllocTRES,State -P | sed "s/$USER/login-a/g" > results/is1/jobs/login-a_<jobid>.sacct
    sacct -j <jobid> --format=JobID,JobIDRaw,Start,End,ElapsedRaw,NodeList,ExitCode -P > results/is1/jobs/login-a_<jobid>.times
    cp <the submitted file> results/is1/jobs/login-a_<jobid>.sbatch

SU per task = elapsed hours x the billing value in AllocTRES (48 for an A100, 7 for a 1g.5gb MIG slice). These files
replace what a run manager would record (submission, sacct, SU used); the rest is in each task's preflight.json (commit,
pinned digests, tarball sha256, package versions, nvidia-smi -L) and in llm2's env block in every record (commit, model
revision, login label, GPU, CUDA, host, Slurm job id). `python scripts/is1_analysis.py status` counts runs from method
and seed only (no value) and lists provenance problems.

The smoke runs (3 steps, every arm and copy, seed 0, on ETTh1 and on ILI, adapters under $IS1_ADAPTERS/smoke):

    python scripts/is1_run.py smoke --table ETTh1 --backend hpc:login-a --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS"
    python scripts/is1_run.py smoke --table ILI --backend hpc:login-a --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS"

What each block runs (array task t covers seeds first + 2t and first + 2t + 1):

* IS ETTh1 (02_IS-ETTh1.sbatch, array 0-9, 00:45:00 per task):

      S=$((0 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 19 ? 19 : S + 1)); python scripts/is1_run.py run --table ETTh1 --seeds $S-$E --arms league2 --prompted --backend hpc:login-a --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_JOB_ID}.json"

* MEM ETTh1 (03_MEM-ETTh1.sbatch, array 0-14, 00:45:00 per task):

      S=$((0 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 29 ? 29 : S + 1)); python scripts/is1_run.py run --table ETTh1 --seeds $S-$E --arms norelabel2 --backend hpc:login-a --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_JOB_ID}.json"

* IS ILI (04_IS-ILI.sbatch, array 0-9, 00:45:00 per task):

      S=$((0 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 19 ? 19 : S + 1)); python scripts/is1_run.py run --table ILI --seeds $S-$E --arms league2 --prompted --backend hpc:login-a --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_JOB_ID}.json"

* MEM ILI (05_MEM-ILI.sbatch, array 0-9, 00:45:00 per task):

      S=$((0 + 2 * SLURM_ARRAY_TASK_ID)); E=$((S + 1 > 19 ? 19 : S + 1)); python scripts/is1_run.py run --table ILI --seeds $S-$E --arms norelabel2 --backend hpc:login-a --per-gpu 2 --root results/is1 --adapters "$IS1_ADAPTERS" --preflight "logs/preflight_${SLURM_JOB_ID}.json"

Addendum 1 (3 Dec 2026, docs/prereg_IS1.md): the picks run at the commit that merges addendum 1 into main (M), not at
4f01b1ba. Before the first pick job, move the cluster checkout once and keep it there:

    git fetch origin && git checkout <M>      # if git refuses over an untracked results/is1/adopted.json: check that
                                              # its sha256 equals `git show <M>:results/is1/adopted.json | sha256sum`,
                                              # remove the untracked copy, and check out again
    python scripts/is1_analysis.py budget     # measured spend; the picks are projected at most 75.6 SU

The pick preflight needs a 1g.5gb slice (on a login node it fails by design), so check it with the first array task:
submit `--array=0` of 06 alone; when its log shows `"ok": true`, submit the rest of 06 (`--array=1-<last>%10`) and 07.

Picks, after every block has finished or failed (or after 2026-12-07 23:59 ET), on the same login:

    python scripts/is1_analysis.py collect
    python scripts/is1_analysis.py parts --table ETTh1 --batch 1 --parts <ceil(ETTh1 configs / 10)>
    python scripts/is1_analysis.py parts --table ILI --batch 1 --parts <ceil(ILI configs / 40)>
    sbatch --array=0-<2 x ETTh1 parts - 1>%10 docs/is1_sbatch/login-a/06_picks-ETTh1.sbatch
    sbatch --array=0-<2 x ILI parts - 1>%10 docs/is1_sbatch/login-a/07_picks-ILI.sbatch

Each pick task runs:

    P=$((SLURM_ARRAY_TASK_ID / 2)); SEED=$((4001 + SLURM_ARRAY_TASK_ID % 2)); python scripts/run_local.py --item PICK_IS1 --dataset ETTh1 --horizon 336 --seed $SEED --device cuda --ids-file results/is1/picks/parts/ETTh1_T336_b1_part$P.txt
    P=$((SLURM_ARRAY_TASK_ID / 2)); SEED=$((4001 + SLURM_ARRAY_TASK_ID % 2)); python scripts/run_local.py --item PICK_IS1 --dataset ILI --horizon 24 --seed $SEED --device cuda --ids-file results/is1/picks/parts/ILI_T24_b1_part$P.txt

(10 ETTh1 configs per part at E4b's p90 of 134 s, 40 ILI configs at 21 s, 1.5x: 40 and 30 minutes). The preflight stops a
task that is not on an A100-SXM4-40GB MIG 1g.5gb slice; the analysis refuses a PICK_IS1 row from any other device.

## 3. Back on the owner's checkout

Copy results/is1/search/, results/is1/picks/, results/is1/jobs/ and results/runs/PICK_IS1/ from the cluster (adapters
stay on scratch), then:

    python scripts/collect_runs.py --no-download --profile hpc --source hpc:PICK_IS1 --item PICK_IS1 --dataset ETTh1 --horizon 336 --seed 4001
    # and seed 4002, and ILI with --horizon 24
    python scripts/is1_analysis.py analyze
    python scripts/is1_gates.py

`scripts/gates.py --item IS1` is not IS1's gate (it is pinned, knows neither LQ nor the union of two pick items, and would
pass G4 and G5 vacuously); scripts/is1_gates.py applies G1 to G6 to IS1.

## SU against the 1,000 SU budget (E4b's unit costs; docs/is1_registration.json "su_plan")

| block | projected SU (GPU and picks) |
|---|---|
| IS ETTh1 | 110.4 |
| MEM ETTh1 | 199.9 |
| IS ILI | 80.2 |
| MEM ILI | 100.8 |
| smokes (ETTh1, ILI) | 7.0 |
| all | 498.3 (A100 415.7, picks at most 75.6) |

Headroom 501.7 SU. A seed whose adoption fails costs about 5.4 SU more.

## For the person running login-a

IS1 runs entirely from your login, billing msai635-class. Only these steps are yours:

1. Run `sbalance` and `sacctmgr show assoc user=$USER format=Account,User,Partition,QOS -p` and send both outputs. If
   msai635-class is not there, stop: login-b runs IS1 instead.
2. Wait for the owner's merge of the registration, then check out that commit on scratch (and keep it there), unpack the
   environment tarball, set up the offline Qwen cache, copy data/trainval/ read-only, create logs/, write the setup file
   of section 1 (E4B_ADAPTERS pointing at the folder the owner shares), and run the setup check.
3. `export IS1_SETUP=<your setup file>`, run the two preflight commands and `bash docs/is1_sbatch/login-a/00_adopt.sh`,
   and send results/is1/adopted.json (it is committed before you submit anything).
4. `sbatch docs/is1_sbatch/login-a/01_smoke.sbatch` and send the end of its log ("smoke PASS" twice).
5. For each block in order, run the `budget` line and its `sbatch` line from section 2, and after each job the two
   `sacct` lines.
6. When every block has finished, run collect, parts and the two pick arrays (section 2), then send results/is1/ and
   results/runs/PICK_IS1/ (not the adapters).
