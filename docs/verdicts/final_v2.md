# Critic: final_v2 (11 Dec 2026)

## final_v2, report code and G3 (critic, 11 Dec 2026): Verdict: REVISE

Critic of the final_v2 package, the report code for the test reading (e6d0e338) and the G3 blocker. main at ec47323b.

**Scope and limits.**
- I read:
  - CLAUDE.md;
  - docs/PLAN.md: A35 and addenda 1 to 4 with their note and correction, and A40 (Order, stage T and stage H);
  - docs/verdicts/RQ3C_registration.md and docs/verdicts/RQ3C.md, all three rounds;
  - docs/ISSUES.md (rows of 10 and 11 Dec) and the top of docs/STATE.md;
  - the amendment draft and the verifier's report (verify_final_v2.md);
  - leaguetst/eval/integrity.py, scripts/eval_test.py, scripts/gates.py, scripts/owner_test_run.sh, scripts/prereg.py, scripts/rq3c_test.py, scripts/ratio_test.py and revin_twin_test.one_sided_permutation;
  - leaguetst/data/test_split.py, its code only;
  - prereg/e0_lock.json, prereg/final_v1.json and the package's prereg/final_v2.json and results/final/prereg_spec.json;
  - section 2 and section 6 of docs/RQ3_test_plan_2026-12-03.md;
  - the diff of e6d0e338 against main.
- I checked:
  - every digest;
  - final_v2 against final_v1, field by field;
  - drift between 7e0f5c41 and ec47323b over every path the prereg reads;
  - the ledger history and its merges;
  - the reflog of origin/main.
- Where I worked:
  - shared, sparse scratch clones under /private/tmp/claude-501/s/446197880188/scratchpad/: g3/clone at ec47323b, rc at e6d0e338;
  - I ran the locked G3 check read-only on main (with `-B`, so no bytecode was written);
  - I ran the proposed code and tests in the clones only.
- What I did not do:
  - no repository or worktree file edited;
  - no test row, test file or file in data/ outside data/trainval/MANIFEST.json opened;
  - owner_test_run.sh and eval_test.py not run, and eval_test.preflight not called;
  - no Modal, no Zaratan, no push, no Claude API.

**Verdict in one paragraph.**
- **The package.** prereg/final_v2.json and results/final/prereg_spec.json are correct as built. The owner may commit them now, with text T1 below in place of the draft's section 2.
- **The test.** It must not run yet. G3 fails on main for a reason the locked code cannot see past. The registered evaluation would be refused at step 7, after K0.
- **G3.** I recommend Amendment A44 (text T3). It replaces the E0-locked append-only walk with a check that compares every commit with its own parents. It changes exactly one locked file, leaguetst/eval/integrity.py, under a successor lock, prereg/e0_lock_v2.json. I wrote the code and the tests and ran them in a scratch clone:
  - G3 is clean on this history with A44;
  - G3 still fails every tampering case I tried.
  The new check is strictly stronger than the locked one except in one respect: it accepts the order in which a merge places two branches' appended rows. The locked check has a false negative (a `merge -s ours` that drops a committed branch row passes), and A44 closes it.
- **The report code.** e6d0e338 needs the changes R1 to R9. The code is in appendix R.

**Where this verdict goes.** Copy it verbatim into a new file, docs/verdicts/final_v2.md. Do not append it to docs/verdicts/RQ3C.md:
- G6 reads the last line of a verdict file that starts with "Verdict:";
- RQ3C's record verdict (ACCEPT, 94dcf0c2) should stay what G6 reads for RQ3C until the test-reading verdict is written.

No line of this section starts with "Verdict:".

---

### Reasons

**1. The final_v2 package itself: accept.**
- **Digests.** I recomputed every digest in the draft and they all match:
  - prereg/final_v2.json is c1433dc0…; results/final/prereg_spec.json is 375da1f5…;
  - prereg/final_v1.json is fb0fe937…; preflight_val.json is 4b573698…;
  - the eleven lines of docs/rq3c.sha256 all match;
  - prereg/e0_lock.json is 94968c62…, and its files match it.
- **final_v2 against final_v1, field by field:**
  - the comparisons, rank checks and primary_endpoint are identical, and so are alpha 0.05 and the bootstrap (4,000 resamples, seed 0);
  - final_v1 has 133 arms and final_v2 has 135, with 408 runs;
  - the only additions are patchtst42_bridge_ETTh1 and patchtst42_revin_off_ETTh1; no arm is removed or changed;
  - the spec equals the prereg minus its three metadata fields.
- **No drift.** `git diff 7e0f5c41 ec47323b` is empty over scripts, leaguetst, prereg, configs, data, tests, results/ledger.jsonl, results/runs/{E6,E3b,RQ3C}, results/verify/RQ3C, results/final and docs/rq3c.sha256. The prereg's git_hash of 7e0f5c41 is therefore harmless. The fallback rule of addendum 1 (blocking 2) was met before final_v2 was written, so final_v2 must be built.

**2. The amendment draft: revise.** Each item below is fixed in T1.
- **F0 (not in the draft).** The draft implies the test is ready to run. It must say that G3 fails, why, and that the test waits for A44.
- **F1 (not mentioned).** The draft says "owner_test_run.sh needs no change". That holds only because of the .gitignore line added at ec47323b, so the amendment must name it.
- **F2.** The draft's "Registered" Phase 0 option has three defects, and T1-R fixes all three:
  - it never names which ratio_test.py field is the claim. `primary.<c>.more_than_5pct_lower` and the printed "more than 5% lower:" line come from the 95% interval. The registered rule is the level-0.975 interval, which is `holm_claims.<c>.claimed` and `holm_claims.<c>.high`;
  - it registers a mutable document by reference without a digest;
  - its "read as prereg/final_v2.json" refers to a line outside the quoted block.

  T1-R also makes the primary a gate for the 5% wording. Otherwise the report could print "more than 5% lower" beside a primary that is not significant after Holm. That reading is stricter than the plan's, and it is set now, before any test row.
- **F3.** The RQ3X_Y16 display of 10 Dec is missing. The owner confirmation is an open "[OWNER]" mark; T1 states it as a sentence the owner commits only if it is true.
- **F4.** Two wordings are inaccurate, "no final_v1 reference remains" and "they enter no comparison and are read only by". The STATE line also lacks the RQ3C gate results that the RQ3C critic's item 8 asked for.
- **Unattributed commits.** The three unattributed commits, and the pushes that went with them, are missing (reason 3).

**3. The three unattributed commits (d41dee33, fd0fc8b8, 95ec4585): yes, the amendment must mention them, as a disclosure and not as an A40 display record.**
- **What they did.** All three commits touched only results/zaratan/arch-20261209-233250-rq3x-pt42-short/:
  - the job files and five Slurm logs;
  - records and per-window files for five short tasks: australian_demand_weekly_short, electricity_daily_short, exchange_daily_short, jena_roof_weekly_short and nn5_daily_short.

  Nothing in results/ledger.jsonl, prereg/, scripts/, leaguetst/ or docs/ changed.
- **Why they belong in A40's terms.** No value is known to have been displayed, so they are not an A40 display record. Four facts still make them material to this registration:
  - **They were pushed.** The local reflog of refs/remotes/origin/main shows "update by push" at 04:57:50, 04:58:10 and 04:59:23 ET on 11 Dec, each right after one of the three commits. origin/main moved from 616bf639 (5 Dec) to 95ec4585, which published the 107 commits made on main since 5 Dec. CLAUDE.md rule 7 reserves pushes for the owner. STATE records the commits but not the pushes, and ISSUES records neither.
  - **They moved G3's anchor.** origin/main is the anchor G3 checks ("HEAD does not contain origin/main"), and A44 relies on it.
  - **They put stage H records on the remote.** nn5_daily_short (the nn5_atm group) is an RL-held-out stage H task, and results/rq3x/heldout_release.json does not exist. A40 forbids displaying stage H values, not committing them, so there is no breach. But the remote now holds them, and the amendment that opens stage T should say so.
  - **The tool could reach the test files.** A tool of unknown identity had write access to the checkout. The full ETTh1 and ILI CSVs are readable there until K0 (caveat C10). Nothing indicates that it read them, and results/test_access.log does not exist. But a direct file read would not be logged, so this is disclosed and not certified.
- **Texts.** The disclosure bullet is in T1, and an ISSUES row for the pushes is T4.

**4. The XT s296 and RQ3X displays.**
- **The 3c43002a exposure** is an XT s296 display "for another purpose" in A40's sense. It must be recorded.
- **The RQ3X_Y16 row** (seed 2022, so not XT s296) falls outside the letter of the recording clause but inside A40's display ban. Record it beside the first, as T1 does.
- **The owner's confirmation.** The verifier's search covered only this Mac's transcripts. So the owner's sentence about other machines is part of the record. If she cannot state it, she adds what she knows before committing, and this text goes back to the critic.

**5. The report code, e6d0e338: revise.** Rulings on the implementer's eight questions, plus one finding of mine (R9). Code for R2 to R9 is in appendix R. I applied it to a scratch copy of e6d0e338: tests/test_report_test_section.py (30 tests: 10 new, 3 changed) and tests/test_rq3x_analysis.py pass.

- **R1 (Q1: outcome (a) with the interval entirely above zero).**
  - No code change. The registered wording is fixed by addendum 4 ("the wording attached to (a), (b) and (c) in addendum 1 is unchanged"). Addendum 4 asks only that the report "states whether the interval includes zero or lies above it", and the sentence already does so with the interval.
  - Understating is the conservative direction, and adding an interpretive sentence in report.py would amount to an unregistered branch.
  - The report's prose may add, only in that branch, the allowed sentence A1 below. It contains no number.

- **R2 (Q2: marker names, and what prints before the markers).**
  - The names are accepted: results/verify/RQ3C/test_verified and results/verify/RQ3C/critic_accept_test.
  - Values, intervals and the uncorrected p may print before the markers, labelled pending. This is the project's precedent (RQ23, RQ2-LCB, RQ3X), and rule 6 binds claims, not the printing of a registered statistic.
  - The words "lower", the outcome letter and the outcome wording wait for both markers. They already do.
  - One change: the pending label sits at the end of a fifteen-line caption, where readers miss it. It moves to its own line directly under the heading.
  - The test-reading verdict is appended to docs/verdicts/RQ3C.md as a new section whose last line is exactly "Verdict: ACCEPT". The owner commits each marker file after that verdict and the verifier's report are committed. Each marker file's single line names the commit it rests on.

- **R3 (Q3: the primaries table and the A23 twin sentence are ungated).** This is the most serious gap in the branch, and it must be gated.
  - "significant after Holm: yes" and "the twin beats the table-best: yes" are claims. Rule 6 forbids them before the verifier's independent re-score, and they print today with no marker.
  - New markers: results/verify/E6/test_verified (the verifier, after re-scoring test_final_v2.json, the twin file and the ratio file from the committed saved runs) and results/verify/E6/critic_accept_test (the owner, after a test-reading verdict in docs/verdicts/E6.md ends "Verdict: ACCEPT").
  - Until both exist, the values and p print labelled pending, the Holm column reads "withheld", and the twin clause reads "the decision is withheld until both markers exist".
  - final_v1 is withdrawn, so its frozen rendering may change. The regression test is rewritten to compare the released rendering.

- **R4 (Q4: the offset is shown for the test only, with a pointer for validation).**
  - Accepted. The pointer must name the exact section and column: "the 'bridge minus E6' column of the section 'RQ3C (A35): PatchTST/42 with instance norm off, validation only, before the test'".
  - Validation offsets must not be set beside test values. The RQ3C critic's never-write list forbids an RQ3C validation number next to the word "test".

- **R5 (Q5: forbidden phrases quoted inside the registered negation).**
  - RQ3C_RESTRICTION stays verbatim. It is registered text, and it quotes the phrases inside a negation.
  - A test checks that every never-write phrase in the RQ3C block occurs only inside that exact sentence, or inside the caption's "'significant' is used only for the Holm-corrected primaries". Any grep-based audit of the report exempts exactly those two strings.

- **R6 (Q6: the Phase 0 primary ratios are not rendered).**
  - They must be rendered. Addendum 4's note says that if the rule is unregistered, "the primary ratios are reported as descriptive intervals only". Omitting them drops a registered descriptive item.
  - Code: the new function ratio_primary_lines.
    - **Switch False (unregistered):** a three-column table (ratio and 95% interval) with "no threshold reading is made". Neither more_than_5pct_lower nor claimed is read.
    - **Switch True (registered):** the level-0.975 upper end beside it, and, after the E6 markers, the plan's section 6 wording, gated on the primary being significant after Holm.
  - The switch PHASE0_REGISTERED is checked by a test against the two exact sentence openings of T1-R and T1-N in docs/PLAN.md.

- **R7 (Q7: the per-horizon layout could be read as a 2x2 decomposition).**
  - Real risk: table_best, RevIN-off, the bridge and E6's PatchTST/42 side by side invite subtracting the four cells.
  - Drop table_best's column from the RQ3C per-horizon table; its per-horizon test means are already in the primary table.
  - Add to the caption: "The four ETTh1 cells … are not a factorial design … no normalisation effect or shape effect is computed from them."
  - table_best minus RevIN-off stays only as the registered endpoint interval.

- **R8 (Q8: registered_test_id switches on a staged but uncommitted prereg).** This is a bug.
  - `git ls-files --error-unmatch` succeeds for a staged file. The fix requires all three of:
    - `git cat-file -e HEAD:prereg/<id>.json`;
    - `git diff --quiet HEAD -- prereg/<id>.json`;
    - root equal to `git rev-parse --show-toplevel`.
  - The test adds the staged case and an edited-after-commit case.

- **R9 (mine).** The branch's consistency check runs only after both markers exist. A mis-branched rq3c file would therefore show nothing unusual to the verifier, whose re-score is what releases the markers.
  - Move the check (rq3c_mismatch) before the marker check, so the "Outcome withheld" line prints whatever the markers say.
  - Extend it to the file's `lower` flag, which the H1 sentence uses.
  - The table already shows p and the intervals, so the mismatch line reveals nothing new.

**6. The G3 blocker: the facts.**
- **The cause.**
  - integrity.append_only_problems walks `git log --reverse -- results/ledger.jsonl` (default history simplification, chronological) and requires each version to start with the one listed before it.
  - IS1 (d5b69589, 17:46 ET) and RQ3C (e99c797d, 18:28 ET) appended from the same parent (11,836 lines).
  - The merge e95a516e has first parent de06104a (main, RQ3C) and second parent 6701b6d0 (IS1). It holds the second parent's version followed by RQ3C's 80 rows, 12,116 lines in all.
- **The reports.** The walk reports e99c797d (it does not start with IS1's version) and e95a516e (it does not start with RQ3C's version). I reproduced exactly these two problems with the locked function, read-only on main.
- **No row was lost.**
  - Main's history has 453 commits and 27 merges, none of them octopus merges.
  - Only two merges have a ledger differing from a parent: 47f03610, which equals one parent and holds the other, and e95a516e.
  - The proposed parent-by-parent check passes on both files.
- **The false negative.** In a synthetic repository, the locked function passes a `git merge -s ours` that drops a side branch's committed row. It follows only the parent the merge equals. The proposed check reports it.
- **Why it cannot be fixed in place.**
  - e95a516e has been on origin/main since 5 Dec at the latest (it is in 57413870, fetched at 00:21 ET that day).
  - integrity.py and eval_test.py are in prereg/e0_lock.json, and the lock "is written once" (G3 refuses a second commit of it).
  - eval_test.preflight adds every G3 problem, so the registered evaluation refuses.
  - Rule 8 forbids a workaround.

**7. The G3 remedies, with their cost to pre-registration integrity.**

| remedy | what changes | cost | ruling |
|---|---|---|---|
| A. Amendment A44: a merge-aware check and a successor lock (T3, appendix A44) | integrity.py only. eval_test.py, prereg.py, stats/metrics/numpy_model/rescore, test_split and MANIFEST stay byte-identical. prereg/e0_lock.json stays. prereg/e0_lock_v2.json is written once, may change only integrity.py's digest, and is checked against the original by digest. | E0's promise becomes "one file, the G3 check, changed once, on 11 Dec, before any test row" instead of "nothing changed after 23 Nov". The code was written after the false positive was seen and after all validation values were known. It decides whether the evaluation may start, never what it computes, and the prereg's own protections (408 checkpoint digests, the 1e-6 validation re-score) are untouched. The new check is stricter than the old one except on branch order in merges. | **Recommended.** |
| B. A recorded override for the one known merge (an allowlist of e99c797d and e95a516e in integrity.py, honoured only if the merge holds both parents' lines) | Also edits integrity.py, so it needs the same successor lock. | The same lock cost as A, for less: the `-s ours` false negative stays; an exception keyed on hashes reads as excusing a failure; the next merge of concurrent appends (several contributors append from branches) fails again and needs another unlock. Its one merit, a smaller diff, is matched by A's verifier step c (old and new checks differ on HEAD in exactly the two known problems). | Rejected. |
| C. Filter the two G3 lines inside eval_test.py (as `--resume` already filters one problem) | eval_test.py, the file that reads test rows. | It unlocks the test-time entry point and puts a suppression list beside the test read. | Rejected: worse than A on every count. |
| D. Rewrite history to linearise the ledger | Pushed history. | G3 then fails on "pushed history was rewritten", and the audit trail is destroyed. | Rejected. |
| E. Run the evaluation outside eval_test.main (call score_runs by hand) or with G3 stubbed | The protocol. | A workaround of a guard (rule 8); the registered entry point is no longer the one that read the test. | Rejected. |
| F. Never run the test; report validation only | Nothing. | Gives up E6's registered primaries, A23's twin and RQ3C's H1 over a false positive. | Rejected as disproportionate. It stays the fallback if A44 fails (T3, last bullet but one). |

**8. owner_test_run.sh's order (K0 before the preflight): keep the script and its registered digest, and add a registered dry preflight.**
- **Why the order is safe.** The preflight runs inside eval_test.py, which also scores. So the script cannot move it ahead of K0 without a new block, which would change the digest c199711d registered in docs/rq3c.sha256. The present order loses nothing on a refusal:
  - no test row is read and no access line is written, because score_runs is not reached;
  - the CSVs are in the encrypted vault;
  - a re-run attaches the existing vault, and `rm -f` is a no-op.
- **What A44 adds.** The cost is procedural, so A44 makes it procedural:
  - the dry preflight (T5) calls the same eval_test.preflight with no vault and reads no test row;
  - the verifier runs it, and then the owner runs it immediately before the script;
  - the output must be "no problem";
  - A44 also registers the recovery steps if step 7 nevertheless refuses.
- **If the owner prefers the script change anyway.** The exact block is T6. It costs a new digest line in docs/rq3c.sha256, a dated note naming the old and the new digest, the verifier and this critic again, and a second 408-run validation re-score at run time. I do not recommend it.

---

### Exact texts and where each goes

| id | text | where | who, when |
|---|---|---|---|
| T1 | A35 addendum 5, with exactly one Phase 0 bullet (T1-R or T1-N) | docs/PLAN.md, directly after "## Amendment A35, addendum 4, note" | owner, in one commit with prereg/final_v2.json, results/final/prereg_spec.json and T2 |
| T2 | STATE entry | docs/STATE.md, top of the 11 Dec entry | same commit as T1 |
| T3 | Amendment A44 | docs/PLAN.md, at the end of the file | owner, after T1, before the A44 code merges |
| T4 | ISSUES row (the pushes) | docs/ISSUES.md, appended | with T1 or T3 |
| T5 | dry preflight command | run by the verifier, then by the owner; output committed as results/verify/final_v2/dry_preflight.txt | after A44's successor lock and push, before scripts/owner_test_run.sh |
| T6 | optional script block (not recommended) | scripts/owner_test_run.sh after line 46 | only if the owner rejects T5 |
| A44-code | leaguetst/eval/integrity.py, full file | replaces the file, on a branch | developer, then verifier |
| A44-tests | tests/test_integrity_merge.py, full file | new file, same branch | developer |
| R-code, R-tests | diffs on top of e6d0e338 | branch worktree-agent-acd56e15526d36ba4 | developer, then verifier, then this critic |
| A1 | allowed and never-write wording for the test reading | this verdict | for whoever writes the report and the deck |

#### T1. Amendment A35, addendum 5 (paste as is; keep exactly one of the two Phase 0 bullets)

```
## Amendment A35, addendum 5 (11 Dec 2026, before any test row: final_v2 registered, final_v1 withdrawn)

* Owner's decision, 11 Dec 2026: prereg/final_v2.json and results/final/prereg_spec.json are committed with this
  amendment (A35; addendum 1, blocking 6; addendum 4). The critic's review of this text is docs/verdicts/final_v2.md.
* final_v1 withdrawn. prereg/final_v1.json (committed at f0908d4e on 28 Nov 2026; sha256
  fb0fe937a16ac8329af1aa97aa397c3f4896cb7ac78107c1bfc1a44c061144b6; registered_at 2026-11-27T22:37:16+00:00) is
  withdrawn: no test evaluation runs on it. The file stays as written. The test split has not been opened under any id:
  results/test_access.log does not exist, no results/final/test_* path exists, and neither has been committed on any
  ref.
* Fallback (addendum 1, blocking 2) passed before final_v2 was written. scripts/rq3c_val_check.py (committed at
  3e602c13, before it ran) re-scored every RQ3C checkpoint on the validation windows through eval_test.preflight's
  NumPy path; results/verify/RQ3C/preflight_val.json (commit 80eaf182; sha256
  4b5736982b92241fccbb2d8258ea70a62345c81dec986b98a36f33c08513bd48) records pass true, 80 of 80 runs within the 1e-6
  tolerance, no problem, both arms at seeds 2021 to 2030 and T = 96, 192, 336, 720. No RQ3C record, checkpoint or
  per-window file, and none of scripts/rq3c_val_check.py, scripts/eval_test.py or leaguetst/eval/, changed after
  80eaf182. The independent verifier of final_v2 re-ran the check on 11 Dec and reproduced every value exactly.
* final_v2 (addendum 1, blocking 6). Built at 7e0f5c41 with the registered command `python scripts/build_prereg_spec.py
  --id final_v2 --items E6,RQ3C --winner-arm table_best --out results/final/prereg_spec.json`, then `python
  scripts/prereg.py --spec results/final/prereg_spec.json`. prereg/final_v2.json: sha256
  c1433dc00bb4685d7b768ca2cd6ef34d1b3e58749d95023d12dfbda9ecf95046; registered_at 2026-12-11T10:16:19+00:00; git_hash
  7e0f5c412e4b22a02e7d44a0fa8c68054315763a (HEAD when prereg.py wrote it); spec_sha256
  7b4aa3c46a55da36262c58b788662728045128a1a8c15e488b894a824ede8f4b. results/final/prereg_spec.json: sha256
  375da1f59a6618c966831570b54fed0f15ef92b95a2bd4b0c818e1b6ed540fba. Between 7e0f5c41 and ec47323b nothing changed in
  scripts/, leaguetst/, prereg/, configs/, data/, tests/, results/ledger.jsonl, results/runs/{E6,E3b,RQ3C},
  results/verify/RQ3C, results/final or docs/rq3c.sha256 (checked by the verifier and the critic). 135 arms, 408 runs,
  2 comparisons, 2 rank checks. final_v1's 133 arms are unchanged entry for entry, and so are its two comparisons
  (table_best against PatchTST/42 on ETTh1 and on ILI, Holm over those two), its two rank checks, alpha 0.05, the
  bootstrap (4,000 resamples, seed 0) and the primary endpoint. The only additions are patchtst42_revin_off_ETTh1 and
  patchtst42_bridge_ETTh1, 40 runs each (seeds 2021 to 2030 at T = 96, 192, 336, 720). They enter no comparison or
  rank check; eval_test.py scores them like every arm; the RQ3C secondary (scripts/rq3c_test.py) and the descriptive
  ratio (scripts/ratio_test.py) are the only readings of them. prereg.py checked all 408 checkpoint digests, and
  rq3c_test.check_prereg accepts final_v2. The verifier's rebuild from the registered command gave the same spec bytes
  and a prereg that differs only in registered_at.
* scripts/owner_test_run.sh: re-pointed to final_v2 at e00c4167 (addendum 4) through ID="final_v2"; no final_v1 path or
  id remains (the header comment names final_v1 as the file final_v2 replaces); unchanged since. Registered digest
  c199711dddd42ba4990d7101b98ab1222fb73d6923b7a53014789336c8a694c2. Its step 9 commits results/test_access.log, which
  .gitignore's `*.log` ignored; ec47323b added `!results/test_access.log` to .gitignore (verifier of final_v2, F1), so
  the script runs as registered.
* Digests registered here, before any test row is read (sha256; each equals docs/rq3c.sha256 or prereg/e0_lock.json at
  this commit):
  - scripts/ratio_test.py cceee4f3f2efcbe316e9a27c1ee7446e16088f7eb3e8b8afdadce1552f6cf586
  - scripts/rq3c_test.py 1f2423450b9ccbe09629fac9032cb613985dd46ea7d6324c4c1c5d0812e06312
  - scripts/revin_twin_test.py f4fb7949e0d0236e96af7ba1ac5b2582a9dfcf3e2f73d4dd116660965966fa7f
  - scripts/owner_test_run.sh c199711dddd42ba4990d7101b98ab1222fb73d6923b7a53014789336c8a694c2
  - scripts/rq3c_val_check.py 5fef713b9fe05cff3ec8ea74d79df4ba639401a03f2dfa9e2f339277df0b7639
  - scripts/build_prereg_spec.py 413fef551986c1a102c3fc70b7e6430d0b5a5561033b30d23fde6e0f9ecae63d
  - scripts/prereg.py a1570d5f53348a18c33e64d2cfba50b88dba4b40f7a6ea16e59c845efa983c10
  - scripts/eval_test.py a102915deb76b52eb7b2ba669e9b72fca5599eaa5827439399e792283d62ad4d
  - leaguetst/eval/stats.py 722a1d1cd1976dee618b1f51f67ad5f641f53951dafb8b00eebcd28ddbf6de64 (imported by
    ratio_test.py and rq3c_test.py)
* Readings unchanged: the RQ3C statistic, outcomes (a) to (c) with their wording, and the offset are addenda 1 and 4 as
  written. The ratio patchtst42_revin_off / patchtst42_bridge and its two-level bootstrap interval are descriptive,
  with no threshold claim. Every secondary is reported with its uncorrected p; "significant" is used only for the
  Holm-corrected primaries.
<T1-R or T1-N goes here>
* RQ3X (A40, Order): this commit opens stage T. A40 asks this commit to record any XT s296 value displayed for another
  purpose before it. Recorded (docs/ISSUES.md, rows of 10 and 11 Dec 2026):
  1. XT s296, 10 Dec 2026 at about 01:11 ET (ISSUES at 3c43002a): one `zrun tail` of XT short tasks 12 and 13, while
     their timeouts were diagnosed, printed four per-epoch training and validation MSE values of one config and one
     config's best validation MSE, on exchange_daily_short (the exchange_fx control). Nothing was computed, compared
     or selected from them.
  2. Not an XT s296 value, but under A40's rule that no RQ3X value is displayed before stage T, so recorded here: 10 Dec
     2026 at 01:23:51 ET (ISSUES at dddab132), an attempt-4 code verifier ran `head -c 600
     results/external/ledger.jsonl` in worktree agent-af9e20f22692d5983, which printed one RQ3X_Y16 row (seed 2022,
     australian_demand_weekly_short, config p16s16l1h4d16f2r2n0i) with its best validation MSE, best epoch and
     per-epoch times. Nothing was computed, compared or selected from it.
  The verifier of final_v2 searched every Claude transcript on this Mac modified since 8 Dec, counting matches and
  printing no value, and found no other display. The owner states that, to her knowledge, no other XT s296, RQ3X or
  later value was displayed to anyone, on this or any other machine, before this commit.
* Unattributed commits and pushes, disclosed. At 04:57 to 04:59 ET on 11 Dec 2026 three commits on main, d41dee33,
  fd0fc8b8 and 95ec4585, were made under the owner's identity by a tool that is not this project's loop, and each was
  pushed at once (local reflog of origin/main: "update by push" at 04:57:50, 04:58:10 and 04:59:23 ET), moving
  origin/main from 616bf639 to 95ec4585 and so publishing the 107 commits made on main since 5 Dec. They touched only
  results/zaratan/arch-20261209-233250-rq3x-pt42-short/ (job files, five Slurm logs, and RQ3X_PT42 records and
  per-window files of australian_demand_weekly_short, electricity_daily_short, exchange_daily_short,
  jena_roof_weekly_short and nn5_daily_short), caught one rsync temporary file and removed it; nothing in
  results/ledger.jsonl, prereg/, scripts/, leaguetst/ or docs/ changed. No value is known to have been displayed.
  nn5_daily_short is an RL-held-out stage H task: its records are now on the remote although
  results/rq3x/heldout_release.json does not exist; A40 forbids displaying them, not committing them, and nobody
  reads them before the release file exists. The tool had write access to the checkout, where the full ETTh1 and ILI
  CSVs are readable until K0 (caveat C10); nothing indicates that it read them and results/test_access.log does not
  exist, but a direct read of a file would not be logged. The owner was asked to stop any auto-commit tool
  (docs/STATE.md, 11 Dec; docs/ISSUES.md, 11 Dec).
* Gate G3 and the test run. G3 fails on main, and eval_test.py's preflight runs G3, so the evaluation would be refused
  before any test row is read (docs/ISSUES.md, 11 Dec 2026; verifier of final_v2, F0). The cause is a false positive of
  the E0-locked append-only check on the 3 Dec ledger merge e95a516e; no ledger row was lost or edited. This addendum
  changes no locked file and no gate. scripts/owner_test_run.sh is not run until Amendment A44 is committed, its code
  and successor lock are verified, the critic accepts it, and its dry preflight reports no problem. RQ3C's gates, run
  by the verifier at 7e0f5c41 with this package in place: G1, G2, G4, G5 and G6 PASS; G3 FAIL for that reason.
* scripts/report.py's test section is re-pointed to final_v2 on a branch (e6d0e338, with the critic's revisions); it
  is merged only after its verifier and critic, and before any test value is rendered.
* Disclosure: written 11 Dec 2026, before any test row. RQ3C's validation values were read on 3 Dec (addendum 4 says
  so); nothing here depends on them, as addendum 1 fixed that final_v2 is built whatever they show.
```

If the owner knows the tool's name, she adds "The tool was <name>." at the end of the "Unattributed commits" bullet. No other change is allowed without a critic re-read.

**T1-R. Phase 0 bullet if the owner registers the rule:**

```
* Phase 0's 5% rule (addendum 4, note): registered here, before any test row. The rule is the block of
  docs/RQ3_test_plan_2026-12-03.md section 2 that begins "Secondary magnitude test, per dataset." and ends "0.917
  (ETTh1) and 0.912 (ILI)." (that file at this commit: sha256
  f75b5fbb4f84ed3aff389de92f440f4d8584809eddb6f00fe95cdc20f72d96b8, git blob
  6e1f85b9a687a3bd59eda1c6eeca1ca27e75110f), applied to final_v2's two comparisons and computed by
  scripts/ratio_test.py (digest above). The claim for a dataset is the field holm_claims.<comparison>.claimed of
  results/final/test_final_v2_ratio.json: true only when the upper end of the ratio's interval at level
  1 - 0.05/2 = 0.975 (holm_claims.<comparison>.high) lies below 0.95. The field primary.<comparison>.more_than_5pct_lower
  and the line "more than 5% lower:" that ratio_test.py prints come from the 95% interval; they are not the claim and
  are never quoted. The 95% interval (primary.<comparison>.low and .high) is reported beside the claim. Wording, from
  section 6 of that file, with the primary as a gate: when the dataset's primary comparison is significant after Holm
  and holm_claims.<comparison>.claimed is true, "more than 5% lower test MSE than PatchTST/42 (registered
  secondary)"; when the primary is significant after Holm and the claim is false, "lower test MSE than PatchTST/42; the
  5% margin is not shown"; when the primary is not significant after Holm, the dataset is reported as not lower, with
  the validation-to-test rank check beside it, and the claim field is not quoted. The rule's own disclosure stands:
  the threshold was chosen on 3 Dec 2026 after the E6 arms' validation means were seen, and before any test row
  existed. scripts/report.py's PHASE0_REGISTERED is set to True in the same commit as the report code.
```

**T1-N. Phase 0 bullet if the owner does not register it:**

```
* Phase 0's 5% rule (addendum 4, note): not registered. The owner decided on 11 Dec 2026, before any test row, not to
  register it. By addendum 4, note, the fields primary.<comparison>.more_than_5pct_lower and
  holm_claims.<comparison>.claimed of results/final/test_final_v2_ratio.json, and the line "more than 5% lower:" that
  scripts/ratio_test.py prints, are never quoted; the primary ratios table_best / PatchTST/42 are reported as
  descriptive 95% intervals only (primary.<comparison>.ratio, .low and .high), and no sentence about a 5% margin is
  written. scripts/owner_test_run.sh runs ratio_test.py unchanged.
```

#### T2. STATE entry (top of the 11 Dec entry, same commit as T1)

```
* final_v2 committed with A35 addendum 5: fallback passed; final_v2 is built (A35 addendum 1). final_v1 withdrawn;
  RQ3X stage T open. Phase 0's 5% rule: <registered | not registered> (A35 addendum 5). RQ3C gates (verifier of
  final_v2, at 7e0f5c41 with the package in place): G1, G2, G4, G5 and G6 PASS; G3 FAIL, the false positive on the
  3 Dec ledger merge (ISSUES, 11 Dec). The test run waits for A44, its verifier, its critic and its dry preflight.
  The unattributed commits of 04:57 to 04:59 ET were also pushed (ISSUES, 11 Dec; A35 addendum 5).
```

The owner keeps one of the two words in angle brackets and deletes the brackets.

#### T3. Amendment A44 (end of docs/PLAN.md)

```
## Amendment A44 (11 Dec 2026, before any test row: G3's append-only check reads merges by their parents; one E0-locked file changes under a successor lock)

* Problem (docs/ISSUES.md, 11 Dec 2026; verifier of final_v2, F0). leaguetst/eval/integrity.append_only_problems,
  locked by E0 on 23 Nov (prereg/e0_lock.json, commit 7504b33e, sha256
  94968c62720211c03a15a502aa4ea2391c3b7515d3dd6169e5a029bd3326819b), walks `git log --reverse -- <file>` as one line
  and requires each version to start with the one listed before it. On 3 Dec IS1's picks (d5b69589) and RQ3C's record
  (e99c797d) appended to results/ledger.jsonl from the same parent version, and the merge e95a516e holds IS1's version
  followed by RQ3C's rows. The walk reports "lost or changed lines" in e99c797d and e95a516e. No row was lost or
  edited: each one-parent commit extends its parent, the merge holds one parent's version followed by exactly the
  other parent's new rows, every committed version is contained in HEAD's ledger, and HEAD has no duplicate row.
  e95a516e has been on origin/main since 5 Dec at the latest, so history is not rewritten, and eval_test.py's preflight
  runs G3, so the registered evaluation would be refused before any test row is read.
* The same walk has a false negative: it follows only the parent that a merge equals, so a merge that keeps one side's
  file (`git merge -s ours`) drops the other branch's committed rows without a report. The critic reproduced the false
  positive and the false negative on synthetic repositories (docs/verdicts/final_v2.md).
* Remedy. Exactly one locked file changes: leaguetst/eval/integrity.py, replaced by the critic's text of 11 Dec 2026
  (docs/verdicts/final_v2.md, appendix A44-code; sha256 211a911c9da913927da2ce5ff3016a1c9006500e64aa54cb88ae0481c05a3068
  when copied byte for byte).
  1. append_only_problems checks every commit reachable from HEAD whose version differs from a parent's against its own
     parents: a one-parent commit must start with its parent's version; a two-parent merge must hold one parent's
     version followed by exactly the lines of the other parent that the first does not hold, in that parent's order
     (nothing dropped, edited, added or repeated); a merge with more parents that changes the file, and any deletion,
     is a problem; the working copy must start with HEAD's version.
  2. A successor lock, prereg/e0_lock_v2.json, written once by the owner with integrity.write_successor_lock after the
     A44 code is merged, and committed alone. It names prereg/e0_lock.json by its sha256, covers exactly its 15 files,
     and changes no digest but integrity.py's. G3 checks every locked file against the successor and still requires
     prereg/e0_lock.json to be committed once and unchanged, the successor to be committed once and unchanged, and HEAD
     to contain origin/main. A later change to integrity.py breaks the successor lock.
  scripts/eval_test.py, scripts/prereg.py, leaguetst/eval/{stats,metrics,numpy_model,rescore}.py, leaguetst/data/ and
  data/trainval/MANIFEST.json do not change: no number of the test evaluation depends on this amendment.
* Tests: tests/test_integrity_merge.py (new; appendix A44-tests). Merges that keep both sides, in either order, pass;
  merges that drop, edit, add, repeat or reorder a line fail; `-s ours` fails; truncation on a side branch fails; a
  three-parent merge that changes the file fails; the successor lock releases only integrity.py, is written once, and
  fails on an edit of another locked file, a second edit of integrity.py, a rewrite of the successor, a successor that
  changes another digest, and an edit of the original lock; the writer refuses when another locked file moved.
  tests/test_e0.py is not changed and its four append-only attacks still fail.
* Order, before any test row is read: (1) this text committed; (2) the code and tests on a branch, the verifier's pass
  (a to d below), the merge; (3) prereg/e0_lock_v2.json written by the owner and committed alone; (4) the verifier's
  checks on main (a to e below); (5) the critic's ACCEPT appended to docs/verdicts/final_v2.md; (6) the owner's push,
  so that the successor lock is anchored on origin/main; (7) the owner runs the dry preflight (e) immediately before
  scripts/owner_test_run.sh, which is unchanged.
* Verifier (independent; its own code for every check):
  a. among the 15 locked files only leaguetst/eval/integrity.py differs from prereg/e0_lock.json, and its text equals
     appendix A44-code; the successor's other 14 digests equal the original lock's;
  b. its own parent-by-parent walk of results/ledger.jsonl and results/test_access.log finds no lost, edited or added
     line at any commit, and HEAD's ledger has no duplicate row;
  c. the E0 version of append_only_problems (`git show 7504b33e:leaguetst/eval/integrity.py`, imported from a scratch
     path) on the same HEAD reports exactly the two problems at e99c797d and e95a516e and nothing else; the A44 version
     reports none;
  d. `python -m leaguetst.eval.integrity` prints "G3 clean" and both locks; the full pytest suite passes; gates G1 to G6
     pass for RQ3C and for E6;
  e. the dry preflight: eval_test.preflight called directly on prereg/final_v2.json (re-scoring all 408 runs on the
     validation windows; no vault, no test row) returns no problem; its output is committed as
     results/verify/final_v2/dry_preflight.txt; results/test_access.log does not exist before or after.
* If owner_test_run.sh's step 7 nevertheless refuses: no test row has been read and no access line written; the vault
  holds the two CSVs. The owner commits results/logs/test_run_status.txt with the message "K0 done; evaluation refused
  before any test access: <the printed problems>", logs the problems in docs/ISSUES.md, and runs nothing else until a
  dated note reviewed by the critic; a re-run attaches the existing vault.
* If G3, the gates or the dry preflight report any problem after step (3), the test does not run: docs/BLOCKED.md is
  written (CLAUDE.md: a gate failing twice on the same item) and the owner decides what follows.
* Cost, stated: prereg/e0_lock.json no longer means "no test-time file changed after 23 Nov"; with
  prereg/e0_lock_v2.json it means "one file, the G3 check, changed once, on 11 Dec 2026, before any test row, with its
  old and new digests recorded". The change was written after the false positive was found and after every validation
  value was known; it decides whether the evaluation may start, never what it computes. The prereg's own protections
  are untouched: every checkpoint digest, and every registered validation MSE re-scored within 1e-6.
* Written 11 Dec 2026 by the critic, before any test row and before any RQ3X stage T value was displayed; the owner
  commits it unchanged.
```

#### T4. ISSUES row (append to docs/ISSUES.md)

```
| 2026-12-11 | Pushes by an unidentified tool, disclosed (critic of final_v2). The local reflog of refs/remotes/origin/main shows "update by push" at 04:57:50, 04:58:10 and 04:59:23 ET on 11 Dec, right after the three unattributed commits d41dee33, fd0fc8b8 and 95ec4585, moving origin/main from 616bf639 (5 Dec) to 95ec4585 and so publishing the 107 commits made on main since 5 Dec. CLAUDE.md rule 7: only the owner pushes. The commits touched only results/zaratan/arch-20261209-233250-rq3x-pt42-short/ (five short tasks, nn5_daily_short among them, an RL-held-out stage H task whose release file does not exist). No value is known to have been displayed. Disclosed in A35 addendum 5. The owner states whether she or a tool of hers pushed and names the tool if known. | open (owner) |
```

#### T5. Dry preflight (A44 step e; the verifier, then the owner, from the repository root)

```
mkdir -p results/verify/final_v2
.venv/bin/python -B - <<'EOF' | tee results/verify/final_v2/dry_preflight.txt
import json
import sys
from pathlib import Path

root = Path.cwd()
sys.path[:0] = [str(root), str(root / "scripts")]
import eval_test  # preflight only: no vault, no test row, no access line

prereg = json.loads((root / "prereg" / "final_v2.json").read_text())
problems = eval_test.preflight(prereg, root, root / "data" / "trainval")
print(f"dry preflight of prereg/final_v2.json ({sum(len(a['runs']) for a in prereg['arms'])} runs): eval_test.preflight only")
print("\n".join(problems) if problems else "no problem")
EOF
test ! -e results/test_access.log && echo "no test access log"
```

The last line must print "no test access log". The output file must end "no problem". Commit it.

#### T6. Optional change to owner_test_run.sh (not recommended; only if the owner rejects T5)

Insert after line 46 (the `fi` that closes the access-log refusal):

```
"$PY" - <<'EOF'
import json
import sys
from pathlib import Path
sys.path[:0] = [".", "scripts"]
import eval_test
problems = eval_test.preflight(json.loads(Path("prereg/final_v2.json").read_text()), Path.cwd().resolve(), Path("data/trainval"))
if problems:
    sys.exit("refused before K0 and before any test access:\n  " + "\n  ".join(problems))
print("preflight clean before K0")
EOF
```

If this change is made, the following all happen before any test row:
- the new digest is appended to docs/rq3c.sha256;
- a dated note naming c199711d as replaced is added to A44;
- the verifier re-hashes the file;
- this critic re-reads it.

#### A1. Wording for the test reading (adds to the RQ3C critic's lists, which stand)

Allowed, labelled as stated, and only after both markers of the reading concerned:
- **Only in outcome (a), when the interval lies entirely above zero:** "In this branch the descriptive table_best minus RevIN-off interval lies entirely above zero: on the test split PatchTST/42's shape with instance normalisation off had the lower four-horizon mean test MSE of the two (descriptive and cross-device, A10G against MIG slices; no test of this direction was registered)."
- "RQ3C's H1 was tested once, as a secondary with an uncorrected one-sided p; it is not among the Holm-corrected primaries."
- **Phase 0 unregistered:** "The table_best / PatchTST/42 ratios are descriptive 95% intervals; no 5% rule was registered before the test."

Never write:
- "RevIN-off PatchTST/42 beats (outperforms, is better than) table_best"; "the search found nothing"; "the searched shape hurts (adds nothing)"; "normalisation is all that matters".
- Any p or "significant" for table_best minus RevIN-off; "significant" for RQ3C's H1.
- Any combination of A23's twin result and RQ3C's result into a normalisation effect and a shape effect, in a table or a sentence.
- primary.<c>.more_than_5pct_lower in any case. holm_claims.<c>.claimed unless T1-R is committed and the primary gate holds.
- Any RQ3C or E6 test value in the deck or report before its markers exist, unless it is labelled "pending verifier re-score".

---

### Verification of the proposed code (scratch only)

- **G3 code (appendix A44-code), in a shared sparse clone at ec47323b:**
  - with the A44 file in place and no successor lock, G3 reports only "changed since the lock: leaguetst/eval/integrity.py";
  - after write_successor_lock and its own commit, it reports "G3 clean" with both locks in the note (the successor "not yet on origin/main");
  - tampering cases all fail G3: a second edit of integrity.py, a rewritten successor that releases stats.py, an edit of stats.py, and an edit of the original lock;
  - the writer refuses when prereg.py has moved;
  - tests/test_integrity_merge.py (18 tests) and tests/test_e0.py's four append-only attacks pass.
- **The comparison of the two checks:**
  - the locked function, read-only on main, gives exactly ['…lost or changed lines in e99c797d', '…in e95a516e'];
  - the A44 function gives none on either file in 2.4 s over 453 commits;
  - on synthetic repositories, the locked function flags the 3 Dec shape and passes `-s ours`, and the A44 function does the reverse.
- **Report code (appendix R), in a shared sparse clone at e6d0e338:**
  - tests/test_report_test_section.py passes (30 tests), and so does tests/test_rq3x_analysis.py;
  - the eight other test files that import report.py pass with the patch (pytest exit 0). One test was deselected: test_committed_registration_matches_its_builder in tests/test_e4b_analysis.py, which needs docs/e4b_registration.json, a file the sparse clone does not hold;
  - a synthetic rendering shows the pending label under the RQ3C heading, "withheld" in the Holm column, the twin decision withheld, the descriptive Phase 0 table, and no table_best column in the RQ3C per-horizon table.

---

### Appendix A44-code: leaguetst/eval/integrity.py, full replacement (sha256 211a911c9da913927da2ce5ff3016a1c9006500e64aa54cb88ae0481c05a3068 with a final newline)

```python
"""Checks behind gate G3: the test log, the ledger and the E0 lock.

This module is itself in LOCKED_FILES, so the list of locked files and the
checks cannot be weakened without breaking the lock. A lock rewritten by
amending its own commit cannot be seen from inside the repository; the
lock digest printed here is also given to the owner, whose push anchors it.

Amendment A44 (11 Dec 2026, before any test row): the append-only check
compares every commit with its own parents instead of walking the history
as one line, so a merge of two branches that both appended (the 3 Dec ledger
merge e95a516e) is read correctly, and a merge that drops a branch's lines
is caught. This file is the only locked file A44 changed. prereg/e0_lock.json
stays as written; prereg/e0_lock_v2.json, written once, records this file's
new digest and every other locked file's digest unchanged from it.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = "prereg/e0_lock.json"
SUCCESSOR_LOCK = "prereg/e0_lock_v2.json"
SUCCESSOR_MAY_CHANGE = ("leaguetst/eval/integrity.py",)  # A44: the only file whose digest the successor may change
APPEND_ONLY = ("results/ledger.jsonl", "results/test_access.log")
LOCKED_FILES = (
    "leaguetst/__init__.py",
    "leaguetst/data/__init__.py",
    "leaguetst/data/loaders.py",
    "leaguetst/eval/__init__.py",
    "leaguetst/data/datasets.py",
    "leaguetst/data/trainval.py",
    "leaguetst/data/test_split.py",
    "data/trainval/MANIFEST.json",
    "leaguetst/eval/integrity.py",
    "leaguetst/eval/metrics.py",
    "leaguetst/eval/numpy_model.py",
    "leaguetst/eval/rescore.py",
    "leaguetst/eval/stats.py",
    "scripts/eval_test.py",
    "scripts/prereg.py",
)


def _git(*args: str, root: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True)


def committed_clean(rel: str, root: Path = ROOT) -> bool:
    return _git("ls-files", "--error-unmatch", rel, root=root).returncode == 0 and \
        _git("diff", "--quiet", "HEAD", "--", rel, root=root).returncode == 0


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _blobs(commits: list[str], rel: str, root: Path) -> dict[str, str | None]:
    """The blob id of ``rel`` in every commit (None where the commit has no such file), from one git call."""
    if not commits:
        return {}
    out = subprocess.run(["git", "cat-file", "--batch-check=%(objectname) %(objecttype)"], cwd=root,
                         input="".join(f"{c}:{rel}\n" for c in commits).encode(), capture_output=True).stdout
    lines = out.decode().splitlines()
    if len(lines) != len(commits):
        raise RuntimeError(f"git cat-file answered {len(lines)} of {len(commits)} queries for {rel}")
    found: dict[str, str | None] = {}
    for commit, line in zip(commits, lines):
        name, _, kind = line.partition(" ")
        found[commit] = name if kind == "blob" else None
    return found


def merge_keeps_both(merged: bytes, parents: list[bytes]) -> bool:
    """A two-parent merge of an append-only file holds one parent's version, then exactly the lines of the
    other parent that the first does not hold, in the other parent's order: nothing dropped, edited, added
    or repeated. Any other merge (three or more parents included) fails."""
    if len(parents) != 2:
        return False
    for first, other in ((parents[0], parents[1]), (parents[1], parents[0])):
        if not merged.startswith(first):
            continue
        held = Counter(first.splitlines(keepends=True))
        rest = []
        for line in other.splitlines(keepends=True):
            if held[line]:
                held[line] -= 1
            else:
                rest.append(line)
        if merged[len(first):] == b"".join(rest):
            return True
    return False


def append_only_problems(rel: str, root: Path = ROOT) -> list[str]:
    """Every commit reachable from HEAD whose version of ``rel`` differs from a parent's is checked against
    its own parents: a one-parent commit must start with its parent's version (a root commit may create the
    file), a two-parent merge must pass merge_keeps_both, and no commit may delete the file. The working copy
    must start with HEAD's version. The order in which branches were committed does not matter."""
    listed = _git("rev-list", "--topo-order", "--reverse", "--parents", "HEAD", root=root)
    graph = [line.split() for line in listed.stdout.decode().splitlines()]
    blobs = _blobs([commit for commit, *_ in graph], rel, root)
    cache: dict[str, bytes] = {}

    def content(blob: str | None) -> bytes:
        if blob is None:
            return b""
        if blob not in cache:
            shown = _git("cat-file", "blob", blob, root=root)
            if shown.returncode != 0:
                raise RuntimeError(f"cannot read blob {blob} of {rel}")
            cache[blob] = shown.stdout
        return cache[blob]

    problems = []
    for commit, *parents in graph:
        mine, theirs = blobs[commit], [blobs[p] for p in parents]
        if theirs and all(mine == blob for blob in theirs):
            continue
        if mine is None:
            if any(blob is not None for blob in theirs):
                problems.append(f"{rel} was deleted in {commit[:8]}")
            continue
        if len(parents) <= 1:
            if not content(mine).startswith(content(theirs[0] if theirs else None)):
                problems.append(f"{rel} lost or changed lines in {commit[:8]}")
        elif not merge_keeps_both(content(mine), [content(blob) for blob in theirs]):
            problems.append(f"{rel} lost, changed or added lines in merge {commit[:8]}")
    head = _git("rev-parse", "--verify", "-q", "HEAD", root=root).stdout.decode().strip()
    last = blobs.get(head)
    path = root / rel
    if last is not None:
        if not path.exists():
            problems.append(f"{rel} is missing from the working tree")
        elif not path.read_bytes().startswith(content(last)):
            problems.append(f"{rel} lost or changed lines since the last commit")
    return problems


def _written_once(rel: str, root: Path) -> list[str]:
    history = _git("log", "--format=%H", "--", rel, root=root).stdout.decode().split()
    return [] if len(history) == 1 else [f"{rel} was changed after it was written ({len(history)} commits)"]


def successor_problems(original: dict, root: Path = ROOT) -> tuple[list[str], dict | None]:
    """Problems with prereg/e0_lock_v2.json, and its files when it exists. It is written once; it names the
    original lock by digest; it covers exactly the original's files; and it changes no digest but those in
    SUCCESSOR_MAY_CHANGE."""
    path = root / SUCCESSOR_LOCK
    if not path.exists():
        return [], None
    problems = []
    if not committed_clean(SUCCESSOR_LOCK, root):
        problems.append(f"{SUCCESSOR_LOCK} is not committed unchanged")
    problems += _written_once(SUCCESSOR_LOCK, root)
    successor = json.loads(path.read_text())
    if successor.get("supersedes") != {"path": LOCK, "sha256": sha(root / LOCK)}:
        problems.append(f"{SUCCESSOR_LOCK} does not name {LOCK} by its digest")
    files = successor.get("files", {})
    if set(files) != set(original):
        problems.append(f"{SUCCESSOR_LOCK} does not cover exactly the files of {LOCK}")
    moved = sorted(f for f in original if f in files and files[f] != original[f] and f not in SUCCESSOR_MAY_CHANGE)
    if moved:
        problems.append(f"{SUCCESSOR_LOCK} changes the digest of: " + ", ".join(moved))
    return problems, files


def g3_problems(root: Path = ROOT) -> tuple[list[str], str]:
    """Problems found, and a note with the lock digests and whether the remote holds them."""
    problems: list[str] = []
    for rel in APPEND_ONLY:
        problems += append_only_problems(rel, root)
    log = root / "results" / "test_access.log"
    if log.exists():
        if not committed_clean("results/test_access.log", root):
            problems.append("results/test_access.log has uncommitted changes")
        for line in log.read_text().splitlines():
            if line.strip():
                prereg = json.loads(line).get("prereg", "")
                if not committed_clean(f"prereg/{prereg}.json", root):
                    problems.append(f"test access for {prereg!r} without a committed prereg file")
    lock_path = root / LOCK
    note = ""
    if not lock_path.exists() or not committed_clean(LOCK, root):
        problems.append(f"{LOCK} is missing or not committed unchanged")
        return problems, note
    history = _git("log", "--format=%H", "--", LOCK, root=root).stdout.decode().split()
    if len(history) != 1:
        problems.append(f"{LOCK} was changed after it was written ({len(history)} commits)")
    files = json.loads(lock_path.read_text())["files"]
    successor, successor_files = successor_problems(files, root)
    problems += successor
    effective = successor_files if successor_files is not None and not successor else files
    missing = [f for f in LOCKED_FILES if f not in files]
    # Every file the committed lock names is checked, so shortening the list
    # in this module cannot release a file.
    covered = sorted(set(files) | set(LOCKED_FILES))
    changed = [f for f in covered if f in effective and (not (root / f).exists() or sha(root / f) != effective[f])]
    if missing:
        problems.append("not covered by the lock: " + ", ".join(missing))
    if changed:
        problems.append("changed since the lock: " + ", ".join(changed))
    has_remote = _git("rev-parse", "--verify", "-q", "origin/main", root=root).returncode == 0
    if has_remote and _git("merge-base", "--is-ancestor", "origin/main", "HEAD", root=root).returncode != 0:
        problems.append("HEAD does not contain origin/main: pushed history was rewritten")

    def anchor(rel: str) -> str:
        commits = _git("log", "--format=%H", "--", rel, root=root).stdout.decode().split()
        anchored = bool(commits) and has_remote and \
            _git("merge-base", "--is-ancestor", commits[-1], "origin/main", root=root).returncode == 0
        return f"lock {sha(root / rel)[:16]} in commit {commits[-1][:8] if commits else '?'}, " + \
            ("anchored on origin/main" if anchored else "not yet on origin/main (the owner's push anchors it)")

    note = anchor(LOCK) + ("; successor " + anchor(SUCCESSOR_LOCK) if successor_files is not None else "")
    return problems, note


def write_lock(root: Path = ROOT) -> Path:
    path = root / LOCK
    if path.exists():
        raise FileExistsError(f"{path} exists; the lock is written once")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"files": {f: sha(root / f) for f in LOCKED_FILES}}, indent=2, sort_keys=True) + "\n")
    return path


def write_successor_lock(root: Path = ROOT) -> Path:
    """A44: written once, by the owner, after this file's A44 version is committed. Refuses unless every
    locked file other than those in SUCCESSOR_MAY_CHANGE still has its original digest."""
    path = root / SUCCESSOR_LOCK
    if path.exists():
        raise FileExistsError(f"{path} exists; the successor lock is written once")
    original = json.loads((root / LOCK).read_text())["files"]
    current = {f: sha(root / f) for f in original}
    moved = sorted(f for f in original if current[f] != original[f] and f not in SUCCESSOR_MAY_CHANGE)
    if moved:
        raise ValueError("locked files changed outside A44: " + ", ".join(moved))
    record = {"amendment": "A44 (docs/PLAN.md, 11 Dec 2026)", "supersedes": {"path": LOCK, "sha256": sha(root / LOCK)},
              "changed": {f: {"from": original[f], "to": current[f]} for f in SUCCESSOR_MAY_CHANGE
                          if current[f] != original[f]},
              "files": current}
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


if __name__ == "__main__":
    found, note = g3_problems(ROOT)
    print("\n".join(found) if found else "G3 clean")
    print(note)
    raise SystemExit(1 if found else 0)
```

### Appendix A44-tests: tests/test_integrity_merge.py, new file (sha256 5a98112aada3298b2b61040d5ce195737da02db03a3c1e9dd7181c526656f76f)

```python
"""A44: G3's append-only check reads merges by their parents, and the successor lock (no test split involved)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.eval import integrity  # noqa: E402

REL = "results/ledger.jsonl"


def _repo(path: Path):
    def git(*args: str, date: str | None = None) -> None:
        env = {**os.environ, "GIT_AUTHOR_NAME": "unit", "GIT_AUTHOR_EMAIL": "unit@example.com",
               "GIT_COMMITTER_NAME": "unit", "GIT_COMMITTER_EMAIL": "unit@example.com"}
        if date:
            env.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
        subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=path, check=True, capture_output=True, env=env)

    git("init", "-q", "-b", "main")
    ledger = path / REL
    ledger.parent.mkdir(parents=True)
    ledger.write_text("a\n")
    git("add", REL)
    git("commit", "-q", "-m", "base", date="2026-12-03T10:00:00")
    return git, ledger


def _merge(path: Path, merged: str | None, side: str = "b\n", main: str = "c\n", ours: bool = False) -> list[str]:
    """A side branch and main each append after the base; the side commit is the earlier one, as IS1's was."""
    git, ledger = _repo(path)
    git("checkout", "-q", "-b", "side")
    ledger.write_text("a\n" + side)
    git("commit", "-q", "-am", "side", date="2026-12-03T11:00:00")
    git("checkout", "-q", "main")
    if ours:
        (path / "other.txt").write_text("x")
        git("add", "other.txt")
        git("commit", "-q", "-m", "main", date="2026-12-03T12:00:00")
        subprocess.run(["git", "merge", "-q", "--no-ff", "--no-commit", "-s", "ours", "side"], cwd=path, capture_output=True)
    else:
        ledger.write_text("a\n" + main)
        git("commit", "-q", "-am", "main", date="2026-12-03T12:00:00")
        subprocess.run(["git", "merge", "-q", "--no-ff", "--no-commit", "side"], cwd=path, capture_output=True)
        ledger.write_text(merged)
        git("add", REL)
    git("commit", "-q", "-m", "merge", date="2026-12-03T13:00:00")
    return integrity.append_only_problems(REL, path)


@pytest.mark.parametrize("merged", ["a\nb\nc\n", "a\nc\nb\n"], ids=["side_first_as_on_3_dec", "main_first"])
def test_a_merge_that_keeps_both_branches_appends_is_clean(tmp_path, merged):
    assert _merge(tmp_path, merged) == []


@pytest.mark.parametrize("merged", ["a\nc\n", "a\nb\n", "a\nb\nC\n", "a\nb\nc\nd\n", "a\nb\nc\nc\n", "b\na\nc\n"],
                         ids=["drops_side_line", "drops_main_line", "edits_line", "adds_line", "repeats_line",
                              "reorders_base"])
def test_a_merge_that_drops_edits_adds_or_repeats_a_line_is_caught(tmp_path, merged):
    found = _merge(tmp_path, merged)
    assert found and all("in merge" in p for p in found)


def test_a_merge_that_keeps_only_one_side_is_caught(tmp_path):
    # The check locked on 23 Nov followed only the parent the merge equals and passed this.
    assert _merge(tmp_path, None, ours=True)


def test_truncation_on_a_side_branch_is_caught_even_if_the_merge_restores_it(tmp_path):
    git, ledger = _repo(tmp_path)
    ledger.write_text("a\nb\n")
    git("commit", "-q", "-am", "two")
    git("checkout", "-q", "-b", "side")
    ledger.write_text("a\n")
    git("commit", "-q", "-am", "truncate")
    git("checkout", "-q", "main")
    ledger.write_text("a\nb\nc\n")
    git("commit", "-q", "-am", "main")
    subprocess.run(["git", "merge", "-q", "--no-ff", "--no-commit", "side"], cwd=tmp_path, capture_output=True)
    ledger.write_text("a\nb\nc\n")
    git("add", REL)
    git("commit", "-q", "-m", "merge")
    assert any("lost or changed lines in" in p for p in integrity.append_only_problems(REL, tmp_path))


def test_a_three_parent_merge_that_changes_the_file_is_caught():
    assert not integrity.merge_keeps_both(b"a\nb\nc\nd\n", [b"a\nb\n", b"a\nc\n", b"a\nd\n"])


def _locked_repo(tmp_path: Path):
    """A repository holding every locked file and the original lock, committed once."""
    git, _ = _repo(tmp_path)
    for rel in integrity.LOCKED_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{rel}\n")
    integrity.write_lock(tmp_path)
    git("add", "-A")
    git("commit", "-q", "-m", "E0 lock")
    return git


def test_the_successor_lock_releases_only_integrity_py(tmp_path):
    git = _locked_repo(tmp_path)
    assert integrity.g3_problems(tmp_path)[0] == []
    (tmp_path / "leaguetst/eval/integrity.py").write_text("A44 version\n")
    git("commit", "-q", "-am", "A44 code")
    assert integrity.g3_problems(tmp_path)[0] == ["changed since the lock: leaguetst/eval/integrity.py"]
    integrity.write_successor_lock(tmp_path)
    with pytest.raises(FileExistsError):
        integrity.write_successor_lock(tmp_path)
    git("add", integrity.SUCCESSOR_LOCK)
    git("commit", "-q", "-m", "successor lock")
    problems, note = integrity.g3_problems(tmp_path)
    assert problems == [] and "successor lock" in note
    record = json.loads((tmp_path / integrity.SUCCESSOR_LOCK).read_text())
    original = json.loads((tmp_path / integrity.LOCK).read_text())["files"]
    assert set(record["changed"]) == {"leaguetst/eval/integrity.py"}
    assert {f: d for f, d in record["files"].items() if f != "leaguetst/eval/integrity.py"} == \
        {f: d for f, d in original.items() if f != "leaguetst/eval/integrity.py"}


@pytest.mark.parametrize("attack", ["edit_another_locked_file", "edit_integrity_again", "rewrite_successor",
                                    "release_a_file_in_successor", "edit_original_lock"])
def test_the_successor_lock_resists_tampering(tmp_path, attack):
    git = _locked_repo(tmp_path)
    (tmp_path / "leaguetst/eval/integrity.py").write_text("A44 version\n")
    git("commit", "-q", "-am", "A44 code")
    integrity.write_successor_lock(tmp_path)
    git("add", integrity.SUCCESSOR_LOCK)
    git("commit", "-q", "-m", "successor lock")
    successor = tmp_path / integrity.SUCCESSOR_LOCK
    if attack == "edit_another_locked_file":
        (tmp_path / "leaguetst/eval/stats.py").write_text("changed\n")
    elif attack == "edit_integrity_again":
        (tmp_path / "leaguetst/eval/integrity.py").write_text("A44 version, edited\n")
    elif attack == "rewrite_successor":
        record = json.loads(successor.read_text())
        record["amendment"] = "other"
        successor.write_text(json.dumps(record))
    elif attack == "release_a_file_in_successor":
        record = json.loads(successor.read_text())
        record["files"]["leaguetst/eval/stats.py"] = "0" * 64
        successor.write_text(json.dumps(record))
    else:
        (tmp_path / integrity.LOCK).write_text((tmp_path / integrity.LOCK).read_text() + " ")
    git("commit", "-q", "-am", attack)
    assert integrity.g3_problems(tmp_path)[0]


def test_the_successor_writer_refuses_when_another_locked_file_moved(tmp_path):
    _locked_repo(tmp_path)
    (tmp_path / "scripts/prereg.py").write_text("changed\n")
    with pytest.raises(ValueError, match="scripts/prereg.py"):
        integrity.write_successor_lock(tmp_path)
```

### Appendix R-code: scripts/report.py, on top of e6d0e338 (`git apply`)

```diff
diff --git a/scripts/report.py b/scripts/report.py
index 746f44b6..167100a2 100644
--- a/scripts/report.py
+++ b/scripts/report.py
@@ -1458,20 +1458,35 @@ RQ3C_OUTCOMES = {
 """A35 addendum 1, Outcomes (blocking 3), verbatim; addendum 4 leaves this wording unchanged."""
 RQ3C_RESTRICTION = 'None of these licenses "the architecture contributes" or "the architecture claim rests on ILI".'
 """A35 addendum 1, Outcomes (blocking 3), verbatim."""
+PRIMARY_TEST_VERIFIED = Path("E6") / "test_verified"
+PRIMARY_TEST_CRITIC = Path("E6") / "critic_accept_test"
+"""Markers for the primaries, the rank checks, A23's twin test and the Phase 0 ratios. The verifier writes the first
+after its independent re-score of test_<id>.json, test_<id>_revin_twin.json and test_<id>_ratio.json from the committed
+saved runs (CLAUDE.md rule 6); the owner writes the second after the critic's verdict on the test reading, ending
+"Verdict: ACCEPT", is appended to docs/verdicts/E6.md. Until both exist the values print, labelled pending, and every
+decision (Holm, the A23 twin, the 5% rule) is withheld."""
+PHASE0_REGISTERED = False
+"""A35 addendum 5 registers Phase 0's 5% rule or not (addendum 4, note); tests/test_report_test_section.py checks this
+switch against docs/PLAN.md. False: the primary ratios are descriptive 95% intervals and no 5% field is read."""
 
 
 def registered_test_id(root: Path = ROOT) -> str:
     """The prereg id the test section reads: the id scripts/owner_test_run.sh names (final_v2) once prereg/<id>.json
-    is committed (tracked, the script's own check), else final_v1, the prereg the owner committed on 23 Nov."""
+    is in HEAD and unchanged in the working tree (a staged file is not committed), else final_v1, the prereg the owner
+    committed on 28 Nov. ``root`` must be the repository's top level."""
     script = root / "scripts" / "owner_test_run.sh"
     named = re.search(r'^ID="([^"]+)"', script.read_text(encoding="utf-8"), re.M) if script.exists() else None
     prereg_id = named.group(1) if named else TEST_PREREG
+    rel = f"prereg/{prereg_id}.json"
     try:
-        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", f"prereg/{prereg_id}.json"], cwd=root,
-                                 capture_output=True).returncode == 0
+        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=root, capture_output=True, text=True)
+        at_top = top.returncode == 0 and Path(top.stdout.strip()).resolve() == Path(root).resolve()
+        in_head = subprocess.run(["git", "cat-file", "-e", f"HEAD:{rel}"], cwd=root, capture_output=True).returncode == 0
+        unchanged = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=root,
+                                   capture_output=True).returncode == 0
     except OSError:
-        tracked = False
-    return prereg_id if tracked else "final_v1"
+        at_top = in_head = unchanged = False
+    return prereg_id if at_top and in_head and unchanged else "final_v1"
 
 
 def ledger_cards(rows: list[dict], arm: str) -> str:
@@ -1490,6 +1505,20 @@ def rq3c_relation(interval: dict) -> str:
     return "lies entirely below zero" if interval["high"] < 0 else "lies entirely above zero"
 
 
+def rq3c_mismatch(r: dict) -> str | None:
+    """None when the file's outcome, relation to zero and 'lower' flag follow from its own p and intervals under A35
+    addendum 4; otherwise the line that replaces the outcome, printed whatever the markers say."""
+    o, t, alpha = r["off_minus_bridge"], r["table_best_minus_off"], r["alpha"]
+    p = o["p_one_sided"]
+    expected = "c" if p > alpha else ("b" if t["high"] < 0 else "a")
+    where, lower = rq3c_relation(t), bool(p <= alpha and o["diff"] < 0)
+    if r["outcome"] == expected and t.get("relation_to_zero") == where and bool(o["lower"]) == lower:
+        return None
+    return (f"Outcome withheld: the file gives outcome ({r['outcome']}) with an interval that "
+            f"{t.get('relation_to_zero')} and lower {bool(o['lower'])}, but its own p and interval give ({expected}) "
+            f"with an interval that {where} and lower {lower} under A35 addendum 4; for the verifier and the critic.")
+
+
 def rq3c_test_sentences(r: dict) -> list[str]:
     """The registered sentences: H1's test and its p; then outcome (a), (b) or (c) of A35 addendum 1 with its fixed
     wording, as addendum 4 decides it, and the restriction. The outcome is withheld when the file's branch or relation
@@ -1504,10 +1533,9 @@ def rq3c_test_sentences(r: dict) -> list[str]:
              f"{off} is not shown to be lower than {bridge} (H1 needs one-sided p at most {alpha:g})."))
     expected = "c" if p > alpha else ("b" if t["high"] < 0 else "a")
     where = rq3c_relation(t)
-    if r["outcome"] != expected or t.get("relation_to_zero") != where:
-        return [h1, f"Outcome withheld: the file gives outcome ({r['outcome']}) with an interval that "
-                    f"{t.get('relation_to_zero')}, but its own p and interval give ({expected}) with an interval that "
-                    f"{where} under A35 addendum 4; for the verifier and the critic."]
+    mismatch = rq3c_mismatch(r)
+    if mismatch:
+        return [h1, mismatch]
     interval = (f"the 95% interval of {best} minus {off} {where} ([{t['low']:+.4f}, {t['high']:+.4f}]; descriptive, "
                 "cross-device, with the backend offset beside it in the table above)")
     condition = f"p above {alpha:g}" if expected == "c" else f"p at most {alpha:g} and {interval}"
@@ -1548,12 +1576,17 @@ def rq3c_test_lines(final_dir: Path, prereg_id: str, verify_dir: Path, rows: lis
                "bootstrap with a ratio of means in place of a difference; descriptive, with no threshold claim. "
                f"{best} minus {off} is descriptive and cross-device; beside it, per horizon, the backend offset (bridge "
                "minus E6's PatchTST/42 on the test split, with each E6 run's GPU), which mixes device and job type (A35 "
-               "addendum 1); the validation offset is in the RQ3C validation section. Per-horizon values are "
-               "descriptive, with no per-horizon p.")
+               "addendum 1); the validation offset is the 'bridge minus E6' column of the section 'RQ3C (A35): "
+               "PatchTST/42 with instance norm off, validation only, before the test' and is not set beside test values "
+               "here. Per-horizon values are descriptive, with no per-horizon p. The four ETTh1 cells (PatchTST/42 and "
+               "table_best, each with instance normalisation on and off) are not a factorial design: they differ in "
+               "device, job type and selection (table_best was chosen on the validation windows), and no normalisation "
+               "effect or shape effect is computed from them; table_best's per-horizon test means are in the primary "
+               "table above.")
     if rows is not None:
         caption += (" GPUs (ledger): " + "; ".join(f"{arm} {ledger_cards(rows, arm)}" for arm in (best, off, bridge, base))
                     + "; E6's ETTh1 primary comparison is itself cross-device (A35 addendum 1).")
-    lines += [caption + " Values: " + verified_note(verify_dir / RQ3C_TEST_VERIFIED, "results/verify/RQ3C/") + ".", "",
+    lines += [f"Values: {verified_note(verify_dir / RQ3C_TEST_VERIFIED, 'results/verify/RQ3C/')}.", "", caption, "",
               "| quantity | estimate | 95% interval | one-sided p (uncorrected) |", "|---|---|---|---|",
               f"| H1: {off} minus {bridge}, endpoint | {o['diff']:+.4f} | [{iv['low']:+.4f}, {iv['high']:+.4f}] | "
               f"{fmt_p(o['p_one_sided'])} |",
@@ -1569,18 +1602,60 @@ def rq3c_test_lines(final_dir: Path, prereg_id: str, verify_dir: Path, rows: lis
         x = ratio["extra"][pair]
         lines.append(f"{label} {x['ratio']:.4f} | [{x['low']:.4f}, {x['high']:.4f}] | none (descriptive) |")
     lines += ["", "Per horizon: mean test MSE over seeds (descriptive, no per-horizon p) and the backend offset.", "",
-              f"| T | {best} | {off} | {bridge} | {base} (E6) | bridge minus E6 (backend offset) | E6 {base} GPUs |",
-              "|---|---|---|---|---|---|---|"]
+              f"| T | {off} | {bridge} | {base} (E6) | bridge minus E6 (backend offset) | E6 {base} GPUs |",
+              "|---|---|---|---|---|---|"]
     for h in horizons:
         m, d = r["per_horizon_mean"][str(h)], r["offset_bridge_minus_e6"][str(h)]
         gpus = ", ".join(f"{n} on {g}" for g, n in sorted(d["e6_gpus"].items())) or "no ledger row"
-        lines.append(f"| {h} | {m[best]:.4f} | {m[off]:.4f} | {m[bridge]:.4f} | {m[base]:.4f} | {d['diff']:+.5f} | "
-                     f"{gpus} |")
+        lines.append(f"| {h} | {m[off]:.4f} | {m[bridge]:.4f} | {m[base]:.4f} | {d['diff']:+.5f} | {gpus} |")
+    mismatch = rq3c_mismatch(r)
+    if mismatch:
+        return lines + ["", mismatch]
     if not sentences_released(verify_dir, verify_dir / RQ3C_TEST_VERIFIED, RQ3C_TEST_CRITIC):
         return lines + ["", withheld_note(f"results/verify/{RQ3C_TEST_VERIFIED.as_posix()}", RQ3C_TEST_CRITIC)]
     return lines + [""] + rq3c_test_sentences(r)
 
 
+def ratio_primary_lines(final_dir: Path, prereg_id: str, verify_dir: Path, result: dict) -> list[str]:
+    """Phase 0's primary ratios (scripts/ratio_test.py). Unregistered (A35 addendum 4, note): descriptive 95% intervals
+    only, and neither more_than_5pct_lower nor claimed is read. Registered (A35 addendum 5): the level-0.975 upper end
+    beside them, and the wording of docs/RQ3_test_plan_2026-12-03.md section 6 after both markers, with the primary
+    significant after Holm as a gate."""
+    name = f"test_{prereg_id}_ratio.json"
+    lines = ["", f"Phase 0 ratios, table_best / PatchTST/42 per dataset (scripts/ratio_test.py; results/final/{name}): "
+                 "the mean test MSE over seeds and horizons of table_best over that of PatchTST/42, with the two-level "
+                 "bootstrap of the primaries (seed rows per arm, then one window-block resample of length L + T per "
+                 "horizon shared by both arms; the prereg's resamples and seed), 95% two-sided percentile."]
+    ratio = load(final_dir / name)
+    if not ratio:
+        return lines + ["", f"Not run yet: scripts/ratio_test.py writes results/final/{name}."]
+    primary = ratio.get("primary", {})
+    if not PHASE0_REGISTERED:
+        lines[-1] += (" Descriptive only: Phase 0's 5% rule was not registered before the test (A35 addendum 4, note, "
+                      "and addendum 5), so no threshold reading is made.")
+        lines += ["", "| comparison | ratio | 95% interval |", "|---|---|---|"]
+        return lines + [f"| {c} | {x['ratio']:.4f} | [{x['low']:.4f}, {x['high']:.4f}] |" for c, x in primary.items()]
+    claims = ratio.get("holm_claims", {})
+    lines[-1] += (" Registered secondary (A35 addendum 5): 'more than 5% lower' only when the upper end of the interval "
+                  "at level 1 - 0.05/2 lies below 0.95 and the dataset's primary comparison is significant after Holm.")
+    lines += ["", "| comparison | ratio | 95% interval | upper end at level 0.975 |", "|---|---|---|---|"]
+    lines += [f"| {c} | {x['ratio']:.4f} | [{x['low']:.4f}, {x['high']:.4f}] | {claims[c]['high']:.4f} |"
+              for c, x in primary.items()]
+    if not sentences_released(verify_dir, verify_dir / PRIMARY_TEST_VERIFIED, PRIMARY_TEST_CRITIC):
+        return lines + ["", withheld_note(f"results/verify/{PRIMARY_TEST_VERIFIED.as_posix()}", PRIMARY_TEST_CRITIC)]
+    lines.append("")
+    for c, x in primary.items():
+        significant = bool(result.get("comparisons", {}).get(c, {}).get("significant_after_holm"))
+        if significant and claims[c]["claimed"]:
+            lines.append(f"- {x['dataset']}: more than 5% lower test MSE than PatchTST/42 (registered secondary).")
+        elif significant:
+            lines.append(f"- {x['dataset']}: lower test MSE than PatchTST/42; the 5% margin is not shown.")
+        else:
+            lines.append(f"- {x['dataset']}: not lower (primary not significant after Holm); the validation-to-test rank "
+                         "check is above.")
+    return lines
+
+
 def test_section(final_dir: Path | None = None, prereg_id: str = TEST_PREREG, verify_dir: Path | None = None,
                  rows: list[dict] | None = None) -> list[str]:
     """The single test evaluation (scripts/eval_test.py), from its committed summary only; written before it ran.
@@ -1588,23 +1663,30 @@ def test_section(final_dir: Path | None = None, prereg_id: str = TEST_PREREG, ve
     Primary: each registered comparison's endpoint (mean over horizons of exact test MSE) difference, its
     seed-level permutation p and the Holm decision over the registered comparisons; beside it the supporting
     two-level bootstrap interval. Then the validation-to-test rank checks and A23's secondary RevIN-twin test.
-    Inside final_v2, RQ3C's registered secondary follows (rq3c_test_lines); final_v1 renders as before.
+    Then Phase 0's primary ratios (ratio_primary_lines). Every decision waits for the E6 test markers. Inside
+    final_v2, RQ3C's registered secondary follows (rq3c_test_lines); final_v1 has no RQ3C block.
     """
     final_dir = final_dir or ROOT / "results" / "final"
+    verify_dir = verify_dir or ROOT / "results" / "verify"
+    released = sentences_released(verify_dir, verify_dir / PRIMARY_TEST_VERIFIED, PRIMARY_TEST_CRITIC)
     result = load(final_dir / f"test_{prereg_id}.json")
     lines = ["", f"## Test evaluation (prereg/{prereg_id}.json)", ""]
     if not result:
         return lines + ["Not run yet: the owner runs it once (scripts/owner_test_run.sh)."]
     lines += ["Endpoint: the mean over horizons of exact test MSE, per seed. p: seed-level permutation test (primary), "
               "Holm over the registered comparisons. Interval: the supporting two-level bootstrap (seeds, then window "
-              "blocks).", "",
+              "blocks). Values: " + verified_note(verify_dir / PRIMARY_TEST_VERIFIED, "results/verify/E6/") + "."
+              + ("" if released else " The Holm decisions and the A23 decision are withheld until the verifier's re-score "
+                 "(results/verify/E6/test_verified) and the critic's ACCEPT (results/verify/E6/critic_accept_test) both "
+                 "exist."), "",
               "| comparison | a | b | seeds a / b | endpoint a minus b | supporting 95% interval | p | significant after Holm |",
               "|---|---|---|---|---|---|---|---|"]
     for name, c in result.get("comparisons", {}).items():
         support = c.get("bootstrap_supporting", {})
         interval = f"[{support['low']:+.4f}, {support['high']:+.4f}]" if "low" in support else ""
         lines.append(f"| {name} | {c['a']} | {c['b']} | {len(c['seeds_a'])} / {len(c['seeds_b'])} | {c['endpoint_diff']:+.4f} | "
-                     f"{interval} | {c['endpoint_p']:.4g} | {'yes' if c.get('significant_after_holm') else 'no'} |")
+                     f"{interval} | {c['endpoint_p']:.4g} | "
+                     f"{('yes' if c.get('significant_after_holm') else 'no') if released else 'withheld'} |")
     for name, c in result.get("comparisons", {}).items():
         per = c.get("per_horizon", {})
         if per:
@@ -1620,10 +1702,13 @@ def test_section(final_dir: Path | None = None, prereg_id: str = TEST_PREREG, ve
     if twin:
         lines += ["", f"A23 secondary test ({twin['twin']} against {twin['table_best']}, one-sided seed permutation, "
                       f"{twin['method']}): endpoint difference {twin['endpoint_diff_twin_minus_table_best']:+.4f}, "
-                      f"p {twin['p_one_sided']:.4g}; the twin beats the table-best: "
-                      f"{'yes' if twin['twin_beats_table_best'] else 'no'}. The primary comparison is unchanged."]
+                      f"p {twin['p_one_sided']:.4g}; "
+                      + (f"the twin beats the table-best: {'yes' if twin['twin_beats_table_best'] else 'no'}."
+                         if released else "the decision is withheld until both markers exist.")
+                      + " The primary comparison is unchanged."]
+    lines += ratio_primary_lines(final_dir, prereg_id, verify_dir, result)
     if prereg_id == RQ3C_PREREG:
-        lines += rq3c_test_lines(final_dir, prereg_id, verify_dir or ROOT / "results" / "verify", rows)
+        lines += rq3c_test_lines(final_dir, prereg_id, verify_dir, rows)
     return lines
 
 
```

### Appendix R-tests: tests/test_report_test_section.py, on top of e6d0e338 (`git apply`)

```diff
diff --git a/tests/test_report_test_section.py b/tests/test_report_test_section.py
index 2afbf442..c63770ae 100644
--- a/tests/test_report_test_section.py
+++ b/tests/test_report_test_section.py
@@ -123,13 +123,17 @@ def final_dir(tmp_path: Path, made, case: str | None, ratio: bool = True, prereg
     return folder
 
 
-def verify(tmp_path: Path, verifier: bool = True, critic: bool = True) -> Path:
+def verify(tmp_path: Path, verifier: bool = True, critic: bool = True, e6: bool = True) -> Path:
     folder = tmp_path / "verify"
     (folder / "RQ3C").mkdir(parents=True)
+    (folder / "E6").mkdir(parents=True)
     if verifier:
         (folder / report.RQ3C_TEST_VERIFIED).write_text("PASS\n")
     if critic:
         (folder / report.RQ3C_TEST_CRITIC).write_text("ACCEPT\n")
+    if e6:
+        (folder / report.PRIMARY_TEST_VERIFIED).write_text("PASS\n")
+        (folder / report.PRIMARY_TEST_CRITIC).write_text("ACCEPT\n")
     return folder
 
 
@@ -155,18 +159,37 @@ def test_not_run_yet(tmp_path):
 def test_renders_comparisons_rank_checks_and_the_twin(tmp_path):
     (tmp_path / "test_final_v1.json").write_text(json.dumps(summary("final_v1")))
     (tmp_path / "test_final_v1_revin_twin.json").write_text(json.dumps(TWIN))
-    text = "\n".join(report.test_section(tmp_path, "final_v1"))
+    text = "\n".join(report.test_section(tmp_path, "final_v1", verify(tmp_path / "v")))
     assert "| ETTh1: table_best vs PatchTST/42 | table_best_ETTh1 | patchtst42_ETTh1 | 10 / 10 | -0.0100 | [-0.0150, -0.0050] | 0.003 | yes |" in text
     assert "| 96 | 0.3800 | 0.3900 |" in text and text.index("| 96 |") < text.index("| 720 |")
     assert "e3b_ETTh1: 0.800 over 64 runs" in text
     assert "the twin beats the table-best: no" in text
 
 
-def test_final_v1_renders_exactly_as_before_even_beside_rq3c_files(tmp_path, made):
+def test_final_v1_once_released_renders_as_before_plus_the_values_note_and_the_ratios(tmp_path, made):
     folder = final_dir(tmp_path, made, "b", prereg_id="final_v1")
-    released = verify(tmp_path)
-    assert report.test_section(folder, "final_v1") == FINAL_V1_BEFORE
-    assert report.test_section(folder, "final_v1", verify_dir=released, rows=[]) == FINAL_V1_BEFORE
+    lines = report.test_section(folder, "final_v1", verify_dir=verify(tmp_path), rows=[])
+    expected = list(FINAL_V1_BEFORE)
+    expected[3] += " Values: verifier re-score in results/verify/E6/."
+    assert lines[:len(expected)] == expected
+    assert lines[len(expected) + 1].startswith("Phase 0 ratios, table_best / PatchTST/42 per dataset")
+    assert not any(x.startswith("### RQ3C") for x in lines)
+
+
+def test_primary_and_twin_decisions_wait_for_the_e6_markers(tmp_path, made):
+    folder = final_dir(tmp_path, made, "b")
+    for verifier, critic in ((False, False), (True, False), (False, True)):
+        sub = tmp_path / f"e{int(verifier)}{int(critic)}"
+        sub.mkdir()
+        marks = verify(sub, e6=False)
+        if verifier:
+            (marks / report.PRIMARY_TEST_VERIFIED).write_text("PASS\n")
+        if critic:
+            (marks / report.PRIMARY_TEST_CRITIC).write_text("ACCEPT\n")
+        text = "\n".join(report.test_section(folder, "final_v2", marks))
+        assert "| 0.003 | withheld |" in text and "| 0.003 | yes |" not in text
+        assert "the decision is withheld until both markers exist" in text and "twin beats" not in text
+        assert ("pending verifier re-score" in text.split("### RQ3C")[0]) is not verifier
 
 
 # Which prereg the report reads
@@ -189,8 +212,13 @@ def test_registered_id_is_final_v2_only_once_committed(tmp_path):
     (tmp_path / "prereg" / "final_v2.json").write_text("{}")
     assert report.registered_test_id(tmp_path) == "final_v1"  # present but not committed
     git(tmp_path, "add", "prereg/final_v2.json")
+    assert report.registered_test_id(tmp_path) == "final_v1"  # staged is not committed
     git(tmp_path, "commit", "-q", "-m", "final_v2")
     assert report.registered_test_id(tmp_path) == "final_v2"
+    (tmp_path / "prereg" / "final_v2.json").write_text('{"edited": true}')
+    assert report.registered_test_id(tmp_path) == "final_v1"  # committed, then changed in the working tree
+    git(tmp_path, "checkout", "--", "prereg/final_v2.json")
+    assert report.registered_test_id(tmp_path) == "final_v2"
     assert report.registered_test_id(tmp_path / "prereg") == "final_v1"  # no owner script, not a repo root
 
 
@@ -329,3 +357,74 @@ def test_a_branch_that_does_not_follow_from_the_file_is_withheld(tmp_path, made)
     assert not [x for x in lines if x.startswith("Outcome (")]
     assert lines[-1].startswith("Outcome withheld: the file gives outcome (a)") and "give (b)" in lines[-1]
     assert not any(words in "\n".join(lines) for words in report.RQ3C_OUTCOMES.values())
+
+
+# Critic, 11 Dec 2026: Phase 0, the pre-release consistency check, the 2x2 risk and the registered negation
+
+def test_phase0_switch_matches_the_plan():
+    plan = " ".join((ROOT / "docs" / "PLAN.md").read_text().split())
+    registered = "Phase 0's 5% rule (addendum 4, note): registered here, before any test row." in plan
+    not_registered = "Phase 0's 5% rule (addendum 4, note): not registered." in plan
+    assert not (registered and not_registered)
+    assert report.PHASE0_REGISTERED is registered
+
+
+def test_unregistered_phase0_prints_descriptive_intervals_and_no_5pct_field(tmp_path, made, monkeypatch):
+    monkeypatch.setattr(report, "PHASE0_REGISTERED", False)
+    _, ratio_text = made("b")
+    ratio = json.loads(ratio_text)
+    lines = report.test_section(final_dir(tmp_path, made, "b"), "final_v2", verify(tmp_path), rows=[])
+    head = "\n".join(lines).split("### RQ3C")[0]
+    x = ratio["primary"][PRIMARY]
+    assert f"| {PRIMARY} | {x['ratio']:.4f} | [{x['low']:.4f}, {x['high']:.4f}] |" in head
+    assert "no threshold reading is made" in head
+    assert "more than 5" not in head.lower() and "claimed" not in head and "0.975" not in head
+
+
+def test_registered_phase0_uses_section_6_wording_after_both_markers(tmp_path, made, monkeypatch):
+    monkeypatch.setattr(report, "PHASE0_REGISTERED", True)
+    _, ratio_text = made("b")
+    ratio = json.loads(ratio_text)
+    folder = final_dir(tmp_path, made, "b")
+    pending = "\n".join(report.test_section(folder, "final_v2", verify(tmp_path / "p", e6=False))).split("### RQ3C")[0]
+    assert "upper end at level 0.975" in pending and "registered secondary)." not in pending
+    assert "5% margin is not shown" not in pending
+    head = "\n".join(report.test_section(folder, "final_v2", verify(tmp_path / "r"))).split("### RQ3C")[0]
+    claimed = ratio["holm_claims"][PRIMARY]["claimed"]
+    assert ("- ETTh1: more than 5% lower test MSE than PatchTST/42 (registered secondary)." in head) is claimed
+    assert ("- ETTh1: lower test MSE than PatchTST/42; the 5% margin is not shown." in head) is not claimed
+    summary_v2 = json.loads((folder / "test_final_v2.json").read_text())
+    summary_v2["comparisons"][PRIMARY]["significant_after_holm"] = False
+    (folder / "test_final_v2.json").write_text(json.dumps(summary_v2))
+    head = "\n".join(report.test_section(folder, "final_v2", verify(tmp_path / "n"))).split("### RQ3C")[0]
+    assert "- ETTh1: not lower (primary not significant after Holm)" in head and "registered secondary)." not in head
+
+
+def test_a_mis_branched_file_is_flagged_before_the_markers_exist(tmp_path, made):
+    folder = final_dir(tmp_path, made, "b")
+    doc = json.loads((folder / "test_final_v2_rq3c.json").read_text())
+    doc["off_minus_bridge"]["lower"] = False
+    (folder / "test_final_v2_rq3c.json").write_text(json.dumps(doc))
+    lines = report.test_section(folder, "final_v2", verify(tmp_path, verifier=False, critic=False, e6=False))
+    assert lines[-1].startswith("Outcome withheld: the file gives outcome (b)") and "lower False" in lines[-1]
+    assert not any(words in "\n".join(lines) for words in report.RQ3C_OUTCOMES.values())
+
+
+def test_the_rq3c_per_horizon_table_leaves_table_best_to_the_primary_table(tmp_path, made):
+    block = rq3c_block(report.test_section(final_dir(tmp_path, made, "b"), "final_v2", verify(tmp_path), rows=[]))
+    header = next(x for x in block.splitlines() if x.startswith("| T |"))
+    assert rt.BEST not in header and header.startswith(f"| T | {rt.OFF} | {rt.BRIDGE} |")
+    assert "are not a factorial design" in block
+
+
+NEVER_WRITE = ("the architecture contributes", "the architecture claim rests on ili", "significant", "confirm",
+               "replicat", "robust", "consistently", "every seed", "of 10 seeds", "explain", "accounts for", "drives",
+               "recovered", "gap closed", "transfers", "generalis", "hurts", "helps", "matches table_best")
+
+
+@pytest.mark.parametrize("case", sorted(LEVELS))
+def test_never_write_phrases_appear_only_inside_the_registered_negation(tmp_path, made, case):
+    block = rq3c_block(report.test_section(final_dir(tmp_path, made, case), "final_v2", verify(tmp_path), rows=[]))
+    rest = block.replace(report.RQ3C_RESTRICTION, "").replace(
+        "'significant' is used only for the Holm-corrected primaries", "").lower()
+    assert [p for p in NEVER_WRITE if p in rest] == []
```
