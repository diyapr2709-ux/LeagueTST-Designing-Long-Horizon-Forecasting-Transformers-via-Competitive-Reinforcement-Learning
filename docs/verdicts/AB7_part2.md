# AB7 part 2 (T1-4, break-even accounting): verdicts

Descriptive and post hoc (docs/prereg_ablations.md, Amendment AB7 Part 2 and its 2 Dec 2026 note). Verifier:
independent re-score PASS at a4dd930f, results/verify/AB7/part2/README.md. Critic verdicts below, verbatim.

## Critic, first review (2 Dec 2026, of 5a796ec0, 38a11070 and a4dd930f), verbatim

Verdict: REVISE

AB7 part 2 is the descriptive, post hoc break-even accounting (T1-4), commits 5a796ec0 (note), 38a11070 (code) and a4dd930f (output). This verdict assumes the verifier's independent re-score agrees. If it does not, this verdict is void.

What holds:
- **Order.** Note 14:11:54, code 14:17:42, output 14:18:46. The output's git_hash is 38a11070 and its script_sha256 matches the committed breakeven.py. results/e4b/analysis.json was committed at 8721daf3 (1 Dec), before the note.
- **The note only fills gaps.** "E3 harness" means scripts/replay.py, including its mixed held-out/in-sample rule on ETTh1. Unrounded budgets, the capping definition, the S_g sources, the advantage signs and the information-only bootstrap are all fills, not changes. "Reached" defined as U >= D(K) is the only reading consistent with the registered either/or rule, so it is forced and not fitted. The disclosure that the four rows and the source epochs were read is adequate.
- **The code does what the note says.** The replay is checked against E3's 30 random runs and their noise_sd, and the random-search regret at 25 and 50 equals E3's summaries. Delta* is (base - extended) / pooled SD. In analysis.json, mean_diff = mean(a) - mean(b), so the signs are right: league2 gets -mean_diff with [-high, -low]; league_e4 gets +mean_diff. The sentence uses U, the upper end of the interval. No value is capped. not_monotone_flag is empty for all four sentences, and all three "below" sentences have U below every D(K), not only D(100).
- **Privacy.** The new note text, breakeven.py, the tests, the JSON, the md and the three commit messages name no institution, cluster, class or allocation. Jobs appear as rl-... ids and the hardware as "hpc". No input folder path reaches the output.

## Blocking

**1. Regenerate results/ablations/AB7-breakeven.md with the caveats it now lacks.** Change summary_md only. Do not touch compute(), the JSON values or the registered sentence text.
- (i) Rename the arm-table header to "advantage over random, E4b descriptive row (no test) [95% interval], SD units", and add a "sign-flip p" column from advantage.p. The md currently calls these "the registered E4b row"; docs/E4b_REPORT.md lists them under "Descriptive comparisons (no test)".
- (ii) Rename the "SU per policy" column to "SU per policy, job average (all E4b policies in the arm's jobs, every arm; includes deployments and the prompted arm; not an arm cost)". As printed, 6.36 and 6.25 read as arm costs. In su.per_arm, league2 and league_e4 show 6.36 against 5.94 for none2 and norelabel2 only because of which jobs the policies ran in.
- (iii) After each target's sentence table, add one generated line per arm that has a sentence: "<arm>: point estimate <value> is below D(K) at K = <list | no K>; the sentence compares only the interval's upper end <u> with D(K)." Where any D(K) < 0, add: "D(K) is negative at K = <list>: any upper end above it reaches that K, even when the whole interval lies below zero."
- (iv) Add one generated line per target: "Random search's mean regret <r25> at 25 and <r50> at 50 full-run equivalents; Delta* over every arm, b and K from <min> to <max>; held-out share of incumbents from <min> to <max>."
- Add a test that these lines appear. Re-run at clean code and commit. The verifier then confirms the JSON differs only in provenance (git_hash, script_sha256).

**2. STATE, docs/verdicts/AB7_part2.md and the report must carry these caveats beside the registered sentences, which stay verbatim.**
- (A) **Every T1-4 sentence:** "Descriptive and post hoc; no claim under rule 6. Delta* is random search's in-table regret change on the E3 harness (ILI held out; ETTh1 mostly in-sample); the advantage is an E4b descriptive row on fresh seeds (no test): different endpoints, same unit. Across all arms, budgets and K, Delta* lies between -0.164 and +0.172 pooled seed SDs, is not monotone in K and is negative in some cells. Random search's in-table regret does not fall from 25 to 50 full-run equivalents (ETTh1 1.462, 1.530; ILI 1.392, 1.417). The break-even is therefore close to zero, and each sentence is decided by the sign of the advantage interval, not by the size of the training cost."
- (B) **ETTh1 league2:** "'Reaches' means only that the interval's upper end (+0.650) is at or above D(K). The point estimate (-0.095) is below D(K) at every K, and the interval includes zero. D(1) is negative (-0.080), so K = 1 is reached by any upper end above -0.080, even for an interval lying entirely below zero. This is not evidence that league2 beats random search or pays back its training."
- (C) **ILI league2:** "The 'below' sentence rests on an upper end of -0.040 against D(100) = -0.017, which is negative on ILI. The row is descriptive, sign-flip p 0.067."
- (D) **SU:** "SU are reported by job (handoff R1), not per arm. The per-policy figure is a job average: each job's SU divided by all E4b policies trained in it, every arm, including deployment of every policy and the prompted arm's searches. Per-arm values differ only by which jobs ran the arm's policies. E4 trained on Modal and has no SU. Hardware: hpc."

**3. Make the timing statement exact.** test_on_the_repository runs breakeven.compute() on the committed tables. It computes every Delta* in memory and asserts only that each is finite. The "Full suite: 388 passed" in 38a11070 therefore computed Delta* before the output commit. From the session's shell history, state in STATE when the full suite was first run relative to 5a796ec0.
- If it was first run after 5a796ec0, say so.
- If it was first run before, add a dated line under the 2 Dec note and in STATE: "Delta* values were computed in memory by the repository test, unprinted, before the note was committed; none was seen." Do not edit the note itself.

## Non-blocking

1. Note (8) defines SU per policy per job only. The per-arm aggregate (the mean over the arm's policies of their job's figure) was chosen by the builder. Say so in STATE. It is not total SU divided by total policies; for example, 6.36 versus about 6.22 for the ETTh1-target jobs.
2. Note (6) would keep a "below at every K" sentence even when it is false at some K. It did not fire here, so leave it, but do not reuse the clause.
3. On ETTh1, Delta* compares regrets scored on different mixes. The held-out share (heldout_share) runs from 0.03 to 0.43 across cells and falls at long extensions. Label the ETTh1 results "mostly in-sample", not just "in-sample".
4. Delta* differences between arms come only from where each S_g lands on the same 30 traces. For example, ETTh1 league2's D(1) is -0.080 against +0.125 for league_e4. Never compare arms by Delta*, and never read Delta*'s seed intervals as tests.
5. A near-zero break-even was foreseeable from E3's random-search regret by budget, which was known when AB7 was registered. Present C3 as an accounting method that comes out near zero on these tables, not as a new negative finding.
6. "Charged in kind" means one source-table epoch is counted as one target-table epoch. This is epochs, not compute (A6).
7. Text that predates this branch, in docs/prereg_ablations.md (Amendment AB7 part (e), line 895, and Part 2's SU source, line 908), docs/STATE.md and docs/HANDOFF_2026-12-01.md (R1), names the cluster or its job-manager tool. It is registered or handoff text, so do not edit it silently: log it in docs/ISSUES.md for the owner. The new STATE line must say "the job manager's verified records" and "hpc" and must not repeat those names.

## Allowed report wording

Every number below comes from results/ablations/AB7-breakeven.json:
- S_g: arms.*.s_g
- extra full-run equivalents: delta_star.*.*.extra_full_runs
- Delta*: delta_star.*.*.delta
- random-search regret: random_search.<b>.regret_sd
- advantages: advantage.sd_units
- U and D(K): sentence.u and sentence.d
- p: advantage.p
- SU: su.jobs.*

Quote no number that is not in that JSON: no margins such as U - D, no SU totals, no ratios.

"Break-even accounting (AB7 part 2; descriptive, post hoc, no claim under rule 6). Charged in kind, each GRPO arm's mean source-training epochs per policy (S_g, 6,264.7 to 11,374.4 epochs) were given to random search on the target table as extra lookups amortized over K = 1, 10 or 100 deployments. Delta*(K) is the resulting drop in random search's mean incumbent regret at budgets 25 and 50 (E3 harness, 30 search seeds; ILI scored held out, ETTh1 mostly in-sample), in pooled seed SDs. At K = 1 the extra lookups add 208.8 to 379.1 full-run equivalents. Across every arm, budget and K, Delta* lies between -0.164 and +0.172 pooled seed SDs, is not monotone in K and is negative in some cells. Random search's in-table regret was 1.462 and 1.530 (ETTh1) and 1.392 and 1.417 (ILI) seed SDs at budgets 25 and 50. Set beside the E4b descriptive rows against random search on fresh seeds (no test; different endpoint, same unit), three arms are below the in-table break-even at every K (different endpoints, descriptive): league_e4 on ETTh1 (-1.790 [-2.714, -0.950]), and league2 and league_e4 on ILI (-0.668 [-1.363, -0.040], sign-flip p 0.067, against a break-even of -0.017 at K = 100; and -1.084 [-1.569, -0.587]). League2 on ETTh1 (-0.095 [-0.851, +0.650]) reaches the in-table break-even at K = 1, 10, 100 (different endpoints, descriptive). Here that means only that its interval includes zero: its point estimate is below the break-even at every K. On these tables the break-even is close to zero, so paying for training comes down to beating random search at all, and no arm's interval showed that. Equal target epochs, source training not charged (A12); not equal compute (A6). On hpc, SU are reported by job, not per arm. The four E4b policy jobs used 230.19 (rl-20261130-135124-e4b-w1-ILI), 237.61 (rl-20261130-135218-e4b-w1-ETTh1), 134.92 (rl-20261130-135237-e4b-w2-ILI) and 135.75 SU (rl-20261130-135239-e4b-w2-ETTh1). That is 5.75 to 6.79 SU per GRPO policy trained in the job, a job average over every arm that includes the deployment of every policy and the prompted arm's searches. The smoke and the two pick-reseed jobs (rl-20261130-134316-e4b-smoke, rl-20261201-161944-pick-ETTh1, rl-20261201-162618-pick-ILI) used 6.99, 63.78 and 12.36 SU. E4 trained on Modal and has no SU."

Never write any of these:
- "pays back", "breaks even" or "worth its training" about any arm
- "reaches" without caveat (B)
- "training is free" or "costless"
- "random search cannot use more budget" beyond these two tables and this harness
- "worse than random search" as a test result
- any reading of Delta* as monotone in K, or any comparison of arms by Delta*
- per-arm SU as an arm's cost
- "equal compute"
- any term on the E4b never-use list

## Critic, final review (2 Dec 2026, of ce66be6c), verbatim

Verdict: ACCEPT

All three blocking items from the first review are fixed at ce66be6c, and the verifier's PASS at a4dd930f still applies to the values.

What I checked:
- **Values unchanged.** The JSON differs from a4dd930f only in provenance.git_hash (ec165040) and provenance.script_sha256. Every value and all four registered sentences are unchanged.
- **Summary regenerates.** results/ablations/AB7-breakeven.md is exactly what summary_md produces from the committed JSON.
- **Tests.** tests/test_ab7_breakeven.py passes, 20 tests. The working tree is clean.
- **Item 1 (summary).** The advantage is now labelled "E4b descriptive row (no test)" and has a sign-flip p column. The SU column is labelled a job average, not an arm cost. Each arm with a sentence has a point-estimate line, and the negative-D(K) warnings print for ETTh1 at K = 1 and ILI at K = 100. Each target has a line with random search's regret and the ranges of Delta* and the held-out share. ETTh1 is labelled "mostly in-sample".
- **Item 2 (caveats).** docs/STATE.md has the four registered sentences verbatim with caveats A to D verbatim beside them. docs/verdicts/AB7_part2.md has the first verdict verbatim, including the allowed wording.
- **Item 3 (timing).** The STATE timing line is specific: before 5a796ec0 only a timing replay without regret and main's own suite ran. tests/test_ab7_breakeven.py first ran after 5a796ec0. I accept this as the session's own record.
- **Privacy.** I scanned every file changed since origin/main and all commit messages on the branch: the job-record folder name, the host domain, and the cluster and job-manager tool names appear nowhere. The ISSUES row names no institution, cluster, class or allocation.

## Blocking

None.

## Non-blocking

1. The summary's header line "Delta* is not monotone in K" is fixed text, not generated. It is true of ETTh1, but on ILI D(K) does fall with K for every arm, and Delta* at b = 25 does too. At the next regeneration, change it to "Delta* need not be monotone in K".
2. The warning line says "any upper end above it reaches that K". The rule is U >= D(K), so "at or above" is more exact. Wording only.
3. Carry over the open items from the first review:
   - the ISSUES row for names in text that predates this branch (owner)
   - never compare arms by Delta*
   - never read Delta*'s seed intervals as tests
   - present C3 as an accounting method that comes out near zero on these tables
4. Nothing on this branch is pushed. The owner pushes.

## Allowed report wording (unchanged from the first review)

Every number below comes from results/ablations/AB7-breakeven.json:
- S_g: arms.*.s_g
- extra full-run equivalents: delta_star.*.*.extra_full_runs
- Delta*: delta_star.*.*.delta
- random-search regret: random_search.<b>.regret_sd
- advantages: advantage.sd_units
- U and D(K): sentence.u and sentence.d
- p: advantage.p
- SU: su.jobs.*

Quote no number that is not in that JSON: no margins such as U - D, no SU totals, no ratios.

"Break-even accounting (AB7 part 2; descriptive, post hoc, no claim under rule 6). Charged in kind, each GRPO arm's mean source-training epochs per policy (S_g, 6,264.7 to 11,374.4 epochs) were given to random search on the target table as extra lookups amortized over K = 1, 10 or 100 deployments. Delta*(K) is the resulting drop in random search's mean incumbent regret at budgets 25 and 50 (E3 harness, 30 search seeds; ILI scored held out, ETTh1 mostly in-sample), in pooled seed SDs. At K = 1 the extra lookups add 208.8 to 379.1 full-run equivalents. Across every arm, budget and K, Delta* lies between -0.164 and +0.172 pooled seed SDs, is not monotone in K and is negative in some cells. Random search's in-table regret was 1.462 and 1.530 (ETTh1) and 1.392 and 1.417 (ILI) seed SDs at budgets 25 and 50. Set beside the E4b descriptive rows against random search on fresh seeds (no test; different endpoint, same unit), three arms are below the in-table break-even at every K (different endpoints, descriptive): league_e4 on ETTh1 (-1.790 [-2.714, -0.950]), and league2 and league_e4 on ILI (-0.668 [-1.363, -0.040], sign-flip p 0.067, against a break-even of -0.017 at K = 100; and -1.084 [-1.569, -0.587]). League2 on ETTh1 (-0.095 [-0.851, +0.650]) reaches the in-table break-even at K = 1, 10, 100 (different endpoints, descriptive). Here that means only that its interval includes zero: its point estimate is below the break-even at every K. On these tables the break-even is close to zero, so paying for training comes down to beating random search at all, and no arm's interval showed that. Equal target epochs, source training not charged (A12); not equal compute (A6). On hpc, SU are reported by job, not per arm. The four E4b policy jobs used 230.19 (rl-20261130-135124-e4b-w1-ILI), 237.61 (rl-20261130-135218-e4b-w1-ETTh1), 134.92 (rl-20261130-135237-e4b-w2-ILI) and 135.75 SU (rl-20261130-135239-e4b-w2-ETTh1). That is 5.75 to 6.79 SU per GRPO policy trained in the job, a job average over every arm that includes the deployment of every policy and the prompted arm's searches. The smoke and the two pick-reseed jobs (rl-20261130-134316-e4b-smoke, rl-20261201-161944-pick-ETTh1, rl-20261201-162618-pick-ILI) used 6.99, 63.78 and 12.36 SU. E4 trained on Modal and has no SU."

Never write any of these:
- "pays back", "breaks even" or "worth its training" about any arm
- "reaches" without caveat (B)
- "training is free" or "costless"
- "random search cannot use more budget" beyond these two tables and this harness
- "worse than random search" as a test result
- any reading of Delta* as monotone in K, or any comparison of arms by Delta*
- per-arm SU as an arm's cost
- "equal compute"
- any term on the E4b never-use list
