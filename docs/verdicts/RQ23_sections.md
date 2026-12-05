# Critic's verdict: A24 addendum 4, A37, A38 and A39 report sections (2026-12-05)

Hostile, NeurIPS-standard review of the four newly rendered sections of docs/REPORT_DRAFT.md, read-only, at HEAD 4c960269
plus the working tree (result files, markers and the regenerated draft). Nothing in the repo was edited; no job, no API
call; data/, results/final/ and results/revalidation/ were not opened. The only git commands run were `git diff -- docs/PLAN.md`
and `git log -1 -- docs/PLAN.md`.

**What I read.** CLAUDE.md; docs/PLAN.md lines 637 to 749 (A24 addendum 4, A37, A38, A39 with their May write and May
not write lists) and the working-tree diff of PLAN.md (only the "Owner decisions for the fourth RQ1 attempt" block is
added; no registration text changed); docs/verdicts/E5_e4b.md, E8.md and E6.md (standing wording rules); docs/REPORT_DRAFT.md
lines 316 to 529 (E5 with the addendum 4 column and spread table, A24 addendum 3, E8 with the A37 and A38 paragraphs, A23
item 1, E6 with the A39 table and sentences, RQ3C, test section); scripts/report.py (e5_section, random_pair_caption,
random_pair_cell, e5_spread_lines, readability_status, etth1_plain_sentence, anova_halves_lines, split_half_lines,
selection_optimism_section, cap_rates, main); the ten result files (results/e5/*_readability*.json, results/anova/*_in_*.json,
results/temporal/ETTh1_T336_splithalf.json, results/optimism/selection_seeds.json); results/verify/RQ23_code/verify_rq23_code.md;
results/verify/RQ23/ (verdict.txt PASS, README.md) and the four markers (readability_verified, halves_verified,
splithalf_verified, optimism_verified); docs/web_research_RQ23_2026-12-05.md (the "Are A24 addendum 4, A37, A38 or A39
mis-specified?" section); docs/STATE.md, two top entries; ledger seeds per config for ETTh1 T=336 and ILI T=24 (counts only).

**Checks that pass.**
- Every printed number in the four sections traces to a result file or a registered constant. I recomputed the rounding of
  every A39 cell (five arms, both value columns, both means, difference, interval ends; the E1 reference values and mean),
  every A37 factor share and every per-field main-effect share with its lowest-mean level (32 cells), every A38 value
  (three Spearmans, four cross ranks, h, the half bounds, the worst mean gap), every addendum 4 column cell for the four
  files (R, excess with its interval, excess vs matched and vs plain) and every spread-table cell (SD, near-tie share,
  separated-pair tau with intervals, the ILI held-out column, 68% = 7018 of 10375). None differs from the file.
- The mandated ETTh1 plain sentence is in both addendum 4 captions and is computed (nine arms, -0.20 to -0.06, all negative).
- Arms are listed by name (alphabetical), never ordered by value, in all four sections.
- The regret clause switches only when a readability file reproduced E5 (code verifier A24-F1 applied); the verifier line
  keys on the PASS marker (A24-F2 applied); the A37 half files carry git_hash and table (A37-F1 applied).
- The ETTh1 interaction column and caption of A37 say "plus seed noise" / "(+ seed noise where seeds = 1)", as E8's accepted header.
- The A38 paragraph states that every best epoch was chosen on all validation windows and that the halves are not
  independent of that choice; it prints ranks, not config ids; "not a prediction of test values and not the A7 rank check".
- A39's two sentences equal the May-write template with the file's values; "Seed-level only" closes each; no fraction of the
  table_best-vs-PatchTST/42 gap is attributed; no other horizon is read.
- No section says "skill", "significant", "robust", "stable", "generalises", "confirmed", "consistently", "independent
  proposal sets", "fANOVA", "explains the drop", "the architecture contributes", "does not matter", "adds little".
- Nothing new sits beside RQ3C's RevIN-off arm or forms a table_best minus RevIN-off value; A39's table carries the same three
  E6 arms as the accepted E6 table and nothing else; RQ3C's section still has no table_best.
- The registered byte-for-byte test of the committed whole-table ANOVA files passed before the A37 run (verifier README).

## Blocking items

**1. A39 prints an unregistered interval.** A39 registers one value (best validation MSE in epochs 1 to 30), the Method's
Welch interval on it, and "the final value beside it", a reference. report.py (selection_optimism_section) prints a second
Welch difference and interval on the best-epoch value. Two intervals on the same seed contrast invite choosing the one that
reads better (on ETTh1 table_best they are [+0.0010, +0.0181] and [+0.0017, +0.0186]). Fix: drop the best-epoch interval.
Header, replacement text: "| dataset | T | arm | GPUs | best in epochs 1-30: seeds 2021 to 2023 | seeds 2024 to 2030 |
difference [Welch 95%] | best-epoch (reference, A39 registers no interval on it): seeds 2021 to 2023 | seeds 2024 to 2030 |
difference |". Cells of the last column: the signed difference only. Caption: replace "with the best-epoch value (best over
the 100 epochs) beside it" by "with the best-epoch value (best over the 100 epochs) beside it as a reference; the registered
value, interval and sentences use the epochs 1 to 30 column only".

**2. The answer sentences print before the critic's pass.** report.py releases A39's two sentences on
results/verify/E6/optimism_verified alone, and prints A37's four sentences and A38's sentence as soon as their verifier
markers exist. The E6 re-review (new item 1(b) and 1(c)) said A39's sentence may be added "once A39 is verified and passes
its critic", and the E8 precedent is that a value awaiting review appears only as a labelled table. Answer: yes, the gate
must also require this review's ACCEPT. Fix: all registered sentences of A37, A38 and A39 (and any future addendum 4
sentence) are emitted only when both the verifier marker and a critic marker exist; the critic marker is
results/verify/RQ23/critic_accept, written by the owner only after a verdict ending "Verdict: ACCEPT" is appended verbatim
to docs/verdicts/RQ23_sections.md. Until then print, in place of the sentences: "Sentences withheld until the verifier's
re-score ([marker path]) and the critic's ACCEPT (results/verify/RQ23/critic_accept) both exist." The tables and captions
may print now.

**3. Spread-table caption omits a registered "Stated now" clause.** A24 addendum 4 states: "ILI norelabel2 search seeds 5
and 6 proposed one identical set and the t interval counts it twice, as in the E5 caption." The column caption carries
"identical sets counted once per search seed as above"; the spread-table caption, where the ILI norelabel2 intervals
(separated-pair tau minus matched +0.145 [+0.022, +0.268], 10 search seeds) are printed, does not. Fix (e5_spread_lines,
after "with t intervals over search seeds at the E5 file's level."): "Identical proposal sets are counted once per search
seed: ILI norelabel2 search seeds 5 and 6 proposed one identical set, so its row's t intervals count that set twice, as in
the E5 caption." The sentence is emitted from e5_duplicates_note's data, not typed.

**4. A37's within-half shares are printed with no reconciliation against E8's whole-table shares.** The reader's first
act will be to set 0.743 and 0.769 (architecture, within each ETTh1 half) against E8's 0.08 and conclude "once
normalisation is fixed, architecture is three quarters of the variance", which is the banned "the architecture contributes"
in other words. The denominators differ: each half's total excludes the instance_norm main effect (83.4% of the ETTh1 table's
sum of squares; 3.3% on ILI) and the instance_norm interactions. Fix (anova_halves_lines caption, after "the same
computation;"): "shares are of each half's own total sum of squares, which excludes the instance_norm main effect
({x}% of the whole {setting} table's sum of squares in E8) and every interaction with instance_norm, so a within-half share
is not comparable with E8's whole-table share for the same factor and the two are not read against each other;" with {x}
taken from the whole-table results/anova file report.py already reads for E8, one clause per table.

**5. The E5 regret clause switched correctly, but it dropped every qualifier.** "it has no test and is read against the
expected regret of a random pair from the same set (A24 addendum 4)" replaced "until a random-pair baseline is shown, is not
read as skill". The new column shows "top-2 minus R" negative with intervals below zero on every arm in every file (-0.70
to -4.00 seed SDs), and nothing tells the reader what that does and does not mean or which sign is which. Fix
(random_pair_caption, after "...minus its mean over the same 200 matched and 200 plain draws;"): "a negative 'top-2 minus R'
means the referee's two top picks have lower regret than a pair drawn uniformly from the same set, the weakest baseline;
the distance of those picks from the set's best is the top-2 regret itself, printed in the previous column; a positive
'vs matched' or 'vs plain' value means that advantage over a random pair is smaller on the proposals than on the comparison
sets. No reading beyond these differences is made." The regret clause in the main E5 caption then reads: "it has no test
and is read only against the expected regret of a random pair from the same set, with the sign conventions in the next
paragraph (A24 addendum 4)."

## Non-blocking items

1. Placement (code verifier A37-n2). The A37 and A38 paragraphs follow E8's closing paragraph "Published ablations on the
   public ETTh1 test split ... the registered A23 and RQ3C readings test it once on this project's test split." A38's
   within-half Spearmans (RevIN-off 0.768, RevIN-on 0.638) immediately after a sentence about RevIN-off and the test invite an
   expectation for RQ3C, which A38 bans. Move both paragraphs before that closing paragraph, or give each its own sub-heading
   ("### A37 (descriptive, under E8)", "### A38 (descriptive, under E8)").
2. A38 rank convention (code verifier A38-n2): add to the A38 caption "ranks are 1 plus the number of configs with a strictly
   lower half-mean; an exact tie at a half's best would refuse the output, and none occurred". Also add "the overall Spearman
   includes the separation between the two instance_norm groups; the within-half values do not", which is why 0.912 sits above
   both within-half values. Accepted otherwise; the verifier's independent ranks agree, so no tie affected a printed value.
3. A37 ILI RevIN-on: "the field with the largest main-effect share is dropout" rests on 0.208 against stride's 0.199 with
   no interval. The template sentence is registered and the table shows both; add nothing, but see the Never-write list
   ("most important", "matters most").
4. A39 zero-variance guard (code verifier A39-n2): accepted as is for the real files, which cannot be constant; a relative
   tolerance in welch() is a code hygiene item for the synthetic tests, not a report item.
5. E6 caption, "The seed-level part is measured by A39 (table below, once it exists)": the table exists; change to
   "(A39 table below)". This is my own verbatim E6 text, so the change is mine to authorise.
6. The mandated sentence "On ETTh1 the referee ranks every arm's proposals worse than plain random configs" is on point
   differences; grpo_none2's plain interval reaches +0.001. The sentence is the registration's own text and the E5 caption
   already prints "negative for 9 of 9 arms"; optionally append "(point differences; one interval, grpo_none2, reaches +0.001)"
   computed from the file.
7. STATE.md's two top entries carry no value from the four analyses (rule 5 holds there).

## The lit-scout's near-tie sentence (docs/web_research_RQ23_2026-12-05.md, item 3)

Allowed, with conditions. The arithmetic is right: s is one seed SD of a single label; the SD of a difference of two
single-seed labels is sqrt(2) s, and of two three-seed means sqrt(2/3) s, so the registered threshold s is about 0.71
difference-SDs on ETTh1 (2268 of 2368 pool configs have one seed; the top 100 have three) and about 1.22 on ILI (every
config has three seeds). It is a definition clause about the registered threshold, not a reading of the values, and it
weakens rather than strengthens the separated-pair tau, so the registration's May-not-write list does not reach it. Conditions:
(a) the factors come from report.py, computed as sqrt(n/2) with n the modal seeds-per-config of each table's E1 rows in the
ledger, never typed; (b) no pair is re-labelled and no new tau is computed (that would need a dated addendum); (c) it goes in
the spread-table caption only. Exact text, after "...over the pairs that differ by at least s, as (concordant - discordant) /
pairs, a pair the prediction ties counting as neither.": "The threshold s is one seed SD of a single label; the SD of the
difference between two labels is about {f_ETTh1} s on ETTh1 (one seed for {n1} of {n} pool configs) and {f_ILI} s on ILI
(three-seed means), so 'separated' means at least {t_ETTh1} and {t_ILI} difference-SDs apart respectively; the registered
threshold is kept and no pair is re-labelled." (f = sqrt(2/n_seeds), t = 1/f, two decimals.)

## Allowed wording (binds the report, docs/STATE.md, the deck and any talk; every number through report.py)

A24 addendum 4:
- "On [setting], the referee's top-2 regret on [arm]'s proposals was [x] seed SDs against [y] expected from a random pair of
  the same proposals (difference [d] [interval]; descriptive)." Always followed in the same paragraph by: "On ETTh1 the referee
  ranks every arm's proposals worse than plain random configs (E5 plain column, [lo] to [hi] over [n] arms)."
- "The E4b proposal sets' SD of true values was [x] against [y] for plain random sets, and [z] for the matched sets."
- "The proposals' narrow spread is consistent with range restriction (spread values above); the matched comparison holds the
  quality band and the instance-norm mix fixed."
- "On ILI, against a label without the referee's seed, the proposals-minus-matched tau was [d] [interval], beside E5's [d']
  [interval'] against the three-seed mean (exploratory; the 0.05 margin does not apply; the seed each search saw is in the
  label for 68% of the scored ILI E4b proposals)."
- Every clause of the two captions as regenerated, plus the fixes in items 3 and 5.

A37:
- The registered sentence: "Within the [RevIN-off | RevIN-on] half of the [setting] table (validation, [one seed | 3 seeds],
  30-epoch cap, A10 grid), the architecture factor's share is [x] and the field with the largest main-effect share is [f]
  (lowest marginal mean at [v]); per-field architecture shares are not an orthogonal split." Only after item 2's gate.
- "Within-half shares are of each half's own total, which excludes the instance_norm main effect; they are not comparable
  with E8's whole-table shares."
- "On ETTh1 the within-half interaction column is interaction plus seed noise (one seed)."

A38:
- The registered sentence: "Between two halves of the ETTh1 validation period that share no hour, the table's per-config
  means have Spearman [x] overall and [y] and [z] within the RevIN-off and RevIN-on halves (one seed, validation)." Only after
  item 2's gate.
- "Every run's best epoch was chosen on all validation windows, so the halves are not independent of that choice."
- "The first half's best config ranks [r] of [n] in the second half, and the second half's best [r'] of [n] in the first
  (descriptive; ranks are 1 plus the number strictly below)."
- "ILI is not covered (no E1 ILI per-window files in this checkout)."

A39:
- The registered sentence, with "best in epochs 1 to 30" named: "At its selection horizon ([setting]), table_best's
  validation value (best in epochs 1 to 30) on seeds 2024 to 2030 was [d] (Welch 95% interval [lo, hi]) above its value on its
  three selection seeds; the unselected arm(s) moved [d1] ([arm]) and [d2] ([arm]). Seed-level only." Only after item 2's gate.
- "The window-level part of selection optimism (table_best was chosen on these same windows) is not measured."
- "E6's PatchTST/42 ETTh1 runs are split between A10 and A10G, so its control mixes a small device term."
- "The best-epoch value is shown beside it as a reference; A39 registers no interval on it."

## Never write (these four sections, STATE, the deck, any talk)

- "skill", "picks near-best proposals", "the referee finds the best proposal", "would work as a screener or reward", "beats a
  random pair" as a finding; any ordering or ranking of arms by R, excess, spread, near-tie share, separated-pair tau or the
  held-out tau; "range restriction explains the drop"; any new reading of "holds" from the held-out label; "independent
  proposal sets"; "significant"; any addendum 4 value in an RQ2 sentence without the ETTh1 plain sentence beside it.
- "the architecture contributes", "architecture matters once normalisation is fixed", "architecture does not matter", "the
  searched shape adds little"; "[field] is the most important field" or "matters most" (A37 ranks shares, two of which on ILI
  RevIN-on differ by 0.009 with no interval); any within-half share set against E8's whole-table share for the same factor
  ("0.08 becomes 0.74"); any within-half marginal mean or share combined at PatchTST/42's or table_best's field values; any
  link from a within-half effect to table_best against PatchTST/42, to RQ3C or to the test; "fANOVA"; "interaction" for
  ETTh1 without "plus seed noise".
- "stable", "stable on test", "generalises", "robust", "confirmed", "consistently", "the ranking holds across time";
  "the halves are independent"; any expectation for the A7 rank check, A23 or RQ3C from A38; any statement about
  table_best, PatchTST/42 or the RQ3C arms from A38, including naming which config is a half's best; any reading of RevIN-off
  0.768 against RevIN-on 0.638 as evidence for either normalisation setting.
- "selection optimism is small", "the remaining gap is real", any fraction of the table_best-vs-PatchTST/42 gap attributed
  to, or left after, optimism ("0.01 of the 0.09"), any subtraction of an A39 difference from an E6 difference; "significant";
  any A39 reading at horizons other than ETTh1 T=336 and ILI T=24; "final validation MSE" for the best-epoch value; any
  Welch interval on the best-epoch value.
- Any of these values beside the word "test" or in a sentence that anticipates the owner's single test run.
- Any of the registered answer sentences in docs/ before the verifier marker and the critic marker of item 2 both exist.

Edited and committed nothing; opened no data/, results/final or results/revalidation; no job, no API call. For acceptance on
re-review: items 1 to 5 applied in scripts/report.py and the regenerated draft (byte-identical to report.py's output), the
critic marker mechanism in place, and this verdict appended verbatim to docs/verdicts/RQ23_sections.md.

Verdict: REVISE

## Re-review of the working tree on ed8a219b (verbatim), 2026-12-05

Read-only. I read `git diff HEAD -- scripts/report.py` in full, the regenerated docs/REPORT_DRAFT.md sections (E5 captions and
spread table, A37, A38, A39), docs/verdicts/RQ23_sections.md, and the five test files' result. I imported scripts/report.py in
memory with OUT redirected to the scratchpad and regenerated the draft; nothing under the repo was written. No data/,
results/final or results/revalidation opened; no git command other than `git log -1`, `git status --porcelain` and `git diff HEAD`.

Blocking items, checked one by one:
1. A39 interval: the header reads "best-epoch (reference, A39 registers no interval on it): seeds 2021 to 2023 | seeds 2024 to
   2030 | difference"; the cells carry the signed difference only (+0.0101, +0.0020, -0.0009, +0.0102, +0.0131, each equal to the
   file's final.diff rounded); the caption carries "beside it as a reference; the registered value, interval and sentences use the
   epochs 1 to 30 column only". Met.
2. Gate: sentences_released() requires the section's verifier marker and results/verify/RQ23/critic_accept; the marker does not
   exist, and the draft prints the withheld note in place of the A37, A38 and A39 sentences (lines 422, 436, 512). With both
   markers simulated in a scratch folder, the released sentences are the registered templates with the file's values (A37 four,
   A38 one, A39 two) and the withheld note disappears. Met.
3. Spread-table caption: "Identical proposal sets are counted once per search seed: ILI grpo_norelabel2_from_ETTh1 search seeds
   5, 6 proposed one identical set, so its row's t intervals count that set twice, as in the E5 caption." Computed from the E5
   files through duplicate_sets. Met.
4. A37 denominator clause present as worded, with 83.4% (ETTh1 T=336) and 3.3% (ILI T=24) read from the whole-table E8 files,
   which match the E8 table's own instance_norm column. Met.
5. E5: the regret clause reads "is read only against the expected regret of a random pair from the same set, with the sign
   conventions in the next paragraph (A24 addendum 4)" and the random-pair caption carries the sign-convention sentences and
   "No reading beyond these differences is made." verbatim. Met.

Non-blocking items applied and checked: "### A37 (descriptive, under E8)" and "### A38 (descriptive, under E8)" sub-headings
(item 1); the A38 rank convention and the overall-Spearman clause (item 2); E6 caption "(A39 table below)" (item 5). The near-tie
clause prints "about 1.41 s on ETTh1 (one seed for 2268 of 2368 pool configs) and 0.82 s on ILI (three-seed means), so
'separated' means at least 0.71 and 1.22 difference-SDs apart respectively; the registered threshold is kept and no pair is
re-labelled", computed from the ledger's E1 seed counts (sqrt(2/n) and 1/f); the counts equal mine (ETTh1: 2268 configs with one
seed, 100 with three; ILI: 2368 with three). No pair is re-labelled and no new tau is computed. Allowed as specified.

Other checks: the regenerated draft is byte-identical to docs/REPORT_DRAFT.md; docs/verdicts/RQ23_sections.md is identical to
the first verdict above; the five test files pass (62 passed, 4 skipped, the opt-in real-file A37 tests), and the tree holds the
same seven changed paths afterwards; no new never-write phrase in the four sections (the sign-convention sentence uses none).

Non-blocking, new:
- The released A39 sentence reads "table_best's validation value on seeds 2024 to 2030"; the caption now fixes which column it
  is, so the template may stay as registered. Optionally insert "(best in epochs 1 to 30)" after "validation value".
- This ACCEPT is of the working tree. It holds for the committed state once the owner commits scripts/report.py, the four test
  files, docs/REPORT_DRAFT.md and docs/verdicts/RQ23_sections.md with this re-review appended verbatim. The owner writes
  results/verify/RQ23/critic_accept only after that commit, then regenerates the draft (the sentences then print) and commits
  the marker and the regenerated draft together; the marker should state the commit it accepts.
- Allowed wording and Never write lists above stand unchanged.

Edited and committed nothing; opened no data/, results/final or results/revalidation; no job, no API call.

Verdict: ACCEPT
