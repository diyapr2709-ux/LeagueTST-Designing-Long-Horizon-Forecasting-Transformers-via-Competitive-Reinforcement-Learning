# A42 and A43: checklist, closing list and change logs (copied verbatim from the registration source, 10 Dec 2026)

## Checklist

### The critic's 14 must-fix items (docs/verdicts/RQ1_attempt4_plan.md, 3.1)

1. RQ1's text: covered. The owner kept "with a league" (5 Dec); league_v3 is RQ1's literal arm with its own sequence
   and five policies; "competitive" by family L only (A42.1, A42.3, A42.10, A42.11).
2. Venue, cost and measurement: covered. The owner's venue decision of 8 Dec 2026 evening (503c8ec7) drops Nexus;
   the 8B runs on Zaratan GPUs within the LeagueTST SU cap, CLAUDE.md rule 10 updated; G-S measures each card type
   before any number is registered; every cost a formula in SU at the billed rates (A42.13, A42.14), with the
   training booking cap set mechanically in A42-M; the 640 SU reservation was released (STATE, 5 Dec).
3. The record: covered (A42.2, A42.20 E4 sentence, A42.21).
4. One primary family and G4: covered, adapted to two arms: the critic's sequence per trained arm, attempt level
   0.0125 split and passed on full credit, the three co-conditions; G4's code and synthetic tests are integration
   items before commit (A42.10, A42.23 CG5).
5. Five policies and five SFT students: covered (A42.3); hierarchical interval and per-policy means beside every test
   (A42.10).
6. Reward and objective: covered. Tail score with group rank; step credit at 0.25 of the search advantage's SD, never
   above 0.5, logged; variance filtering at 75%, pairs together; KL 0, direction named for any run that uses it;
   token-sum aggregation applied; truncated importance weight 2; MAIN_V4 registered field by field. The test that the
   trainer runs the preset is an integration item (A42.6, A42.23 CG1 to CG3).
7. Firewall: covered (A42.5, A42.7): provenance allowlist, mandatory fingerprints, content check with positive
   controls, sparse checkout without results/ or data/, test-metric tables refused, the split committed (pinned by the
   XT_PILOT spec). Open: the sampler's split-side check and the import test (A42.23 CG15 to CG17).
8. Deployment integrity: covered (A42.9): Oracle only, no uncharged value, freeze manifest with adapter, deployment
   and analysis hashes before any target lookup, one batch, the critic's timing check.
9. Same-information controls: covered (A42.3): tpe_warm in both sequences, portfolio descriptive, anonymised
   deployments of every LLM arm, base_v3 with the same prompt.
10. Attribution: covered (A42.3 shuffled_v3 with 3 policies, A42.12 attribution family, A42.13 G-RL and G-FP,
    A42.21).
11. Gates: covered (A42.13), with thresholds; dates as the critic ruled (G-RL by 2027-01-10, kill 2027-02-26), which
    the owner kept on 8 Dec 2026.
12. RQ1-T registered separately: covered (A43), with HPO-B's official protocol, the forecasting tables descriptive,
    the interpretation table and "posed after three nulls".
13. Disclosures: covered (A42.18 items 1 to 4, 8, 14; A42.16 power from a committed script [COMPUTE]; cost per arm
    A42.14).
14. Claude: covered (A42.15): locked whole-search reservations, Haiku's long-prompt tier, no fallbacks, anonymised
    only, created_at recorded, first public push 2026-10-29 (owner, 8 Dec 2026), no Fable teacher.

### The caveat audit's open items (27) and dropped rows (3)

* Covered by a clause: C1 (A42.3, A42.6, A42.10), C2 (A42.11), C6 (A42.7), C8 (A42.17), C11 (A42.13 gate 8), C36
  (closed; A42.14), C46 (A42.6), C69 (A42.12), C76 (A42.17), C79 (A42.8), C96 (A42.4, [COMPUTE] at commit), C100
  (A42.9), C101 (A42.18 item 13, disclosed), C104 (A42.12 and A43, partly: no leave-one-family-out for the LLM arms),
  C118 (A42.17), C130 (closed), C47 (A42.18 item 8, disclosed), C48 (A42.18, disclosed), C74 (A42.3, A42.12), C56 (A42.18
  item 16, stated by the committer), C77 (A42.17), C78 (A42.17).
* Covered for attempt 4, with an owner part left: C75 (attempt 4's per-architecture regret registered; the historical
  A15 table open), C116 (attempt 4's addenda; the full appendix open), C117 (attempt 4's costs; the historical
  reconciliation open).
* Owner steps: C7 done by the owner on 8 Dec 2026 (rule-10 lines, cfeac514); C10 (K0) remains the owner's and does not
  block attempt 4.
* Not covered (outside attempt 4): C58 (E8 sentence withdrawal, routed to E8's critic), C114 (E6 commit), C135
  (related-work correction).

### Rulings on the draft's [OWNER] list (critic, section 3)

| item | ruling | reason |
|---|---|---|
| Qwen2.5-7B fallback (A42.4) | **Stands, mechanical.** The 5 Dec decision names it in writing ("Qwen2.5-7B-Instruct fallback"). It replaces Qwen3-8B for every LLM arm only after two base failures at G-S (E12's definition), before any SFT student or value, recorded in A42-M; no further owner decision. A base failure of the 7B: "not run". | My plan verdict asked for written approval or removal; the 5 Dec decision is the written approval. Consistent with CLAUDE.md's "a fallback itself fails" stop. |
| HPO-B meta-train with an unstated metric split (A42.5) | **Admit**, flag set for source HPO-B v3 only by A42's own dated line; provenance labelled "unstated"; disclosed. | Rule 1 covers only ETTh1's and ILI's test split (owner, 8 Dec); HPO-B's response never bears on ETTh1 or ILI; training on HPO-B meta-train is the standard use (S1, S3, S27). Dropping it would leave A43's HPO-B reading as transfer from nothing. |
| Tier C training subset (A42.5) | **s296 at seed 2021**, XT's tables as A40 requires; no further Tier C table for training. | Fits the owner's about 1.4k SU table approval with booking margin (s592 roughly doubles it and could pass the 1.5k line that needs a new yes); RQ3X needs s296 anyway; Tier B surrogates already cover the full 2,368-config space. |
| A43 held-out forecasting tables (A43.2) | **s296, seeds 2021 (XT), 2022 and 2023 (attempt 4)**. | They are descriptive (four tasks, minimum Wilcoxon p 0.125); larger tables buy no test and cost picks' SU. |
| TPE teacher episodes E_T (A42.5) | **2,000 = 500 training tables x 4 TPE episodes** (search seeds 0 to 3) at budget 50 and k = 8; ReST-EM keeps the best 2 per table. Claude episodes, if a tier passes G-T, replace TPE's table by table for as many tables as the $90 cap buys. | sft.select_episodes keeps ceil(half) per table, so one episode per table would select nothing. About 1,000 kept episodes, about 10k rows, a few GPU-hours per student. |
| PICK_E4B reuse (A42.8) | **Reuse**, only rows on a 1g.5gb MIG slice with the current recipe; each (config, target, seed) trained at most once in attempt 4 and its one value serves every arm. Disclose that these values were read before. | Common across arms by construction, so it cannot favour one; saves SU for the never-cut primary picks. |
| uniform_v3's place and the GPU-hour cut order (A42.3, A42.14) | **Seven-step ladder, uniform_v3 first** (5 to 3, then no "competitive"), then train_fraction 0.5, G 16 to 8, inner epochs 2 to 1, updates 150 to 100, tables 32 to 16, shuffled_v3 dropped. Floors: 5 policies each of league_v3 and grpo_v3, 5 students, endpoint, sequences, gates and deployment untouched. | Cutting the controls first spares the primary's RL signal (the owner's standing goal); "competitive" was not supported in E4. The draft's three steps are too shallow (2.6). |
| G-RL date and kill date (A42.13) | **G-RL passed by 2027-01-10 23:59 ET; no attempt-4 job on Nexus or Zaratan starts after 2027-02-26 23:59 ET.** The Nexus projection must fit, at 4 GPUs and 80% availability, between the A42-M commit and 2027-02-12, leaving two weeks for the pick batch. | 23 Dec (the rethink) cannot survive realistic update times plus SFT and queueing, and a calendar miss is a G-RL failure. If the owner's aim is ICML 2027 (paper 22 Jan, the rethink's assumption), these dates must be moved before commit; nothing in PLAN or STATE records that aim, so I rule for the stronger design. |
| Nexus GPU-hour cap (A42.14) | **No cap beyond the calendar and 4 GPUs at once**, unless the sponsor's recorded approval names one (then also that cap). | The owner's 5 Dec approval sets none; the calendar binds. |
| Attempt-4 Zaratan SU cap (A42.14) | **1,000 SU of bookings** (spent plus outstanding worst cases: PICK_V4 and A43's seed-2022 and 2023 tables), and never more than the LeagueTST remainder minus outstanding XT and RQ3X bookings. | 3,102 SU left on 5 Dec, minus the pilot's 11.95, minus about 1.4 to 1.5k for XT and 500 for RQ3X (A40 R9), leaves about 1.09k; 1,000 keeps a margin inside the 4.0 kSU cap. My pick estimate (about 300 to 450 SU expected) fits; the SU cut order handles the rest. |
| SU tie-break after the pick count (A42.14) | **Ruled now**: after the four drafted cuts, Claude and Fable picks, then fresh seeds 4003 and 4004 for every arm alike (E4b's two-seed endpoint, recorded); then the primary is "not run for budget". | No choice is left for after the counts. |
| created_at and first-public-push dates (A42.15) | created_at: **the committer records it from the Models API** (GET /v1/models/{id}, no charge) before the pilot. First public push date: **OWNER-ONLY** (section 4). | created_at is retrievable by any key holder; the push date is a fact only the owner has. |
| Licences table (A42.18 item 15) | **The committer compiles it from the external MANIFEST before the training bundle**; HPO-B's and LCBench's unclear licences disclosed; derived arrays stay outside the repository (A41's rule). | A record, not a decision; the owner approved the sources on 5 Dec. |
| Test evaluation status (A42.18 item 16) | **Mechanical**: the committer states at commit and at the freeze whether results/test_access.log holds any line (A40's precedent). | A file fact. |
| RQ3X values read status (A42.18 item 17) | **Mechanical**: recorded in STATE at commit (A40's precedent). | A file fact. |
| K0 (A42.18 item 19) | **OWNER-ONLY**, not blocking attempt 4. | Only the owner can date K0. |
| Pin-list refresh (A42.17) | **Do not refresh** docs/e4b.sha256 or docs/e4_rerun.sha256 (registered pins); the committer writes docs/attempt4.sha256 and a dated ISSUES line listing stale pins. | Refreshing a registered pin rewrites history. |
| Naming rule (A42.17) | **Venue names as PLAN uses them (Nexus, Zaratan, partition or slice type); no login, host name or scratch path in committed records.** | A records rule, not a fact; the owner's open IS1 naming row concerns old records and is unaffected. |
| G-V's sponsor approval and rule-10 lines (A42.13 gate 1) | **OWNER-ONLY** (section 4). | A fact only the owner has, and a hard rule's reading. |
| Commit of A42 and A43 | **Allowed** (the owner authorised everything except pushing). | |

Note (docs/PLAN.md, "Owner decision on the 8B venue, 8 Dec 2026 evening", commit 503c8ec7): the rulings above that name Nexus (the Nexus projection under the dates, the Nexus GPU-hour cap, Nexus in
the naming rule) are superseded by the owner's venue decision; A42.13 rows 1, 2, 5, 9 and 10 and A42.14 carry the
Zaratan form. The dates stand.

### OWNER-ONLY slots (critic, section 4), as the owner filled them on 8 Dec 2026 (commit cfeac514)

1. **Nexus sponsor's approval**, recorded verbatim in docs/ISSUES.md with its date, and any GPU-hour cap or job
   limit it names (fact only the owner has; gate G-V).
   Filled: docs/ISSUES.md row of 2026-12-08: the sponsor approved LeagueTST's use of UMIACS Nexus (partition tron) for
   the Qwen3-8B training, "with no GPU-hour cap or job limit named beyond the default QoS (at most 4 GPUs at once)".
   A42.13 row 10's Nexus cap is therefore 4 GPUs at once and the calendar, no GPU-hour cap.
   Superseded: the owner dropped Nexus the same evening (docs/PLAN.md, "Owner decision on the 8B venue, 8 Dec 2026 evening", commit 503c8ec7); the approval is not used.
2. **Rule 10 lines** beside CLAUDE.md's rule 10: Nexus (tron, A6000, at most 4 GPUs) runs the 8B SFT, training,
   gates and LLM deployment and receives the sparse training checkout, the training bundle and, after the freeze
   record, the deployment bundle holding the ETTh1 and ILI validation tables; Zaratan MIG 1g.5gb slices run picks and
   external tables (hard rule's reading; gate G-V).
   Filled (cfeac514), then updated (503c8ec7): CLAUDE.md rule 10 now reads "Venues set by the owner, 8 Dec 2026 (Nexus
   dropped the same evening): Zaratan GPUs of any available type (A100, H100, V100; msai635-class, within the
   LeagueTST SU cap; the card per stage is the one the smoke measures as cheapest per unit of work) run the 8B SFT,
   training, gates and LLM deployment and receive the sparse training checkout, the training bundle and, after the
   freeze record, the deployment bundle holding the ETTh1 and ILI validation tables; Zaratan MIG 1g.5gb slices run
   picks and external tables."
3. **Rule 5 line for attempt 4**, in the form of the 8 Dec line: attempt 4's non-ledger result files (results/
   attempt4/, A43's HPO-B and forecasting results, the external-ledger rows of A43's seed-2022 and seed-2023 tables)
   are append-only, written once, and reach docs/ only through scripts/report.py (hard rule's reading). Until it
   exists, no attempt-4 number other than PICK_V4's enters docs/ or the report; training may start without it.
   Filled: docs/PLAN.md, "Owner decisions for the fourth RQ1 attempt, 8 Dec 2026", commit cfeac514, "Rule 5 for attempt 4", in A42.17's words.
4. **The repository's first public push date** (fact), for the created_at bar on teacher duty.
   Filled: 2026-10-29; the repository was public from its creation (owner, 8 Dec 2026). Fable 5.2 (created
   2026-11-09) therefore runs on anonymised tables only, as A42.15 already requires.
5. **K0's dated outcome** (fact; not blocking attempt 4).
   [OWNER: K0's dated outcome (A42.18 item 19); open, not blocking attempt 4]
6. **The dates of A42.13 row 9** (G-RL passed by 2027-01-10 23:59 ET; no attempt-4 job after 2027-02-26 23:59 ET; and
   A42.14's 2027-02-12 line, two weeks before the kill date), as the critic ruled them.
   Filled: the owner kept the critic's dates on 8 Dec 2026; attempt 4 is not aimed at the ICML 2027 deadlines.

### [MEASURE] and [COMPUTE] marks

* [MEASURE] (recorded in addendum A42-M with the sha256 of the output files, before any SFT student, policy or Claude
  call): t_G, t_L, t_E, t_F, t_D, t_V, t_H, peak GPU memory, decode tokens per second, the mean sampler/trainer gap,
  and, descriptively, the base's parse-failure and forced-close rates, return SD and anchor hit rate (G-S, one
  short run per card type, grpo_v3 and league_v3), each card's billed rate r_c, the storage sizes of A42.4, and C_train
  from zrun's SU ledger at the A42-M commit (A42.14); c_long and c_short (XT_PILOT cost check). Measured later and applied by a
  registered formula, not by a commit: each Claude tier's cost per search (G-T pilot), which sets the teacher-set
  size and n_C.
* [COMPUTE], filled before A42's commit: the Qwen prompt template sha256 and the Claude rendering's sha256 (A42.4); Qwen3-8B's licence and config at the pinned revision (A42.4); c_pick from the committed sacct files, by scripts/rl4_c_pick.py (A42.14); scripts/rl4_power.py outputs (A42.16).
* Recorded after A42's commit where the text places them, not [COMPUTE] marks of step (1): R, counted from the TPE teacher episodes run between the two commits and recorded in A42-M (A42.14); V's table list and digests, committed with A42-M (A42.5); the training bundle's manifest and guard record, committed before the first SFT student (A42.5, A42.7, A42.23 CG29).

## Closing list: what was applied

Every replacement text of the critic's section 5 was copied from critic_registration_RQ1_attempt4.md by line range
(no retyping), so each is word for word; inline phrases were replaced in place.

| E | what | section of this text |
|---|---|---|
| E1 | two-step commit paragraph ("on any attempt-4 table", A42-M contents, the 7B exception, TPE episodes between commits) | header |
| E2 | seed blocks paragraph (shuffled_v3 on seeds 0 to 59); rows uniform_v3, shuffled_v3, tpe_warm and portfolio (target's shape); proposals per step and step limits (58 steps, idle 8) | A42.3 |
| E3 | fallback bullet (mechanical, two base failures); Claude rendering of the prompt with its own [COMPUTE] digest | A42.4 |
| E4 | HPO-B meta-train admitted with the unstated-metric flag; Tier A converter rule (cells as draws, at least 100 cells); LCBench after A41 items 1 to 3; Tier C s296 seed 2021; pool weighting by source; 2,000 TPE episodes (500 tables x 4, best 2 kept); V and M seed sets; A40 display rule | A42.5 |
| E5 | one draw of 40 tables and the pair-aware streaming filter; token-sum constant 296; updates and train_fraction; mismatch stop and resume as job chains; median-baseline reason; final checkpoint and gates in their own job | A42.6 |
| E6 | RQ3X firewall (A40 R8) | A42.7 |
| E7 | PICK_E4B reuse (MIG rows with the current recipe only); deployment rerun counts as retried | A42.8 |
| E8 | freeze contents (HPO-B harness, Claude arms, list hashes); Claude inside the batch; Truth wording; A18's offset on the ETTh1 target; env-default bullet deleted | A42.9 |
| E9 | credit as p* = max(p_main, p_worst, p_anon); validity as graph-based closed testing; "RQ1: yes" with family L in the same sentence; G4 refusals and global-null test | A42.10 |
| E10 | family L at Holm 0.025 with p*; no league wording if uniform_v3 is cut to 3 | A42.11 |
| E11 | attribution family on seeds 0 to 59 with the rule-6 sentence; Claude family against the anonymised-copy runs | A42.12 |
| E12 | gate rows 2 (G-S criteria and fix rule), 5 (G-RL process), 6, 7 (three-level intervals), 9 (dates 2027-01-10 and 2027-02-26), 10 (caps: 4 GPUs, 1,000 SU) | A42.13 |
| E13 | t_D and t_V; R counted between commits; H_gate with 24 policies; Nexus pass rule (0.8 of hours to 2027-02-12); SU formulas (A43's seed-2022 and 2023 tables only); seven-step cut ladder; SU cut order with the tie-break | A42.14 |
| E14 | max_tokens 8,192 and step limits for Claude; created_at procedure; round-robin comparator seeds; Fable seeds 0, 20, 40, 60, 80 | A42.15 |
| E15 | pin list kept with a dated ISSUES line; naming rule; rule-5 reading for attempt 4 | A42.17 |
| E16 | items 15, 16, 17 and 19 reworded; items 20 to 27 added | A42.18 |
| E17 | RQ1 answer sentence; mechanism wording ("learns from the reward" never); four never-writes added | A42.20, A42.21 |
| E18 | code gaps replaced by the critic's section 6 (status paragraph and C1 to C25) | A42.23 |
| E19 | HPO-B task list from the split file; held-out tables s296, seeds 2021 to 2023 | A43.2 |
| E20 | cell semantics as draws; G-ID stop applies to A43 | A43.3 |
| E21 | Wilcoxon details and worst case; credit with p* | A43.4 |
| E22 | cell-handicap disclosure | A43.5 |
| E23 | header's repo line (78ebde3e, A40 and A41 committed); "Lists for the owner" replaced by the critic's section 3 rulings and section 4 OWNER-ONLY list | header; Checklist |

Rulings of the critic's section 3 that needed an edit outside an E text: A43.5's conditional bullet on HPO-B not being
admitted is removed (HPO-B meta-train is admitted, E4); the caveat map rows C56, C77 and C78 and the checklist follow
the rulings on the test-evaluation statement, the pin lists and naming.

Consistency edits (no E text, needed so the text does not contradict an E text): the A42 header and the A42.13
introduction say "before the first GPU minute of attempt 4 on any attempt-4 table" (critic 2.4 item 3); the Tier A
bullet's parenthetical now points to E4's converter rule instead of describing averaged cells; the checklist's
references to the old A42.23 items now name the critic's C numbers.

Owner's answers of 8 Dec 2026 (docs/PLAN.md block of that date, docs/ISSUES.md row of 2026-12-08, CLAUDE.md rule 10;
commit cfeac514) fill the slots in A42.13 rows 1 and 9, A42.15 (first public push 2026-10-29), A42.17 (rule 5), the
caveat map row C7, the checklist and the OWNER-ONLY list. The Claude created_at dates the coordinator read from the
Models API on 8 Dec are recorded in A42.15. Only K0's dated outcome stays an [OWNER] slot (A42.18 item 19, OWNER-ONLY
item 5), and it does not block attempt 4.

Notes for the committer: E13's [COMPUTE] sentence ends "(E1)", the critic's label for the header's two-step commit
paragraph; it is kept word for word. [MEASURE] marks go into A42-M; [COMPUTE] marks are filled before A42's commit.

## Changes for the owner's venue decision of 8 Dec 2026 evening (commit 503c8ec7)

Only what the decision forces; every other accepted word is unchanged. For the critic to check these and nothing else:

| # | change | section |
|---|---|---|
| V1 | [MEASURE] mark: the Zaratan smoke per card type, billed rates and storage sizes replace "the Nexus smoke" | Marks |
| V2 | new bullet: storage of the 8B weights, environment and checkpoints on Zaratan scratch (group quota pre-flight, copy-then-delete) | A42.4 |
| V3, V4 | resume as chains of Zaratan Slurm jobs; each job's time limit set so its booking fits the training cap; a chain that cannot fit stops and the policy counts as failed | A42.6 |
| V5 | 8B jobs run from the sparse checkout, never zrun's layout that links data/trainval/; pre-flight refusals; same-filesystem separation stated | A42.7 |
| V6 | G-V: Zaratan GPU partition, storage fits the quota; Nexus approval not used | A42.13 row 1 |
| V7 | G-S: one short run per card type (V100, A100, H100) on 2 tables, 90 minutes, in bfloat16, booked against C_train in cost order; ineligible cards; base failure only if every card fails | A42.13 row 2 |
| V8 | G-RL: no other policy starts before G-RL passes (SU is charged on Zaratan) | A42.13 row 5 |
| V9 | calendar: "on Zaratan" (Nexus removed) | A42.13 row 9 |
| V10 | caps: Zaratan GPU bookings at most C_train, at most 4 GPU jobs at once; MIG 1,000 SU; both with XT and RQ3X within the LeagueTST remainder | A42.13 row 10 |
| V11 to V19 | per-card symbols and rates; t_E as 32 x t_V; card per stage chosen by SU per unit of work; SU_GPU; pass rule against C_train (fixed at A42-M, after the smoke's spend); C_train's formula and when it is fixed; G-$ at A42-M; ladder named for the GPU projection; cost reporting in GPU-hours and SU with the card | A42.14 |
| V20 | naming: venue Zaratan with partition, card or slice type | A42.17 |
| V21, V22, V23 | devices (item 11); job chains on Zaratan (item 26); new item 28 disclosing Nexus approved then dropped, the shared SU cap, "not run for compute" accepted, the trainval copy on the same filesystem | A42.18 |
| V24 | May-write cost words: GPU-hours and SU, card types | A42.20 |
| V25 | caveat map C6 names the 8B venue | A42.22 |
| V26, V27, V28 | CG4 chains Zaratan jobs; CG10 smoke per card type; new CG26 (Zaratan GPU launch path and C_train) and CG27 (storage pre-flight) | A42.23 |
| V29 | checklist item 2 | Checklist |
| V30 | note under the critic's rulings: its Nexus rulings are superseded, dates stand | Rulings |
| V31, V32 | OWNER-ONLY slots 1 and 2: Nexus approval superseded; rule 10's updated wording quoted | OWNER-ONLY slots |
| V33 | [MEASURE] list: per-card smoke, rates, storage sizes, C_train | [MEASURE] and [COMPUTE] marks |

## Changes for the critic's Addendum 2 (W1 to W9, applied word for word)

| W | change | section |
|---|---|---|
| W1 | B_XT defined before and after XT's specs are committed (1,500 SU approval minus XT's spend until then); C_train never above the msai635-class balance Slurm reports | A42.14 (C_train) |
| W2 | league smoke's rival pool seeded with three distinct adapters; A100 smoked first, H100 only if it could change A42-M's decision, V100 not eligible and not smoked, a smoke stopped at its limit makes its card ineligible; a job chain changes card type only at a resume | A42.13 row 2 |
| W3 | new bullet: every 8B job in bfloat16; V100 ineligible; no stage in float16 | A42.4 |
| W4 | a write refused for quota during a job is an infrastructure interruption | A42.4 (storage bullet) |
| W5 | interleaved policy starts after G-RL, at most 4 jobs at once | A42.13 row 5 |
| W6 | runtime audit hook (sys.addaudithook) and symlink refusal; a policy whose hook fires is failed and recorded in ISSUES | A42.7 (training checkout bullet) |
| W7 | A43's seed-2022 and seed-2023 tables built only after G-RL passes and before the freeze | A43.2 |
| W8 | 8B bookings in zrun's SU ledger; two tests added to CG26 | A42.23 CG26 |
| W9 | new CG28 (audit hook and symlink tests); bfloat16 support recorded per card type and a card without it refused before any smoke job, added to A42.13 row 2's eligibility rule (as its own sentence after W2's insertion) and to CG10 | A42.23 CG28, CG10; A42.13 row 2 |

Placement notes: W9's sentence follows W2's insertion in row 2's "if it fails" column and ends CG10; in both places it
starts a new sentence, so its first word is capitalised ("The smoke records ..."), otherwise word for word. Row 2's header cell still reads "one short run per card type: V100, A100, H100" (V7, accepted
in Addendum 2); W2's text now says V100 is not smoked, and the header was left as accepted because nothing else was to
change.

## Change after the critic's Addendum 2 (for its final check)

* A42.10: one "Stated now" sentence from the code verifier of 9 Dec 2026, worded by the critic's Addendum 3 (the 0.0125
  control is for the twelve hypotheses about the realised policies, not for a method-level hypothesis; read as A42.19
  states). No number is stated.
* A42.6, filtering bullet: the streaming filter's warm-up (fewer than 8 means in the window), the order of test and
  append, and the window restored on resume (verifier B9 (b); critic Addendum 3).
* A42.5, A42.6, A42.7 and A42.23: the critic's Addendum 4 edits N15-1, N15-2 and N17-1 to N17-5 applied word for word
  (the league's start checkpoint and its rival draw before update 21; BundleGuard at the training venue and the
  fingerprint scope of A42.5; new CG29, the training bundle's guard record).
