# NeurIPS paper checklist (draft)

Drafted 2026-11-25 from the repository. Question wording is shortened; check it
against the call the paper is submitted to. Each answer points to the file that
supports it. "Open" marks what the authors must still do or decide.

| # | Question | Answer | Where |
|---|---|---|---|
| 1 | Do the claims in the abstract and introduction match the contributions and scope? | Open (left to the authors after the 30 Nov test). The supported claims are null or negative: no search method beats random search on fresh seeds (RQ1 for the CPU methods), no league effect is detected, and the space is a small PatchTST family (A10, A11, A15). The abstract must not claim a win, "competitive" learning, or transformer design. | docs/STATE.md; docs/PLAN.md A10, A11, A15; results/picks/*_analysis.json; results/independent/E4_soumitra.json; docs/ablations.md |
| 2 | Are limitations discussed? | Yes, to be gathered in one section: 74 architectures crossed with 32 training settings; ETTh1 has one seed per config, so its replays are in-sample; tables give validation error only; one LLM family; results of the Mac arms are exploratory; AB-L's registered test is too liberal; E3b's K7 check of the replay table against live training failed on ILI, so every ILI result, including every ablation, holds for the replay table only, not for live training (docs/PLAN.md K7; docs/STATE.md, 23 Nov). | docs/feasible_set.md; docs/prereg_E4.md A18; docs/prereg_ablations.md AB1, AB3; docs/ablations.md |
| 3 | Theory: assumptions and proofs? | Not applicable; there are no theoretical results. | |
| 4 | Can the main results be reproduced from the paper and its supplement? | Partly. CPU analyses re-run from the committed ledger and scripts; the ablation outputs are committed with them. GPU runs need the listed hardware and their own rerun. docs/REPRODUCE.md (Soumitra's audit) is still to come. | results/ledger.jsonl; scripts/; docs/HANDOFF_soumitra.md at e62beff9 (removed from docs/ 1 Dec); docs/REPRODUCE.md (pending) |
| 5 | Open access to data and code? | Partly. Code and result tables are in the repository. The original benchmark files must be downloaded by the user: ETDataset's licence (CC BY-ND 4.0 as recorded in the prereg; to be checked on its page) does not allow redistributing the split files. | scripts/download_data.py; scripts/make_trainval.py; docs/prereg_ablations.md Phase B item 3 |
| 6 | Are the experimental settings specified? | Yes. | configs/; docs/PLAN.md; docs/prereg_E4.md; docs/prereg_ablations.md |
| 7 | Are error bars or significance tests reported and defined? | Partly. Seeds per arm, intervals and what they resample are stated; the ablation tables say in their headers that intervals are Welch t 95%, unadjusted, beside Holm-adjusted p. Each family's Holm size is registered and multiplicity is per family; one Holm over all registered ablation tests is shown as an exploratory, post hoc sensitivity. Family 3's composition is still owed (docs/verdicts/E4_independent_soumitra.md). The registered AB-P and AB-G families ran on Soumitra's RTX (AB2; Soumitra's AB4, 15db163). The result of record is results/ablations/LLM-registered.json (scripts/ablations/llm_registered.py, run once under Diya's AB4, 2ab2996; AB6 made the two AB4 texts one registration), compared field by field with three re-scores in results/ablations/LLM-registered_comparison.json: Anirudh's LLM-rtx.json (verifier's report in docs/verdicts/ablations_rtx_reviews.md), the verifier's blind verify_rtx/ab4/recompute_ab4.json and Soumitra's rtx/RTX_tests.json. The registered results are the AB-P family (Holm over 3: anon vs ref, repair vs ref, scale trend) and the AB-G family (Holm over 2: step trend, KL trend), on ILI held-out AUC in pooled seed-SD units, positive is worse. Their values (difference or rho, interval, p, Holm p, decision) and the comparison's field and disagreement counts are in results/ablations/LLM-registered.json and LLM-registered_comparison.json and are rendered from them by scripts/ablations/report.py in docs/ablations.md (RTX section); they are not typed here (CLAUDE.md rule 5). AB4 report disclosure (AB6 addendum 1, docs/prereg_ablations.md): Diya's 2ab2996 postdates five of the six AB4 DONE lines; analyses (i) to (iii) and the reading rule were registered after the runs and before their author read any value, and stay registered secondary with that caveat. Step-trend caveat: the step levels are nested (shared seeds; a 30-step policy is a prefix of the 60- and 120-step policies up to GPU nondeterminism), so the trend's p is anti-conservative; the headline reading is (ii), the per-policy sign flip (dose-response), and (i), trained policies against the untrained model, both rendered in docs/ablations.md (RTX section) with Diya's reading rule. The ablation tests are secondary and not claims under CLAUDE.md rule 6 (no paired block-bootstrap interval). Detectable effects use the registered normal approximation, which is optimistic for 10-seed arms; the ST section shows the t-quantile version beside it. The Mac runs are exploratory. | leaguetst/eval/stats.py; docs/ablations.md (RTX, one-Holm and ST sections); docs/prereg_ablations.md |
| 8 | Are the compute resources reported? | Partly. Epoch charges and GPU time per record are in the ledger and run files. Two dollar records exist and differ: the E4 rerun's metered spend stated in commit 22111da's message and docs/STATE.md (24 Nov), and the month-to-date Modal summary in results/logs/ab2_modal_billing.txt on origin/soumitra-leg2; the Compute section of docs/ablations.md renders both from those sources, and Soumitra is asked to reconcile them. scripts/ablations/compute.py sums the recorded seconds of every committed search and training record per arm and per card (E3 and E4 on Modal, the RTX arms of AB2 and AB4, the Mac arms of AB3), with target and source epochs, and the RTX queue wall clock including the interrupted run; the totals are in the Compute section of docs/ablations.md (results/ablations/compute.json). Still open: the CPU replays record no seconds; failed E4 attempts left error records with no seconds (34 of 45 policies on 23 Nov); no dollar record is split per arm; the 23 Nov E4 training attempt, superseded by A25 and never deployed, is shown apart as compute only; equal target epochs are not equal compute (A6, A11). | results/ledger.jsonl; results/ablations/compute.json; docs/ablations.md (Compute); docs/STATE.md (24 Nov); results/ablations/mps/; docs/LEG2_anirudh.md |
| 9 | Does the work follow the NeurIPS code of ethics? | Yes to the authors' knowledge: public electricity-transformer and influenza-surveillance series, no personal data. | data/README.md |
| 10 | Broader impacts? | Open (left to the authors after the 30 Nov test): one short paragraph. Likely points: forecasting errors in health surveillance, compute cost of search, and that a null result discourages spending on LLM-driven search in small spaces. | |
| 11 | Safeguards for high-risk data or models? | Not applicable; LoRA adapters of an existing open model trained to write forecaster configs. | |
| 12 | Are existing assets credited and their licences respected? | Partly. Model licences, read on 2026-11-26 from the LICENSE files at the pinned revisions and the licence field of each model card (the fetch report is in docs/verdicts/model_licences.md): Qwen2.5-0.5B-Instruct (7ae5576) and Qwen2.5-1.5B-Instruct (989aa79) are Apache 2.0; Qwen2.5-3B-Instruct (aa8e725, used only in AB-P scale) is under the Qwen Research License (non-commercial use only, s.2a; a model trained on its outputs and distributed must say "Built with Qwen" or "Improved using Qwen", s.4b). Still open: PatchTST, DLinear, RevIN, ETDataset, the CDC ILI data and the software baselines (SMAC3, DEHB, ConfigSpace, Optuna, scikit-learn, transformers, peft) must be cited with licences. | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE ; https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/LICENSE ; https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE ; model cards (current page, not pinned): https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct , https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct , https://huggingface.co/Qwen/Qwen2.5-3B-Instruct ; docs/related_work.md; requirements-*.txt |
| 13 | Are new assets documented? | Planned: the two result tables as a benchmark with a loader and Croissant metadata (Phase B item 3). Not part of this submission unless finished. | docs/prereg_ablations.md Phase B |
| 14 | Crowdsourcing and human subjects: instructions and pay? | Not applicable. | |
| 15 | IRB approval? | Not applicable. | |
| 16 | Declaration of LLM usage? | Yes: Qwen2.5-1.5B-Instruct, prompted and GRPO-trained, is the method under study. Separately, AI coding assistants wrote and ran much of the code and drafted documents under the authors' direction; the verifier and critic passes were AI subagents too, not independent people. The authors decide how to state this under the call's policy. Verdict files: AB-L and E4 (docs/verdicts), and the ablations' CPU and Mac LLM parts (docs/verdicts/ablations_cpu_reviews.md, docs/verdicts/ablations_llm_reviews.md) and the RTX families (docs/verdicts/ablations_rtx_reviews.md). | docs/prereg_E4.md; leaguetst/architect/; CLAUDE.md; docs/HANDOFF_*.md at e62beff9 (removed from docs/ 1 Dec) |

## Open items for the authors

* Authorship: docs/ISSUES.md (23 Nov) leaves the author list open and README.md
  still calls this a solo project.
* Test-row contacts are disclosed in docs/ISSUES.md and should be in the paper.
* The vault step (K0) was open on 23 Nov; say when it was completed.
* Deviations from registration to list in an appendix: A1 to A30 and AB1 to
  AB7, including the E4 rerun after out-of-memory failures, the two retried
  policies (A29), the A24 margin set after prompted Qwen was seen, and the Mac
  arms; and on the ablations:
  * the two amendments both headed AB4: Soumitra's (15db163, origin/soumitra-leg2),
    under which the RTX arms ran, and Diya's (2ab2996, main), committed after
    most of those arms had finished, which names the computation of record,
    registers analyses (i) to (iii) and the reading rule, and sets an 18:00 ET
    deadline; AB6 (27 Nov) makes the two texts one registration (run-time
    rules from Soumitra's, analysis from Diya's), and its addendum 1 records
    that 2ab2996 postdates five of the six AB4 runs and that its "What
    existed" paragraph was wrong in fact;
  * AB5 (510633d): Anirudh's independent computation and the scale trend's
    statistic; its "What existed" paragraph is wrong in fact, corrected with a
    date in docs/ablations.md (Runs, re-runs);
  * the AB3 addenda 1 to 4, all exploratory; addendum 4 was written after a
    critic had reported its values;
  * AB3 addendum 5 (cdcebdfe, 28 Nov, exploratory, registered before any run):
    repaired GRPO on the Mac as a new hypothesis, not a rescue (R0, R1, R2;
    scripts/ablations/llm_mps_repaired.py), descriptive only and never pooled
    with the RTX arms; complete 29 Nov; descriptive; critic-reviewed (addendum 7);
  * AB3 addendum 6 (c3e326f0, 28 Nov, exploratory, while R0 ran and before any
    pilot output was read): applies the critic's review of addendum 5 (the
    effective KL weight replaces the step-size caveat; R0 is an oracle
    diagnostic read against random search over the RevIN-on configs,
    results/ablations/revin-on-random.json; a manipulation check on the KL to
    the base model; the analysis code, scripts/ablations/repair_analysis.py,
    committed before any output was read);
  * AB7 (28 Nov, secondary and post hoc, proposed by the strategy scout after
    every registered result had been seen; never an RQ1 claim): part 1
    (c59f7689), TOST equivalence bounds for the registered nulls
    (results/ablations/TOST.json), and part 2 (5d4c2a8d), four CPU replay arms
    on the ILI table (results/ablations/AB7-arms.json), both rendered in
    docs/ablations.md (ST equivalence and AB7, part 2 sections); AB7 addendum 1
    (disclosure only, after both files were computed and a critic had reviewed
    them; appended at the end of docs/prereg_ablations.md) records
    that the margin's multiple was chosen after the registered differences were
    seen, how wide the margins are, that the S3 prior comes from prompted ETTh1
    searches with ETTh1 feedback, and the unpaired tests under shared random
    numbers;
  * the rerun of the RTX computation after the f9c0d62 fix, with both outputs
    kept (results/ablations/LLM-first-AB4-run.json and LLM-rtx.json);
  * the analyses added after every result was seen, each labelled exploratory
    or descriptive in docs/ablations.md (one Holm over all ablation tests, the
    failure case, the anytime figure, compute, the t-quantile column).
* docs/STATE.md quotes a cross-table rank (1,828) that results/table_stats.json
  now gives as 1,341.
* The registered AB-P and AB-G arms ran on Soumitra's RTX 4080 Laptop GPU (AB2;
  Soumitra's AB4, 15db163). The Apple M4 Pro (torch MPS) runs of the same
  questions are exploratory (AB3) and never pooled with them. The result of
  record is results/ablations/LLM-registered.json (llm_registered.py under
  Diya's AB4; AB6 made the two AB4 texts one registration), and
  results/ablations/LLM-registered_comparison.json compares it field by field
  with the three re-scores (checklist row 7; the counts are rendered in
  docs/ablations.md, RTX section). scripts/ablations/llm_rtx.py
  (this branch; a test pins the llm_tests.py it imports) and llm_registered.py
  (main) both use scripts/ablations/llm_tests.py at sha256 08c72a4c; Soumitra's
  rtx_tests.py reads the 5abbd20 copy (01b70835) from git since 2aa3f889, so
  both run on main.
