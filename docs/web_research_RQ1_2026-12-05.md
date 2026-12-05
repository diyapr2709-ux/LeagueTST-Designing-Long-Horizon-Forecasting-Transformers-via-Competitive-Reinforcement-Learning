# Lit-scout: evidence for RQ1's fourth attempt (multi-table GRPO architect)

Written 2026-12-05 by a read-only lit-scout agent. No repo file was edited and nothing was run; no data/, results/final/
or results/revalidation/ file was opened. Inputs read: CLAUDE.md, the top entry of docs/STATE.md,
scratchpad_c39700ea/rl_agent/design.md (all sections) and scratchpad_c39700ea/scout_rl_methods.md (skimmed, to add to it
rather than repeat it).

Rules for this file:
* Every paper below was opened in this session (arXiv abstract, arXiv/ar5iv HTML, or a proceedings page). Quotes were
  taken with a fetch tool that returns short verbatim excerpts (about 125 characters at most), so many quotes are
  sentence fragments. Section, table and figure numbers come from the opened page.
* Some ar5iv renderings double digits (for example "6464" for 64); where a number could be such an artefact it is flagged.
* "Scout's reading" marks my inference, not a paper's claim. Arithmetic is marked as mine and is not a ledger number
  (CLAUDE.md rule 5).
* Papers the earlier methods scout opened but I did not reopen (for example PatchTST 2211.14730, ReST-EM, DeepSeek-R1,
  EVOLvE, IsoCompute, NAP, πBO) are not cited here. The design's citations of them rest on that scout's record.

## Sources

Opened = the page was fetched and read in this session. "Abstract only" means only the arXiv abstract page was read, so
only abstract-level claims are used.

| id | Title (short) | Venue | Year | URL | Opened |
|---|---|---|---|---|---|
| S1 | OptFormer: Towards Learning Universal Hyperparameter Optimizers with Transformers | NeurIPS 2022 (arXiv comment) | 2022 | https://arxiv.org/abs/2205.13320 ; https://ar5iv.labs.arxiv.org/html/2205.13320 | yes |
| S2 | MetaBO: Meta-Learning Acquisition Functions for Transfer Learning in BO | ICLR 2020 (mlanthology) | 2020 | https://arxiv.org/abs/1904.02642 ; https://ar5iv.labs.arxiv.org/html/1904.02642 ; https://mlanthology.org/iclr/2020/volpp2020iclr-metalearning | yes |
| S3 | FSBO: Few-Shot Bayesian Optimization with Deep Kernel Surrogates | ICLR 2021 | 2021 | https://arxiv.org/abs/2101.07667 ; https://ar5iv.labs.arxiv.org/html/2101.07667 | yes |
| S4 | PFNs4BO: In-Context Learning for Bayesian Optimization | ICML 2023 (PMLR 202) | 2023 | https://arxiv.org/abs/2305.17535 ; https://ar5iv.labs.arxiv.org/html/2305.17535 | yes |
| S5 | ifBO: In-Context Freeze-Thaw BO for HPO | ICML 2024 | 2024 | https://arxiv.org/abs/2404.16795 ; https://arxiv.org/html/2404.16795 | yes |
| S6 | HyperBO: Pre-trained Gaussian Processes for BO (PD1) | JMLR 25(212) | 2024 | https://arxiv.org/abs/2109.08215 ; https://arxiv.org/html/2109.08215v6 | yes |
| S7 | MPHD: Transfer Learning for BO on Heterogeneous Search Spaces | TMLR (journal ref) | 2024 | https://arxiv.org/abs/2309.16597 ; https://arxiv.org/html/2309.16597v2 | yes |
| S8 | Deshwal et al., Sample-Efficient BO with Transfer Learning for Heterogeneous Search Spaces | not stated on opened page | 2024 | https://ar5iv.labs.arxiv.org/html/2409.05325 | yes |
| S9 | OmniPred: Language Models as Universal Regressors | TMLR | 2024 | https://arxiv.org/abs/2402.14547 ; https://arxiv.org/html/2402.14547v6 | yes |
| S10 | RIBBO: Reinforced In-Context Black-Box Optimization | IJCAI 2025, pp. 8939-8947 | 2025 | https://arxiv.org/abs/2402.17423 ; https://arxiv.org/html/2402.17423v3 ; https://www.ijcai.org/proceedings/2025/994 | yes |
| S11 | ZeroShotOpt: Towards Zero-Shot Pretrained Models for Efficient BBO | arXiv preprint | 2025 | https://arxiv.org/html/2510.03051 | yes |
| S12 | GRPOformer: HPO via Group Relative Policy Optimization | arXiv preprint | 2025 | https://arxiv.org/abs/2509.17105 ; https://arxiv.org/html/2509.17105 | yes |
| S13 | SemanticOpt: Towards LLM-Based Semantic Black-Box Optimization | arXiv preprint (v3 May 2026) | 2025 | https://arxiv.org/abs/2510.25404 ; https://arxiv.org/html/2510.25404 | yes |
| S14 | LLAMBO: Large Language Models to Enhance Bayesian Optimization | ICLR 2024 (poster) | 2024 | https://arxiv.org/abs/2402.03921 ; https://arxiv.org/html/2402.03921v2 | yes |
| S15 | OPRO: Large Language Models as Optimizers | ICLR 2024 | 2024 | https://arxiv.org/abs/2309.03409 ; https://arxiv.org/html/2309.03409v3 | yes |
| S16 | Zhang et al., Using Large Language Models for Hyperparameter Optimization | arXiv preprint (no venue on page) | 2023/2024 | https://arxiv.org/abs/2312.04528 ; https://arxiv.org/html/2312.04528v2 | yes |
| S17 | GENIUS: Can GPT-4 Perform Neural Architecture Search? | arXiv preprint | 2023 | https://arxiv.org/html/2304.10970 | yes |
| S18 | Gupta et al., LLMs for Bayesian Optimization in Scientific Domains: Are We There Yet? | EMNLP 2025 | 2025 | https://arxiv.org/abs/2509.21403 ; https://arxiv.org/html/2509.21403 | yes |
| S19 | Rodrigues and Vas, When Is an LLM Worth It for HPO? A Budget-Matched Study | arXiv preprint | 2026 | https://arxiv.org/html/2606.21641v1 | yes |
| S20 | Ferreira et al., Can LLMs Beat Classical HPO Algorithms? A Study on autoresearch | arXiv preprint | 2026 | https://arxiv.org/abs/2603.24647 | abstract only |
| S21 | AgentHPOBench | arXiv preprint | 2026 | https://arxiv.org/abs/2607.29626 | abstract only (HTML 404) |
| S22 | Surina et al., Algorithm Discovery With LLMs: Evolutionary Search Meets RL | arXiv preprint | 2025 | https://arxiv.org/abs/2504.05108 | abstract only |
| S23 | Paprika: Training a Generally Curious Agent | ICML 2025 | 2025 | https://arxiv.org/abs/2502.17543 ; https://arxiv.org/html/2502.17543v4 | yes |
| S24 | Schmied et al., LLMs are Greedy Agents: Effects of RL Fine-tuning | arXiv preprint | 2025 | https://arxiv.org/abs/2504.16078 ; https://arxiv.org/html/2504.16078 | yes |
| S25 | Krishnamurthy et al., Can large language models explore in-context? | NeurIPS 2024 | 2024 | https://arxiv.org/abs/2403.15371 | abstract only |
| S26 | LaMer: Meta-RL Induces Exploration in Language Agents | ICLR 2026 | 2026 | https://arxiv.org/abs/2512.16848 | abstract only |
| S27 | HPO-B: A Large-Scale Reproducible Benchmark for Black-Box HPO | NeurIPS Datasets and Benchmarks 2021 | 2021 | https://arxiv.org/abs/2106.06257 ; https://ar5iv.labs.arxiv.org/html/2106.06257 ; https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/ec8956637a99787bd197eacd77acce5e-Abstract-round2.html | yes |
| S28 | HPOBench: Reproducible Multi-Fidelity Benchmark Problems for HPO | NeurIPS Datasets and Benchmarks 2021 | 2021 | https://arxiv.org/abs/2109.06716 ; https://ar5iv.labs.arxiv.org/html/2109.06716 | yes |
| S29 | Demšar, Statistical Comparisons of Classifiers over Multiple Data Sets | JMLR 7:1-30 | 2006 | https://www.jmlr.org/papers/v7/demsar06a.html | yes (abstract page) |
| S30 | Lindauer and Hutter, Best Practices for Scientific Research on NAS | JMLR 21(243) | 2020 | https://www.jmlr.org/papers/v21/20-056.html ; https://ar5iv.labs.arxiv.org/html/1909.02453 | yes |
| S31 | Li and Talwalkar, Random Search and Reproducibility for NAS | UAI 2019 (journal ref) | 2019 | https://arxiv.org/abs/1902.07638 ; https://ar5iv.labs.arxiv.org/html/1902.07638 | yes |
| S32 | Yang et al., NAS evaluation is frustratingly hard | ICLR 2020 | 2020 | https://arxiv.org/abs/1912.12522 ; https://ar5iv.labs.arxiv.org/html/1912.12522 | yes |
| S33 | NAS-Bench-201 | ICLR 2020 (spotlight) | 2020 | https://arxiv.org/abs/2001.00326 ; https://ar5iv.labs.arxiv.org/html/2001.00326 | yes |
| S34 | Hyperband | JMLR 18(185) | 2018 | https://jmlr.org/papers/v18/16-558.html ; https://ar5iv.labs.arxiv.org/html/1603.06560 | yes |
| S35 | Agarwal et al., Deep RL at the Edge of the Statistical Precipice | NeurIPS 2021 | 2021 | https://arxiv.org/abs/2108.13264 | abstract only |
| S36 | Bouthillier et al., Accounting for Variance in ML Benchmarks | MLSys 2021 (arXiv: "Submitted to MLSys 2021") | 2021 | https://arxiv.org/abs/2103.03098 ; https://ar5iv.labs.arxiv.org/html/2103.03098 | yes |
| S37 | Bordt et al., Elephants Never Forget: Memorization and Learning of Tabular Data in LLMs | COLM 2024 ("COLM camera ready") | 2024 | https://arxiv.org/abs/2404.06209 ; https://arxiv.org/html/2404.06209v3 | yes |
| S38 | Wu et al., Reasoning or Memorization? Unreliable Results of RL Due to Data Contamination | AAAI 2026 (arXiv comment) | 2025 | https://arxiv.org/abs/2507.10532 | abstract only |
| S39 | Yin et al., Enhancing Zero-Shot TS Forecasting in Off-the-Shelf LLMs via Noise Injection | arXiv preprint | 2025 | https://arxiv.org/abs/2512.20140 | abstract only |
| S40 | Fidel-TS: A High-Fidelity Multimodal Benchmark for TS Forecasting | arXiv preprint | 2025 | https://arxiv.org/abs/2509.24789 | abstract only |
| S41 | TSFMAudit: Data Contamination Auditing in Forecasting TSFMs | arXiv preprint | 2026 | https://arxiv.org/abs/2605.26161 | abstract only |
| S42 | EvoCast: Autonomous Research Agents for Forecasting Architecture Evolution | arXiv preprint | 2026 | https://arxiv.org/abs/2610.04517 | abstract only |
| S43 | DeepSeekMath (introduces GRPO) | arXiv preprint | 2024 | https://arxiv.org/abs/2402.03300 ; https://arxiv.org/html/2402.03300v3 | yes |
| S44 | DAPO: An Open-Source LLM RL System at Scale | NeurIPS 2025 | 2025 | https://arxiv.org/abs/2503.14476 ; https://arxiv.org/html/2503.14476v2 ; https://papers.nips.cc/paper_files/paper/2025/hash/a4277440d50f1f15d2cb4c14f7e0c0d2-Abstract-Conference.html | yes |
| S45 | Dr. GRPO: Understanding R1-Zero-Like Training: A Critical Perspective | arXiv preprint (venue not confirmed on an opened page) | 2025 | https://arxiv.org/abs/2503.20783 ; https://arxiv.org/html/2503.20783 | yes |
| S46 | GiGPO: Group-in-Group Policy Optimization for LLM Agent Training | NeurIPS 2025 (arXiv comment) | 2025 | https://arxiv.org/abs/2505.10978 ; https://arxiv.org/html/2505.10978 | yes |
| S47 | RAGEN / StarPO: Self-Evolution in LLM Agents via Multi-Turn RL | arXiv preprint | 2025 | https://arxiv.org/abs/2504.20073 ; https://arxiv.org/html/2504.20073 | yes |
| S48 | Spurious Rewards: Rethinking Training Signals in RLVR | arXiv preprint | 2025 | https://arxiv.org/abs/2506.10947 | abstract only |
| S49 | MC-GRPO: Median-Centered GRPO for Small-Rollout RL | arXiv preprint | 2026 | https://arxiv.org/abs/2601.22582 | abstract only |
| S50 | Zhu and Kang, Noisy Data is Destructive to RLVR | arXiv preprint | 2026 | https://arxiv.org/abs/2603.16140 | abstract only |
| S51 | Yue et al., Does RL Really Incentivize Reasoning Capacity Beyond the Base Model? | NeurIPS 2025 (oral, journal ref on arXiv) | 2025 | https://arxiv.org/abs/2504.13837 ; https://arxiv.org/html/2504.13837 | yes |
| S52 | Razin et al., Vanishing Gradients in Reinforcement Finetuning of LMs | ICLR 2024 | 2024 | https://arxiv.org/abs/2310.20703 | abstract only |
| S53 | Razin et al., What Makes a Reward Model a Good Teacher? An Optimization Perspective | NeurIPS 2025 | 2025 | https://arxiv.org/abs/2503.15477 | abstract only |
| S54 | LlMBO: How Low Can You Go: Fine-Tuning LLMs with BO | arXiv preprint | 2026 | https://arxiv.org/abs/2610.18504 | abstract only; not used as evidence (BO tunes an LLM, the reverse direction) |

**Found in search but not opened, so not cited:** AgentHPO (2402.01881), LLMatic (2306.01102), Optuna vs Code Llama
(2504.06006), BoLT (2605.17000), LLMSYS-HPOBench (2605.08305), GA-NAS (2105.09356), Universal offline BBO via LM
embeddings (2506.07109), Training diffusion LMs for BBO (2603.17919), SPICE (2601.03015), LLM agents for time-series
survey (2608.26226), Time-LLM, LLM4TS. MetaBO's OpenReview page (browser check) and its iclr.cc page (HTTP 404) could not be
opened; its venue rests on the mlanthology page. No opened source measured whether an LLM recalls PatchTST's ETTh1
numbers (see Q4).

---

## Q1. Prior work that trains an optimizer or search policy across many tasks and tests on held-out tasks

### 1a. Summary table

"RS" = random search. "Held-out family" asks whether the test tasks came from a search space or function family absent
from training. Margins are as stated on the opened pages; where no number was reported, the cell says so.

| Paper | Trained on | Held-out protocol | Baselines (TPE?) | Budget, repeats | Margin over RS / TPE | Held-out family? |
|---|---|---|---|---|---|---|
| OptFormer S1 | ~750K real Vizier studies, 10M generated HPO-B studies, 10M BBOB studies; one 250M model | temporal split (real data); HPO-B test datasets; 5 BBOB functions held out | RS, GP-UCB, Vizier, ABLR, FSBO, HyperBO; no TPE | 100 trials; 5 runs | "outperforms all baselines across the board"; no RS number in the part read | HPO-B: no (test spaces are also in meta-train); BBOB: 5 held-out functions |
| MetaBO S2 | PPO-trained acquisition on draws of one function class; HPO on 35 datasets | unseen draws from the same distribution; 15 held-out datasets | EI, TAF; no RS, no TPE | median over 100 runs | beats EI and TAF | no, by design |
| FSBO S3 | deep-kernel GP meta-trained on AdaBoost, GLMNet, SVM metadata | leave-one-task-out within each space | RS, GP, GP(WS), RGPE, MetaBO, ABLR, MHGP; no TPE | 50 to 100 trials; 10 repeats; Wilcoxon | Table 1 means: regret 0.80 vs 2.16 (AdaBoost), 0.16 vs 0.29 (GLMNet), 0.36 vs 0.83 (SVM) against RS | no |
| PFNs4BO S4 | synthetic priors only; 7 HPO-B validation spaces chose the prior's settings | 9 HPO-B test spaces; Bayesmark; PD1 | RS, GP, DNGO, DGP, HEBO, OptFormer; HyperOpt on Bayesmark | 50 evaluations; 5 to 10 repeats | HEBO+ prior "outperforms the baselines" on HPO-B; no RS number | yes (never trained on these benchmarks) |
| ifBO S5 | synthetic learning curves only | LCBench (35), PD1 (16), Taskset (24) | DyHPO, DPL, Hyperband, ASHA, FT-BO, RS | 1000 epochs-steps per task; 10 seeds | "either outperforms (on LCBench and Taskset) or competes closely (on PD1)" | yes |
| HyperBO S6 | pre-trained GP on PD1 tasks sharing a space | held-out test tasks; a harder setting holding out related tasks | RS, STBO, MIMO, MAF (RL-learned acquisition), others | 5 seeds | "at least 3 times more efficiently than the best competing methods"; RS beat MAF when related tasks were held out | no (same space) |
| RIBBO S10 | offline histories of 7 behaviour algorithms (RS, grid, hill climbing, RE, Eagle, CMA-ES, GP-EI) | HPO-B v3 test split; BBOB trained on 4 categories, tested on the 5th | behaviour cloning, OptFormer, the behaviour algorithms; RS dropped from the plot | 5 training seeds x 5 runs | "superior or at least equivalent" to the best behaviour algorithm, except SVM and rover | BBOB category: yes; across spaces: no |
| ZeroShotOpt S11 | GP functions, offline RL on trajectories of 12 BO variants | BBOB and VLSE zero-shot; HPO-B after fine-tuning | GP-EI/UCB/JES/MES/TS, CMA-ES, PSO, DE; no RS, no TPE | 50 evaluations; 5 seed splits | HPO-B zero-shot 0.885 (rank 8) vs GP-JES 0.915; fine-tuned 0.913 (rank 2) | synthetic to BBOB: yes; to HPO-B it needed fine-tuning |
| GRPOformer S12 | GRPO on a non-LLM Transformer, 36 OpenML scenarios | not stated | BOformer, LLM-HPO, OptFormer, SBOA; no TPE; RS only as a normaliser | trials and seeds not stated | BtR 94.44% vs 91.67% (best baseline); MnR 1.81 in one table, 1.31 in another | not stated |
| SemanticOpt S13 | SFT (LoRA) of a 27B Qwen on >100K HEBO trajectories | "out-of-distribution" benchmarks; exclusion from training not stated | HEBO variants, PFNs4BO, LLAMBO, GPT-5.4, base Qwen; no RS, no TPE | 25 evaluations; seeds not reported | mean 0.904 vs HEBO-GP 0.872; worse on categorical-only spaces | partly |
| LLAMBO S14 | no training (GPT-3.5 prompted) | Bayesmark tasks plus private and synthetic tasks | GP-DKL, SKOpt, Optuna TPE, SMAC3 | 25 trials, 5 seeds | "excels in earlier stages of the search" | n/a |
| Zhang et al. S16 | no training (GPT-4 Turbo prompted) | HPOBench, 32 tasks | RS, SMAC3 RF and GP; no TPE | 10 evaluations (also 30 and 100); one seed | beats RS on 81.25% of tasks at 10 evaluations; at 100, BO-GP mean rank 1.88 vs 2.08 | n/a |
| GENIUS S17 | no training (GPT-4) | NAS-Bench-201, NAS-Bench-Macro and others | random sampling, NAS methods | 10 iterations | NAS-Bench-201 CIFAR-10 93.79 vs 94.36 for the leaders | n/a |
| Paprika S23 | SFT then RPO on 10 task groups (17,181 SFT trajectories) | leave one group out | initial model | 3 seeds (curriculum test) | LOO improves 9 of 10 groups; some groups get no transfer or negative transfer | yes |
| Greedy agents S24 | PPO-style RLFT, 30K updates, pool of 512 bandits | not described | bandit algorithms | | "remains sub-optimal compared to bandit algorithms" | no |

### 1b. Quotes, paper by paper

**OptFormer (S1).** Data: "There are around 750K studies, each with on average 300 trials" (Sec. 5); "we generate 10M, 500K
studies for training and validation respectively" (App. C.1, HPO-B). Held-out: "The train/test subsets of RealWorldData
are split temporally to avoid information leak" (Sec. 6). The HPO-B training split "includes all the 16 test search spaces
as well as less frequent search spaces in the meta-training split" (App. C.1). So its HPO-B result is transfer across
datasets inside a known space, not to a new space. Baselines: "Random Search, our implementation of GP-UCB, and the
well-tuned Vizier service" (Sec. 6.3), plus "three recent transfer-learning methods". TPE is not among them. Result: "The
OptFormer (EI) outperforms all baselines across the board on both benchmarks" (Sec. 6.3). The learned policy alone is
weaker: "the prior policy returned by the OptFormer does not perform as well as Vizier" (Sec. 6.3). On metadata: "Removing
the majority of metadata hurts function prediction" (Fig. 5b caption).

**MetaBO (S2).** Training: "we use the Proximal Policy Optimization (PPO) algorithm" (Sec. 4). Held-out: "the intended use
case of our method is on unseen functions drawn from the training distribution" (Sec. 5). Without shared structure it
"falls back to the performance level of general AFs" (abstract, as quoted on the page). FSBO later reported that "the
Reinforcement Learning method does not work well for larger number of trials" (S3, Sec. 7.1).

**FSBO (S3).** Protocol: "evaluated in a leave-one-task-out cross-validation" (Sec. 7); "The experiments are repeated ten
times" (Sec. 7); significance by "the Wilcoxon signed rank test with a confidence level of 95%" (Sec. 7.1). FSBO "outperforms
all other transfer methods in all three tasks" (Sec. 7.1). Every test task shares its training tasks' search space.

**PFNs4BO (S4).** "We train a single PFN which is shared across search spaces for one particular prior" (App. E); "we split
off a set of 7 validation search spaces from our largest benchmark, HPO-B" (Sec. 7), used to set the prior. On HPO-B "the
HEBO+ prior outperforms the baselines" (Sec. 7.1). Limits: "PFNs tend to work worse for data that has a very low likelihood
in the prior distribution" (Sec. 8); "Our method seems to work worse for non-accuracy based tasks" (Sec. 8).

**ifBO (S5).** "We train a single instance of FT-PFN model exclusively on synthetic data" and it is strong "despite never
having been trained on real HPO data" (Sec. 1). Budget: "Each algorithm is allocated a total budget of 1000 steps for every
task" (Sec. 5.2), about 20 full trainings; 10 seeds; normalized regret and average rank. Result: ifBO "either outperforms (on
LCBench and Taskset) or competes closely (on PD1)" (Sec. 5.2).

**HyperBO (S6).** Same-space assumption: each search space "has multiple tasks" over "the same set of hyperparameters of a
system" (Sec. 7). Held-out: training uses "at most 18 training tasks that do not involve the same task dataset as the test
task" (Sec. 7.4.1). An RL-learned acquisition lost to random search there: MAF "used reinforcement learning to learn an
acquisition function" (Sec. 7.2), and "Rand fell behind most BO alternatives but outperformed MAF, RFGP and STBO in terms of
average regrets" (Sec. 7.4.1). Repeats: "Each method was repeated 5 times with different random seeds" (Sec. 7.4).

**RIBBO (S10).** HPO-B: "the meta-training/test splits have been predefined by the authors and we adhere to this standard
setup" (Sec. 4.1). BBOB: trained on 4 of 5 function categories and tested on the held-out one (Sec. 4.3; the page's "44 of
the 55" is a digit-doubling artefact). Random search was omitted from Fig. 2 "due to their poor performance". Result:
"superior or at least equivalent efficacy in comparison to the best behavior algorithm", with the exception that "RIBBO does
not perform well on the SVM problem" (Sec. 4.3). Limit: "we only consider the model training over continuous search space
with the same dimensionality" (Conclusion).

**ZeroShotOpt (S11).** "offline reinforcement learning on large-scale optimization trajectories collected from 12 BO
variants" (abstract); "the BBOB and VLSE tests are completely zero-shot" (Sec. 4.2). On HPO-B the zero-shot model ranks 8th
(0.885) behind GP-JES (0.915), and reaches rank 2 (0.913) only after fine-tuning on HPO-B training data (Table 1, Sec. 3.4).
"Our approach is currently limited to continuous, single-objective optimization under 20D" (Sec. 5).

**GRPOformer (S12).** The only opened paper that applies GRPO to an HPO policy. "GRPO enables rapid trajectory
construction and optimization strategy learning from scratch" (abstract). It uses "36 hyperparameter optimization scenarios"
(Sec. 3.1), states no train/test split, has no TPE, and reports no seeds or test. The same model's MnR is 1.81 in Table 1
and 1.31 in Table 2.

**SemanticOpt (S13).** "We fine-tune Qwen 3.5 27B on over 100,000 trajectories" (Sec. 3.2), "with supervised next-token
prediction on the assistant responses only" (App. B.1). No RL. Its weak spot matters for PatchTST's categorical space: "it
performs relatively worse on benchmarks with only categorical parameters, such as Nasbench201 and Iron Mind" (Sec. 5). On
contamination: "GPT-5.4 achieves the best performance on three of the publicly available datasets", read as "possible
memorization" (Table 2 caption).

**LLAMBO (S14), OPRO (S15), Zhang et al. (S16), GENIUS (S17): prompted LLMs, no training.**
* LLAMBO "excels in earlier stages of the search, when fewer observations are available" (Sec. 7). It also states that
  "performing inference through LLMs incurs a much larger computational footprint than traditional BO algorithms"
  (Sec. 8).
* OPRO: "the performance of OPRO degrades dramatically on problems with larger sizes" and "the farthest insertion
  heuristic starts to outperform all LLMs" (Sec. 3.2).
* Zhang et al.: "For all tasks, we use 10 function evaluations" (Table 1). "Our reported results are a single seed with a
  temperature of 0" (App. B.2). At 100 iterations GPT-4 Turbo is "comparable to Bayesian optimization up to trajectories of
  length 100" (Table 5).
* GENIUS on NAS-Bench-201 is "slightly behind leading methods" (Table 1).

**Studies that test LLM optimizers against classical ones at equal budget (2025 to 2026).**
* Gupta et al. (S18, EMNLP 2025): "passing random feedback does not hurt the performance of the framework at all" (Sec. 5);
  "classical methods such as linear bandits and Gaussian process optimization consistently outperform LLM agents"
  (abstract). The early edge is prior knowledge: "The strong initially performance of the LLMs is therefore likely the
  result of theirs priors" (Sec. 5).
* Rodrigues and Vas (S19): at 12 evaluations the LLM advisor is statistically tied with TPE (TPE minus LLM +0.45 pp, p =
  0.10, Table 1). Its early lead is the seed configuration: "It is the fixed default configuration the loop is seeded
  with, scored before any model is queried" (Sec. 5.1). Its proposals add "-0.01 pp on held-out test (p=0.92)" (Sec. 5.1).
  Statistics: 40 paired units, bootstrap CIs, paired t and Wilcoxon (Sec. 4).
* Ferreira et al. (S20, abstract): "classical methods such as CMA-ES and TPE consistently outperform LLM-based agents";
  "LLMs are most effective as a complement to classical optimizers, not as a replacement".
* AgentHPOBench (S21, abstract): agents "still face clear limitations in sustained iterative refinement".

**RL-trained LLMs for exploration and search (not HPO).**
* Paprika (S23): LOO models "can match or sometimes even exceed the performance of group-specific training"; "Paprika (LOO)
  improves success rate on 9 out of 10 task groups"; but "for some task groups there is no transfer at all or negative
  transfer (wordle)" (Sec. 4). Its limits: "Paprika would perform worse in the absence of a good base model" (Sec. 6).
* Greedy agents (S24): "We fine-tune Gemma2 2B and 9B on self-generated CoT rationales for 30K updates" (Sec. 4.3); "While
  RLFT improves the exploration, it remains sub-optimal compared to bandit algorithms" (Sec. 5).
* LaMer (S26, abstract): meta-RL "cross-episode training"; "better generalization to more challenging or previously unseen
  tasks compared to the RL-trained agents"; gains of "11%, 14%, and 19%" on Sokoban, MineSweeper and Webshop.
* Surina et al. (S22, abstract): RL fine-tuning of the LLM inside an evolutionary loop "accelerates the discovery of
  superior algorithms" on combinatorial tasks.

**Answer to Q1.** Learned optimizers beat random search clearly when the test task shares the training tasks' space (FSBO,
HyperBO, OptFormer on HPO-B, RIBBO on HPO-B). Gains on truly unseen families come from synthetic-prior surrogates (ifBO,
PFNs4BO) and from RIBBO's and OptFormer's held-out BBOB functions, all of them continuous or fixed-dimension settings with BO-style
acquisition. TPE is rarely a baseline in this literature: of the trained methods only LLAMBO (untrained) ran Optuna TPE.
**No opened paper fine-tunes an LLM with RL (GRPO, PPO or RLOO) for HPO, NAS or black-box optimisation and tests it on
held-out tasks against TPE at equal budget.** The nearest are GRPOformer (non-LLM, no held-out protocol, no TPE, no
seeds), SemanticOpt (LLM with SFT only, no RS or TPE), and RL-trained LLM explorers on bandits and games (Paprika, Greedy
agents, LaMer), which still trail classical bandit algorithms where that comparison is made. Equal-budget studies of
prompted LLMs (S16, S18, S19, S20) find any edge at the very start of a search and none by tens of evaluations.

---

## Q2. Transfer from benchmark families to a new search space

**Most transfer methods assume one shared space.** MPHD (S7): prior approaches "typically assume" the test function "has
the _same domain_ as the training functions" (Introduction). Deshwal et al. (S8): "all related experiments have exactly the
same (homogeneous) search space", and their own method "only transfers information between the shared parameters in any
two tasks" (Remark). HPO-B's transfer protocol (S27) splits datasets within each space, so it never tests a new space.

**Direct tests of transfer to an unseen space show small or negative gains.**
* MPHD (S7), leave-one-space-out ("NToT"): pre-training excluded the test space, and PD1 was never seen. On PD1, "HyperBO,
  ABLR, and FSBO outperformed MPHD Standard (NToT)" (Sec. 4.3), that is, methods pre-trained on the target's own space beat
  the method pre-trained on other spaces. On HPO-B, MPHD reached "lower final regrets than all baseline methods" but HyperBO
  was better "when the number of BO iterations was smaller than 80" (Sec. 4.3).
* OmniPred (S9): on unseen studies, the pre-trained model without fine-tuning scored 0.68 mean error against 0.28 for a
  single-task model (Fig. 7 table), and "a BBOB-pretrained model leads to significantly worse results than even a
  single-task model" on AutoML (Table 5). Anonymising names hurt: AutoML error rose from 0.19 to 0.44 (Table 4), and "the
  model fails to train over the full anonymized BBOB dataset" (Sec. 5.2).
* ZeroShotOpt (S11): zero-shot transfer from synthetic functions to HPO-B ranked 8th; fine-tuning on HPO-B was needed.
* RIBBO (S10): fixed dimensionality only.
* Paprika (S23): leave-one-family-out improved 9 of 10 families, with none or negative transfer on some.
* SemanticOpt (S13): worst on categorical-only spaces such as NAS-Bench-201.

**Positive evidence comes from synthetic priors drawn broadly.** ifBO (S5) and PFNs4BO (S4) transfer from synthetic
training to real benchmarks they never saw, but both are probabilistic surrogates inside a BO loop, and PFNs4BO warns of
failure on data "with a very low likelihood in the prior distribution" (Sec. 8).

**Answer to Q2.** No opened paper shows that training on HPO-B, LCBench or NAS-Bench families helps a policy on a
different, categorical, architecture-shaped space such as PatchTST's. The evidence ranks the design's tiers this way:
1. In-space tables (Tier C, new PatchTST tables) are the most supported data (FSBO, HyperBO, MPHD's PD1 result).
2. Broad synthetic surrogates over the deployment space (Tier B) come next (ifBO, PFNs4BO, Paprika-style breadth).
3. Cross-space public benchmarks (Tier A) are the least supported for transfer (MPHD NToT, OmniPred, ZeroShotOpt). They
   may still teach generic search behaviour, which only the leave-family-out check can show.

Anonymising names on 50% of tables has a cost in OmniPred's regression setting. That supports keeping a named share
and measuring both forms, as the design already does.

---

## Q3. Evaluation standards reviewers will expect

**HPO-B official protocol (S27).**
* Splits: "80% of the datasets to meta-train, 10% to meta-validation, and 10% to meta-test" (Sec. 5); "Methods should be
  compared on the meta-data splits contained in HPO-B-v3" (Sec. 6).
* Initial points: "five different sets of five initial configurations" (Sec. 5).
* Budget and metrics: results "for all trials from 1 to 100 (excluding the seeds)" (Sec. 6). Metrics are "average
  normalized regret at trial e" and average rank, the "mean across tasks of the ranks of competing methods" (Sec. 6).
* Testing: "critical difference diagrams [7] be computed for the ranks of all runs @25, @50, and @100 trials" (Sec. 6).

**Statistical tests.**
* Demšar (S29): "the Wilcoxon signed ranks test for comparison of two classifiers", "the Friedman test with the
  corresponding post-hoc tests" for several methods, and "CD (critical difference) diagrams".
* FSBO (S3) used the Wilcoxon signed-rank test at 95%.
* HPOBench (S28) ran "32 repetitions with different seeds" (Sec. 5.1) and used "the sign test to verify significance",
  dividing alpha by the number of comparisons (Table 2). This is a precedent for corrected tests in HPO benchmarking.
* Bouthillier et al. (S36): "As many sources of variation as possible should be randomized whenever possible"
  (Introduction). Compare "in terms of probability of improvement" with "the non-parametric percentile bootstrap"
  (Sec. 4.1), with "a threshold of 0.75" (Sec. 5); "29 trainings" is their minimum sample (App. C.3).
* Agarwal et al. (S35, abstract): results from few runs "cannot ignore the uncertainty in results". They recommend
  "interval estimates of aggregate performance", "interquartile mean scores" and "performance profiles".

**Equal budget and strong baselines.**
* Lindauer and Hutter (S30): "Compare Against Random Sampling and Random Search" (BP 8); "Random search is an anytime
  procedure that should be run for the same amount of time as other approaches" (BP 8); "Use the Same Evaluation
  Protocol" (BP 6); "Perform Multiple Runs with Different Seeds" (BP 9); compute "measured in an end-to-end fashion"
  (BP 13); "Run Ablation Studies" (BP 5); "Use Tabular or Surrogate Benchmarks If Possible" (BP 10).
* Hyperband (S34): "random 2x, a variant of random search with twice the budget of other methods" (Sec. 4); "Random 2x
  is competitive with SMAC and TPE" (Sec. 4.2.2); "We set a total budget constraint in terms of iterations instead of compute
  time" (Sec. 4.1).

**Known pitfalls and the headroom problem.**
* Li and Talwalkar (S31): "random search with early-stopping is a competitive NAS baseline" (abstract); "the gap between
  SOTA NAS methods and standard hyperparameter optimization is much smaller than previously reported" (Sec. 4.2.1);
  "results need to be reported over several independent experimental runs" (Sec. 5).
* Yang et al. (S32): "many NAS techniques struggle to significantly beat the average architecture baseline" (abstract);
  "the training protocol is often far more important than the architecture used" (Sec. 4.2). Seeds reorder methods: "the
  Kendall tau correlation between the two sets of training is 0.48" (Sec. 5.3). They propose "a method's relative
  improvement over the randomly sampled average architecture" (abstract).
* NAS-Bench-201 (S33): over 500 runs, CIFAR-10 test accuracy is RS 93.70, REA 93.92, REINFORCE 93.85 and BOHB 93.61,
  against an optimum of 94.37 (Table 5). Scout's reading: the four methods differ by at most 0.31 points, well under half
  of the gap between RS and the optimum.
* HPOBench (S28): "even advanced methods can be outperformed by RS in individual benchmarks" (Sec. 5.4).

**Answer to Q3: what a NeurIPS, ICML or ICLR reviewer will look for in this claim.**
1. An in-distribution result on a recognised benchmark under its official protocol. For HPO-B that means the v3 meta-test
   split untouched by training, its five initial sets, normalized regret and average rank at 25, 50 and 100 trials, and CD
   diagrams. A reviewer can then place the method beside FSBO, OptFormer and PFNs4BO.
2. Random search and TPE run at the same budget, plus a random-2x row so the gain reads as budget saved.
3. Paired tests across tasks (Wilcoxon or sign test, Friedman with CD for several methods), or bootstrap intervals with
   probability of improvement, corrected for multiplicity.
4. Training seeds as a randomised source of variance. Three policies is thin against S36's advice and against Yang et
   al.'s rank instability. The design's hierarchical bootstrap is the right tool; five policies would be safer.
5. End-to-end cost reported beside equal target epochs (S30 BP 13), which the design already plans.
6. Ablations, which the design has, and headroom stated up front: the design's 1.26 SD ceiling sentence matches
   Yang et al.'s relative-improvement framing.

---

## Q4. Contamination: memorised benchmark results, and the controls papers use

**Evidence of memorisation.**
* Tabular data (S37): "We find that LLMs perform better on datasets seen during training, indicating that memorization
  leads to overfitting" (Introduction). Perturbing memorised datasets "leads to an average accuracy drop of 6 percentage
  points", while on novel datasets "we also don't observe significant changes between the original, perturbed, and task
  formats" (Sec. 4.2). Without controls "we might have erroneously concluded that few-shot learning with GPT-4 frequently
  outperforms traditional statistical learning algorithms" (Sec. 7).
* Qwen2.5 and RL (S38, abstract): "pre-training on massive web-scale corpora leaves Qwen2.5 susceptible to data
  contamination in widely used benchmarks"; on a clean generator "only accurate reward signals yield steady improvements".
* NAS benchmarks (S17): "the benchmarks employed in our studies have all been 'seen' by GPT-4" (Sec. 6). No control was
  run.
* Black-box optimisation (S13): GPT-5.4's best scores on public datasets are flagged as "possible memorization" (Table 2
  caption).
* Time series: no opened source measures LLM recall of PatchTST or ETTh1 leaderboard numbers. Papers treat it as a risk
  and control it with new data. S39 introduces "two novel TS datasets that fall outside all utilized LLMs' pre-training
  scopes". S40 lists "pre-training data contamination" as a benchmark-design problem. S41 audits time-series foundation
  models ("contaminated datasets tend to exhibit faster loss reduction with smaller backbone movement"), not LLM recall.
  S42 does not discuss leakage in its abstract.

**Controls used in the literature.**

| Control | Paper and quote | Note for LeagueTST |
|---|---|---|
| Strip task context and names | LLAMBO (S14): "LLAMBO (UnInf)" removes the description and names and shows "the crucial role of prior knowledge"; a no-context run "demonstrated similar optimization behavior without any meta-data" (App. C.2) | the design's anonymised deployments are this control |
| Hash or anonymise names | OmniPred (S9): anonymised models "can no longer observe useful correlations from common textual clues" (Sec. 5.2) | expect anonymisation to cost performance even without contamination; the named-minus-anonymised gap is not pure contamination |
| Show only outputs, shift the function | Zhang et al. (S16): prompts give "only function outputs without revealing benchmark details" (Sec. 5); shifted functions "mitigate the LLM's potential to memorize the original" (App. E) | relabelled value codes are the categorical analogue |
| Data after the model's cutoff, private or synthetic data | Zhang et al. (S16): a dataset "released after the knowledge cutoff of the LLM" (Sec. 4.4); LLAMBO (S14): datasets "the LLM would not have seen during pretraining" (Sec. 7); Bordt et al. (S37) | Tier C tables and the surrogates are new by construction; ETTh1 and ILI are not |
| Perturbation and memorisation tests | Bordt et al. (S37): header, row-completion, feature-completion and first-token tests (Sec. 3.1) | a cheap probe: ask each base to complete ETTh1 or PatchTST result rows (without opening test data) |
| Shuffled feedback | Gupta et al. (S18): pairing configurations with other outcomes, "which breaks their joint dependency" (Sec. 5) | not a contamination test as such, but it shows whether a prior is doing all the work |
| Clean-data rewards | Wu et al. (S38): a "fully clean" generator | the design's surrogates play this role for the shuffled-reward control |

**Answer to Q4.** Memorisation of public tabular datasets and benchmarks is documented (S37, S38). LLM authors
acknowledge it for NAS benchmarks (S17) and black-box benchmarks (S13). For PatchTST or ETTh1 numbers it is plausible
but unmeasured in what I opened. The standard controls are anonymised names, relabelled or shifted values, data after the
model's cutoff, and memorisation probes. The design has the first two and the first-group prior probe. Spurious Rewards
(S48) adds a specific risk for Qwen (see Q5): RL can amplify pretraining priors even under uninformative rewards, so an RL
policy could learn to lean harder on a contaminated PatchTST prior. This is one more reason to run the anonymised and
relabelled target deployments for grpo_v3 and not only for prompted arms.

---

## Q5. GRPO details the design relies on

| Design item | What the paper says | Matches the design? |
|---|---|---|
| G1 asymmetric clip 0.2 / 0.28 | DAPO (S44): "we set the clipping parameter εlow to 0.2 and εhigh to 0.28" (Sec. 4.1), motivated by "the entropy collapse phenomenon" (Sec. 3.1) in long chain-of-thought | yes. The motivation comes from long reasoning traces; the design's 96-token span is short, so the benefit is untested here |
| G7 dynamic sampling | DAPO: "over-sample and filter out prompts with the accuracy equal to 1 and 0" until the batch is full; "A zero advantage results in zero policy gradients" (Sec. 3.2) | partly. DAPO's rule is for binary rewards. With continuous percentile returns, eight exactly equal returns will be rare, so G7 as written ("returns are equal") will almost never fire. RAGEN's variance-based filtering is the closer precedent: "retaining 75% of rollouts extends stability in FrozenLake from 100 to 140 steps, while 50% avoids collapse entirely" (S47, Sec. 4.2) |
| G3 token sum over a constant | Dr. GRPO (S45): remove the 1/|o_i| term; "MAX_TOKENS is a global constant during the entire training" (App. A code caption). DAPO's token-level loss is a separate token mean (Sec. 3.3) | yes; the design labels token_mean as DAPO and token_sum as Dr. GRPO, which is correct |
| G4 no SD normalisation | Dr. GRPO: "Questions with lower standard deviations" "are given higher weights during policy updates" (Sec. 3.1). GRPO's original rewards are "normalized by subtracting the group average and dividing by the group standard deviation" (S43, Sec. 4.1). DAPO keeps SD normalisation (Eq. 9). GiGPO reports a "w/o std" variant that "surpasses GRPO by 13.3% on ALFWorld and 10.6% on WebShop" at 1.5B (S46, Sec. 5.2) | yes, it follows Dr. GRPO and GiGPO's w/o-std variant. It departs from DAPO, so the main configuration is a combination no single paper tested |
| G9 GiGPO step credit | GiGPO (S46): an "anchor state grouping mechanism that retroactively constructs step-level groups" (abstract); discount γ = 0.95 (App. E.1); in experiments, states grouped "if their similarity (longest matching subsequence) exceeds the threshold of 0.9" (Sec. 5.1); limit: "its reliance on state matching"; with no repeated states "it naturally degrades to GRPO" (Sec. 6) | the mechanism is described correctly. Scout's reading: the design's anchor is "same evaluated set" across 8 searches. After the first few proposals, 8 searches with different seed draws on a 2,368-config table will almost never share an evaluated set, so step credit will be near-empty past step 1. GiGPO itself used similarity, not exact identity |
| G11 KL near 0 | DAPO: "we will exclude the KL term from our proposed algorithm" (Sec. 2.3) | yes |
| Ratio and clip against the sampler (G1, G2) | DeepSeekMath (S43): "The policy model only has a single update following each exploration stage" (Sec. 4.1 or 4.2, iterative GRPO) | Scout's reading: E4 and E4b's ratio-1 single update matches GRPO as first described. The new multi-epoch clipped update follows DAPO's "16 gradient updates for each rollout step" (Sec. 4.1) |
| Multi-turn agent RL | RAGEN (S47): "Echo Trap where reward variability cliffs and gradient spikes" (abstract); "without fine-grained, reasoning-aware reward signals, agent reasoning hardly emerge through multi-turn RL" (abstract); agents "often regress to direct action selection if reasoning offers no distinct reward advantage" (Sec. 1); "rollouts come from diverse initial states with multiple responses per initial state" (Sec. 1) | relevant: the 96-token reasoning span may collapse into filler; monitor its length and entropy |

**Failure modes reported for low-variance, small-headroom or noisy rewards.**
* Low reward variance stalls learning. "We prove that the expected gradient for an input vanishes when its reward standard
  deviation under the model is small" (S52, abstract), and SFT first is "the most promising candidate" remedy (S52). A
  reward that "induces low reward variance" gives a "flat landscape"; "even a perfectly accurate reward model can lead to
  extremely slow optimization" (S53, abstract). Scout's reading: on ETTh1-like tables, random search's pick is already
  near percentile 0.985 (design Sec. 5). A linear percentile reward therefore has tiny within-group spread. Without SD
  normalisation (G4) those groups give near-zero gradient; with it, they amplify lookup noise. This is a direct argument
  for the tail score G15 or a within-table rank transform, not a tie-break.
* Noisy baselines in small groups: "noise in the shared baseline induces advantage sign flips" (S49, abstract); a median
  baseline reduces "the gap between G=2 and G=8 to within 1%".
* Noise hurts RLVR: "noise is destructive to RLVR" and "current RLVR methods cannot yet compensate for poor data quality"
  (S50, abstract). The design's denoised training values (G8) address this.
* Random rewards still move Qwen: GRPO improves Qwen2.5-Math-7B "by 21.4 percentage points using randomly assigned
  rewards" (S48, abstract), through "a clipping bias from the clip term", and such rewards "often fail to produce gains for
  other model families" (S48). The authors urge "validating RL methods across diverse models". This supports the design's
  shuffled-reward arm. It also means every main and control arm being Qwen is a weakness.
* RL sharpens and does not add: "the observed reasoning abilities originate from and are bounded by the base model";
  "distillation can introduce new reasoning patterns from the teacher" (S51, abstract); "six popular RLVR algorithms perform
  similarly" (S51). For RQ1 this predicts that grpo_v3 versus sft_v3 (L2) is the hardest comparison to win. A warm start
  from a stronger teacher is where new search skill can enter.
* Multi-turn: "Echo Trap" collapse (S47), and agentic RL is named as the open direction in S51 ("multi-turn agent-environment
  interactions may alleviate this problem", Sec. 7).

---

## Q6. Verdict

**Most likely result.** A null result on ETTh1 T = 336 against random search, TPE and RE, and probably against the
untrained Qwen3-8B with the same improved prompt. A win over sft_v3 (L2) is the least likely of all. Reasons from the
literature:
1. No opened paper shows that training on other benchmark families helps a policy on a new categorical search space, and
   the direct tests (S7, S9, S11) show small or negative transfer.
2. Prompted LLMs lose their edge over TPE and random search within tens of evaluations (S16, S18, S19, S20). That edge
   comes from priors (S18, S19), which is exactly what the anonymised controls remove.
3. RL on LLMs mostly sharpens what the base or SFT teacher already does (S51). RL-trained LLM explorers still trail classical
   bandit algorithms (S24).
4. Random search is near the top on narrow tabular spaces (S31, S32, S33), and the project's own ceiling is 1.26 SD.

A positive in-distribution check (K-V3-4: grpo_v3 beats its SFT start on validation tables) is plausible, given
Paprika's leave-one-out gains (S23) and RIBBO's in-split gains (S10). The gap between that and the ETTh1 endpoint is
the likely story.

**What would count as novel.**
* Any pre-registered, equal-epoch test of an RL-fine-tuned LLM optimizer on held-out targets against TPE, with many
  paired seeds and contamination controls. No opened paper has done it. GRPOformer has no held-out split, no TPE and no
  seeds; Zhang et al. use one seed; SemanticOpt uses SFT only and has no random or TPE baseline. A careful null result
  with a stated ceiling and power is publishable as an evaluation contribution, in the spirit of S31 and S32.
* Showing that the trained policy uses feedback (the permutation test of S18) where the base does not. That would be a new
  mechanistic result even if the endpoint is null.
* A leave-family-out result for an RL-trained LLM over HPO tables (Paprika's design applied to HPO).
* A win over TPE on ETTh1 would be novel but is unlikely.

**Changes the literature most strongly supports.**

1. **Add a feedback-permutation control for every LLM arm, as a gate before target deployment.** On validation tables,
   rerun each arm (qwen_prompted_v3, sft_v3, grpo_v3, Claude) with outcomes shuffled across the configurations in its
   history, as in S18. An arm whose terminal return does not drop is not searching, whatever its endpoint. The evidence:
   S18 ("passing random feedback does not hurt the performance of the framework at all"), S25 (only GPT-4 with chain of
   thought and a summarised history explored robustly), S24 ("remains sub-optimal compared to bandit algorithms"), and the
   project's own IS1 finding that about 80% of the effect is present without training. This costs lookups only, no GPU.
   It turns "learns to search" into a registered, testable claim, and it is the cleanest RQ1-adjacent novelty.

2. **Move the training mix and the in-distribution test toward the target's own space, and report an official-protocol
   benchmark.**
   * Make Tier B surrogates over the PatchTST feasible set, plus any affordable Tier C PatchTST tables, the core of the
     mixture. Keep Tier A as auxiliary breadth.
   * Register a leave-one-family-out check on Tier A (Paprika-style, S23) so that cross-family transfer is measured
     rather than assumed.
   * Keep HPO-B-v3's meta-test split out of training, SFT and checkpoint choice, and report it under the official
     protocol (S27: five initial sets, trials 1 to 100, normalized regret and average rank, CD at 25, 50 and 100), with
     random search and TPE alongside.
   * Evidence: in-space transfer is the only well-supported kind (S3, S6); out-of-space transfer is weak or negative (S7
     NToT on PD1, S9, S11); synthetic priors over the right space do transfer (S4, S5); SemanticOpt is weakest on
     categorical-only spaces (S13).
   * The HPO-B result gives reviewers a comparable in-distribution number even if ETTh1 is null.

3. **Give the reward enough within-group variance and treat noise explicitly.**
   * Adopt the tail score (G15) or a within-table rank transform as the main pick score, instead of leaving it to a
     1.5B arena. Linear percentile rewards near 0.985 have low within-group spread, and low reward SD makes the gradient
     vanish (S52) and the landscape flat (S53).
   * Replace exact-equality dynamic sampling with variance-based filtering of the lowest-spread groups. G7 as written
     will rarely fire on continuous returns (S44 is binary; S47 filters by variance).
   * Use G = 16 or a median baseline if lookup noise stays at 20 to 30% of within-group spread (S49).
   * Measure GiGPO's anchor hit rate in the smoke run. If exact anchors are rare past step 1, switch to similarity
     grouping as GiGPO itself did (S46, threshold 0.9), or report G9 as inactive.
   * Keep the shuffled-reward arm, and if compute allows, add one non-Qwen base to the 1.5B attribution family (S48: Qwen
     gains from random rewards; S38: Qwen2.5 contamination).

Lower priority, also supported:
* Report budget 25 separately from 50. Prompted-LLM edges appear early (S14, S16, S19).
* Add a random-2x descriptive row to express any gain as budget saved (S34).
* Consider 5 policies instead of 3 (S35, S36, S32).

If the owner wants a design more likely to give a positive result than RQ1's pure policy, the literature points to
hybrids: an LLM sharing a classical optimizer's state (S20's Centaur) or proposing centres that a classical rule then
samples around (S18's LLMNN). Those are not RQ1's question and would be a secondary family.
