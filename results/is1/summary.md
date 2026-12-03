# IS1 (docs/prereg_IS1.md): in-sample control and memoriser of E4b's version 2

LQ: mean regret of a run's distinct full lookups within 50 (LQ25: 25) full-run equivalents on the table it searched, in pooled seed SDs (ETTh1 seed 2021, in-sample; ILI held-out seeds). Lower is better. Family IS1: Holm over 2. Never pooled with E4b; no RQ1 sentence.

| row | design | n | mean diff [95% interval] | p | Holm | reading | LQ25 | fresh-seed incumbent |
|---|---|---|---|---|---|---|---|---|
| IS1 ETTh1 is1_league2_ETTh1 copies vs random_replay LQ50 | two_sample | 20/500 | -0.345 [-0.562, -0.149] | 4e-05 | reject | Holm rejection in the predicted direction | -0.286 [-0.458, -0.123] | +0.005 [-0.002, +0.012] |
| IS1 ETTh1 is1_norelabel2_ETTh1 vs random fresh@25+50 | paired | 30/30 | -0.009 [-0.014, -0.003] | 0.00578 | reject | Holm rejection in the predicted direction |  |  |
| IS1 ETTh1 is1_league2_ETTh1 copies vs is1_qwen_prompted_v2_ETTh1 copies LQ50 | paired | 20/20 | -0.066 [-0.289, +0.153] | 0.578 | descriptive |  | -0.310 [-0.535, -0.059] | +0.015 [-0.001, +0.030] |
| IS1 ETTh1 is1_league2_ETTh1 vs grpo_league2_from_ILI LQ50 | paired | 20/20 | -0.212 [-0.997, +0.550] | 0.601 | descriptive |  | -0.124 [-1.065, +0.805] | +0.004 [-0.006, +0.014] |
| IS1 ETTh1 is1_league2_ETTh1 vs qwen_prompted_v2 LQ50 | paired | 20/20 | +0.212 [-0.472, +0.922] | 0.556 | descriptive |  | -0.111 [-0.968, +0.785] | +0.003 [-0.006, +0.013] |
| IS1 ETTh1 is1_league2_ETTh1 copies vs is1_league2_ETTh1 LQ50 | paired | 20/20 | +0.436 [-0.103, +0.989] | 0.136 | descriptive |  | +0.431 [-0.228, +1.086] | +0.002 [-0.006, +0.008] |
| IS1 ETTh1 is1_league2_ETTh1 recency: copy with the last training map vs the other | paired | 20/20 | -0.330 [-1.190, +0.494] | 0.455 | descriptive |  |  |  |
| IS1 ETTh1 is1_norelabel2_ETTh1 copies vs random_replay LQ50 | two_sample | 30/500 | +0.053 [-0.100, +0.194] | 0.391 | descriptive |  | +0.014 [-0.150, +0.161] | -0.002 [-0.019, +0.010] |
| IS1 ETTh1 is1_norelabel2_ETTh1 vs random_replay LQ50 | two_sample | 30/500 | -2.440 [-2.586, -2.291] | 1e-05 | descriptive |  | -3.183 [-3.341, -3.014] | -0.009 [-0.014, -0.003] |
| IS1 ILI is1_league2_ILI copies vs random_replay LQ50 | two_sample | 20/500 | -0.070 [-0.271, +0.126] | 0.27 | descriptive |  | -0.046 [-0.252, +0.142] | +0.009 [+0.003, +0.014] |
| IS1 ILI is1_norelabel2_ILI vs random fresh@25+50 | paired | 20/20 | +0.000 [-0.004, +0.004] | 0.962 | descriptive |  |  |  |
| IS1 ILI is1_league2_ILI copies vs is1_qwen_prompted_v2_ILI copies LQ50 | paired | 20/20 | -0.053 [-0.271, +0.171] | 0.658 | descriptive |  | -0.073 [-0.285, +0.138] | +0.007 [+0.000, +0.014] |
| IS1 ILI is1_league2_ILI vs grpo_league2_from_ETTh1 LQ50 | paired | 20/20 | +0.114 [-0.435, +0.619] | 0.687 | descriptive |  | +0.128 [-0.436, +0.632] | +0.004 [-0.002, +0.010] |
| IS1 ILI is1_league2_ILI vs qwen_prompted_v2 LQ50 | paired | 20/20 | +0.181 [-0.242, +0.569] | 0.408 | descriptive |  | +0.164 [-0.263, +0.541] | +0.010 [+0.002, +0.018] |
| IS1 ILI is1_league2_ILI copies vs is1_league2_ILI LQ50 | paired | 20/20 | -0.253 [-0.713, +0.226] | 0.327 | descriptive |  | -0.221 [-0.684, +0.253] | -0.002 [-0.009, +0.005] |
| IS1 ILI is1_league2_ILI recency: copy with the last training map vs the other | paired | 20/20 | -0.031 [-0.211, +0.143] | 0.732 | descriptive |  |  |  |
| IS1 ILI is1_norelabel2_ILI copies vs random_replay LQ50 | two_sample | 20/500 | +0.000 [-0.132, +0.133] | 0.994 | descriptive |  | +0.004 [-0.163, +0.177] | -0.002 [-0.010, +0.005] |
| IS1 ILI is1_norelabel2_ILI vs random_replay LQ50 | two_sample | 20/500 | -1.731 [-1.861, -1.612] | 1e-05 | descriptive |  | -1.907 [-2.070, -1.749] | +0.000 [-0.004, +0.005] |

Decision rule: manipulation_check_ETTh1: passed: memorised knowledge did not survive relabelling; IS: IS rejects on ETTh1: the failure is transfer; NAS-Bench-201 uses version 2 with antithetic pairs; MEM: MEM rejects on ETTh1: the endpoint sees a policy that knows the table
ETTh1 provenance: every record names a registered login in its shard, a host and a Slurm job id; copies match
ILI provenance: every record names a registered login in its shard, a host and a Slurm job id; copies match
