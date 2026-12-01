# E4b (docs/prereg_E4b.md; designed after E4's result was known)

Endpoint: mean over budgets 25 and 50 of the pick's validation MSE at fresh seeds 4001 and 4002 (PICK_E4B); lower is better. Paired by search seed: sign-flip permutation p, bootstrap interval over seeds, Holm within each registered family; worst case with failed or missing seeds imputed against the arm under test. Beside each primary test, random search against the same comparator on the same seeds.

| comparison | family | pairs | mean diff [95% interval] | p | Holm | win | Wilcoxon p | negative pairs | worst-case p | random vs same comparator |
|---|---|---|---|---|---|---|---|---|---|---|
| ILI T24 grpo_league2_from_ETTh1 vs grpo_league_e4_from_ETTh1 fresh@25+50 | E4b primary | 20 | -0.0041 [-0.0107, +0.0029] | 0.2629 | no | no | 0.312 | 14 | 0.2629 | -0.0106 [-0.0154, -0.0057] p 0.00071 |
| ILI T24 grpo_league2_from_ETTh1 vs qwen_prompted_v2 fresh@25+50 | E4b primary | 20 | +0.0061 [-0.0007, +0.0133] | 0.1062 | no | no | 0.189 | 9 | 0.1062 | -0.0004 [-0.0049, +0.0040] p 0.867 |
| ILI T24 grpo_league2_from_ETTh1 vs re fresh@25+50 | E4b primary | 20 | +0.0071 [+0.0018, +0.0129] | 0.02025 | no | no | 0.0362 | 6 | 0.02025 | +0.0006 [-0.0031, +0.0045] p 0.788 |
| ILI T24 grpo_league2_from_ETTh1 vs tpe fresh@25+50 | E4b primary | 20 | +0.0095 [+0.0038, +0.0156] | 0.004694 | reject | no | 0.0073 | 5 | 0.004694 | +0.0029 [-0.0011, +0.0066] p 0.161 |
| ILI T24 qwen_prompted_v2 vs qwen_prompted fresh@25+50 | E4b attribution | 10 | +0.0010 [-0.0047, +0.0056] | 0.7734 | no | no | 0.432 | 3 | 0.7734 |  |
| ILI T24 grpo_league2_from_ETTh1 vs grpo_none2_from_ETTh1 fresh@25+50 | E4b attribution | 10 | -0.0030 [-0.0130, +0.0064] | 0.5762 | no | no | 0.375 | 7 | 0.5762 |  |
| ILI T24 grpo_league2_from_ETTh1 vs grpo_norelabel2_from_ETTh1 fresh@25+50 | E4b attribution | 10 | -0.0063 [-0.0163, +0.0036] | 0.2891 | no | no | 0.322 | 6 | 0.2891 |  |
| ETTh1 T336 grpo_league2_from_ILI vs grpo_league_e4_from_ILI fresh@25+50 | E4b primary | 20 | -0.0224 [-0.0398, -0.0061] | 0.02271 | no | no | 0.0328 | 14 | 0.02271 | -0.0236 [-0.0358, -0.0125] p 0.000343 |
| ETTh1 T336 grpo_league2_from_ILI vs qwen_prompted_v2 fresh@25+50 | E4b primary | 20 | -0.0010 [-0.0074, +0.0057] | 0.7776 | no | no | 0.756 | 10 | 0.7776 | -0.0022 [-0.0112, +0.0066] p 0.639 |
| ETTh1 T336 grpo_league2_from_ILI vs re fresh@25+50 | E4b primary | 20 | +0.0015 [-0.0081, +0.0115] | 0.7683 | no | no | 0.841 | 9 | 0.7683 | +0.0003 [-0.0043, +0.0057] p 0.918 |
| ETTh1 T336 grpo_league2_from_ILI vs tpe fresh@25+50 | E4b primary | 20 | -0.0000 [-0.0064, +0.0065] | 0.9944 | no | no | 1 | 9 | 0.9944 | -0.0013 [-0.0072, +0.0051] p 0.687 |
| ETTh1 T336 qwen_prompted_v2 vs qwen_prompted fresh@25+50 | E4b attribution | 10 | +0.0045 [-0.0062, +0.0156] | 0.4766 | no | no | 0.496 | 4 | 0.4766 |  |
| ETTh1 T336 grpo_league2_from_ILI vs grpo_none2_from_ILI fresh@25+50 | E4b attribution | 10 | -0.0018 [-0.0145, +0.0097] | 0.7852 | no | no | 0.91 | 4 | 0.7852 |  |
| ETTh1 T336 grpo_league2_from_ILI vs grpo_norelabel2_from_ILI fresh@25+50 | E4b attribution | 10 | -0.0252 [-0.0346, -0.0146] | 0.005859 | reject | yes | 0.00586 | 9 | 0.005859 |  |

Descriptive (no test):

| comparison | pairs | mean diff [95% interval] | sign-flip p | negative pairs |
|---|---|---|---|---|
| ILI T24 grpo_league2_from_ETTh1 vs random fresh@25+50 | 20 | +0.0065 [+0.0004, +0.0133] | 0.067 | 6 |
| ILI T24 grpo_league2_from_ETTh1 vs asha fresh@25+50 | 20 | +0.0060 [-0.0012, +0.0133] | 0.123 | 7 |
| ILI T24 grpo_league2_from_ETTh1 vs qwen_prompted fresh@25+50 | 10 | +0.0037 [-0.0052, +0.0137] | 0.488 | 6 |
| ILI T24 grpo_league_e4_from_ETTh1 vs grpo_league_from_ETTh1 fresh@25+50 | 10 | -0.0088 [-0.0119, -0.0057] | 0.00195 | 10 |
| ILI T24 grpo_league_e4_from_ETTh1 vs qwen_prompted_v2 fresh@25+50 | 20 | +0.0102 [+0.0058, +0.0148] | 0.000341 | 3 |
| ILI T24 grpo_norelabel2_from_ETTh1 vs qwen_prompted_v2 fresh@25+50 | 10 | +0.0090 [-0.0030, +0.0197] | 0.186 | 3 |
| ILI T24 grpo_norelabel2_from_ETTh1 vs grpo_league_e4_from_ETTh1 fresh@25+50 | 10 | +0.0031 [-0.0070, +0.0134] | 0.602 | 4 |
| ILI T24 random vs grpo_league_e4_from_ETTh1 fresh@25+50 | 20 | -0.0106 [-0.0154, -0.0057] | 0.00071 | 17 |
| ILI T24 random vs qwen_prompted_v2 fresh@25+50 | 20 | -0.0004 [-0.0049, +0.0040] | 0.867 | 10 |
| ILI T24 random vs re fresh@25+50 | 20 | +0.0006 [-0.0031, +0.0045] | 0.788 | 9 |
| ILI T24 random vs tpe fresh@25+50 | 20 | +0.0029 [-0.0011, +0.0066] | 0.161 | 6 |
| ETTh1 T336 grpo_league2_from_ILI vs random fresh@25+50 | 20 | +0.0013 [-0.0086, +0.0112] | 0.81 | 7 |
| ETTh1 T336 grpo_league2_from_ILI vs asha fresh@25+50 | 20 | -0.0005 [-0.0083, +0.0080] | 0.906 | 14 |
| ETTh1 T336 grpo_league2_from_ILI vs qwen_prompted fresh@25+50 | 10 | +0.0001 [-0.0096, +0.0113] | 0.98 | 7 |
| ETTh1 T336 grpo_league_e4_from_ILI vs grpo_league_from_ILI fresh@25+50 | 10 | +0.0035 [-0.0237, +0.0327] | 0.814 | 6 |
| ETTh1 T336 grpo_league_e4_from_ILI vs qwen_prompted_v2 fresh@25+50 | 20 | +0.0214 [+0.0061, +0.0375] | 0.0192 | 6 |
| ETTh1 T336 grpo_norelabel2_from_ILI vs qwen_prompted_v2 fresh@25+50 | 10 | +0.0208 [+0.0109, +0.0295] | 0.00781 | 1 |
| ETTh1 T336 grpo_norelabel2_from_ILI vs grpo_league_e4_from_ILI fresh@25+50 | 10 | -0.0048 [-0.0274, +0.0169] | 0.703 | 5 |
| ETTh1 T336 random vs grpo_league_e4_from_ILI fresh@25+50 | 20 | -0.0236 [-0.0358, -0.0125] | 0.000343 | 17 |
| ETTh1 T336 random vs qwen_prompted_v2 fresh@25+50 | 20 | -0.0022 [-0.0112, +0.0066] | 0.639 | 12 |
| ETTh1 T336 random vs re fresh@25+50 | 20 | +0.0003 [-0.0043, +0.0057] | 0.918 | 9 |
| ETTh1 T336 random vs tpe fresh@25+50 | 20 | -0.0013 [-0.0072, +0.0051] | 0.687 | 14 |
