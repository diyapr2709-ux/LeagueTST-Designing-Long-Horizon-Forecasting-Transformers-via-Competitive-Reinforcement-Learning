"""Apply docs/novelty_plan_2026-12-01.md section 5 to the verifier's own numbers (rescore.json) and write
verify_out.json (everything: re-score, mechanism, branch, sentences required, addendum 4, gates)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning/.claude/worktrees/agent-a9239ab6172aeee2a")
r = json.loads((HERE / "rescore.json").read_text())
claims = {c["name"]: c for c in r["claims"]}
desc = {c["name"]: c for c in r["descriptive"]}
H = {t: json.loads((WT / "results/ablations/AB7-headroom.json").read_text())["tables"][s]["class"]["mean_25_50"]["class"]
     for t, s in (("ETTh1", "ETTh1_T336"), ("ILI", "ILI_T24"))}
setting = {"ETTh1": ("336", "ILI"), "ILI": ("24", "ETTh1")}


def name(t, a, b):
    h, _ = setting[t]
    return f"{t} T{h} {a} vs {b} fresh@25+50"


def n14(lo, hi, sign):
    if sign == "+":
        return "supported" if lo > 0 else ("refuted" if hi < 0 else "undecided")
    return "supported" if hi < 0 else ("refuted" if lo > 0 else "undecided")


inputs = {}
for t in ("ETTh1", "ILI"):
    src = setting[t][1]
    comps = {"qwen_prompted_v2": "qwen_prompted_v2", "re": "re", "tpe": "tpe", "league_e4": f"grpo_league_e4_from_{src}",
             "none2": f"grpo_none2_from_{src}", "norelabel2": f"grpo_norelabel2_from_{src}"}
    W, L, WC, NOTRUN = {}, {}, {}, []
    for key, c in comps.items():
        e = claims[name(t, f"grpo_league2_from_{src}", c)]
        if e.get("not_run"):
            NOTRUN.append(e["name"])
        W[key], L[key] = e["win"], e["loss_L"]
        WC[key] = e["worst_case"]["win"] if e["win"] else None
    e = claims[name(t, "qwen_prompted_v2", "qwen_prompted")]
    W["dec"], L["dec"] = e["win"], e["loss_L"]
    mp = r["mechanism_predictions"][t]
    mrow = mp[f"grpo_league2_from_{src} minus qwen_prompted_v2"]
    M = mrow["class"] if mrow["pairs"] >= 5 else "undecided"
    nrow = mp[f"grpo_norelabel2_from_{src} minus qwen_prompted_v2"]
    share_side = n14(nrow["low"], nrow["high"], nrow["predicted_sign"])
    d = desc[name(t, f"grpo_norelabel2_from_{src}", "qwen_prompted_v2")]
    row_side = "predicted" if d["low"] > 0 else ("other" if d["high"] < 0 else "neither")
    if min(nrow["pairs"], d["pairs"]) < 5:
        NR = "undecided"
    elif share_side == "refuted" or row_side == "other":
        NR = "refuted"
    elif share_side == "supported" and row_side == "predicted":
        NR = "supported"
    else:
        NR = "undecided"
    rivals_reject = claims[name(t, f"grpo_league2_from_{src}", f"grpo_none2_from_{src}")]["holm_reject"]
    inputs[t] = {"W": W, "L": L, "WC_for_W": WC, "M": M, "M_interval": [mrow["mean_diff"], mrow["low"], mrow["high"], mrow["predicted_sign"]],
                 "NR": NR, "NR_share": [nrow["mean_diff"], nrow["low"], nrow["high"], nrow["predicted_sign"], share_side],
                 "NR_row": [d["mean_diff"], d["low"], d["high"], row_side], "H": H[t], "not_run": NOTRUN,
                 "S_RIV_holm": rivals_reject}

win = any(inputs["ETTh1"]["W"][c] for c in ("qwen_prompted_v2", "re", "tpe"))
nmech = (not win) and any(inputs[t]["NR"] == "supported" for t in inputs)
branch = "WIN" if win else ("N-MECH" if nmech else "N-PLAIN")

required = []
for t in ("ETTh1", "ILI"):
    I = inputs[t]
    if I["W"]["league_e4"]:
        required.append(f"S-E4 {t}")
    if I["W"]["qwen_prompted_v2"]:
        required.append(f"S-RL {t}: W" + (" (as S-ILI)" if t == "ILI" else ""))
    elif I["L"]["qwen_prompted_v2"]:
        required.append(f"S-RL {t}: L")
    else:
        required.append(f"S-RL {t}: no difference shown, with interval")
    if t == "ILI":
        for c in ("qwen_prompted_v2", "re", "tpe"):
            if I["W"][c]:
                required.append(f"S-ILI {c}")
    for c, v in I["L"].items():
        if v and c not in ("qwen_prompted_v2", "dec"):
            required.append(f"S-LOSS {t} {c}" + (" + '(a rejection on the robustness table)'" if t == "ILI" else ""))
    for c, v in I["WC_for_W"].items():
        if v is False:
            required.append(f"S-WC {t} {c}")
    for c in ("re", "tpe"):
        e = claims[name(t, f"grpo_league2_from_{setting[t][1]}", c)]
        if not e["holm_reject"]:
            required.append(f"S-POW {t} {c}")
    if I["W"]["norelabel2"]:
        required.append(f"S-REL {t}")
    elif I["L"]["norelabel2"]:
        required.append(f"S-NOREL {t}: L")
    else:
        required.append(f"S-NOREL {t}: not separated")
    if I["S_RIV_holm"]:
        required.append(f"S-RIV {t}")
    if I["W"]["dec"]:
        required.append(f"S-DEC {t}: W")
    elif I["L"]["dec"]:
        required.append(f"S-DEC {t}: L")
    required.append(f"NR {t}: {I['NR']}")
    required.append(f"M {t}: {I['M']}")
    required.append(f"N1 {t}: {I['H']}")
required += ["S-COST (SU per arm; T1-4 sentence omitted if T1-4 not done)", "S-ATT"]

addendum4 = json.loads((HERE / "addendum4_check.json").read_text())
gates = {}
for item in ("PICK_E4B", "E4b"):
    p = HERE / f"gates_{item}.log"
    gates[item] = p.read_text().strip().splitlines() if p.exists() else None

out = {"verdict_inputs": inputs, "branch": branch, "required_sentences": required, "rescore": r,
       "addendum4": addendum4, "gates": gates}
(HERE / "verify_out.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
print(json.dumps(inputs, indent=1))
print("BRANCH", branch)
print("\n".join(required))
