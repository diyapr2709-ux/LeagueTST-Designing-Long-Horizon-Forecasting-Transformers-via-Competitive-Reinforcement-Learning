"""Independent re-score of the E8 cap rates / instance_norm column and the A23 item 1 REVIN section.
Reads only results/ledger.jsonl and the printed docs/REPORT_DRAFT.md text (plus results/anova for the share column)."""
import json, re, math, statistics, collections
ROOT="/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning"
OUT="/private/tmp/claude-501/s/867703060776/scratchpad/verifier_e8"
rows=[json.loads(l) for l in open(f"{ROOT}/results/ledger.jsonl") if l.strip()]
report=open(f"{ROOT}/docs/REPORT_DRAFT.md").read()
res={"quantities":{}, "flags":[]}
def rec(name, printed, mine, fmt):
    s=fmt(mine); d=None
    try: d=abs(float(re.sub(r"[%+]","",printed))-float(re.sub(r"[%+]","",s)))
    except ValueError: d=0.0 if printed==s else float("nan")
    res["quantities"][name]={"printed":printed,"mine":s,"abs_diff":d,"match":printed==s}

# ---------- (a)+(b): E8 table rows ----------
sec=report.split("## E8: where the variance is")[1].split("\n## ")[0]
e8rows=[l for l in sec.splitlines() if l.startswith("| ") and "T=" in l]
assert len(e8rows)==3, e8rows
for line in e8rows:
    cells=[c.strip() for c in line.strip("|").split("|")]
    ds,T=cells[0].split(" T="); T=int(T); scale=cells[1]; seeds=int(cells[2])
    name=f"{ds}_T{T}{'_log' if scale=='log' else ''}"
    an=json.load(open(f"{ROOT}/results/anova/{name}.json"))
    # (a) instance_norm share and direction, from the anova JSON (already reproduced bit for bit in rescore_e8.py)
    me=an["main_effects"]["instance_norm"]
    rec(f"{name}/instance_norm_share_pct", cells[7].split(",")[0], me["share"]*100, lambda v:f"{v:.1f}%")
    rec(f"{name}/instance_norm_lower", cells[7].split(", ")[1], "off" if me["means"]["False"]<me["means"]["True"] else "on", str)
    # (b) cap rates, my own selection of the rows E8 used
    e1=[r for r in rows if r["item"]=="E1" and r["dataset"]==ds and int(r["horizon"])==T and r["best_val_mse"] is not None and math.isfinite(r["best_val_mse"])]
    if seeds==1:
        # rows E8 used = first row appended per config (ledger order); check it is a single seed
        first={}
        for r in e1: first.setdefault(r["config_id"], r)
        used=list(first.values()); used_seeds=sorted({r["seed"] for r in used})
        if used_seeds!=[2021]: res["flags"].append(f"{name}: first-appended rows span seeds {used_seeds}")
    else:
        used=e1
    assert len(used)==2368*seeds, len(used)
    caps={int(r["training"]["epochs"]) for r in used}; assert caps=={30}, caps
    at=lambda r:int(r["best_epoch"])>=int(r["training"]["epochs"])
    allr=sum(map(at,used))/len(used)
    on=[r for r in used if bool(r["model_config"]["instance_norm"])]; off=[r for r in used if not bool(r["model_config"]["instance_norm"])]
    assert len(on)==len(off)==len(used)//2
    p_all,p_on,p_off=[c.strip() for c in cells[8].split("/")]
    rec(f"{name}/cap_all",p_all,allr*100,lambda v:f"{v:.1f}%")
    rec(f"{name}/cap_on",p_on,sum(map(at,on))/len(on)*100,lambda v:f"{v:.1f}%")
    rec(f"{name}/cap_off",p_off,sum(map(at,off))/len(off)*100,lambda v:f"{v:.1f}%")
    res["quantities"][f"{name}/cap_counts"]={"used_rows":len(used),"at_cap_all":sum(map(at,used)),"at_cap_on":sum(map(at,on)),"at_cap_off":sum(map(at,off))}

# ---------- (c): A23 item 1 ----------
sec=report.split("## A23 item 1")[1].split("\n## ")[0]
revin=[r for r in rows if r["item"]=="REVIN"]
assert {(r["dataset"],int(r["horizon"]),int(r["seed"]),int(r["training"]["epochs"]),int(r["training"]["patience"])) for r in revin}=={("ETTh1",336,2021,100,100)}
# twin mapping with my own key: config_id with the n0/n1 flag removed, plus seed
def twin_key(r):
    cid=r["config_id"]; m=re.fullmatch(r"(p\d+s\d+l\d+h\d+d\d+f\d+r\d)n([01])(i|m)",cid); assert m, cid
    assert (m.group(2)=="1")==bool(r["model_config"]["instance_norm"]), cid
    return (m.group(1)+m.group(3), int(r["seed"]))
groups=collections.defaultdict(list)
for r in revin: groups[twin_key(r)].append(r)
pairs={}
for k,g in groups.items():
    ons=[r for r in g if r["model_config"]["instance_norm"]]; offs=[r for r in g if not r["model_config"]["instance_norm"]]
    if len(ons)!=1 or len(offs)!=1:
        res["flags"].append(f"ambiguous twin {k}: {len(offs)} off, {len(ons)} on"); continue
    on,off=ons[0],offs[0]
    # model_config identical except instance_norm (second independent check of the mapping)
    a={x:y for x,y in on["model_config"].items() if x!="instance_norm"}; b={x:y for x,y in off["model_config"].items() if x!="instance_norm"}
    if a!=b: res["flags"].append(f"model_config mismatch in pair {k}")
    pairs[off["config_id"]]=(off,on)
assert len(pairs)==20, len(pairs)
# E1 seed-2021 rows for the twins; check uniqueness of (config_id, seed)
e1=collections.defaultdict(list)
for r in rows:
    if r["item"]=="E1" and r["dataset"]=="ETTh1" and int(r["horizon"])==336: e1[(r["config_id"],int(r["seed"]))].append(r)
dups=[k for k,v in e1.items() if len(v)>1]
if dups: res["flags"].append(f"duplicate E1 (config_id, seed) keys: {dups[:5]}")
tab=[l for l in sec.splitlines() if re.match(r"\| p\d", l)]
assert len(tab)==20, len(tab)
d30,d100,bon,boff=[],[],[],[]
printed_ids=[]
for line in tab:
    cells=[c.strip() for c in line.strip("|").split("|")]
    cid=cells[0]; printed_ids.append(cid); off,on=pairs[cid]
    eo=e1[(off["config_id"],2021)]; en=e1[(on["config_id"],2021)]; assert len(eo)==len(en)==1
    assert int(eo[0]["training"]["epochs"])==30 and int(en[0]["training"]["epochs"])==30
    dc=en[0]["best_val_mse"]-eo[0]["best_val_mse"]; dh=on["best_val_mse"]-off["best_val_mse"]
    d30.append(dc); d100.append(dh); bon.append(int(on["best_epoch"])); boff.append(int(off["best_epoch"]))
    rec(f"A23/{cid}/at_cap",cells[1],dc,lambda v:f"{v:+.4f}")
    rec(f"A23/{cid}/at_100",cells[2],dh,lambda v:f"{v:+.4f}")
    rec(f"A23/{cid}/best_epoch_off_on",cells[3],f"{off['best_epoch']} / {on['best_epoch']}",str)
assert printed_ids==sorted(printed_ids) and set(printed_ids)==set(pairs)
m=re.search(r"Mean on minus off: ([+-][\d.]+) at the cap \((\d+) of (\d+) pairs with off lower\), ([+-][\d.]+) at 100 epochs \((\d+) of (\d+) with off lower\)\. RevIN-on best epochs at 100: median (\d+), (\d+) of (\d+) beyond the cap; RevIN-off: median (\d+), (\d+) of (\d+) beyond\.",sec)
assert m, "summary sentence not found"
g=m.groups()
rec("A23/mean_at_cap",g[0],statistics.mean(d30),lambda v:f"{v:+.4f}")
rec("A23/n_off_lower_at_cap",f"{g[1]} of {g[2]}",f"{sum(v>0 for v in d30)} of {len(d30)}",str)
rec("A23/mean_at_100",g[3],statistics.mean(d100),lambda v:f"{v:+.4f}")
rec("A23/n_off_lower_at_100",f"{g[4]} of {g[5]}",f"{sum(v>0 for v in d100)} of {len(d100)}",str)
rec("A23/on_median_best_epoch",g[6],statistics.median(bon),lambda v:f"{v:.0f}")
rec("A23/on_beyond_cap",f"{g[7]} of {g[8]}",f"{sum(b>30 for b in bon)} of {len(bon)}",str)
rec("A23/off_median_best_epoch",g[9],statistics.median(boff),lambda v:f"{v:.0f}")
rec("A23/off_beyond_cap",f"{g[10]} of {g[11]}",f"{sum(b>30 for b in boff)} of {len(boff)}",str)
res["A23_raw"]={"median_on_exact":statistics.median(bon),"median_off_exact":statistics.median(boff),"best_on":bon,"best_off":boff}
# header sentence facts
hdr=re.search(r"(\d+) twin pairs .* for (\d+) epochs with patience (\d+) at seed \[(\d+)\]",sec).groups()
rec("A23/header",f"{hdr}",f"{('20','100','100','2021')}",str)
mism=[k for k,v in res["quantities"].items() if "match" in v and not v["match"]]
res["summary"]={"n_quantities":sum("match" in v for v in res["quantities"].values()),"mismatches":mism,
  "max_abs_diff":max(v["abs_diff"] for v in res["quantities"].values() if "abs_diff" in v and v["abs_diff"]==v["abs_diff"])}
json.dump(res,open(f"{OUT}/cap_revin_comparison.json","w"),indent=2)
print(json.dumps(res["summary"],indent=1)); print("flags:",res["flags"])
for k,v in res["quantities"].items():
    if "cap" in k or "mean" in k or "median" in k or "beyond" in k or "lower" in k or "instance" in k or "header" in k: print(f"{k:45s} {v}")
