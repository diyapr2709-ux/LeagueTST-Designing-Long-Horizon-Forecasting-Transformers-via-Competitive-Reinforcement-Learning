"""Independent re-score of E8 (balanced two-way ANOVA over the E1 table). numpy only.
Choices decoded from each row's model_config, never from leaguetst."""
import json, math, sys, collections
import numpy as np
ROOT="/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning"
OUT="/private/tmp/claude-501/s/867703060776/scratchpad/verifier_e8"
ARCH=("patch_len","stride","n_layers","d_model","ff_ratio"); SET=("n_heads","dropout","instance_norm")
FIELDS=("patch_len","stride","n_layers","n_heads","d_model","ff_ratio","dropout","instance_norm")

def load(dataset,horizon):
    per=collections.OrderedDict(); choice={}; seeds_seen=collections.defaultdict(list); modes=set()
    for line in open(f"{ROOT}/results/ledger.jsonl"):
        r=json.loads(line)
        if r.get("item")!="E1" or r["dataset"]!=dataset or int(r["horizon"])!=horizon: continue
        v=r["best_val_mse"]
        if v is None or not math.isfinite(v) or r.get("diverged"): continue
        mc=r["model_config"]; modes.add(mc["channel_mode"])
        c={k:mc[k] for k in FIELDS if k!="stride"}
        c["stride"]="half" if mc["stride"]*2==mc["patch_len"] else "full"
        assert mc["stride"] in (mc["patch_len"], mc["patch_len"]//2), mc
        per.setdefault(r["config_id"],[]).append(v); choice[r["config_id"]]=c; seeds_seen[r["config_id"]].append(r["seed"])
    return per,choice,seeds_seen,modes

def anova(per,choice,log,mode):
    """mode: 'truncate' (anova.py rule, first min-seeds rows) or 'mean' (per-config mean of all seeds, n_r=1)."""
    if mode=="truncate":
        n_r=min(len(v) for v in per.values()); vals={c:np.array(v[:n_r]) for c,v in per.items()}
    else:
        n_r=1; vals={c:np.array([np.mean(v)]) for c,v in per.items()}
    if log: vals={c:np.log(v) for c,v in vals.items()}
    archs=sorted({tuple(choice[c][f] for f in ARCH) for c in vals})
    sets=sorted({tuple(choice[c][f] for f in SET) for c in vals},key=str)
    cube=np.full((len(archs),len(sets),n_r),np.nan)
    for c,v in vals.items():
        cube[archs.index(tuple(choice[c][f] for f in ARCH)),sets.index(tuple(choice[c][f] for f in SET))]=v
    assert not np.isnan(cube).any(), "unbalanced"
    g=cube.mean(); cell=cube.mean(2); am=cell.mean(1); sm=cell.mean(0); na,ns,_=cube.shape
    ssa=ns*n_r*((am-g)**2).sum(); sss=na*n_r*((sm-g)**2).sum(); ssc=n_r*((cell-g)**2).sum()
    ssi=ssc-ssa-sss; ssn=((cube-cell[:,:,None])**2).sum(); sst=((cube-g)**2).sum()
    assert abs(ssa+sss+ssi+ssn-sst)<1e-9*sst
    res={"configs":len(vals),"architectures":na,"settings":ns,"seeds_used":n_r,"log_scale":log,
         "share":{"architecture":ssa/sst,"training_setting":sss/sst,
                  "interaction":ssi/sst if n_r>1 else None,
                  "interaction_plus_noise":(ssi+ssn)/sst if n_r==1 else None,
                  "seed_noise":ssn/sst if n_r>1 else None},"main_effects":{}}
    for f in FIELDS:
        grp=collections.defaultdict(list)
        for c,v in vals.items(): grp[choice[c][f]].append(v.mean())
        means={str(k):float(np.mean(v)) for k,v in grp.items()}; cnt={str(k):len(v) for k,v in grp.items()}
        between=sum(cnt[k]*n_r*(means[k]-g)**2 for k in means)
        res["main_effects"][f]={"share":float(between/sst),"means":means,"counts":cnt}
    res["best_architecture"]=dict(zip(ARCH,archs[int(np.argmin(am))])); res["best_setting"]=dict(zip(SET,sets[int(np.argmin(sm))]))
    return res

def compare(mine,ref,path=""):
    diffs={}
    if isinstance(ref,dict):
        assert set(ref)==set(mine), (path,set(ref)^set(mine))
        for k in ref: diffs.update(compare(mine[k],ref[k],f"{path}/{k}"))
    elif isinstance(ref,(int,float)) and not isinstance(ref,bool):
        diffs[path]=abs(float(mine)-float(ref))
    else:
        assert mine==ref or str(mine)==str(ref), (path,mine,ref)
    return diffs

report={}
for ds,T,log in (("ETTh1",336,False),("ETTh1",336,True),("ILI",24,False),("ILI",24,True)):
    per,choice,seeds_seen,modes=load(ds,T)
    nseeds=collections.Counter(len(v) for v in per.values())
    res=anova(per,choice,log,"truncate")
    name=f"{ds}_T{T}{'_log' if log else ''}"
    ref=json.load(open(f"{ROOT}/results/anova/{name}.json"))
    ref={k:v for k,v in ref.items() if k not in("dataset","horizon")}
    diffs=compare(res,ref)
    bykey=collections.defaultdict(float)
    for p,d in diffs.items():
        top=p.split("/")[1] if p.count("/")>=2 and p.split("/")[1]=="main_effects" else p.split("/")[1]
        bykey[top]=max(bykey[top],d)
    report[name]={"channel_modes":sorted(modes),"rows":sum(len(v) for v in per.values()),"seeds_per_config":dict(nseeds),
                  "max_abs_diff_by_top_key":dict(bykey),"max_abs_diff_overall":max(diffs.values()),"n_numbers_compared":len(diffs)}
    if ds=="ETTh1":
        multi=[c for c,v in per.items() if len(v)>1]
        first_seed=collections.Counter(seeds_seen[c][0] for c in multi)
        report[name]["etth1_multiseed_configs"]=len(multi)
        report[name]["seed_kept_by_truncation_for_multiseed_configs"]=dict(first_seed)
        report[name]["seed_order_all_configs"]={str(k):v for k,v in collections.Counter(tuple(s) for s in seeds_seen.values()).items()}
        alt=anova(per,choice,False,"mean")
        report[name]["sensitivity_3seed_means_where_available"]={"share":alt["share"],"instance_norm_share":alt["main_effects"]["instance_norm"]["share"],
            "instance_norm_means":alt["main_effects"]["instance_norm"]["means"]}
        # setting-field orthogonality check: sum of the three setting main effects vs training_setting share
        report[name]["sum_setting_main_effects"]=sum(res["main_effects"][f]["share"] for f in SET)
        report[name]["sum_arch_main_effects"]=sum(res["main_effects"][f]["share"] for f in ARCH)
    json.dump(res,open(f"{OUT}/{name}_rescore.json","w"),indent=2,sort_keys=True,default=str)
json.dump(report,open(f"{OUT}/comparison.json","w"),indent=2,default=str)
print(json.dumps(report,indent=2,default=str))
