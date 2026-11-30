from __future__ import annotations
import hashlib,json,time
import numpy as np,pandas as pd,torch
from common_v3 import *
from train_v3 import train_fold
torch.set_num_threads(4);OUT=ROOT/"metrics"/"selection_v3_runs.csv"
BASE={"d":16,"nhead":2,"layers":1,"ff_mult":2,"dropout":.1,"attn_dropout":.1,"aux_weight":.3,"cross_weight":.3,"gate_reg":.01,"use_gap":True,"seq_len":48,"lr":1e-3,"weight_decay":1e-4,"batch_size":256,"route_weight":.5,"weighting":"hybrid","beta":.5,"beta_trainable":False}
C={"G00":{**BASE,"weighting":"global","beta":0},"H25":{**BASE,"beta":.25},"H50":BASE,"H100":{**BASE,"beta":1.0},"HT50":{**BASE,"beta_trainable":True},"HR100":{**BASE,"route_weight":1.0}}
def read():return pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
def run(stage,ids,seeds,allfolds,epochs,patience):
 rows=read();done={(x["stage"],x["candidate"],x["scenario"],int(x["fold"]),int(x["seed"])) for x in rows}
 for cid in ids:
  for sc in ["slow","fast","combined"]:
   for fi,vc in enumerate(folds(sc) if allfolds else folds(sc)[:1]):
    tc=[x for x in cells(sc,"train") if x not in vc]
    for seed in seeds:
     if (stage,cid,sc,fi,seed) in done:continue
     z,_,_,_=train_fold(sc,C[cid],tc,vc,seed,epochs,patience);r={"stage":stage,"candidate":cid,"scenario":sc,"fold":fi,"val_cells":"|".join(vc),"seed":seed,"best_epoch":z["best_epoch"],"route_score":z["route_score"],"parameters":z["parameters"],"seconds":z["seconds"]}
     for mode in ["both","td","fd"]:
      for k,v in z["metrics"][mode].items():r[f"{mode}_{k}"]=v
     rows.append(r);pd.DataFrame(rows).to_csv(OUT,index=False);print("DONE",stage,cid,sc,fi,seed,f'{z["route_score"]:.5f}',flush=True)
 return pd.DataFrame(rows)
def rank(d,stage,ids):return d[(d.stage==stage)&d.candidate.isin(ids)].groupby(["candidate","scenario"]).route_score.mean().groupby("candidate").mean().sort_values()
d=run("A",list(C),[11,22],False,15,4);top2=list(rank(d,"A",list(C)).head(2).index);print("TOP2",top2,flush=True)
d=run("B",top2,[11,22,33],True,25,5);q=d[(d.stage=="B")&d.candidate.isin(top2)];cell=q.groupby(["candidate","scenario"]).route_score.mean().reset_index();s=cell.groupby("candidate").route_score.agg(["mean","std","count"]).reset_index();s["se"]=s["std"]/np.sqrt(s["count"]);s=s.merge(q.groupby("candidate").parameters.mean().rename("parameters"),on="candidate");best=s.sort_values("mean").iloc[0];eligible=s[s["mean"]<=best["mean"]+best.se];chosen=eligible.sort_values(["parameters","mean"]).iloc[0].candidate;ep={sc:int(np.median(q[(q.candidate==chosen)&(q.scenario==sc)].best_epoch)) for sc in ["slow","fast","combined"]}
lock={"status":"LOCKED_BEFORE_V3_EXTERNAL_BENCHMARK","selection_data":"DOD100 only","external_benchmark_accessed":False,"candidate":chosen,"config":C[chosen],"fixed_epochs":ep,"stage_A_top2":top2,"stage_B_summary":s.to_dict("records"),"one_standard_error":{"best":best.candidate,"threshold":float(best["mean"]+best.se),"eligible":eligible.candidate.tolist(),"selected":chosen},"recorded_training_seconds":float(d.seconds.sum())};decision={k:lock[k] for k in ["selection_data","candidate","config","fixed_epochs","stage_A_top2","stage_B_summary","one_standard_error"]};lock["configuration_sha256"]=hashlib.sha256(json.dumps(decision,sort_keys=True).encode()).hexdigest();save_json(ROOT/"configs"/"LOCKED_V3_CONFIGURATION.json",lock);s.to_csv(ROOT/"metrics"/"selection_v3_summary.csv",index=False);print("LOCKED",chosen,lock["configuration_sha256"],flush=True)
