from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from common_v3 import *
from train_v3 import train_all,predict

torch.set_num_threads(4)
LOCK=ROOT/"configs"/"LOCKED_V3_CONFIGURATION.json"
PLAN=ROOT/"configs"/"PREDECLARED_EXTERNAL_EVALUATION_V3.json"
OUT=ROOT/"metrics";CK=ROOT/"models";OUT.mkdir(exist_ok=True);CK.mkdir(exist_ok=True)

def add_metrics(rows,scenario,variant,seed,route,y,p,cell):
    mm=metrics(y,p); cms=[]
    for c in sorted(set(cell)):cms.append(metrics(y[cell==c],p[cell==c])["RMSE"])
    rows.append({"scenario":scenario,"variant":variant,"seed":seed,"route":route,**mm,
                 "CellMacro_RMSE":float(np.mean(cms)),"WorstCell_RMSE":float(np.max(cms))})

def main():
    lock=json.loads(LOCK.read_text(encoding="utf-8"));plan=json.loads(PLAN.read_text(encoding="utf-8"))
    assert lock["status"].startswith("LOCKED") and lock["external_benchmark_accessed"] is False
    assert plan["frozen_before_external_evaluation"] and plan["primary"]==lock["candidate"]
    variants={"HR100":{},"G00":plan["controls"]["G00"]["overrides"]}
    # Record access before opening the external rows. The scientific lock hash is unchanged.
    lock["external_benchmark_accessed"]=True
    lock["external_benchmark_accessed_at_stage"]="post-lock primary and predeclared global-only control"
    save_json(LOCK,lock)
    runs=[];percell=[];predrows=[];gaterows=[];weights=[];hist=[];manifest=[]
    for variant,over in variants.items():
      cfg={**lock["config"],**over}
      for scenario in ["slow","fast","combined"]:
       df=load_frame(scenario,train_only=False);te_cells=cells(scenario,"test")
       for seed in SEEDS:
        t0=time.time();cp=CK/f"{variant}_{scenario}_seed{seed}.pt"
        m,sc,hh=train_all(scenario,cfg,seed,int(lock["fixed_epochs"][scenario]),save=cp)
        te=windows(df,te_cells,sc,cfg["seq_len"],cfg["use_gap"])
        gw=torch.softmax(m.head_weight_logits.detach(),0).cpu().numpy();beta=float(torch.sigmoid(m.beta_logit).detach()) if m.beta_logit is not None else float(m.beta)
        weights.append({"scenario":scenario,"variant":variant,"seed":seed,"global_weight_td":float(gw[0]),"global_weight_fd":float(gw[1]),"global_weight_cross":float(gw[2]),"beta":beta})
        y=te["y"].numpy().ravel()*sc.ys+sc.ym;cell=te["cell"]
        for route in ["both","td","fd"]:
          o=predict(m,te,route);p=o["fusion"].ravel()*sc.ys+sc.ym
          add_metrics(runs,scenario,variant,seed,route,y,p,cell)
          for c in sorted(set(cell)):
            z=cell==c;percell.append({"scenario":scenario,"variant":variant,"seed":seed,"route":route,"cell":c,"n":int(z.sum()),**metrics(y[z],p[z])})
          for i in range(len(y)):
            predrows.append({"scenario":scenario,"variant":variant,"seed":seed,"route":route,"cell":cell[i],"cycle":float(te["cycle"][i]),"actual":float(y[i]),"predicted":float(p[i]),"error":float(p[i]-y[i])})
            gaterows.append({"scenario":scenario,"variant":variant,"seed":seed,"route":route,"cell":cell[i],"cycle":float(te["cycle"][i]),"effective_weight_td":float(o["gate"][i,0]),"effective_weight_fd":float(o["gate"][i,1]),"effective_weight_cross":float(o["gate"][i,2])})
        # Both-input component experts are retained for diagnosis but are not separate input routes.
        ob=predict(m,te,"both")
        for head in ["td","fd","cross"]:
          p=ob[head].ravel()*sc.ys+sc.ym;add_metrics(runs,scenario,variant,seed,f"both_head_{head}",y,p,cell)
        for h in hh:hist.append({"scenario":scenario,"variant":variant,"seed":seed,**h})
        manifest.append({"checkpoint":cp.name,"scenario":scenario,"variant":variant,"seed":seed,"epochs":lock["fixed_epochs"][scenario],"parameters":count_params(m),"seconds":time.time()-t0})
        pd.DataFrame(runs).to_csv(OUT/"final_v3_metrics.csv",index=False);pd.DataFrame(percell).to_csv(OUT/"final_v3_per_cell.csv",index=False)
        print("FINAL",variant,scenario,seed,f'{runs[-6]["CellMacro_RMSE"]:.5f}',flush=True)
    pd.DataFrame(predrows).to_csv(OUT/"final_v3_predictions.csv",index=False)
    pd.DataFrame(gaterows).to_csv(OUT/"final_v3_effective_weights.csv",index=False)
    pd.DataFrame(weights).to_csv(OUT/"final_v3_global_weights.csv",index=False)
    pd.DataFrame(hist).to_csv(OUT/"final_v3_training_history.csv",index=False)
    pd.DataFrame(manifest).to_csv(CK/"checkpoint_manifest.csv",index=False)

if __name__=="__main__":main()
