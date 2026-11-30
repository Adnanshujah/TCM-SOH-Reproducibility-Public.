from __future__ import annotations
from pathlib import Path
import pandas as pd
from common_v3 import ROOT,TRAIN,TEST,SLOW_TD,FAST_TD,FD

REG=ROOT.parents[1]/"outputs"/"Experiment_Registry.csv"
SEL=pd.read_csv(ROOT/"metrics"/"selection_v3_runs.csv")
FIN=pd.read_csv(ROOT/"metrics"/"final_v3_metrics.csv")
MAN=pd.read_csv(ROOT/"models"/"checkpoint_manifest.csv")
old=pd.read_csv(REG)
assert not old.Notes.fillna("").str.contains("V3_EXPLICIT_WEIGHTS").any(),"V3 registry rows already exist"
n=int(old.Experiment_ID.str.extract(r"(\d+)")[0].astype(int).max())+1;rows=[]

def base_row(exp,stage,scenario,model,mode,seed,epoch,status,out,notes):
    td=SLOW_TD if scenario=="slow" else FAST_TD if scenario=="fast" else sorted(set(SLOW_TD+FAST_TD))
    train=TRAIN[scenario] if scenario in TRAIN else TRAIN["slow"]+TRAIN["fast"]
    test=TEST[scenario] if scenario in TEST else TEST["slow"]+TEST["fast"]
    return {"Experiment_ID":f"EXP_{exp:03d}","Date":"2026-09-03","Stage":stage,"Scenario":scenario,
      "Model":model,"Input_Mode":mode,"TD_Features":"; ".join(td),"FD_Features":"; ".join(FD),
      "Train_Cells":"|".join(train),"Test_Cells":"|".join(test),"Seed":seed,"Embedding_Dim":16,
      "Hidden_Dim":16,"Attention_Heads":2,"Dropout":0.1,"Learning_Rate":0.001,"Weight_Decay":0.0001,
      "Loss_Weights":"fusion=1;aux=0.3;cross=0.3;gate=0.01;triple-route",
      "Best_Epoch":epoch,"Train_Loss":"","Test_MAE":"","Test_RMSE":"","Test_R2":"",
      "Parameter_Count":18409,"Status":status,"Output_Directory":out,"Notes":notes}

for _,r in SEL.iterrows():
    z=base_row(n,f"V3 DOD100 Selection {r.stage}",r.scenario,f"Trainable-weight V3 — {r.candidate}",
      "TD+FD + TD-only + FD-only",int(r.seed),int(r.best_epoch),"COMPLETED_TRAINING_ONLY_SELECTION",
      "work/SOH_Modeling_V3_TrainableWeights/metrics/selection_v3_runs.csv",
      f"V3_EXPLICIT_WEIGHTS; fold={int(r.fold)}; val={r.val_cells}; route_score={r.route_score:.8f}; no DOD50")
    rows.append(z);n+=1
for _,r in MAN.iterrows():
    q=FIN[(FIN.scenario==r.scenario)&(FIN.variant==r.variant)&(FIN.seed==r.seed)].set_index("route")
    z=base_row(n,"V3 Final External Evaluation",r.scenario,f"Trainable-weight V3 — {r.variant}",
      "one checkpoint: TD+FD, TD-only, FD-only",int(r.seed),int(r.epochs),"COMPLETED_POST_LOCK_EXTERNAL",
      f"outputs/FINAL_PUBLICATION_RESULTS_V3_TRAINABLE_WEIGHTS/checkpoints/{r.checkpoint}",
      f"V3_EXPLICIT_WEIGHTS; both CellMacro={q.loc['both','CellMacro_RMSE']:.8f}; TD-only={q.loc['td','CellMacro_RMSE']:.8f}; FD-only={q.loc['fd','CellMacro_RMSE']:.8f}")
    z["Train_Loss"]="";z["Test_MAE"]=q.loc["both","MAE"];z["Test_RMSE"]=q.loc["both","RMSE"];z["Test_R2"]=q.loc["both","R2"]
    rows.append(z);n+=1
new=pd.DataFrame(rows,columns=old.columns);pd.concat([old,new],ignore_index=True).to_csv(REG,index=False)
new.to_csv(ROOT/"metrics"/"v3_experiment_registry_rows.csv",index=False)
print("REGISTERED",len(new),new.Experiment_ID.iloc[0],new.Experiment_ID.iloc[-1])
