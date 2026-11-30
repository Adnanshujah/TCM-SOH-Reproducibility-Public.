from __future__ import annotations
import hashlib, json, math, random
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"authoritative"
SLOW_TD=["ETCV","DV_1st_miY","IC_2nd_maY","IRE_exp","DE_Y20_X2nd","IC_2nd_maX"]
FAST_TD=["IRE_exp","CVCT","DE_1st_miY","DE_1st_miX","DE_2nd_miX","DE_Y20_X2nd"]
FD=["R0","EIS Peak Re","EIS Peak -Im","EIS Peak Frequency","LF -Im"]
TRAIN={"slow":["#1","#2","#3","#10","#11","#12"],"fast":["#4","#6","#7","#9"]}
TEST={"slow":["#13","#14","#15","#16","#17","#18"],"fast":["#19","#21"]}
SEEDS=[11,22,33,44,55]

def seed_all(seed): random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def save_json(p,o):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    with open(p,"w",encoding="utf-8") as f: json.dump(o,f,indent=2,allow_nan=False)
def load_frame(scenario,train_only=False):
    frames=[]
    for rate,fn,td in [("slow","TD_FD_Features_SOH_Dataset_Slow.csv",SLOW_TD),("fast","TD_FD_Features_SOH_Dataset_Fast.csv",FAST_TD)]:
        d=pd.read_csv(DATA/fn); d["BatteryName"]=d.BatteryName.astype(str); d["rate"]=rate; d["rate_id"]=0 if rate=="slow" else 1
        d["td"]=[np.asarray(x,np.float32) for x in d[td].to_numpy()]; d["fd"]=[np.asarray(x,np.float32) for x in d[FD].to_numpy()]
        if train_only:d=d[d.BatteryName.isin(TRAIN[rate])]
        frames.append(d)
    if scenario=="slow":return frames[0].reset_index(drop=True)
    if scenario=="fast":return frames[1].reset_index(drop=True)
    return pd.concat(frames,ignore_index=True)
def cells(scenario,split):
    d=TRAIN if split=="train" else TEST
    return d[scenario] if scenario in d else d["slow"]+d["fast"]
def folds(scenario):
    if scenario=="slow":return [["#1","#10"],["#2","#11"],["#3","#12"]]
    if scenario=="fast":return [["#4"],["#6"],["#7"],["#9"]]
    return [["#4","#1","#10"],["#6","#2"],["#7","#3","#11"],["#9","#12"]]

@dataclass
class Scaler:
    tm:dict; ts:dict; fm:dict; fs:dict; ym:float; ys:float
    def json(self):return {"td_mean":{k:v.tolist() for k,v in self.tm.items()},"td_std":{k:v.tolist() for k,v in self.ts.items()},"fd_mean":{k:v.tolist() for k,v in self.fm.items()},"fd_std":{k:v.tolist() for k,v in self.fs.items()},"y_mean":self.ym,"y_std":self.ys}
def fit_scaler(df,fit_cells):
    f=df[df.BatteryName.isin(fit_cells)]; tm={};ts={};fm={};fs={}
    for rate in f.rate.unique():
        q=f[f.rate==rate]; a=np.stack(q.td);b=np.stack(q.fd);tm[rate]=a.mean(0);ts[rate]=np.maximum(a.std(0),1e-7);fm[rate]=b.mean(0);fs[rate]=np.maximum(b.std(0),1e-7)
    y=f.SOH_Label.to_numpy();return Scaler(tm,ts,fm,fs,float(y.mean()),float(max(y.std(),1e-7)))
def windows(df,use_cells,scaler,seq_len,use_gap=True):
    out={k:[] for k in ["td","fd","mask","gap","y","rate","cell","cycle","weight"]}; counts={c:int((df.BatteryName==c).sum()) for c in use_cells}
    for cell in use_cells:
        q=df[df.BatteryName==cell].sort_values("Actual Cycle Number");
        if q.empty:continue
        rate=q.rate.iloc[0]; td=np.clip((np.stack(q.td)-scaler.tm[rate])/scaler.ts[rate],-6,6);fd=np.clip((np.stack(q.fd)-scaler.fm[rate])/scaler.fs[rate],-6,6); cyc=q["Actual Cycle Number"].to_numpy(np.float32); y=(q.SOH_Label.to_numpy(np.float32)-scaler.ym)/scaler.ys
        for i in range(len(q)):
            a=max(0,i-seq_len+1);n=i-a+1;xt=np.zeros((seq_len,6),np.float32);xf=np.zeros((seq_len,5),np.float32);m=np.zeros(seq_len,bool);g=np.zeros((seq_len,1),np.float32)
            xt[-n:]=td[a:i+1];xf[-n:]=fd[a:i+1];m[-n:]=True
            if use_gap:g[-n:,0]=np.log1p(cyc[i]-cyc[a:i+1])/np.log(1001.0)
            out["td"].append(xt);out["fd"].append(xf);out["mask"].append(m);out["gap"].append(g);out["y"].append([y[i]]);out["rate"].append(0 if rate=="slow" else 1);out["cell"].append(cell);out["cycle"].append(cyc[i]);out["weight"].append([1/counts[cell]])
    for k in ["td","fd","gap","y","weight"]:out[k]=torch.tensor(np.asarray(out[k]),dtype=torch.float32)
    out["mask"]=torch.tensor(np.asarray(out["mask"]),dtype=torch.bool);out["rate"]=torch.tensor(out["rate"],dtype=torch.long);out["cell"]=np.asarray(out["cell"]);out["cycle"]=np.asarray(out["cycle"])
    out["weight"]/=out["weight"].mean();return out
def take(d,idx,device="cpu"):
    z={}
    for k,v in d.items(): z[k]=v[idx].to(device) if torch.is_tensor(v) else v[idx]
    return z
def iter_batches(d,batch,seed,shuffle=True,device="cpu"):
    n=len(d["y"]); ix=np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    for a in range(0,n,batch):yield take(d,ix[a:a+batch],device)
def metrics(y,p):
    y=np.asarray(y).ravel();p=np.asarray(p).ravel();e=p-y;return {"MAE":float(np.mean(abs(e))),"RMSE":float(np.sqrt(np.mean(e*e))),"R2":float(1-np.sum(e*e)/np.sum((y-y.mean())**2))}
def count_params(m):return sum(p.numel() for p in m.parameters() if p.requires_grad)

