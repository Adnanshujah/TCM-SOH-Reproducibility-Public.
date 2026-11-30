from __future__ import annotations
import copy,time,random
import numpy as np,torch
from common_v3 import *
from model_v3 import TrainableWeightThreeHead

def make_model(c):return TrainableWeightThreeHead(**{k:c[k] for k in ["d","nhead","layers","ff_mult","dropout","attn_dropout","aux_weight","cross_weight","gate_reg","use_gap","weighting","beta","beta_trainable"]})
@torch.no_grad()
def predict(m,data,mode,batch=512,device="cpu"):
    m.eval();out={k:[] for k in ["td","fd","cross","fusion","gate"]}
    for b in iter_batches(data,batch,0,False,device):
        o=m(b,mode)
        for k in out:out[k].append(o[k].cpu().numpy())
    return {k:np.concatenate(v) for k,v in out.items()}
def eval_mode(m,data,sc,mode,device="cpu"):
    o=predict(m,data,mode,device=device);y=data["y"].numpy().ravel()*sc.ys+sc.ym;p=o["fusion"].ravel()*sc.ys+sc.ym;cm=[]
    for c in sorted(set(data["cell"])):z=data["cell"]==c;cm.append(metrics(y[z],p[z])["RMSE"])
    return {**metrics(y,p),"CellMacro_RMSE":float(np.mean(cm)),"WorstCell_RMSE":float(np.max(cm))},o
def train_fold(scenario,cfg,train_cells,val_cells,seed,max_epochs=25,patience=5,device="cpu"):
    seed_all(seed);df=load_frame(scenario,train_only=True);sc=fit_scaler(df,train_cells);tr=windows(df,train_cells,sc,cfg["seq_len"],cfg["use_gap"]);va=windows(df,val_cells,sc,cfg["seq_len"],cfg["use_gap"]);m=make_model(cfg).to(device);opt=torch.optim.AdamW(m.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"]);best=None;bestv=1e9;bad=0;hist=[];t0=time.time()
    for ep in range(1,max_epochs+1):
        m.train();ls=[]
        for b in iter_batches(tr,cfg["batch_size"],seed*1000+ep,True,device):
            opt.zero_grad(set_to_none=True);ob=m(b,"both");lb,_=m.base_loss(ob,b,(ep-1)/max(1,max_epochs-1));ot=m(b,"td");of=m(b,"fd");w=b["weight"];lt=(w*(ot["fusion"]-b["y"]).square()).sum()/w.sum();lf=(w*(of["fusion"]-b["y"]).square()).sum()/w.sum();loss=lb+cfg["route_weight"]*(lt+lf);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();ls.append(float(loss.detach()))
        vm={mode:eval_mode(m,va,sc,mode,device)[0] for mode in ["both","td","fd"]};v=float(np.mean([vm[x]["CellMacro_RMSE"] for x in vm]));hist.append({"epoch":ep,"loss":np.mean(ls),"route_score":v})
        if v<bestv-1e-5:bestv=v;best=copy.deepcopy(m.state_dict());bestep=ep;bestmet=vm;bad=0
        else:bad+=1
        if bad>=patience:break
    m.load_state_dict(best);return {"metrics":bestmet,"route_score":bestv,"best_epoch":bestep,"history":hist,"parameters":count_params(m),"seconds":time.time()-t0},m,sc,va
def train_all(scenario,cfg,seed,epochs,device="cpu",save=None):
    seed_all(seed);df=load_frame(scenario,train_only=True);cc=cells(scenario,"train");sc=fit_scaler(df,cc);tr=windows(df,cc,sc,cfg["seq_len"],cfg["use_gap"]);m=make_model(cfg).to(device);opt=torch.optim.AdamW(m.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"]);hist=[]
    for ep in range(1,epochs+1):
      m.train();ls=[]
      for b in iter_batches(tr,cfg["batch_size"],seed*1000+ep,True,device):
        opt.zero_grad(set_to_none=True);ob=m(b,"both");lb,_=m.base_loss(ob,b,(ep-1)/max(1,epochs-1));ot=m(b,"td");of=m(b,"fd");w=b["weight"];loss=lb+cfg["route_weight"]*((w*(ot["fusion"]-b["y"]).square()).sum()/w.sum()+(w*(of["fusion"]-b["y"]).square()).sum()/w.sum());loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();ls.append(float(loss.detach()))
      hist.append({"epoch":ep,"loss":float(np.mean(ls))})
    if save:torch.save({"state_dict":m.state_dict(),"config":cfg,"scaler":sc.json(),"seed":seed,"epochs":epochs},save)
    return m,sc,hist
