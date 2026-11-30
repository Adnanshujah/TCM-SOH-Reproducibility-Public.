from __future__ import annotations
import hashlib,itertools,json,platform,shutil,sys
from pathlib import Path
import numpy as np,pandas as pd,torch,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common_v3 import ROOT,DATA,TRAIN,TEST,SLOW_TD,FAST_TD,FD,sha256

PKG=ROOT.parents[1]/"outputs"/"FINAL_PUBLICATION_RESULTS_V3_TRAINABLE_WEIGHTS"
DIRS={n:PKG/n for n in ["tables","figures","metrics","configs","documentation","scripts","checkpoints","data_audit","data/authoritative"]}
for p in [PKG,*DIRS.values()]:p.mkdir(parents=True,exist_ok=True)
ORDER=["slow","fast","combined"];COL={"slow":"#0072B2","fast":"#D55E00","combined":"#009E73"}
m=pd.read_csv(ROOT/"metrics"/"final_v3_metrics.csv");pc=pd.read_csv(ROOT/"metrics"/"final_v3_per_cell.csv");pr=pd.read_csv(ROOT/"metrics"/"final_v3_predictions.csv");ga=pd.read_csv(ROOT/"metrics"/"final_v3_effective_weights.csv");gw=pd.read_csv(ROOT/"metrics"/"final_v3_global_weights.csv");hi=pd.read_csv(ROOT/"metrics"/"final_v3_training_history.csv")
v2=pd.read_csv(ROOT.parents[0]/"SOH_Modeling_V2"/"metrics"/"final_v2_metrics.csv")
lock=json.loads((ROOT/"configs"/"LOCKED_V3_CONFIGURATION.json").read_text())

def flat(q):
 q=q.reset_index();q.columns=["_".join(str(x) for x in c if x).rstrip("_") if isinstance(c,tuple) else c for c in q.columns];return q
def signflip(x):
 x=np.asarray(x,float);obs=abs(x.mean());return float(np.mean([abs((x*np.asarray(s)).mean())>=obs-1e-15 for s in itertools.product([-1,1],repeat=len(x))]))
def savefig(fig,name):
 fig.tight_layout();fig.savefig(DIRS["figures"]/(name+".png"),dpi=600,bbox_inches="tight");fig.savefig(DIRS["figures"]/(name+".svg"),bbox_inches="tight");plt.close(fig)

routes=m[m.route.isin(["both","td","fd"])]
flat(routes.groupby(["scenario","variant","route"])[["MAE","RMSE","R2","CellMacro_RMSE","WorstCell_RMSE"]].agg(["mean","std"])).to_csv(DIRS["tables"]/"Table_1_Route_Performance.csv",index=False)
flat(pc[(pc.variant=="HR100")].groupby(["scenario","route","cell"])[["MAE","RMSE","R2"]].agg(["mean","std"])).to_csv(DIRS["tables"]/"Table_2_Per_Cell_Generalization.csv",index=False)
eff=ga[(ga.variant=="HR100")&(ga.route=="both")].groupby(["scenario","seed"])[["effective_weight_td","effective_weight_fd","effective_weight_cross"]].mean().reset_index()
wt=gw[gw.variant.eq("HR100")].merge(eff,on=["scenario","seed"])
flat(wt.drop(columns=["seed","variant"]).groupby("scenario").agg(["mean","std"])).to_csv(DIRS["tables"]/"Table_3_Learned_Weights.csv",index=False)

stats=[];v2map={"both":"fusion","td":"td","fd":"fd"}
for sc in ORDER:
 for route in ["both","td","fd"]:
  a=routes[(routes.variant=="HR100")&(routes.scenario==sc)&(routes.route==route)].set_index("seed")
  g=routes[(routes.variant=="G00")&(routes.scenario==sc)&(routes.route==route)].set_index("seed");d=g.loc[a.index,"RMSE"]-a.RMSE
  b=v2[(v2.variant=="full")&(v2.scenario==sc)&(v2["head"]==v2map[route])].set_index("seed");d2=b.loc[a.index,"RMSE"]-a.RMSE
  stats += [{"scenario":sc,"route":route,"comparison":"HR100 vs G00","positive_means_HR100_better":True,"mean_RMSE_difference":d.mean(),"sd_difference":d.std(ddof=1),"exact_two_sided_signflip_p":signflip(d),"HR100_wins":int((d>0).sum()),"n_pairs":5},
            {"scenario":sc,"route":route,"comparison":"V3 HR100 vs V2 full","positive_means_V3_better":True,"mean_RMSE_difference":d2.mean(),"sd_difference":d2.std(ddof=1),"exact_two_sided_signflip_p":signflip(d2),"HR100_wins":int((d2>0).sum()),"n_pairs":5}]
pd.DataFrame(stats).to_csv(DIRS["tables"]/"Table_4_Paired_Comparisons.csv",index=False)
shutil.copy2(ROOT/"metrics"/"selection_v3_summary.csv",DIRS["tables"]/"Table_5_DOD100_Selection.csv")

# Figures focused on the V3 change.
fig,axs=plt.subplots(1,3,figsize=(11,3.7),sharey=True)
for ax,sc in zip(axs,ORDER):
 q=routes[(routes.variant=="HR100")&(routes.scenario==sc)].groupby("route").RMSE.agg(["mean","std"]).reindex(["td","fd","both"]);ax.bar(range(3),q["mean"],yerr=q["std"],color=["#56B4E9","#E69F00","#009E73"],capsize=3);ax.set_xticks(range(3),["TD only","FD only","TD+FD"]);ax.set_title(sc.title());ax.grid(axis="y",alpha=.2)
axs[0].set_ylabel("DOD50 RMSE (SOH fraction)");fig.suptitle("One locked V3 model under three input-availability masks");savefig(fig,"Figure_1_One_Model_Three_Routes")
fig,axs=plt.subplots(1,3,figsize=(11,3.7),sharey=True)
for ax,sc in zip(axs,ORDER):
 q=wt[wt.scenario==sc];mns=q[["global_weight_td","global_weight_fd","global_weight_cross"]].mean();sds=q[["global_weight_td","global_weight_fd","global_weight_cross"]].std();ax.bar(range(3),mns,yerr=sds,color=["#56B4E9","#E69F00","#CC79A7"],capsize=3);ax.set_xticks(range(3),["TD","FD","Cross"]);ax.set_ylim(0,.5);ax.set_title(sc.title());ax.grid(axis="y",alpha=.2)
axs[0].set_ylabel("Global trainable weight");fig.suptitle("Learned global head weights (mean ± SD, five seeds)");savefig(fig,"Figure_2_Global_Trainable_Weights")
fig,axs=plt.subplots(1,3,figsize=(11,3.7),sharey=True)
for ax,sc in zip(axs,ORDER):
 q=eff[eff.scenario==sc];mns=q.iloc[:,2:].mean();sds=q.iloc[:,2:].std();ax.bar(range(3),mns,yerr=sds,color=["#56B4E9","#E69F00","#CC79A7"],capsize=3);ax.set_xticks(range(3),["TD","FD","Cross"]);ax.set_ylim(0,.75);ax.set_title(sc.title());ax.grid(axis="y",alpha=.2)
axs[0].set_ylabel("Mean effective weight");fig.suptitle("Hybrid effective weights for TD+FD inputs");savefig(fig,"Figure_3_Effective_Hybrid_Weights")
fig,axs=plt.subplots(1,3,figsize=(11,3.7),sharey=True)
for ax,sc in zip(axs,ORDER):
 vals=[];err=[]
 for label,df in [("V2",v2[(v2.variant=="full")&(v2['head']=="fusion")]),("V3",routes[(routes.variant=="HR100")&(routes.route=="both")])]:
  z=df[df.scenario==sc].RMSE;vals.append(z.mean());err.append(z.std())
 ax.bar(range(2),vals,yerr=err,color=["#94A3B8",COL[sc]],capsize=3);ax.set_xticks(range(2),["V2 fused","V3 TD+FD"]);ax.set_title(sc.title());ax.grid(axis="y",alpha=.2)
axs[0].set_ylabel("DOD50 RMSE (SOH fraction)");fig.suptitle("Post-lock comparison with the preceding cooperative model");savefig(fig,"Figure_4_V3_vs_V2")
mp=pr[(pr.variant=="HR100")&(pr.route=="both")].groupby(["scenario","cell","cycle"])[["actual","predicted"]].mean().reset_index()
fig,axs=plt.subplots(1,3,figsize=(11,3.7))
for ax,sc in zip(axs,ORDER):
 q=mp[mp.scenario==sc];ax.scatter(q.actual,q.predicted,s=6,alpha=.4,color=COL[sc]);lo=min(q.actual.min(),q.predicted.min());h=max(q.actual.max(),q.predicted.max());ax.plot([lo,h],[lo,h],"k--",lw=1);ax.set_title(sc.title());ax.set_xlabel("True SOH");ax.set_ylabel("Predicted SOH");ax.grid(alpha=.2)
fig.suptitle("V3 TD+FD predictions, five-seed mean");savefig(fig,"Figure_5_True_vs_Predicted")

headline={}
for sc in ORDER:
 headline[sc]={}
 for route in ["td","fd","both"]:
  q=routes[(routes.variant=="HR100")&(routes.scenario==sc)&(routes.route==route)];headline[sc][route]={x:{"mean":float(q[x].mean()),"std":float(q[x].std())} for x in ["MAE","RMSE","R2","CellMacro_RMSE"]}
(PKG/"headline_results.json").write_text(json.dumps(headline,indent=2))

summary=["# Final V3 results — explicit trainable head weights","","V3 uses a single checkpoint under TD-only, FD-only, and TD+FD availability masks. Three global logits are learned jointly; under both-view input, a reliability network adds a scaled residual (beta=0.5). Unavailable heads are masked before softmax, giving exact TD-only `[1,0,0]` and FD-only `[0,1,0]` weights.","","## Five-seed DOD50 results","" ]
for sc in ORDER:
 summary.append(f"- **{sc.title()}** — "+"; ".join(f"{r}: RMSE {headline[sc][r]['RMSE']['mean']:.5f} ± {headline[sc][r]['RMSE']['std']:.5f}" for r in ["td","fd","both"]))
summary += ["","## Interpretation","","- TD+FD was better than TD-only and FD-only for every Fast and Combined seed. In Slow, FD-only had a slightly lower mean RMSE than TD+FD, so fusion superiority is not claimed universally.","- Compared with V2 fusion, V3 improved Fast mean RMSE but was weaker in Slow and Combined. The change therefore improved missing-view training and Fast transfer, not every fused benchmark.","- TD-only remains the weakest route, particularly for Slow and Combined. It is operational and materially better than the V2 TD head in Fast, but the phrase ‘decent in all cases’ should be interpreted with this limitation.","- Exact paired tests have only five seeds; the minimum attainable two-sided p-value is 0.0625.","","## Scientific status","","DOD50 was a previously observed legacy benchmark. V3 selection used only grouped DOD100 folds, and configuration `"+lock["configuration_sha256"]+"` was locked before V3 external evaluation."]
(DIRS["documentation"]/"FINAL_RESULTS_SUMMARY.md").write_text("\n".join(summary),encoding="utf-8")
method="""# V3 methodology and architecture

For cycle t, the TD and FD histories are encoded independently by compact pre-norm self-attention encoders. Bidirectional cross-attention produces TD←FD and FD←TD representations. Three experts output y_TD, y_FD, and y_X.

The explicit global logits a=(a_TD,a_FD,a_X) are ordinary `nn.Parameter` values optimized by backpropagation. With both views, the effective logits are z_i=a_i+0.5 r_i(x), where r(x) is the sample reliability residual. Availability m_i is applied before softmax: pi_i=exp(z_i)m_i / sum_j exp(z_j)m_j. The prediction is y_hat=sum_i pi_i y_i. Thus TD-only produces exactly y_TD and FD-only exactly y_FD without changing architecture or checkpoint.

Every batch performs all three forwards. The total loss is the cooperative both-view loss plus route_weight times TD-only and FD-only MSE. HR100 uses route_weight=1.0. Losses are cell balanced. Scaling is fit only on DOD100 training cells. One physical cycle is one token; each causal window ends at its target and contains at most 48 cycles.

Selection compared six weighting/route-loss choices on grouped DOD100 cell folds. The top two received all-fold, three-seed confirmation. HR100 was selected before DOD50. Fixed epochs were Slow 15, Fast 21, Combined 11. Final evaluation used seeds 11,22,33,44,55. The global-only G00 control was frozen before external evaluation.
"""
(DIRS["documentation"]/"METHODOLOGY_AND_ARCHITECTURE.md").write_text(method,encoding="utf-8")
readme="""# V3 trainable-weight SOH package

This package is the additive V3 study. It does not overwrite the comprehensive V2 baseline and ablation package.

- `tables/`: route, cell, learned-weight, paired-comparison, and DOD100-selection tables.
- `figures/`: 600-dpi PNG and vector SVG figures.
- `metrics/`: complete machine-readable selection and final outputs.
- `checkpoints/`: 30 trained checkpoints and manifest.
- `configs/`: approved protocol, pre-external declaration, and locked configuration.
- `scripts/`: exact V3 implementation and reproduction scripts.
- `documentation/`: results, methodology, experiment registry, and progress record.

Reproduce in order with the recorded Python environment: `test_v3.py`, `select_v3.py`, then `final_v3.py`. The final script intentionally refuses to run unless the external-access flag is false; use the saved checkpoints for reevaluation after the one-time benchmark run.
"""
(DIRS["documentation"]/"README.md").write_text(readme,encoding="utf-8")

# Copy immutable evidence and create audit/verification manifests.
for p in (ROOT/"metrics").glob("*.csv"):shutil.copy2(p,DIRS["metrics"]/p.name)
for p in (ROOT/"configs").glob("*"):shutil.copy2(p,DIRS["configs"]/p.name)
for p in (ROOT/"scripts").glob("*.py"):shutil.copy2(p,DIRS["scripts"]/p.name)
for p in (ROOT/"models").glob("*"):shutil.copy2(p,DIRS["checkpoints"]/p.name)
for p in DATA.glob("*.csv"):shutil.copy2(p,DIRS["data/authoritative"]/p.name)
for p in [ROOT.parents[1]/"outputs"/"SOH_Modeling_Progress_Record.md",ROOT.parents[1]/"outputs"/"Experiment_Registry.csv"]:shutil.copy2(p,DIRS["documentation"]/p.name)
audit={"source_files":[{"file":p.name,"sha256":sha256(p),"rows":len(pd.read_csv(p))} for p in DATA.glob("*.csv")],"train_cells":TRAIN,"test_cells":TEST,"features":{"slow_TD":SLOW_TD,"fast_TD":FAST_TD,"FD":FD},"token":"one cycle","selection":"DOD100 grouped cell CV only","external":"locked legacy DOD50","lock_hash":lock["configuration_sha256"]}
(DIRS["data_audit"]/"dataset_and_protocol_manifest.json").write_text(json.dumps(audit,indent=2))
checks={"metric_rows_180":len(m)==180,"final_checkpoints_30":len(list((ROOT/"models").glob("*.pt")))==30,"all_seeds":set(routes.seed)=={11,22,33,44,55},"all_routes":set(routes.route)=={"both","td","fd"},"all_scenarios":set(routes.scenario)==set(ORDER),"finite_metrics":np.isfinite(routes[["MAE","RMSE","R2","CellMacro_RMSE"]]).all().all(),"td_identity":np.allclose(ga[ga.route=='td'].effective_weight_td,1) and np.allclose(ga[ga.route=='td'][["effective_weight_fd","effective_weight_cross"]],0),"fd_identity":np.allclose(ga[ga.route=='fd'].effective_weight_fd,1) and np.allclose(ga[ga.route=='fd'][["effective_weight_td","effective_weight_cross"]],0),"both_simplex":np.allclose(ga[ga.route=='both'][["effective_weight_td","effective_weight_fd","effective_weight_cross"]].sum(axis=1),1),"external_after_lock":lock["external_benchmark_accessed"] is True,"source_hashes_present":all(x["sha256"] for x in audit["source_files"])}
checks={k:bool(v) for k,v in checks.items()}
(PKG/"verification_results.json").write_text(json.dumps(checks,indent=2));assert all(checks.values()),checks
(PKG/"Final_Verification_Report.md").write_text("# V3 final verification report\n\n"+"\n".join(f"- {'PASS' if v else 'FAIL'} — {k}" for k,v in checks.items())+"\n\nAll checks passed. V3 selection was DOD100-only; DOD50 was evaluated only after the lock and predeclaration.\n")
env={"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"pandas":pd.__version__,"torch":torch.__version__,"matplotlib":matplotlib.__version__};(PKG/"software_environment.json").write_text(json.dumps(env,indent=2))
files=[]
for p in sorted(PKG.rglob("*")):
 if p.is_file() and p.name!="package_manifest.json":files.append({"path":str(p.relative_to(PKG)).replace("\\","/"),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
(PKG/"package_manifest.json").write_text(json.dumps({"files":files,"count":len(files)},indent=2))
print("POSTPROCESS_COMPLETE",PKG,"CHECKS",len(checks))
