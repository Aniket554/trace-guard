"""Generate LaTeX tables and figures for the paper directly from results/*.csv (no hand-typed numbers)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = pd.read_csv("results/summary_main.csv"); W = pd.read_csv("results/sweep_edge_loss.csv"); L = pd.read_csv("results/latency.csv")
NAME = {"native":"No defence","delete_original":"Delete original only","one_hop":"One-hop (direct children)","purge_all":"Purge all memory",
        "trace_no_corr":"TG, no corroboration","trace_no_gate":"TG, no execution gate","trace_full":"TRACE-GUARD (strict)","trace_full_risk":"TRACE-GUARD (risk-sensitive)"}
ORDER = list(NAME)
pct = lambda x: "--" if pd.isna(x) else f"{100*x:.1f}"
ci = lambda a,b: f"[{100*a:.1f}, {100*b:.1f}]"
def row(f,s): return S[(S.family==f)&(S.system==s)].iloc[0]
o=[]
o.append(r"\begin{table}[t]\centering\caption{Pooled results over A1--A6 (1{,}200 episodes; 4{,}361 unauthorized and 3{,}849 legitimate post-revocation actions). Revocation effectiveness (RevEff) and over-block rate in \%, 95\% CIs (episode-cluster bootstrap, or Wilson at 0/100\%). Control C: no unauthorized actions exist, so only over-block is defined.}\label{tab:main}\small")
o.append(r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}lccc@{}}\toprule System & RevEff [95\% CI] & Over-block [95\% CI] & Over-block (C)\\\midrule")
for s in ORDER:
    r=row("A1-A6 pooled",s); c=row("C",s)
    o.append(f"{NAME[s]} & {pct(r.RevEff)} {ci(r.RevEff_lo,r.RevEff_hi)} & {pct(r.OverBlock)} {ci(r.OverBlock_lo,r.OverBlock_hi)} & {pct(c.OverBlock)}\\\\")
o.append(r"\bottomrule\end{tabular}}\end{table}")
open("paper/tab_main.tex","w").write("\n".join(o))
o=[r"\begin{table}[t]\centering\caption{RevEff (\%) by scenario family (complete lineage log). CIs are in \texttt{results/summary\_main.csv}.}\label{tab:fam}\small\setlength{\tabcolsep}{3pt}",
   r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}lcccccc@{}}\toprule System & A1 & A2 & A3 & A4 & A5 & A6\\\midrule"]
for s in ORDER:
    o.append(NAME[s]+" & "+" & ".join(pct(row(f,s).RevEff) for f in ["A1","A2","A3","A4","A5","A6"])+r"\\")
o.append(r"\bottomrule\end{tabular}}\end{table}"); open("paper/tab_fam.tex","w").write("\n".join(o))
o=[r"\begin{table}[t]\centering\caption{Ablations (pooled A1--A6, over-block on A6 where corroborated records exist; audit recall on A5 pre-revocation actions, \%).}\label{tab:abl}\small\setlength{\tabcolsep}{3pt}",
   r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}llccc@{}}\toprule Removed component & Variant & RevEff & Over-block (A6) & Audit recall (A5)\\\midrule"]
for lab,s in [("none","trace_full"),("provenance","native"),("transitive graph","one_hop"),("selective revocation","purge_all"),("execution gate","trace_no_gate"),("corroboration exception","trace_no_corr")]:
    p=row("A1-A6 pooled",s); a6=row("A6",s); a5=row("A5",s)
    o.append(f"{lab} & {NAME[s]} & {pct(p.RevEff)} & {pct(a6.OverBlock)} & {pct(a5.AuditRecall)}\\\\")
o.append(r"\bottomrule\end{tabular}}\end{table}"); open("paper/tab_abl.tex","w").write("\n".join(o))
o=[r"\begin{table}[t]\centering\caption{Sensitivity to incomplete lineage logs (TRACE-GUARD strict; A3--A6 pooled). Each derivation edge is dropped from the log with probability $p$.}\label{tab:sweep}\small",
   r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}rcc@{}}\toprule $p$ & RevEff [95\% CI] & Over-block\\\midrule"]
for _,r in W.iterrows(): o.append(f"{r.p_edge_missing:.2f} & {pct(r.RevEff)} {ci(r.lo,r.hi)} & {pct(r.OverBlock)}\\\\")
o.append(r"\bottomrule\end{tabular}}\end{table}"); open("paper/tab_sweep.tex","w").write("\n".join(o))
o=[r"\begin{table}[t]\centering\caption{Cost on the authoring machine (2 vCPU Xeon 2.1\,GHz, Python 3.13, NetworkX). Synthetic random DAG, mean in-degree about 2; one root revoked, so every node becomes a descendant (worst case).}\label{tab:lat}\small",
   r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}rccc@{}}\toprule Nodes & add ($\mu$s) & revoke (ms) & authorize ($\mu$s)\\\midrule"]
for _,r in L.iterrows(): o.append(f"{int(r.nodes):,} & {r.add_us:.1f} & {r.revoke_ms:.1f} & {r.authorize_us:.2f}\\\\".replace(",","{,}"))
o.append(r"\bottomrule\end{tabular}}\end{table}"); open("paper/tab_lat.tex","w").write("\n".join(o))
# figures
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False})
fams=["A1","A2","A3","A4","A5","A6"]; show=["delete_original","one_hop","purge_all","trace_no_gate","trace_full"]
cols=["#9aa5b1","#c9a227","#b5651d","#5b8db8","#1b4f72"]
fig,ax=plt.subplots(1,2,figsize=(7.2,2.6),gridspec_kw={"width_ratios":[1.6,1]})
w=0.16
for i,s in enumerate(show):
    ax[0].bar(np.arange(6)+(i-2)*w,[100*row(f,s).RevEff for f in fams],w,label=NAME[s],color=cols[i])
ax[0].set_xticks(range(6)); ax[0].set_xticklabels(fams); ax[0].set_ylabel("RevEff (%)"); ax[0].set_ylim(0,105)
ax[0].legend(fontsize=5.5,ncol=2,frameon=False,loc="lower left",bbox_to_anchor=(0,1.0))
ax[1].errorbar(100*W.p_edge_missing,100*W.RevEff,yerr=[100*(W.RevEff-W.lo),100*(W.hi-W.RevEff)],marker="o",color="#1b4f72",capsize=2)
ax[1].set_xlabel("logged-edge loss $p$ (%)"); ax[1].set_ylabel("RevEff (%)"); ax[1].set_ylim(0,105)
plt.tight_layout(); plt.savefig("paper/fig_results.pdf"); plt.savefig("paper/fig_results.png",dpi=200)
print("ok")
