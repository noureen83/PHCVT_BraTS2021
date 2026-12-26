import pandas as pd, numpy as np, matplotlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]  # repository root
def P(name):
    """Return the path of a result file anywhere under results/."""
    hits = sorted((ROOT / 'results').rglob(name))
    if not hits: raise FileNotFoundError(name)
    return str(hits[0])

matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import rankdata
import sys
B='#257de0'; OR='#f47230'; T1='#191919'; T2='#666666'
def auc(y,s):
    y=np.asarray(y,bool); r=rankdata(s); n1=y.sum(); n0=len(y)-n1
    return (r[y].sum()-n1*(n1+1)/2)/(n1*n0)
coh=['internal','brats_africa','ucsf_lgg']; lab={'internal':'Internal\n(n = 188)','brats_africa':'BraTS-Africa\n(n = 94)','ucsf_lgg':'UCSF-PDGM\n(n = 98)'}
N={c:pd.read_csv(P(f'N4_mc_all_seeds_{c}.csv')) for c in coh}
plt.rcParams.update({'font.size':8,'axes.edgecolor':T2,'axes.labelcolor':T1,'xtick.color':T2,'ytick.color':T2,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(7.2,6.0))
# a
a=ax[0,0]
for j,(col,name,c) in enumerate([('mi_roi','MC-dropout mutual information',B),('det_entropy_roi','Deterministic entropy',OR)]):
    for i,co in enumerate(coh):
        d=N[co]; v=[auc(g.mean_dice<0.75,g[col]) for _,g in d.groupby('seed')]
        x=i+(j-0.5)*0.36
        a.bar(x,np.mean(v),0.32,color=c,alpha=0.35,edgecolor='none',label=name if i==0 else None)
        a.scatter(np.full(5,x)+np.linspace(-0.08,0.08,5),v,s=14,color=c,zorder=3,edgecolor='white',linewidth=0.6)
a.axhline(0.5,ls='--',color=T2,lw=0.8); a.set_xticks(range(3)); a.set_xticklabels([lab[c] for c in coh]); a.set_ylim(0.4,1.0); a.set_ylabel('AUROC'); a.legend(frameon=False,loc='upper right',fontsize=7)
# b
b=ax[0,1]; D=pd.read_csv(P('R_seed42_detection_N4.csv')); D=D[D.score=='MC dropout MI']
for k,(co,c) in enumerate(zip(coh,[B,OR,'#00b894'])):
    g=D[D.cohort==co].sort_values('fail_thr'); x=np.arange(3)+(k-1)*0.22
    b.errorbar(x,g.AUROC,yerr=[g.AUROC-g.lo,g.hi-g.AUROC],fmt='o',color=c,ms=5,lw=1.5,capsize=0,label=lab[co].replace('\n',' '))
    for xi,yi,f in zip(x,g.hi,g.failures): b.text(xi,yi+0.012,str(int(f)),ha='center',fontsize=6.5,color=T2)
b.axhline(0.5,ls='--',color=T2,lw=0.8); b.set_xticks(range(3)); b.set_xticklabels(['< 0.70','< 0.75','< 0.80']); b.set_xlabel('Failure threshold (patient mean Dice)'); b.set_ylabel('AUROC, seed 42 (95% CI)'); b.set_ylim(0.4,1.05); b.legend(frameon=False,fontsize=6.5,loc='lower left')
# c
c_=ax[1,0]
for j,(col,name,c) in enumerate([('mi_roi','Tumor neighborhood',B),('mi_brain','Whole brain mask',OR)]):
    for i,co in enumerate(coh):
        d=N[co]; v=np.mean([auc(g.mean_dice<0.75,g[col]) for _,g in d.groupby('seed')])
        x=i+(j-0.5)*0.36; c_.bar(x,v,0.32,color=c,edgecolor='none',label=name if i==0 else None); c_.text(x,v+0.01,f'{v:.3f}',ha='center',fontsize=6.5,color=T1)
c_.axhline(0.5,ls='--',color=T2,lw=0.8); c_.set_xticks(range(3)); c_.set_xticklabels([lab[c] for c in coh]); c_.set_ylim(0.4,1.0); c_.set_ylabel('Five-seed mean MI AUROC'); c_.legend(frameon=False,fontsize=7,loc='upper right')
# d
d_=ax[1,1]; T=pd.read_csv(P('R_seed42_alert_table_N4.csv')); T=T[T.cohort=='brats_africa']
for st,name,c in [('cohort-own quantile',"BraTS-Africa's own quantile",B),('internal-test threshold transferred','Internal cutoff applied unchanged',OR)]:
    g=T[T.setting==st]; d_.plot(g.rate*100,g.alert*100,'-o',color=c,lw=2,ms=5,label=name)
d_.plot([0,32],[0,32],'--',color=T2,lw=0.8); d_.set_xlabel('Nominal alert rate (%)'); d_.set_ylabel('Observed BraTS-Africa alert rate (%)'); d_.set_xlim(0,32); d_.set_ylim(0,70); d_.legend(frameon=False,fontsize=7,loc='upper left')
g=T[(T.setting.str.startswith('internal'))&(T.rate==0.1)]; d_.annotate('42.6%',(10,42.6),xytext=(10,45.2),ha='center',va='bottom',fontsize=7,color=T1)
for a_,l in zip(ax.flat,'abcd'): a_.text(-0.14,1.04,l,transform=a_.transAxes,fontweight='bold',fontsize=10)
fig.tight_layout(); fig.savefig(sys.argv[1] if len(sys.argv) > 1 else 'fig4.png',dpi=300); print('ok')
