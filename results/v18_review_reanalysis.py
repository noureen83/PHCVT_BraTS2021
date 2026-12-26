import pandas as pd, numpy as np, sys
from scipy.stats import wilcoxon, mannwhitneyu
import os; U=os.environ.get('DATA_DIR','./')
f=pd.read_csv(U+'internal_full_volume_patient_rows.csv',dtype={'member':str})
k=pd.read_csv(U+'brats_africa_phcvt_s42_roi_uncertainty.csv')
rng=np.random.default_rng(2026); B=10000
def auroc(y,s):
    y=np.asarray(y,bool); s=np.asarray(s,float); pos=s[y]; neg=s[~y]
    if len(pos)==0 or len(neg)==0: return np.nan
    r=pd.Series(np.r_[pos,neg]).rank().values; return (r[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
out=[]
print('=== M22: recompute full-volume Dice equivalence (seed-averaged per patient)')
s=f[f.variant=='single']; wt=s.groupby(['patient_id','family']).mean_dice.mean().unstack()
for k2 in ['UNet','ResUNet','AttentionUNet']:
    x=(wt.PHCVT_proposed-wt[k2]).values; idx=rng.integers(0,len(x),(B,len(x))); bs=x[idx].mean(1)
    r=dict(analysis='M22 full-volume Dice recomputed',comparator=k2,n=len(x),estimate=x.mean(),ci95_low=np.percentile(bs,2.5),ci95_high=np.percentile(bs,97.5),ci90_low=np.percentile(bs,5),ci90_high=np.percentile(bs,95),p=wilcoxon(x).pvalue)
    out.append(r); print({a:(round(b,4) if isinstance(b,float) else b) for a,b in r.items()})
e=f[f.variant=='ensemble'].set_index(['patient_id','family']).mean_dice.unstack()
for k2 in ['UNet','ResUNet','AttentionUNet']:
    x=(e.PHCVT_proposed-e[k2]).values; bs=x[rng.integers(0,len(x),(B,len(x)))].mean(1)
    r=dict(analysis='M22 ensemble Dice recomputed',comparator=k2,n=len(x),estimate=x.mean(),ci95_low=np.percentile(bs,2.5),ci95_high=np.percentile(bs,97.5),ci90_low=np.percentile(bs,5),ci90_high=np.percentile(bs,95),p=wilcoxon(x).pvalue)
    out.append(r); print({a:(round(b,4) if isinstance(b,float) else b) for a,b in r.items()})

print('=== C7: common failure set')
d42=f[(f.family=='PHCVT_proposed')&(f.member=='42')].set_index('patient_id')
mc=f[f.variant=='mc_dropout'].set_index('patient_id')
ens={fam:f[(f.variant=='ensemble')&(f.family==fam)].set_index('patient_id') for fam in ['PHCVT_proposed','UNet','ResUNet','AttentionUNet']}
ids=d42.index
targets={'PH-CVT seed-42 deterministic Dice<0.75':d42.mean_dice<0.75,
         'hard case: mean of 4 ensembles Dice<0.75':pd.concat([ens[x].mean_dice for x in ens],axis=1).mean(1)<0.75}
scores={'MC dropout MI (PH-CVT s42)':mc.unc_mi,'MC dropout entropy':mc.unc_entropy,'deterministic entropy (PH-CVT s42)':d42.unc_entropy,
        **{f'ensemble MI {x}':ens[x].unc_mi for x in ens}}
for tn,t in targets.items():
    t=t.reindex(ids); print(tn,'failures',int(t.sum()))
    base=scores['MC dropout MI (PH-CVT s42)'].reindex(ids).values
    idx=rng.integers(0,len(ids),(2000,len(ids)))
    for sn,sc in scores.items():
        v=sc.reindex(ids).values; a=auroc(t.values,v)
        bsa=np.array([auroc(t.values[i],v[i]) for i in idx]); bsd=np.array([auroc(t.values[i],base[i])-auroc(t.values[i],v[i]) for i in idx])
        r=dict(analysis='C7 common failure set',target=tn,n_fail=int(t.sum()),score=sn,auroc=a,ci95_low=np.nanpercentile(bsa,2.5),ci95_high=np.nanpercentile(bsa,97.5),
               diff_MC_minus_this=auroc(t.values,base)-a,diff_ci95_low=np.nanpercentile(bsd,2.5),diff_ci95_high=np.nanpercentile(bsd,97.5),p_boot=2*min((bsd<=0).mean(),(bsd>=0).mean()) if sn!='MC dropout MI (PH-CVT s42)' else np.nan)
        out.append(r); print('  ',sn,round(a,3),(round(r['ci95_low'],3),round(r['ci95_high'],3)),'MC-minus',round(r['diff_MC_minus_this'],3),(round(r['diff_ci95_low'],3),round(r['diff_ci95_high'],3)))

print('=== Priority 8: MI score distribution internal vs BraTS-Africa (PH-CVT s42, MC T=12, tumour-neighbourhood rule)')
mi_int=mc.unc_mi.values; mi_ext=k.unc_mi.values
q=lambda v:(np.median(v),np.percentile(v,25),np.percentile(v,75))
print('internal median/IQR',np.round(q(mi_int),5),'external',np.round(q(mi_ext),5),'MWU p',mannwhitneyu(mi_int,mi_ext).pvalue)
for pct in [90,80]:
    th=np.percentile(mi_int,pct); print(f'internal top-{100-pct}% threshold {th:.5f}: internal alert {np.mean(mi_int>th):.3f}, external alert {np.mean(mi_ext>th):.3f}')
    fe=k.mean_dice<0.75; al=mi_ext>th
    print('   external sensitivity',round(al[fe].mean(),3),'specificity',round((~al[~fe]).mean(),3),'n fail',int(fe.sum()))
    fi=(mc.mean_dice<0.75).values; ai=mi_int>th; print('   internal (MC-mean failures) sens',round(ai[fi].mean(),3),'spec',round((~ai[~fi]).mean(),3),'n fail',int(fi.sum()))
for name,v in [('internal',mc),('external',k)]:
    print(name,'Spearman MI vs ROI voxels',round(v.unc_mi.corr(v.roi_voxels_160,method='spearman'),3),'median ROI',int(v.roi_voxels_160.median()))
pd.DataFrame(out).to_csv('v18_review_reanalysis.csv',index=False)
