import pandas as pd, numpy as np, sys
from scipy.stats import wilcoxon
d=pd.read_csv(sys.argv[1],dtype={'member':str})
print(d.groupby(['family','variant']).patient_id.nunique())
rng=np.random.default_rng(2026)
fams={'UNet':'U-Net','ResUNet':'ResU-Net','AttentionUNet':'Attention U-Net'}
out=[]
for variant in ['single','ensemble']:
    s=d[d.variant==variant]
    wt=s.groupby(['patient_id','family']).WT_dice.mean().unstack()
    pp=s.groupby(['patient_id','family'])[['ET_true_ml','ET_pred_ml']].mean().reset_index(); pp=pp[pp.ET_true_ml<1]; fp=(pp.set_index(['patient_id','family']).ET_pred_ml>=0.1).astype(float).unstack()
    print(variant,'ETfp rate',fp.mean().round(3).to_dict());print(variant,'mean WT', wt.mean().round(4).to_dict(), 'n', len(wt))
    rows=[]
    for k,name in fams.items():
        if k not in wt or 'PHCVT_proposed' not in wt: continue
        x=(wt['PHCVT_proposed']-wt[k]).dropna().values
        bs=np.array([x[rng.integers(0,len(x),len(x))].mean() for _ in range(10000)])
        p=wilcoxon(x).pvalue
        fx=(fp['PHCVT_proposed']-fp[k]).dropna().values
        fb=np.array([fx[rng.integers(0,len(fx),len(fx))].mean() for _ in range(10000)])
        rows.append(dict(variant=variant,comparator=name,n=len(x),dWT=x.mean(),ci95_low=np.percentile(bs,2.5),ci95_high=np.percentile(bs,97.5),ci90_low=np.percentile(bs,5),ci90_high=np.percentile(bs,95),wilcoxon_p=p,
            n_nonenh=len(fx),dETfp_rate=fx.mean(),etfp_ci95_low=np.percentile(fb,2.5),etfp_ci95_high=np.percentile(fb,97.5)))
    r=pd.DataFrame(rows)
    ps=r.wilcoxon_p.values; o=np.argsort(ps); m=len(ps); h=np.empty(m); run=0
    for i,j in enumerate(o): run=max(run,min(1,(m-i)*ps[j])); h[j]=run
    r['p_holm']=h; r['equivalent_pm0.01']=(r.ci90_low>-0.01)&(r.ci90_high<0.01)
    out.append(r)
R=pd.concat(out); pd.set_option('display.width',250); print(R.round(4).to_string(index=False))
R.to_csv('/mnt/project-files/notebooks/results/ucsf_lgg_paired_WT_differences.csv',index=False)
