import pandas as pd, numpy as np, sys
from scipy.stats import rankdata
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]  # repository root
def P(name):
    """Return the path of a result file anywhere under results/."""
    hits = sorted((ROOT / 'results').rglob(name))
    if not hits: raise FileNotFoundError(name)
    return str(hits[0])

def roc_auc_score(y,s):
    y=np.asarray(y).astype(bool); r=rankdata(s); n1=y.sum(); n0=len(y)-n1
    return (r[y].sum()-n1*(n1+1)/2)/(n1*n0)
import sys
O = (sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'results' / 'revision')) + '/'
rng=np.random.default_rng(7)
ref={}
d=pd.read_csv(P('internal_full_volume_patient_rows.csv')); ref['internal']=d.drop_duplicates('patient_id').set_index('patient_id')[['WT_true_ml','TC_true_ml','ET_true_ml']]
d=pd.read_csv(P('brats_africa_phcvt_s42_roi_uncertainty.csv')); ref['brats_africa']=d.drop_duplicates('patient_id').set_index('patient_id')[['WT_true_ml','TC_true_ml','ET_true_ml']]
d=pd.read_csv(P('ucsf_pdgm_lgg_patient_rows.csv')); ref['ucsf_lgg']=d.drop_duplicates('patient_id').set_index('patient_id')[['WT_true_ml','TC_true_ml','ET_true_ml']]
def auc(y,s):
    return roc_auc_score(y,s) if 0<y.sum()<len(y) else np.nan
rows=[];dec=[];miss=[]
for c in ['internal','brats_africa','ucsf_lgg']:
    n4=pd.read_csv(P(f'N4_mc_all_seeds_{c}.csv')).join(ref[c],on='patient_id')
    assert n4.TC_true_ml.notna().all(), c
    n4['fail']=n4.mean_dice<0.75
    n4['poor_wt']=n4.WT_dice<0.75
    n4['fp_tc']=(n4.TC_true_ml==0)&(n4.TC_dice==0)
    n4['fp_et']=(n4.ET_true_ml==0)&(n4.ET_dice==0)
    n4['fp_core']=n4.fp_tc|n4.fp_et
    n4['fail_poorwt']=n4.fail&n4.poor_wt
    n4['fail_fp_only']=n4.fail&~n4.poor_wt&n4.fp_core
    n4['fail_other']=n4.fail&~n4.poor_wt&~n4.fp_core
    ints=pd.read_csv(P('N4_mc_all_seeds_internal.csv'))
    for s,g in n4.groupby('seed'):
        thr=np.quantile(ints[ints.seed==s].mi_roi,0.90)
        dec.append(dict(cohort=c,seed=s,n=len(g),failures=int(g.fail.sum()),fail_poor_WT=int(g.fail_poorwt.sum()),fail_FP_core_only=int(g.fail_fp_only.sum()),fail_other=int(g.fail_other.sum()),poor_WT_all=int(g.poor_wt.sum()),FP_TC_or_ET_all=int(g.fp_core.sum()),FP_ET_all=int(g.fp_et.sum()),ref_ET_empty=int((g.ET_true_ml==0).sum()),ref_TC_empty=int((g.TC_true_ml==0).sum())))
        if c!='internal':
            f=g[g.fail&(g.mi_roi<thr)]
            for _,r in f.iterrows():
                worst=min([('WT',r.WT_dice),('TC',r.TC_dice),('ET',r.ET_dice)],key=lambda x:x[1])[0]
                kind='false TC/ET call' if r.fp_core else ('poor WT' if r.poor_wt else f'under-segmented {worst}')
                miss.append(dict(cohort=c,seed=s,patient_id=r.patient_id,mean_dice=r.mean_dice,WT=r.WT_dice,TC=r.TC_dice,ET=r.ET_dice,ref_TC_ml=r.TC_true_ml,ref_ET_ml=r.ET_true_ml,ref_WT_ml=r.WT_true_ml,mi=r.mi_roi,thr=thr,mi_pct_internal=(ints[ints.seed==s].mi_roi<r.mi_roi).mean(),principal_error=kind))
    # endpoint AUROCs: seed 42 with CI and five-seed mean with patient bootstrap across seeds
    piv={e:n4.pivot(index='patient_id',columns='seed',values=e) for e in ['mi_roi','fail','poor_wt','fp_core','fp_et']}
    pids=piv['mi_roi'].index.values; seeds=piv['mi_roi'].columns
    for e in ['fail','poor_wt','fp_core','fp_et']:
        Y=piv[e].values.astype(int); S=piv['mi_roi'].values
        ev=Y.sum(0)
        per=[auc(Y[:,j],S[:,j]) for j in range(len(seeds))]
        m=np.nanmean(per) if np.isfinite(per).any() else np.nan
        bs=[];b42=[]
        j42=list(seeds).index(42)
        for b in range(4000):
            ix=rng.integers(0,len(pids),len(pids))
            v=[auc(Y[ix,j],S[ix,j]) for j in range(len(seeds))]
            bs.append(np.nanmean(v) if np.isfinite(v).any() else np.nan); b42.append(v[j42])
        bs=np.array(bs);b42=np.array(b42)
        rows.append(dict(cohort=c,endpoint=e,events_per_seed='/'.join(map(str,ev)),auroc_seed42=per[j42],s42_lo=np.nanpercentile(b42,2.5) if np.isfinite(b42).any() else np.nan,s42_hi=np.nanpercentile(b42,97.5) if np.isfinite(b42).any() else np.nan,auroc_5seed=m,lo=np.nanpercentile(bs,2.5) if np.isfinite(bs).any() else np.nan,hi=np.nanpercentile(bs,97.5) if np.isfinite(bs).any() else np.nan))
pd.DataFrame(dec).to_csv(O+'R11_failure_decomposition_N4.csv',index=False)
pd.DataFrame(rows).to_csv(O+'R11_endpoint_auroc_N4.csv',index=False)
pd.DataFrame(miss).to_csv(O+'R14_missed_failures_internal_test_cutoff_N4.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
print(pd.DataFrame(dec)); print(pd.DataFrame(rows).round(3))
m=pd.DataFrame(miss); print(m.groupby(['cohort','seed']).size()); print(m.groupby(['cohort','principal_error']).size())
print(m[(m.cohort=='brats_africa')&(m.seed==42)].round(3))
print(m.groupby('cohort')[['WT','TC','ET','ref_WT_ml','mi_pct_internal']].median().round(3))
