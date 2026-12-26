from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]  # repository root
def P(name):
    """Return the path of a result file anywhere under results/."""
    hits = sorted((ROOT / 'results').rglob(name))
    if not hits: raise FileNotFoundError(name)
    return str(hits[0])

"""CPU reanalyses of the existing per-patient files (Supplementary Tables S10, S11, S14, S15)."""
import numpy as np, pandas as pd, sys
from scipy.stats import rankdata
O = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'results' / 'revision')
FAIL = 0.75; NB = 10_000

def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return (rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

MC = pd.concat([pd.read_csv(P(f'N4_mc_all_seeds_{c}.csv')) for c in ['internal', 'brats_africa', 'ucsf_lgg']])
MC['fail'] = MC.mean_dice < FAIL
seeds = sorted(MC.seed.unique())

# ---------- patient bootstrap of the five-seed mean AUROC difference ----------
def cohort_arrays(c, col='mi_roi'):
    g = MC[MC.cohort == c]
    pids = sorted(g.patient_id.unique())
    Y = g.pivot(index='patient_id', columns='seed', values='fail').loc[pids, seeds].values
    S = g.pivot(index='patient_id', columns='seed', values=col).loc[pids, seeds].values
    return Y, S
def mean_auc(Y, S): return np.nanmean([auroc(Y[:, k], S[:, k]) for k in range(Y.shape[1])])
def boot_mean_auc(Y, S, rng, n=NB):
    out = np.empty(n); N = len(Y)
    for b in range(n):
        i = rng.integers(0, N, N); out[b] = mean_auc(Y[i], S[i])
    return out
rows = []
rng = np.random.default_rng(2026)
cache = {}
for c in ['internal', 'brats_africa', 'ucsf_lgg']:
    for col in ['mi_roi', 'det_entropy_roi', 'mi_brain']:
        Y, S = cohort_arrays(c, col)
        cache[(c, col)] = (mean_auc(Y, S), boot_mean_auc(Y, S, rng))
for col in ['mi_roi', 'det_entropy_roi', 'mi_brain']:
    for c in ['internal', 'brats_africa', 'ucsf_lgg']:
        a, b = cache[(c, col)]
        rows.append(dict(score=col, cohort=c, contrast='five-seed mean AUROC', estimate=a,
                         ci95_low=np.nanpercentile(b, 2.5), ci95_high=np.nanpercentile(b, 97.5)))
    for ext in ['brats_africa', 'ucsf_lgg']:
        a0, b0 = cache[('internal', col)]; a1, b1 = cache[(ext, col)]; d = b0 - b1
        rows.append(dict(score=col, cohort=f'internal minus {ext}', contrast='difference of five-seed mean AUROC',
                         estimate=a0 - a1, ci95_low=np.nanpercentile(d, 2.5), ci95_high=np.nanpercentile(d, 97.5),
                         p_two_sided=min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
R13 = pd.DataFrame(rows); R13.to_csv(f'{O}/R13_five_seed_mean_auroc_bootstrap.csv', index=False)
print(R13.round(3).to_string())

# per-seed failure counts and AUROC (single source = N4)
per = []
for (c, s), g in MC.groupby(['cohort', 'seed']):
    per.append(dict(cohort=c, seed=s, n=len(g), failures=int(g.fail.sum()), auroc_mi=auroc(g.fail, g.mi_roi),
                    auroc_det=auroc(g.fail, g.det_entropy_roi), auroc_mi_brain=auroc(g.fail, g.mi_brain),
                    empty_neighbourhoods=int((g.roi_voxels_160 == 0).sum()), min_roi_voxels=int(g.roi_voxels_160.min())))
PER = pd.DataFrame(per); PER.to_csv(f'{O}/R_per_seed_failures_auroc_N4.csv', index=False)
print(PER.round(3).to_string())

# ---------- label-free recalibration from n unlabeled external cases ----------
rows = []
rng = np.random.default_rng(7)
for c in ['brats_africa', 'ucsf_lgg']:
    for s in seeds:
        g = MC[(MC.cohort == c) & (MC.seed == s)]; sc = g.mi_roi.values; y = g.fail.values; N = len(sc)
        for n in [10, 20, 30, 40, 50]:
            ar, sens = [], []
            for _ in range(2000):
                idx = rng.permutation(N); cal, ev = idx[:n], idx[n:]
                thr = np.quantile(sc[cal], 0.90); f = sc[ev] >= thr
                ar.append(f.mean()); sens.append(f[y[ev]].mean() if y[ev].any() else np.nan)
            rows.append(dict(cohort=c, seed=s, n_calibration=n, alert_mean=np.mean(ar), alert_p05=np.percentile(ar, 5),
                             alert_p95=np.percentile(ar, 95), sens_mean=np.nanmean(sens)))
RC = pd.DataFrame(rows); RC.to_csv(f'{O}/R25_label_free_recalibration_per_seed.csv', index=False)
RCs = RC.groupby(['cohort', 'n_calibration'])[['alert_mean', 'alert_p05', 'alert_p95', 'sens_mean']].mean().reset_index()
RCs.to_csv(f'{O}/R25_label_free_recalibration_summary.csv', index=False); print(RCs.round(3).to_string())

# transferred internal-test threshold (old analysis) for reference, from N4
tr = []
for s in seeds:
    thr = np.quantile(MC[(MC.cohort == 'internal') & (MC.seed == s)].mi_roi, 0.90)
    for c in ['internal', 'brats_africa', 'ucsf_lgg']:
        g = MC[(MC.cohort == c) & (MC.seed == s)]; f = g.mi_roi.values >= thr; y = g.fail.values
        tr.append(dict(seed=s, cohort=c, alert=f.mean(), caught=int((f & y).sum()), failures=int(y.sum()),
                       sens=(f & y).sum() / y.sum(), ppv=(f & y).sum() / max(f.sum(), 1)))
TR = pd.DataFrame(tr); TR.to_csv(f'{O}/R_transferred_internal_test_threshold_N4.csv', index=False)
print(TR.groupby('cohort')[['alert', 'sens', 'ppv']].agg(['mean', 'std']).round(3))

# ---------- matched-seed differences (internal full volume) + two-stage bootstrap ----------
IV = pd.read_csv(P(f'internal_full_volume_patient_rows.csv'), dtype={'member': str})
IV = IV[IV.variant == 'single'].copy(); IV['seed'] = IV.member.astype(int)
rows = []; rng = np.random.default_rng(11)
for comp in ['UNet', 'ResUNet', 'AttentionUNet']:
    W = {}
    for s in seeds:
        a = IV[(IV.family == 'PHCVT_proposed') & (IV.seed == s)].set_index('patient_id').mean_dice
        b = IV[(IV.family == comp) & (IV.seed == s)].set_index('patient_id').mean_dice
        d = (a - b).dropna(); W[s] = d
        rows.append(dict(comparator=comp, seed=s, diff=d.mean(), n=len(d)))
    M = pd.DataFrame(W).dropna().values   # patients x seeds
    # two-stage bootstrap: resample matched seed pairs, then patients
    bs = np.empty(NB)
    for b in range(NB):
        k = rng.integers(0, M.shape[1], M.shape[1]); i = rng.integers(0, M.shape[0], M.shape[0])
        bs[b] = M[np.ix_(i, k)].mean()
    rows.append(dict(comparator=comp, seed='two-stage', diff=M.mean(), n=M.shape[0],
                     ci95_low=np.percentile(bs, 2.5), ci95_high=np.percentile(bs, 97.5),
                     ci90_low=np.percentile(bs, 5), ci90_high=np.percentile(bs, 95)))
MS = pd.DataFrame(rows); MS.to_csv(f'{O}/R16_matched_seed_differences_internal_fullvolume.csv', index=False)
print(MS.round(4).to_string())

# ---------- margin sensitivity ----------
T2 = pd.read_csv(P(f'N6_table2_bootstrap_10000.csv'))
T2 = T2[T2.protocol.isin(['selected-slice', 'full-volume', 'full-volume ensemble'])]
T2 = T2[T2.comparator.isin(['UNet', 'ResUNet', 'AttentionUNet', 'TransUNet', 'SwinUnet', 'PHCVT_lite'])]
BA = pd.read_csv(P(f'PHCVT_BraTSAfrica_5seed_paired.csv'))
U = pd.read_csv(P(f'ucsf_lgg_paired_WT_differences.csv'))
recs = []
for _, r in T2.iterrows():
    recs.append(dict(cohort='BraTS 2021 internal', protocol=r.protocol, comparator=r.comparator, metric='mean Dice',
                     diff=r['diff'], ci90_low=r.ci90_low, ci90_high=r.ci90_high))
for _, r in BA.iterrows():
    recs.append(dict(cohort='BraTS-Africa', protocol='full-volume, 5-seed mean', comparator=r.comparator, metric=f'{r.region} Dice',
                     diff=r['diff'], ci90_low=r.ci90_low, ci90_high=r.ci90_high))
for _, r in U.iterrows():
    recs.append(dict(cohort='UCSF-PDGM', protocol=f'full-volume, {r.variant}', comparator=r.comparator, metric='WT Dice',
                     diff=r.dWT, ci90_low=r.ci90_low, ci90_high=r.ci90_high))
MG = pd.DataFrame(recs)
MG['smallest_equivalence_margin'] = np.maximum(MG.ci90_low.abs(), MG.ci90_high.abs())
for m in [0.005, 0.0075, 0.01, 0.015, 0.02]:
    MG[f'eq_{m}'] = (MG.ci90_low > -m) & (MG.ci90_high < m)
MG.to_csv(f'{O}/R22_margin_sensitivity.csv', index=False)
print(MG.round(4).to_string())
