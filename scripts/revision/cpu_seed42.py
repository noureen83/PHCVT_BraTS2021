from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]  # repository root
def P(name):
    """Return the path of a result file anywhere under results/."""
    hits = sorted((ROOT / 'results').rglob(name))
    if not hits: raise FileNotFoundError(name)
    return str(hits[0])

"""Seed-42 illustrated example recomputed from the five-seed MC-dropout run (single prediction set)."""
import numpy as np, pandas as pd, sys
from scipy.stats import rankdata, spearmanr, mannwhitneyu
O = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'results' / 'revision'); NB = 2000
def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return (rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def auprc(y, s):
    y = np.asarray(y, bool); o = np.argsort(-np.asarray(s), kind='stable'); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1); return (prec * y).sum() / max(y.sum(), 1)
def aurc(d, s):
    r = (1 - d)[np.argsort(s, kind='stable')]; return float(np.mean(np.cumsum(r) / np.arange(1, len(r) + 1)))
def boot(f, *arrs, n=NB, seed=1):
    rng = np.random.default_rng(seed); out = []; N = len(arrs[0])
    while len(out) < n:
        i = rng.integers(0, N, N); v = f(*[a[i] for a in arrs])
        if np.isfinite(v): out.append(v)
    return np.percentile(out, [2.5, 97.5])
MC = {c: pd.read_csv(P(f'N4_mc_all_seeds_{c}.csv')) for c in ['internal', 'brats_africa', 'ucsf_lgg']}
S42 = {c: g[g.seed == 42].reset_index(drop=True) for c, g in MC.items()}
rows = []
for c, g in S42.items():
    d = g.mean_dice.values
    for thr in [0.70, 0.75, 0.80]:
        y = d < thr
        for lab, col in [('MC dropout MI', 'mi_roi'), ('MC dropout predictive entropy', 'entropy_roi'),
                         ('Deterministic predictive entropy', 'det_entropy_roi'), ('MC dropout MI, whole brain mask', 'mi_brain')]:
            s = g[col].values; lo, hi = boot(auroc, y, s)
            r = dict(cohort=c, fail_thr=thr, score=lab, failures=int(y.sum()), n=len(y), AUROC=auroc(y, s), lo=lo, hi=hi,
                     rho=spearmanr(s, 1 - d).statistic)
            if thr == 0.75:
                r['AUPRC'] = auprc(y, s); r['AUPRC_lo'], r['AUPRC_hi'] = boot(auprc, y, s)
                r['rho_lo'], r['rho_hi'] = boot(lambda a, b: spearmanr(a, 1 - b).statistic, s, d)
                r['AURC'] = aurc(d, s); r['AURC_lo'], r['AURC_hi'] = boot(aurc, d, s); r['oracle_AURC'] = aurc(d, -d)
            rows.append(r)
T = pd.DataFrame(rows); T.to_csv(f'{O}/R_seed42_detection_N4.csv', index=False); print(T.round(3).to_string())
# paired MI vs deterministic entropy (internal, seed 42), and internal-external AUROC drop
g = S42['internal']; y = g.mean_dice.values < 0.75
print('paired MI - det', auroc(y, g.mi_roi) - auroc(y, g.det_entropy_roi), boot(lambda a, b, c: auroc(a, b) - auroc(a, c), y, g.mi_roi.values, g.det_entropy_roi.values))
for c in ['brats_africa', 'ucsf_lgg']:
    e = S42[c]; ye = e.mean_dice.values < 0.75
    rng1, rng2 = np.random.default_rng(1), np.random.default_rng(2)
    def bs(yy, ss, rng):
        out = []
        while len(out) < 5000:
            i = rng.integers(0, len(yy), len(yy)); v = auroc(yy[i], ss[i])
            if np.isfinite(v): out.append(v)
        return np.array(out)
    dd = bs(y, g.mi_roi.values, rng1) - bs(ye, e.mi_roi.values, rng2)
    print(c, 'drop', auroc(y, g.mi_roi) - auroc(ye, e.mi_roi), np.percentile(dd, [2.5, 97.5]), 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
    print(c, 'median MI', np.median(g.mi_roi), np.percentile(g.mi_roi, [25, 75]), np.median(e.mi_roi), np.percentile(e.mi_roi, [25, 75]),
          'MW P', mannwhitneyu(g.mi_roi, e.mi_roi).pvalue)
    print(c, 'rho MI vs roi size', spearmanr(g.mi_roi, g.roi_voxels_160).statistic, spearmanr(e.mi_roi, e.roi_voxels_160).statistic,
          'median roi', np.median(g.roi_voxels_160), np.median(e.roi_voxels_160))
# alert-rate table for seed 42 (fixed budget and transferred internal-test threshold)
rows = []
rng = np.random.default_rng(5)
def stats(flag, y, d):
    tp = (flag & y).sum(); return flag.mean(), tp, tp / y.sum(), tp / max(flag.sum(), 1), d[~flag].mean(), ((~flag) & (~y)).sum() / (~y).sum()
for r in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
    thr_i = np.quantile(g.mi_roi, 1 - r)
    for c in ['internal', 'brats_africa', 'ucsf_lgg']:
        e = S42[c]; yy = e.mean_dice.values < 0.75; ss = e.mi_roi.values; dd = e.mean_dice.values
        for setting, thr in [('cohort-own quantile', np.quantile(ss, 1 - r)), ('internal-test threshold transferred', thr_i)]:
            if c == 'internal' and setting != 'cohort-own quantile': continue
            f = ss >= thr; ar, tp, se, pp, dr, sp = stats(f, yy, dd)
            bs_se, bs_pp = [], []
            for _ in range(NB):
                i = rng.integers(0, len(yy), len(yy)); th = np.quantile(ss[i], 1 - r) if setting == 'cohort-own quantile' else thr
                fi = ss[i] >= th; yi = yy[i]
                if yi.sum(): bs_se.append((fi & yi).sum() / yi.sum())
                if fi.sum(): bs_pp.append((fi & yi).sum() / fi.sum())
            rows.append(dict(rate=r, cohort=c, setting=setting, alert=ar, caught=int(tp), failures=int(yy.sum()), sens=se,
                             sens_lo=np.percentile(bs_se, 2.5), sens_hi=np.percentile(bs_se, 97.5), ppv=pp,
                             ppv_lo=np.percentile(bs_pp, 2.5), ppv_hi=np.percentile(bs_pp, 97.5), dice_retained=dr, dice_all=dd.mean(), spec=sp))
A = pd.DataFrame(rows); A.to_csv(f'{O}/R_seed42_alert_table_N4.csv', index=False); print(A.round(3).to_string())
# common failure set: MC MI (seed 42, N4) vs CNN/PH-CVT ensemble MI, internal
IV = pd.read_csv(P(f'internal_full_volume_patient_rows.csv'), dtype={'member': str})
E = IV[IV.variant == 'ensemble'].pivot(index='patient_id', columns='family', values='unc_mi')
g2 = g.set_index('patient_id').loc[E.index]; y2 = (g2.mean_dice < 0.75).values
print('common failure set n fail', y2.sum())
for fam in E.columns:
    a = auroc(y2, g2.mi_roi.values); b = auroc(y2, E[fam].values)
    print(fam, round(a, 3), round(b, 3), round(a - b, 3), boot(lambda yy, s1, s2: auroc(yy, s1) - auroc(yy, s2), y2, g2.mi_roi.values, E[fam].values))
# CNN ensembles own failure set (reproduce Table S3)
for fam in E.columns:
    h = IV[(IV.variant == 'ensemble') & (IV.family == fam)]; yy = h.mean_dice.values < 0.75
    print('own', fam, yy.sum(), round(auroc(yy, h.unc_mi.values), 3))
