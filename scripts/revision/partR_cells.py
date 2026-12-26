# Part R cells (additional analyses). Each string is one notebook cell.
R_MD = r'''# Part R — Additional analyses (`SESSION = "REVISION"`)

Inference and statistics only. **No model is trained and no existing checkpoint, threshold or result file is changed.** Every step is resumable and writes to `extended_studies/revision_R/` on Drive. An error log is written to `extended_studies/revision_R/logs/` and the runtime is released automatically on error and after the last cell.

| Step | Paper item | What it adds | Device | A100 | T4 |
|---|---|---|---|---|---|
| R1 | Table S14 | Raw NIfTI for the 188 **validation** patients (streams the BraTS 2021 archive once) | CPU | 15–25 min | 15–25 min |
| R2 | Tables S14, S16–S18 | MC dropout (K = 12, same dropout seeds as Part N) for all five PH-CVT seeds on validation, internal test, BraTS-Africa and UCSF-PDGM; per patient: region Dice, recall, precision, volumes, false-positive connected components, nested-region violations, uncertainty scores | GPU | 2.5–3.5 h | 7–9 h |
| R3 | Tables S13–S18 | Statistics: validation-derived alert cutoff transferred unchanged (two-level bootstrap), failure decomposition, missed-failure audit, nested-region audit, per-seed external ablation differences | CPU | 5–10 min | 5–10 min |
| R4 | Table S12 | Full-volume evaluation of TransUNet (3 seeds), Swin-Unet (3 seeds) and PH-CVT-Lite (5 seeds) on the 188 internal test patients, paired with PH-CVT on matched seeds | GPU | 25–40 min | 1–1.5 h |
| R5 | Table S19 | Grad-CAM++ on small tumors, non-enhancing slices (BraTS 2021) and non-enhancing UCSF-PDGM gliomas, same layers and metrics as Supplementary Table S6 | GPU | 10–15 min | 25–40 min |
| R6 | – | All outputs zipped to `extended_studies/revision_R_outputs.zip` | CPU | < 1 min | < 1 min |

**Total:** about 3.5–4.5 h on an A100. **How to run:** keep `SESSION = "REVISION"` in Cell 0 and choose **Runtime ▸ Run all**. After a disconnect, Run all again: finished patients are skipped.
'''

R1 = r'''# ---------- R1. Setup, helpers and raw validation volumes ----------
if SESSION == 'REVISION':
    import glob, os, shutil, subprocess, sys, time, json, datetime, nibabel as nib, torch, torch.nn.functional as F
    from scipy import ndimage
    from scipy.stats import rankdata
    OUTR = STUDY_DIR / 'revision_R'; OUTR.mkdir(parents=True, exist_ok=True)
    R_LOG = OUTR / 'logs'; R_LOG.mkdir(exist_ok=True)
    RAW_VAL_DRIVE = DRIVE_ROOT / 'raw_val'; RAW_VAL_DRIVE.mkdir(parents=True, exist_ok=True)
    EXCLUDED = {'BraTS-SSA-00230-000'}        # zero-byte T2w, as in the paper (94 of 95 gliomas)
    MIN_FP_ML = 0.1                           # component-volume threshold used in Supplementary Table S2
    STRUCT26 = np.ones((3, 3, 3), bool)       # 26-connectivity for connected components

    def extract_raw_ids(ids, dest):
        """Same archive-streaming logic as the test-volume cell, for any list of BraTS 2021 patients."""
        need = sorted(pid for pid in ids if not raw_patient_complete(pid, dest))
        if not need:
            print(f'Raw volumes already complete in {dest.name}: {len(ids)}/{len(ids)}'); return
        print(f'{len(need)} patients still need raw volumes; downloading the archive...')
        configure_kaggle_auth()
        ds_path = Path(kagglehub.dataset_download(CONFIG['dataset_handle']))
        staging = LOCAL_ROOT / 'raw_val_staging'; staging.mkdir(parents=True, exist_ok=True); need_set = set(need)
        tar_path = find_training_archive(ds_path) or find_training_archive(ds_path.parent)
        if tar_path is not None:
            with tarfile.open(tar_path, 'r:*') as tf:
                for member in tf:
                    m = PATIENT_RE.search(member.name)
                    if not member.isfile() or m is None or m.group(1) not in need_set: continue
                    fname = Path(member.name).name
                    if not (fname.startswith(m.group(1)) and fname.endswith('.nii.gz')): continue
                    target = staging / m.group(1) / fname; target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_suffix('.part')
                    with tf.extractfile(member) as src, open(tmp, 'wb') as dst: shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
                    os.replace(tmp, target)
        else:
            root = find_preextracted_root(ds_path) or find_preextracted_root(ds_path.parent)
            dirs = patient_dirs_from_root(root)
            for pid in need:
                if pid in dirs:
                    (staging / pid).mkdir(parents=True, exist_ok=True)
                    for s in RAW_FILES:
                        src = dirs[pid] / f'{pid}_{s}.nii.gz'
                        if src.exists(): shutil.copy2(src, staging / pid / src.name)
        for pid in tqdm(need, desc='Copying validation volumes to Drive'):
            if not raw_patient_complete(pid, staging): print('  incomplete in archive, skipped:', pid); continue
            (dest / pid).mkdir(parents=True, exist_ok=True)
            for s in RAW_FILES:
                src = staging / pid / f'{pid}_{s}.nii.gz'; tmp = dest / pid / (src.name + '.part')
                shutil.copy2(src, tmp); os.replace(tmp, dest / pid / src.name)
        shutil.rmtree(staging, ignore_errors=True)
        print(f'Raw validation volumes: {sum(raw_patient_complete(p, dest) for p in ids)}/{len(ids)}')

    extract_raw_ids(val_ids, RAW_VAL_DRIVE)
    assert all(raw_patient_complete(p, RAW_VAL_DRIVE) for p in val_ids), 'validation volumes incomplete; re-run'
    RAW_LOCAL.mkdir(parents=True, exist_ok=True)               # load_patient() reads RAW_LOCAL/<pid>
    for pid in tqdm([p for p in val_ids if not raw_patient_complete(p, RAW_LOCAL)], desc='Copy validation volumes locally'):
        shutil.copytree(RAW_VAL_DRIVE / pid, RAW_LOCAL / pid, dirs_exist_ok=True)

    # --- cohort loaders (BraTS-Africa and UCSF loaders copied unchanged from Part N, N4) ---
    def find_ssa_roots(base):
        counts = {}
        for p in glob.glob(f'{base}/**/BraTS-SSA-*-000/*seg.nii*', recursive=True):
            root = str(Path(p).parent.parent); counts[root] = counts.get(root, 0) + 1
        return counts

    def ssa_cases():
        global SSA_ROOT
        roots = find_ssa_roots('/content/drive/MyDrive/AI_Brain_Tumor') or find_ssa_roots('/content/kaggle_cache')
        if not roots:
            try:
                from google.colab import userdata
                os.environ['KAGGLE_API_TOKEN'] = userdata.get('kaggle_API')
            except Exception as e:
                print('Colab secret kaggle_API not available:', type(e).__name__)
            os.environ.setdefault('KAGGLEHUB_CACHE', '/content/kaggle_cache')
            import kagglehub
            roots = find_ssa_roots(kagglehub.dataset_download('shahriyarhasib/brats-africa-dataset'))
        assert roots, 'BraTS-Africa not found on Drive or Kaggle.'
        SSA_ROOT = Path(max(roots, key=roots.get))
        cases = sorted(p.name for p in SSA_ROOT.glob('BraTS-SSA-*-000') if p.name not in EXCLUDED)
        assert len(cases) == 94, f'expected 94 BraTS-Africa cases, found {len(cases)}'
        return cases

    def load_ssa(pid):
        d = SSA_ROOT / pid
        get = lambda m: nib.load(str(next(d.glob(f'{pid}-{m}.nii*'))))
        raw_flair = get('t2f').get_fdata()
        vols = [robust_normalize(get(m).get_fdata()) for m in ('t1n', 't1c', 't2w')] + [robust_normalize(raw_flair)]
        seg_img = get('seg'); seg = np.asarray(seg_img.get_fdata()).astype(np.uint8); seg[seg == 4] = 3
        H, W, D = seg.shape
        x = torch.from_numpy(np.ascontiguousarray(np.stack(vols, 0).transpose(3, 0, 1, 2)))
        x = F.interpolate(x, size=(CONFIG['image_size'],) * 2, mode='bilinear', align_corners=False).half().float()
        gt = label_to_regions(seg).astype(bool)
        return {'pid': pid, 'x': x.to(DEVICE), 'gt_np': gt, 'gt': torch.from_numpy(gt).to(DEVICE),
                'brain': torch.from_numpy(raw_flair != 0).to(DEVICE), 'shape': (H, W, D),
                'spacing': tuple(float(z) for z in seg_img.header.get_zooms()[:3]), 'flair': vols[3]}

    def cohort(name):
        if name in ('validation', 'internal'):
            return (list(val_ids) if name == 'validation' else list(test_ids)), load_patient
        if name == 'brats_africa':
            return ssa_cases(), load_ssa
        if name == 'ucsf_lgg':
            idx = build_ucsf_index(); ok = idx[idx.status == 'ok']
            ref_codes = axcodes_from_affine(nib.load(str(next(RAW_TEST_DRIVE.rglob('*_flair.nii.gz')))).affine)
            by_id = {r.subject: r for _, r in ok.iterrows()}
            return list(by_id), (lambda cid: load_external_case(by_id[cid], ref_codes)[0])
        raise ValueError(name)

    def brain_160(case):
        b = case['brain'].float().permute(2, 0, 1).unsqueeze(1)
        return F.interpolate(b, size=(CONFIG['image_size'],) * 2, mode='nearest')[:, 0] > 0.5

    def region_mean(u, mask):
        n = int(mask.sum())
        return 0.0 if n == 0 else float(u.mean(1)[mask].mean())

    def auroc(y, s):
        y = np.asarray(y, bool); s = np.asarray(s, float); n1 = y.sum(); n0 = len(y) - n1
        if n1 == 0 or n0 == 0: return np.nan
        return (rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

    def holm_adj(p):
        p = np.asarray(p, float); adj = np.full_like(p, np.nan); ok = np.where(np.isfinite(p))[0]
        order = ok[np.argsort(p[ok])]; run = 0.0
        for k, i in enumerate(order):
            run = max(run, (len(order) - k) * p[i]); adj[i] = min(1.0, run)
        return adj

    def boot_paired(d, n=10_000, seed=0):
        d = np.asarray(d, float); rng = np.random.default_rng(seed)
        b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
        return dict(diff=d.mean(), ci95_low=np.percentile(b, 2.5), ci95_high=np.percentile(b, 97.5),
                    ci90_low=np.percentile(b, 5), ci90_high=np.percentile(b, 95),
                    p_boot=min(1.0, max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / n)))
    print('Part R output folder:', OUTR)
else:
    print('Part R runs only when SESSION = "REVISION" (Cell 0).')
'''

R2 = r'''# ---------- R2. MC dropout with lesion-level audit, five PH-CVT seeds, four cohorts (GPU, resumable) ----------
# Same K = 12 passes, dropout-mask seeds (1000 + training seed), thresholds and tumor-neighborhood rule as Part N (N4),
# so the scores reproduce Supplementary Table S9. New per-patient fields:
#   * per region: true positives, predicted and reference volumes (-> recall, precision, volume ratio);
#   * reference-empty regions: number and volumes of predicted connected components (26-connectivity),
#     and the Dice obtained when components smaller than MIN_FP_ML are disregarded (Table S16);
#   * nested-region violations: predicted ET outside predicted TC, TC outside WT (Table S18).
R_COHORTS = ['validation', 'internal', 'brats_africa', 'ucsf_lgg']

def lesion_audit(mean160, th, case):
    H, W, D = case['shape']; sp = case.get('spacing', (1.0, 1.0, 1.0)); vml = float(np.prod(sp)) / 1000.0
    p = F.interpolate(mean160, size=(H, W), mode='bilinear', align_corners=False).permute(1, 2, 3, 0)
    pred = p >= torch.tensor(th, device=p.device, dtype=p.dtype).view(3, 1, 1, 1)
    gt = case['gt']
    inter = (pred & gt).sum((1, 2, 3)).double().cpu().numpy()
    ps = pred.sum((1, 2, 3)).double().cpu().numpy(); gs = gt.sum((1, 2, 3)).double().cpu().numpy()
    row = {}; dice_raw, dice_clean = [], []
    pred_np = pred.cpu().numpy()
    for r, name in enumerate(REGION_NAMES):
        d = 2 * inter[r] / (ps[r] + gs[r]) if ps[r] + gs[r] > 0 else 1.0
        row.update({f'{name}_dice': d, f'{name}_tp_ml': inter[r] * vml, f'{name}_pred_ml': ps[r] * vml,
                    f'{name}_true_ml': gs[r] * vml, f'{name}_present': bool(gs[r] > 0),
                    f'{name}_recall': inter[r] / gs[r] if gs[r] > 0 else np.nan,
                    f'{name}_precision': inter[r] / ps[r] if ps[r] > 0 else np.nan})
        dc = d
        if gs[r] == 0 and ps[r] > 0:                       # false-positive call in a reference-empty region
            lab, n = ndimage.label(pred_np[r], structure=STRUCT26)
            vols = np.bincount(lab.ravel())[1:] * vml
            row.update({f'{name}_fp_components': int(n), f'{name}_fp_largest_ml': float(vols.max()),
                        f'{name}_fp_components_ge_min': int((vols >= MIN_FP_ML).sum())})
            dc = 0.0 if (vols >= MIN_FP_ML).any() else 1.0
        else:
            row.update({f'{name}_fp_components': 0, f'{name}_fp_largest_ml': 0.0, f'{name}_fp_components_ge_min': 0})
        row[f'{name}_dice_clean'] = dc; dice_raw.append(d); dice_clean.append(dc)
    row['mean_dice'] = float(np.mean(dice_raw)); row['mean_dice_clean'] = float(np.mean(dice_clean))
    et_out = (pred[2] & ~pred[1]).sum().item(); tc_out = (pred[1] & ~pred[0]).sum().item()
    row.update(et_outside_tc_ml=et_out * vml, tc_outside_wt_ml=tc_out * vml)
    return row

if SESSION == 'REVISION':
    PH = member_list('PHCVT_proposed')
    assert len(PH) == 5, f'expected 5 PH-CVT seeds, found {[s for s, _, _ in PH]}'
    PH_NETS = {s: (load_member('PHCVT_proposed', s, c), th) for s, c, th in PH}
    for name in R_COHORTS:
        out = OUTR / f'R2_mc_audit_{name}.csv'
        cases, loader = cohort(name)
        rows = pd.read_csv(out).to_dict('records') if out.exists() else []
        if rows:
            cnt = pd.Series([r['patient_id'] for r in rows]).value_counts(); done = set(cnt[cnt >= len(PH_NETS)].index)
            rows = [r for r in rows if r['patient_id'] in done]
        else:
            done = set()
        todo = [c for c in cases if c not in done]; print(f'\n{name}: {len(done)}/{len(cases)} done, {len(todo)} to go'); t0 = time.time()
        for i, pid in enumerate(todo):
            case = loader(pid); brain = brain_160(case)
            for s, (net, th) in PH_NETS.items():
                p = predict_probs(net, case['x']); det_ent = binary_entropy(p)
                torch.manual_seed(1000 + s)                                   # identical to Part N (N4)
                mean, var, exp_ent, _ = predict_mc(net, case['x'], MC_PASSES_FULLVOLUME)
                total = binary_entropy(mean); mi = (total - exp_ent).clamp_min(0)
                roi = mean[:, 0] > 0.05
                rows.append(dict(cohort=name, patient_id=pid, seed=s, **lesion_audit(mean, th, case),
                                 mi_roi=region_mean(mi, roi), entropy_roi=region_mean(total, roi),
                                 mi_brain=region_mean(mi, brain), det_entropy_roi=region_mean(det_ent, p[:, 0] > 0.05),
                                 roi_voxels_160=int(roi.sum()), brain_voxels_160=int(brain.sum())))
                del p, det_ent, mean, var, exp_ent, total, mi, roi
            del case, brain; torch.cuda.empty_cache()
            if i % 5 == 4 or i == len(todo) - 1:
                pd.DataFrame(rows).to_csv(out, index=False)
                el = time.time() - t0; print(f'{name}: {len(done) + i + 1}/{len(cases)}  {el / 60:.1f} min  (~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left)')
        pd.DataFrame(rows).to_csv(out, index=False)
    for v in PH_NETS.values(): v[0].to('cpu')
    del PH_NETS; torch.cuda.empty_cache()
'''

R3 = r'''# ---------- R3. Statistics (CPU) ----------
if SESSION == 'REVISION':
    FAIL = FAILURE_DICE; NB = 10_000; rng0 = np.random.default_rng(2026)
    A = pd.concat([pd.read_csv(OUTR / f'R2_mc_audit_{c}.csv') for c in R_COHORTS], ignore_index=True)
    A['fail'] = A.mean_dice < FAIL; A['fail_clean'] = A.mean_dice_clean < FAIL
    SEEDS = sorted(A.seed.unique()); EVAL = ['internal', 'brats_africa', 'ucsf_lgg']

    # (0) reproduction check against Part N (Supplementary Table S9)
    rep = A.groupby(['cohort', 'seed']).apply(lambda g: pd.Series({'failures': int(g.fail.sum()), 'AUROC_MI': auroc(g.fail, g.mi_roi),
                                                                   'empty_neighbourhoods': int((g.roi_voxels_160 == 0).sum())})).reset_index()
    n4 = OUTN / 'N5_failure_detection_per_seed.csv' if 'OUTN' in globals() else STUDY_DIR / 'update_N' / 'N5_failure_detection_per_seed.csv'
    if Path(n4).exists():
        old = pd.read_csv(n4); old = old[(old.score == 'MC dropout MI') & (old.aggregation == 'tumour neighbourhood')]
        rep = rep.merge(old[['cohort', 'seed', 'failures', 'AUROC']].rename(columns={'failures': 'failures_N4', 'AUROC': 'AUROC_N4'}), how='left')
    rep.to_csv(OUTR / 'R3_0_reproduction_vs_partN.csv', index=False); print('Reproduction check:'); print(rep.round(3).to_string(index=False))

    def arr(c, col):
        g = A[A.cohort == c]; pids = sorted(g.patient_id.unique())
        return g.pivot(index='patient_id', columns='seed', values=col).loc[pids, SEEDS].values

    # (1) validation-derived alert cutoff, frozen and applied unchanged
    VAL = arr('validation', 'mi_roi')
    def op(thr, S, Y):
        f = S >= thr; tp = (f & Y).sum(); return f.mean(), tp, Y.sum() - tp, tp / max(Y.sum(), 1), tp / max(f.sum(), 1)
    rows = []
    for q in (0.90, 0.80):
        thr_pt = np.quantile(VAL, q, axis=0)                                   # one cutoff per seed
        for c in EVAL:
            S, Y = arr(c, 'mi_roi'), arr(c, 'fail').astype(bool)
            per = np.array([op(thr_pt[k], S[:, k], Y[:, k]) for k in range(len(SEEDS))])
            # two-level bootstrap: re-estimate each seed's validation quantile AND resample evaluation patients
            bs = np.empty((NB, 4))
            for b in range(NB):
                iv = rng0.integers(0, len(VAL), len(VAL)); ie = rng0.integers(0, len(S), len(S))
                th_b = np.quantile(VAL[iv], q, axis=0)
                m = np.array([op(th_b[k], S[ie, k], Y[ie, k]) for k in range(len(SEEDS))])
                bs[b] = [m[:, 0].mean(), m[:, 3].mean(), m[:, 4].mean(), m[:, 1].mean()]
            for k, s in enumerate(SEEDS):
                rows.append(dict(quantile=q, cohort=c, seed=s, cutoff=thr_pt[k], alert_rate=per[k, 0], caught=int(per[k, 1]),
                                 missed=int(per[k, 2]), failures=int(Y[:, k].sum()), sensitivity=per[k, 3], ppv=per[k, 4]))
            rows.append(dict(quantile=q, cohort=c, seed='five-seed mean', alert_rate=per[:, 0].mean(), caught=per[:, 1].mean(),
                             missed=per[:, 2].mean(), failures=Y.sum(0).mean(), sensitivity=per[:, 3].mean(), ppv=per[:, 4].mean(),
                             alert_ci_low=np.percentile(bs[:, 0], 2.5), alert_ci_high=np.percentile(bs[:, 0], 97.5),
                             sens_ci_low=np.percentile(bs[:, 1], 2.5), sens_ci_high=np.percentile(bs[:, 1], 97.5),
                             ppv_ci_low=np.percentile(bs[:, 2], 2.5), ppv_ci_high=np.percentile(bs[:, 2], 97.5)))
    VT = pd.DataFrame(rows); VT.to_csv(OUTR / 'R3_1_validation_cutoff_transfer.csv', index=False)
    print('\nValidation-derived cutoff, applied unchanged:'); print(VT[VT.seed == 'five-seed mean'].round(3).to_string(index=False))
    # validation cohort's own failure discrimination (for reference)
    print('Validation AUROC per seed:', [round(auroc(arr('validation', 'fail')[:, k], VAL[:, k]), 3) for k in range(len(SEEDS))])

    # (2) failure decomposition and endpoint-specific discrimination
    def boot_auc_mean(Y, S, n=2000):
        out = []
        while len(out) < n:
            i = rng0.integers(0, len(Y), len(Y)); v = np.nanmean([auroc(Y[i, k], S[i, k]) for k in range(Y.shape[1])])
            if np.isfinite(v): out.append(v)
        return np.percentile(out, [2.5, 97.5])
    A['poor_WT'] = A.WT_dice < FAIL
    A['fp_TC_or_ET'] = ((~A.TC_present) & (A.TC_fp_components_ge_min > 0)) | ((~A.ET_present) & (A.ET_fp_components_ge_min > 0))
    A['fp_ET'] = (~A.ET_present) & (A.ET_fp_components_ge_min > 0)
    rows = []
    for c in EVAL:
        g = A[A.cohort == c]
        for s, h in g.groupby('seed'):
            rows.append(dict(cohort=c, seed=s, failures=int(h.fail.sum()), failures_after_disregarding_sub01ml=int(h.fail_clean.sum()),
                             ceased=int((h.fail & ~h.fail_clean).sum()), ref_empty_ET=int((~h.ET_present).sum()), ref_empty_TC=int((~h.TC_present).sum()),
                             poor_WT=int(h.poor_WT.sum()), fp_TC_or_ET=int(h.fp_TC_or_ET.sum()), fp_ET=int(h.fp_ET.sum()),
                             fail_and_poorWT=int((h.fail & h.poor_WT).sum()), fail_and_fp_only=int((h.fail & h.fp_TC_or_ET & ~h.poor_WT).sum())))
    DEC = pd.DataFrame(rows); DEC.to_csv(OUTR / 'R3_2a_failure_decomposition.csv', index=False)
    print('\nFailure decomposition:'); print(DEC.to_string(index=False))
    rows = []
    for c in EVAL:
        S = arr(c, 'mi_roi'); Sd = arr(c, 'det_entropy_roi')
        for ep in ['fail', 'fail_clean', 'poor_WT', 'fp_TC_or_ET', 'fp_ET']:
            Y = arr(c, ep).astype(bool); ev = Y.sum(0)
            est = np.nanmean([auroc(Y[:, k], S[:, k]) for k in range(len(SEEDS))])
            ok = (ev >= 5).all() and ((len(Y) - ev) >= 5).all()
            lo, hi = boot_auc_mean(Y, S) if ok else (np.nan, np.nan)
            rows.append(dict(cohort=c, endpoint=ep, events_per_seed=','.join(map(str, ev)), AUROC_MI_mean=est, ci_low=lo, ci_high=hi,
                             AUROC_det_entropy_mean=np.nanmean([auroc(Y[:, k], Sd[:, k]) for k in range(len(SEEDS))]),
                             estimable=ok))
    EP = pd.DataFrame(rows); EP.to_csv(OUTR / 'R3_2b_endpoint_specific_auroc.csv', index=False)
    print('\nEndpoint-specific AUROC (five-seed mean, patient bootstrap 95% CI, estimable if >= 5 events and non-events per seed):')
    print(EP.round(3).to_string(index=False))

    # (3) failures that received low uncertainty scores
    rows = []
    for s in SEEDS:
        thr_v = np.quantile(A[(A.cohort == 'validation') & (A.seed == s)].mi_roi, 0.90)
        thr_t = np.quantile(A[(A.cohort == 'internal') & (A.seed == s)].mi_roi, 0.90)
        for c in EVAL:
            g = A[(A.cohort == c) & (A.seed == s) & A.fail].copy()
            for lab, thr in [('validation cutoff', thr_v), ('internal-test cutoff', thr_t)]:
                for _, r in g.iterrows():
                    dices = {k: r[f'{k}_dice'] for k in REGION_NAMES}; worst = min(dices, key=dices.get)
                    rec, prc = r[f'{worst}_recall'], r[f'{worst}_precision']
                    if not r[f'{worst}_present']: kind = 'false-positive call (reference empty)'
                    elif r[f'{worst}_pred_ml'] == 0: kind = 'region missed entirely'
                    elif rec < prc: kind = 'under-segmentation'
                    else: kind = 'over-segmentation'
                    rows.append(dict(seed=s, cohort=c, cutoff=lab, patient_id=r.patient_id, missed=bool(r.mi_roi < thr), mi_roi=r.mi_roi,
                                     mean_dice=r.mean_dice, WT_dice=r.WT_dice, WT_recall=r.WT_recall,
                                     WT_volume_ratio=r.WT_pred_ml / r.WT_true_ml if r.WT_true_ml > 0 else np.nan,
                                     worst_region=worst, worst_region_dice=dices[worst], principal_error=kind,
                                     TC_dice=r.TC_dice, ET_dice=r.ET_dice, roi_voxels_160=r.roi_voxels_160))
    MISS = pd.DataFrame(rows); MISS.to_csv(OUTR / 'R3_3_missed_failures_all.csv', index=False)
    summ = (MISS.groupby(['cohort', 'cutoff', 'missed'])
                .agg(n=('patient_id', 'size'), WT_recall_median=('WT_recall', 'median'), WT_vol_ratio_median=('WT_volume_ratio', 'median'),
                     WT_dice_median=('WT_dice', 'median')).reset_index())
    kinds = MISS.groupby(['cohort', 'cutoff', 'missed', 'worst_region', 'principal_error']).size().rename('n').reset_index()
    summ.to_csv(OUTR / 'R3_3_missed_failures_summary.csv', index=False); kinds.to_csv(OUTR / 'R3_3_missed_failures_error_types.csv', index=False)
    print('\nMissed versus caught failures:'); print(summ.round(3).to_string(index=False)); print(kinds.to_string(index=False))
    s42 = MISS[(MISS.seed == 42) & (MISS.cohort == 'brats_africa') & MISS.missed]
    s42.to_csv(OUTR / 'R3_3_seed42_brats_africa_missed.csv', index=False)
    print('\nSeed 42, BraTS-Africa, failures below the cutoff:'); print(s42.round(3).to_string(index=False))

    # (4) nested-region violations
    rows = []
    for c in ['validation'] + EVAL:
        g = A[A.cohort == c]
        for s, h in g.groupby('seed'):
            rows.append(dict(cohort=c, seed=s, n=len(h),
                             pct_ET_outside_TC_any=100 * (h.et_outside_tc_ml > 0).mean(), pct_ET_outside_TC_ge01=100 * (h.et_outside_tc_ml >= MIN_FP_ML).mean(),
                             median_ET_outside_TC_ml=h.loc[h.et_outside_tc_ml > 0, 'et_outside_tc_ml'].median(),
                             pct_TC_outside_WT_any=100 * (h.tc_outside_wt_ml > 0).mean(), pct_TC_outside_WT_ge01=100 * (h.tc_outside_wt_ml >= MIN_FP_ML).mean(),
                             median_TC_outside_WT_ml=h.loc[h.tc_outside_wt_ml > 0, 'tc_outside_wt_ml'].median(),
                             failures_with_violation=int((h.fail & ((h.et_outside_tc_ml > 0) | (h.tc_outside_wt_ml > 0))).sum())))
    NEST = pd.DataFrame(rows); NEST.to_csv(OUTR / 'R3_4_nested_region_violations.csv', index=False)
    print('\nNested-region violations:'); print(NEST.groupby('cohort').mean(numeric_only=True).round(3).to_string())

    # (5) per-seed external ablation differences (files written by Part M, cell M4)
    m4 = sorted(STUDY_DIR.rglob('M4_ablation_patient_dice.csv')); m1 = sorted(STUDY_DIR.rglob('M1_patient_seed_dice.csv'))
    if m4 and m1:
        M4 = pd.read_csv(m4[0]); M1 = pd.read_csv(m1[0]); M1 = M1[M1.variant == 'single']
        rows = []
        for s in sorted(M4.seed.unique()):
            for comp in ['PHCVT_proposed', 'UNet']:
                a = M4[M4.seed == s].set_index('patient_id'); b = M1[(M1.family == comp) & (M1.seed == s)].set_index('patient_id')
                for r in ['WT_dice', 'TC_dice', 'ET_dice']:
                    d = (a[r] - b[r]).dropna(); rows.append(dict(seed=s, comparator=comp, region=r[:2], **boot_paired(d.values, seed=int(s))))
        AB = pd.DataFrame(rows); AB.to_csv(OUTR / 'R3_5_brats_africa_ablation_per_seed.csv', index=False)
        print('\nBraTS-Africa, ablation minus comparator per seed (90% CI for the -0.01 non-inferiority margin):')
        print(AB.round(4).to_string(index=False))
    else:
        print('M4/M1 files not found under', STUDY_DIR)
'''

R4 = r'''# ---------- R4. Full-volume protocol for TransUNet, Swin-Unet and PH-CVT-Lite (GPU, resumable) ----------
R4_FAMILIES = ['TransUNet', 'SwinUnet', 'PHCVT_lite']
if SESSION == 'REVISION':
    ensure_transformer_baseline_deps(R4_FAMILIES)
    OUT4 = OUTR / 'R4_full_volume_rows.csv'
    MEM = {f: member_list(f) for f in R4_FAMILIES}; print({f: [s for s, _, _ in m] for f, m in MEM.items()})
    nmem = sum(len(m) for m in MEM.values())
    rows = pd.read_csv(OUT4, dtype={'member': str}).to_dict('records') if OUT4.exists() else []
    if rows:
        cnt = pd.Series([r['patient_id'] for r in rows]).value_counts(); done = set(cnt[cnt >= nmem].index)
        rows = [r for r in rows if r['patient_id'] in done]
    else:
        done = set()
    todo = [p for p in test_ids if p not in done]; print(f'{len(done)}/{len(test_ids)} done, {len(todo)} to go')
    for fam, mem in MEM.items():
        pass
    NETS4 = {(f, s): (load_member(f, s, c), th) for f, m in MEM.items() for s, c, th in m}
    for i, pid in enumerate(tqdm(todo, desc='Full volume, transformer baselines')):
        case = load_patient(pid)
        for (fam, s), (net, th) in NETS4.items():
            row, _ = score_prediction(predict_probs(net, case['x']), th, case)
            row.update(patient_id=pid, family=fam, member=str(s), variant='single', n_members=1); rows.append(row)
        del case
        if i % 10 == 9: pd.DataFrame(rows).to_csv(OUT4, index=False)
    R4_ROWS = pd.DataFrame(rows); R4_ROWS.to_csv(OUT4, index=False)
    for v in NETS4.values(): v[0].to('cpu')
    del NETS4; torch.cuda.empty_cache()

    FVR = pd.read_csv(STUDY_DIR / 'full_volume' / 'full_volume_patient_rows.csv', dtype={'member': str})
    ALL = pd.concat([FVR[FVR.variant == 'single'], R4_ROWS], ignore_index=True); ALL['seed'] = ALL.member.astype(int)
    cols = ['mean_dice', 'WT_dice', 'TC_dice', 'ET_dice', 'mean_hd95']
    summ = ALL.groupby(['family', 'seed'])[cols].mean().groupby('family').agg(['mean', 'std']).round(4)
    summ.to_csv(OUTR / 'R4_full_volume_seed_mean_sd.csv'); print(summ.to_string())
    res = []
    for comp in R4_FAMILIES:
        seeds = sorted(set(ALL.loc[ALL.family == comp, 'seed']) & set(ALL.loc[ALL.family == 'PHCVT_proposed', 'seed']))
        sub = ALL[ALL.seed.isin(seeds) & ALL.family.isin(['PHCVT_proposed', comp])]
        for c in ['mean_dice', 'mean_hd95']:
            w = sub.groupby(['patient_id', 'family'])[c].mean().unstack('family').dropna()
            r = boot_paired(w['PHCVT_proposed'] - w[comp]); margin = 1.0 if c.endswith('hd95') else EQUIVALENCE_MARGIN
            per_seed = [float((sub[(sub.family == 'PHCVT_proposed') & (sub.seed == s)].set_index('patient_id')[c]
                               - sub[(sub.family == comp) & (sub.seed == s)].set_index('patient_id')[c]).mean()) for s in seeds]
            res.append(dict(comparator=comp, metric=c, matched_seeds=','.join(map(str, seeds)), n_patients=len(w), **r,
                            per_seed_diff=';'.join(f'{x:.4f}' for x in per_seed),
                            equivalent=bool(-margin < r['ci90_low'] and r['ci90_high'] < margin)))
    R4P = pd.DataFrame(res)
    for c in ['mean_dice', 'mean_hd95']:
        m = R4P.metric == c; R4P.loc[m, 'p_holm'] = holm_adj(R4P.loc[m, 'p_boot'])
    R4P.to_csv(OUTR / 'R4_full_volume_paired.csv', index=False)
    print('\nPH-CVT minus comparator, full volume, matched seeds (10,000 resamples, Holm across the three comparators):')
    print(R4P.round(4).to_string(index=False))
'''

R5 = r'''# ---------- R5. Grad-CAM++ on small and non-enhancing tumors (GPU) ----------
# Same frozen seed-42 checkpoint, target, layers (fusion, dec3, dec1) and metrics as Supplementary Table S6.
# Strata fixed from ground truth before inference, one slice per patient, up to 100 patients each:
#   S6 (reproduction)  : largest-WT slice with WT >= 500, TC >= 150, ET >= 50 px (original criteria)
#   small              : WT 50-400 px, the slice whose WT area is closest to 200 px (BraTS 2021 test cache)
#   non-enhancing slice: WT >= 300 px and ET = 0 px, largest-WT such slice (BraTS 2021 test cache)
#   UCSF non-enhancing : UCSF-PDGM grade 2-3 tumors with reference ET < 1 mL, largest-WT slice at 160 x 160
from scipy.ndimage import distance_transform_edt
if SESSION == 'REVISION':
    G5 = OUTR / 'gradcampp_strata'; G5.mkdir(exist_ok=True)
    gnet = ProbabilisticHybridCNNViTUNet(4, 3, CONFIG['image_size'])
    gnet.load_state_dict(torch.load(BEST_MODEL_PATH, map_location='cpu', weights_only=False)['model_state'], strict=True)
    gnet.to(DEVICE).eval()
    for p_ in gnet.parameters(): p_.requires_grad_(False)
    LAYERS = {'fusion': gnet.fusion, 'dec3': gnet.dec3, 'dec1': gnet.dec1}
    gth = [float(v) for v in seg_thresholds]

    def _cam(act, grad, hw):
        g2, g3 = grad.pow(2), grad.pow(3); s = act.sum(dim=(2, 3), keepdim=True)
        den = 2.0 * g2 + s * g3; den = torch.where(den.abs() > 1e-12, den, torch.ones_like(den))
        a = torch.nan_to_num(g2 / den, nan=0.0, posinf=0.0, neginf=0.0)
        cam = F.relu(((a * F.relu(grad)).sum(dim=(2, 3), keepdim=True) * act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=hw, mode='bilinear', align_corners=False)[0, 0]; rg = cam.max() - cam.min()
        return ((cam - cam.min()) / rg if rg > 1e-12 else torch.zeros_like(cam)).detach().float().cpu().numpy()

    def cams_for(x, r):
        acts = {}; hooks = [m.register_forward_hook(lambda mod, i, o, k=k: acts.__setitem__(k, o)) for k, m in LAYERS.items()]
        try:
            with torch.enable_grad():
                x = x.clone().requires_grad_(True); logits = gnet(x)['seg_logits'][:, r]; prob = torch.sigmoid(logits)
                roi = (prob.detach() >= gth[r]).float(); empty = bool(roi.sum() < 1)
                if empty:
                    flat = prob.detach().reshape(-1); idx = torch.topk(flat, k=max(1, int(0.01 * flat.numel()))).indices
                    roi = torch.zeros_like(flat).index_fill_(0, idx, 1.0).reshape_as(prob)
                score = (logits * roi).sum() / roi.sum().clamp_min(1.0); keys = list(LAYERS)
                grads = torch.autograd.grad(score, [acts[k] for k in keys])
                return {k: _cam(acts[k].float(), g.float(), x.shape[-2:]) for k, g in zip(keys, grads)}, empty
        finally:
            for h in hooks: h.remove()

    def loc_metrics(cam, gt, tol=5):
        gt = gt.astype(bool); af = gt.mean(); tot = cam.sum()
        en = float(cam[gt].sum() / tot) if tot > 1e-12 else np.nan
        peak = np.unravel_index(int(np.argmax(cam)), cam.shape); dist = float(distance_transform_edt(~gt)[peak])
        k = int(gt.sum()); top = np.zeros(cam.size, bool)
        if k > 0: top[np.argsort(cam.ravel(), kind='stable')[-k:]] = True
        top = top.reshape(cam.shape)
        return dict(gt_pixels=k, area_fraction=float(af), energy_in_gt=en, energy_enrichment=en / af if af > 0 else np.nan,
                    pointing_strict=bool(dist == 0), pointing_tol=bool(dist <= tol),
                    cam_dice_area_matched=float(2 * (top & gt).sum() / (top.sum() + gt.sum())) if k > 0 else np.nan)

    with h5py.File(LOCAL_H5['test'], 'r') as f:
        masks = f['masks'][:]; pids = np.array([p.decode() if isinstance(p, bytes) else str(p) for p in f['patient_id'][:]])
    reg = np.stack([label_to_regions(m) for m in masks]).sum((2, 3))           # (N, 3) pixel counts at 160 x 160
    T = pd.DataFrame({'idx': np.arange(len(masks)), 'pid': pids, 'WT': reg[:, 0], 'TC': reg[:, 1], 'ET': reg[:, 2]})
    def pick(df, key, asc):
        df = df.assign(_k=key(df)).sort_values(['pid', '_k', 'idx'], ascending=[True, asc, True]).groupby('pid').head(1).sort_values('pid')
        return df.iloc[np.linspace(0, len(df) - 1, min(100, len(df))).round().astype(int)] if len(df) > 100 else df
    STRATA = {
        'S6 reproduction (large, ET-positive)': pick(T[(T.WT >= 500) & (T.TC >= 150) & (T.ET >= 50)], lambda d: d.WT, False),
        'small tumor slice (WT 50-400 px)': pick(T[(T.WT >= 50) & (T.WT <= 400)], lambda d: (d.WT - 200).abs(), True),
        'non-enhancing slice (WT >= 300 px, ET = 0)': pick(T[(T.WT >= 300) & (T.ET == 0)], lambda d: d.WT, False),
    }
    rows = []
    for sname, df in STRATA.items():
        print(f'{sname}: {len(df)} patients')
        for r_ in df.itertuples():
            smp = test_dataset[int(r_.idx)]; x = smp['image'].unsqueeze(0).to(DEVICE); gt = smp['regions'].numpy() > 0.5
            for ri, rn in enumerate(REGION_NAMES):
                if gt[ri].sum() == 0: continue
                cams, empty = cams_for(x, ri)
                for layer, cam in cams.items():
                    rows.append(dict(stratum=sname, cohort='BraTS 2021 test', patient_id=r_.pid, region=rn, layer=layer,
                                     empty_prediction=empty, **loc_metrics(cam, gt[ri])))
    # UCSF-PDGM non-enhancing gliomas
    cases_u, loader_u = cohort('ucsf_lgg'); n_u = 0
    for cid in cases_u:
        case = loader_u(cid); gt = case['gt_np']
        if gt[2].sum() * np.prod(case['spacing']) / 1000 >= 1.0 or gt[0].sum() == 0: del case; continue
        g160 = F.interpolate(case['gt'].float().permute(3, 0, 1, 2), size=(CONFIG['image_size'],) * 2, mode='nearest') > 0.5  # (D,3,160,160)
        d = int(g160[:, 0].sum((1, 2)).argmax()); g = g160[d].cpu().numpy()
        if g[0].sum() < 50: del case; continue
        x = case['x'][d:d + 1]
        for ri, rn in enumerate(REGION_NAMES):
            if g[ri].sum() == 0: continue
            cams, empty = cams_for(x, ri)
            for layer, cam in cams.items():
                rows.append(dict(stratum='UCSF-PDGM non-enhancing glioma', cohort='UCSF-PDGM', patient_id=cid, region=rn, layer=layer,
                                 empty_prediction=empty, **loc_metrics(cam, g[ri])))
        n_u += 1; del case
    print(f'UCSF-PDGM non-enhancing: {n_u} patients')
    G = pd.DataFrame(rows); G.to_csv(G5 / 'gradcampp_strata_per_case.csv', index=False)
    rng5 = np.random.default_rng(42); out = []
    for (st, layer, rn), g in G.groupby(['stratum', 'layer', 'region'], sort=False):
        h = g[~g.empty_prediction]; row = dict(stratum=st, layer=layer, region=rn, n=len(h), n_empty_excluded=int(g.empty_prediction.sum()),
                                               chance=h.area_fraction.mean(), median_gt_pixels=h.gt_pixels.median())
        for m in ['energy_in_gt', 'energy_enrichment', 'pointing_strict', 'pointing_tol', 'cam_dice_area_matched']:
            v = h[m].astype(float).values; v = v[np.isfinite(v)]; row[m] = v.mean() if len(v) else np.nan
            if len(v) > 1:
                b = rng5.choice(v, (2000, len(v))).mean(1); row[m + '_lo'], row[m + '_hi'] = np.percentile(b, [2.5, 97.5])
        out.append(row)
    GS = pd.DataFrame(out); GS.to_csv(G5 / 'gradcampp_strata_summary.csv', index=False)
    print(GS.round(3).to_string(index=False))
    gnet.to('cpu'); del gnet; torch.cuda.empty_cache()
'''

R6 = r'''# ---------- R6. Collect Part R outputs ----------
if SESSION == 'REVISION':
    archive = shutil.make_archive(str(STUDY_DIR / 'revision_R_outputs'), 'zip', root_dir=OUTR)
    print('Part R outputs:', OUTR); print('Zip archive   :', archive)
    for p in sorted(OUTR.rglob('*.csv')): print('  -', p.relative_to(OUTR))
    print('Download revision_R_outputs.zip and upload it to the project so the manuscript tables can be filled in.')
'''

RELEASE_TOP = r'''# Automatic runtime release (project rule): armed here, near the top.
# On any error the traceback is saved to Drive and the runtime is released; the last cell releases it on finish.
RELEASE_ON_FINISH = True    # False = keep the runtime after the last cell
RELEASE_ON_ERROR = True     # False = keep the runtime after an error (to debug interactively)
import traceback, datetime
AUTO_LOG_DIR = DRIVE_ROOT / 'outputs' / 'extended_studies' / 'revision_R' / 'logs'; AUTO_LOG_DIR.mkdir(parents=True, exist_ok=True)

def auto_release_runtime(reason):
    if not IN_COLAB:
        print(f'[{reason}] not running in Colab; nothing to release'); return
    print(f'[{reason}] releasing the Colab runtime ...')
    try:
        from google.colab import drive; drive.flush_and_unmount()      # every result file reaches Drive first
    except Exception as e:
        print('  drive flush skipped:', e)
    from google.colab import runtime; runtime.unassign()

def _auto_on_error(shell, etype, evalue, tb, tb_offset=None):
    shell.showtraceback((etype, evalue, tb), tb_offset=tb_offset)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    try:
        (AUTO_LOG_DIR / f'ERROR_2D08_{stamp}.txt').write_text(''.join(traceback.format_exception(etype, evalue, tb)))
        print(f'error log saved to {AUTO_LOG_DIR}/ERROR_2D08_{stamp}.txt; finished patients are on Drive, Run all resumes')
    except Exception as e:
        print('could not write the error log:', e)
    if RELEASE_ON_ERROR:
        auto_release_runtime('error')

if IN_COLAB:
    get_ipython().set_custom_exc((Exception,), _auto_on_error)
print('runtime release: on finish', RELEASE_ON_FINISH, '| on error', RELEASE_ON_ERROR)
'''

RELEASE_END = r'''# ---------- Final cell: release the runtime when everything has finished ----------
print('All cells finished.')
if RELEASE_ON_FINISH:
    auto_release_runtime('finished')
'''
