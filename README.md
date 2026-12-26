# PH-CVT: hybrid convolutional–transformer U-Net for glioma segmentation, with equivalence testing and external uncertainty validation

Code, executed notebooks, the patient-level split and the per-patient result tables for the manuscript

> **Equivalence testing and external uncertainty validation of a hybrid convolutional–transformer network for glioma segmentation**
> Noureen Hameed, Talha Farooq Khan, Majid Hussain, Shakeel Saeed, Abdul Rauf
> The University of Faisalabad, Pakistan. Manuscript under review.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23434518.svg)](https://doi.org/10.5281/zenodo.23434518)

PH-CVT U-Net is a 2D multimodal (T1, T1ce, T2, FLAIR) residual U-Net with a 384-channel bottleneck, an ASPP module, a four-layer transformer, gated fusion of the convolutional and transformer features, an auxiliary deep-supervision head, a tumor-presence detection head and Monte Carlo (MC) dropout uncertainty. It is compared with U-Net, ResU-Net, Attention U-Net, TransUNet, Swin-Unet and the smaller PH-CVT-Lite on BraTS 2021 (fixed patient-level split, 875 / 188 / 188), then tested zero-shot on BraTS-Africa (94 patients) and UCSF-PDGM WHO grade 2–3 glioma (98 patients).

## Main results

All values come from the files in `results/`; the manuscript tables give the full numbers.

- **Accuracy (internal test, 188 patients).** The three convolutional baselines scored slightly higher than PH-CVT under both evaluation protocols. On full volumes, PH-CVT was equivalent to each of them within ±0.01 Dice (paired patient bootstrap, 10,000 resamples, Holm correction). At a ±0.005 margin, equivalence held in only 4 of the 9 comparisons with these baselines (two protocols plus the ensembles; Table S11).
- **Failure detection (failure = patient mean Dice < 0.75).** MC-dropout mutual information in the tumor neighborhood gave a five-seed mean AUROC of 0.862 internally, 0.804 on BraTS-Africa and 0.739 on UCSF-PDGM. The internal − BraTS-Africa difference was 0.058 (95% CI −0.059 to 0.183).
- **Alert cutoffs did not transfer.** A cutoff set to flag 10% of internal patients flagged 37% of BraTS-Africa patients (five-seed mean), so uncertainty-based review needs a site-specific cutoff (Tables S14 and S15).
- **Cost.** PH-CVT has 17.94 M parameters and was 1.8–2.9 times slower per slice than the convolutional baselines (Table 1).

## Repository layout

```
notebooks/
  01_PHCVT_2D_BraTS2021_study.ipynb        main study. SESSION = "A"/"B": training of seeds 31415/27182;
                                            "FINAL": internal tables and figures, Part K (uncertainty) and
                                            Part L (all-slice detection, MC latency); "AFRICA5": Part M
                                            (BraTS-Africa, five seeds, external ablation M4)
  02_UCSF_PDGM_selective_download.ipynb    downloads only the needed UCSF-PDGM v5 files from TCIA
  03_UCSF_PDGM_LGG_curation.ipynb          selects WHO grade 2-3 cases and exports them in BraTS layout
  04_PHCVT_2D_UCSF_LGG_external_eval.ipynb zero-shot evaluation on UCSF-PDGM grade 2-3
  05_PHCVT_2D_PartN_additional_analyses.ipynb  SESSION = "UPDATE": bootstrap P values, full-volume
                                            ablation, MC dropout for all five seeds and three cohorts
  06_PHCVT_2D_original_training_seeds42-123-2026_GradCAMpp.ipynb  training of every model on seeds
                                            42/123/2026 and Grad-CAM++ at three network depths
  07_alert_rate_sensitivity_cpu.ipynb      alert-rate sensitivity (CPU)
  08_PHCVT_2D_additional_analyses.ipynb    additional analyses (Tables S10-S19), executed, with outputs:
                                            seeded MC dropout on the validation cohort, validation-derived
                                            cutoffs, failure decomposition, missed-failure audit, nested
                                            regions, full-volume TransUNet / Swin-Unet / PH-CVT-Lite,
                                            Grad-CAM++ strata
  executed_runs/                           the Colab runs of notebooks 01, 04, 05 and 06 that produced the
                                            reported numbers, saved with their outputs (dated file names)
scripts/
  flops_count.py                           GFLOPs per 160 x 160 slice
  revision/partR_cells.py                  source of the analysis cells in notebook 08
  revision/cpu_revision.py                 five-seed AUROC bootstrap, matched-seed differences, margin
                                            sensitivity, label-free recalibration, transferred cutoffs
  revision/cpu_seed42.py                   seed-42 detection and alert tables (Fig. 4)
  revision/cpu_decomp.py                   failure decomposition and missed failures (CPU check of notebook 08)
  revision/make_fig1.py, make_fig4.py, make_figS4.py   redraw Figure 1, Figure 4 and Supplementary Fig. S4
data/splits/patient_level_split_1251.csv   fixed patient-level split (875 / 188 / 188) used by every model
results/                                   per-patient and summary tables (see results/README.md)
```

The scripts in `scripts/revision/` read their inputs from `results/` and need only pandas, NumPy, SciPy and Matplotlib. Run them from any folder, for example `python scripts/revision/cpu_revision.py /tmp/out`; with no argument they write to `results/revision/`. Each reproduces the stored CSV files exactly.

## Where each result in the paper comes from

| Paper item | Notebook or script | Result file |
|---|---|---|
| Figure 1 | `scripts/revision/make_fig1.py` | (drawing) |
| Table 1, selected-slice part; Table S1; Fig. S1 | 06, then 01 `FINAL` | `results/table3a_paired_selected_slice.csv` |
| Table 1, full-volume part and ensembles; Table 2; Fig. 2 | 01 `FINAL` | `results/internal_full_volume_patient_rows.csv`, `results/table3b_paired_full_volume.csv` |
| Table 1(b) cost; Fig. S3 | 01 `FINAL` (efficiency cell; see `executed_runs/`), `scripts/flops_count.py` | `results/efficiency/`, `results/PHCVT_2D_flops_per_slice.csv` |
| Table 2 bootstrap P values; Table S8 | 05 (N6) | `results/partN/N6_table2_bootstrap_10000.csv` |
| Full-volume ablation (Table S1) | 05 (N3) | `results/partN/N3_*.csv` |
| Table 3; Fig. 3; Table S7 | 01 `AFRICA5` (M1, M2) | `results/brats_africa/` |
| Fig. 4; Tables S3, S4, S9 | 05 (N4, N5); `scripts/revision/cpu_seed42.py`, `make_fig4.py` | `results/partN/N4_*.csv`, `N5_*.csv`; `results/revision/R_seed42_*.csv` |
| Table S2 (UCSF-PDGM) | 02, 03, 04 | `results/ucsf_pdgm_lgg_patient_rows.csv`, `results/ucsf_lgg_paired_WT_differences.csv` |
| Table S5 (alert rate) | 07 | `results/PHCVT_K4_alert_rate_sensitivity.csv` |
| Table S6 (Grad-CAM++) | 06 | written to Drive (`extended_studies/gradcam_pp_v3/`) |
| Table S10 (matched seeds, two-stage bootstrap) | `cpu_revision.py` | `results/revision/R16_*.csv` |
| Table S11 (margin sensitivity) | `cpu_revision.py` | `results/revision/R22_margin_sensitivity.csv` |
| Table S12 (full-volume TransUNet, Swin-Unet, PH-CVT-Lite) | 08 (R4) | `results/revision/R4_*.csv` |
| Table S13 (external ablation per seed) | 01 `AFRICA5` (M4), 08 (R3.5) | `results/brats_africa/PHCVT_BraTSAfrica_ablation_no_transformer_paired.csv`, `results/revision/R3_5_*.csv` |
| Table S14 (validation-derived and transferred cutoffs) | 08 (R3.1), `cpu_revision.py` | `results/revision/R3_1_*.csv`, `R_transferred_internal_test_threshold_N4.csv` |
| Table S15 (label-free recalibration) | `cpu_revision.py` | `results/revision/R25_*.csv` |
| Table S16 (failure composition, endpoint AUROCs) | 08 (R3.2), `cpu_decomp.py` | `results/revision/R3_2a_*.csv`, `R3_2b_*.csv`, `R11_*.csv` |
| Table S17 (missed failures) | 08 (R3.3), `cpu_decomp.py` | `results/revision/R3_3_*.csv`, `R14_*.csv` |
| Table S18 (nested regions) | 08 (R3.4) | `results/revision/R3_4_nested_region_violations.csv` |
| Table S19 (Grad-CAM++ strata) | 08 | `results/revision/gradcampp_strata/` |
| Five-seed mean AUROCs and their bootstrap | `cpu_revision.py` | `results/revision/R13_*.csv`, `R_per_seed_failures_auroc_N4.csv` |
| Supplementary Note 1 (detection head, MC latency) | 01 `FINAL` (Part L), 05 (N2) | `results/partN/N2_small_tumour_slices.csv` |
| Fig. S2 | 05 (N7) | (figure) |
| Fig. S4 | `scripts/revision/make_figS4.py` | values of Table S3 |

`results/revision/R3_0_reproduction_vs_partN.csv` compares this run with the earlier seeded run (every failure count and AUROC within 0.001). The per-patient MC-dropout outputs of this run are in `results/revision/R2_mc_audit_*.csv`.

## Trained checkpoints

The 46 trained checkpoints used in the paper are not stored in this repository because of their size (about 3 GB). They are available from the corresponding authors on reasonable request, as `PHCVT_2D_checkpoints.zip`. Each run has two files:

- `<model>_seed<N>.pt`: a dictionary with one key, `model_state` (the PyTorch `state_dict`). Load it with `model.load_state_dict(torch.load(path, map_location="cpu")["model_state"])`, using the model class defined in notebook 01.
- `<model>_seed<N>_thresholds.json`: the frozen per-region probability thresholds chosen on the validation cohort.

| `<model>` in the file name | Model in the paper | Seeds |
|---|---|---|
| `PHCVT_proposed` | PH-CVT | 42, 123, 2026, 27182, 31415 |
| `PHCVT_lite` | PH-CVT-Lite | 42, 123, 2026, 27182, 31415 |
| `UNet`, `ResUNet`, `AttentionUNet` | U-Net, ResU-Net, Attention U-Net | 42, 123, 2026, 27182, 31415 |
| `TransUNet`, `SwinUnet` | TransUNet, Swin-Unet | 42, 123, 2026 |
| `PHCVT_no_transformer` | ablation: without transformer and gated fusion | 42, 123, 2026 |
| `PHCVT_no_aspp` | ablation: without ASPP | 42, 123, 2026 |
| `PHCVT_no_attention_fusion` | ablation: averaging instead of gated fusion | 42, 123, 2026 |
| `PHCVT_no_auxiliary` | ablation: without the auxiliary head | 42, 123, 2026 |
| `PHCVT_segmentation_only` | ablation: without the auxiliary and detection heads | 42, 123, 2026 |

## How to reproduce (Google Colab)

1. **Secrets.** In Colab Secrets, add your Kaggle API token as `kaggle_API` and enable notebook access. Mount Google Drive when asked. Outputs go to `MyDrive/AI_Brain_Tumor/`. No token or password is stored in any notebook.
2. **Split.** Copy `data/splits/patient_level_split_1251.csv` to `MyDrive/AI_Brain_Tumor/shared_brats1251/`.
3. **Train.** Seeds 42, 123 and 2026 of every model and ablation: notebook 06. Seeds 31415 and 27182 of PH-CVT, PH-CVT-Lite and the three convolutional baselines: notebook 01 with `SESSION = "A"` in one runtime and `"B"` in another; training resumes after disconnects.
4. **Evaluate.** Notebook 01 with `SESSION = "FINAL"` and `ANALYSIS_SEEDS = None`, then `SESSION = "AFRICA5"` for BraTS-Africa. Notebooks 02, 03 and 04 for UCSF-PDGM. Notebook 05 with `SESSION = "UPDATE"`, and notebook 07 on a CPU runtime.
5. **Additional analyses.** Notebook 08 (GPU), then the scripts in `scripts/revision/` (CPU).

Every analysis cell is resumable and writes its tables and figures to Drive under `paper_outputs/`.

**Hardware and software.** NVIDIA A100 (40 or 80 GB) for training and timing; NVIDIA T4 for some evaluations. Python 3.13, PyTorch 2.11 (CUDA 13.0).

## Data (not redistributed)

| Dataset | Source | Use |
|---|---|---|
| BraTS 2021 Task 1 (1,251 patients) | RSNA-ASNR-MICCAI BraTS 2021, https://www.synapse.org/brats2021 | training, validation, internal test (875 / 188 / 188) |
| BraTS-Africa glioma (95 cases; 94 complete) | The Cancer Imaging Archive; Kaggle mirror `shahriyarhasib/brats-africa-dataset` | external test 1 |
| UCSF-PDGM v5, WHO grade 2–3 (98 evaluated) | The Cancer Imaging Archive, https://doi.org/10.7937/tcia.bdgf-8v37 | external test 2 |

Only case identifiers and derived per-patient metrics are included; no images or segmentations.

## Citation

Please cite the manuscript once it is published, and this archive (DOI above; metadata in `CITATION.cff`). Please also cite the datasets: Baid et al. 2021 (BraTS 2021), Adewole et al. 2023 (BraTS-Africa) and Calabrese et al. 2022 (UCSF-PDGM).

## License

MIT (see `LICENSE`). The datasets keep their own licenses and terms of use.
