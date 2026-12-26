# Result tables

Tables reported in the paper, exported from `MyDrive/AI_Brain_Tumor/PH_CVT_BraTS1251/outputs/extended_studies/`. The main README maps each file to the table or figure it supports.

- `brats_africa/`: five-seed BraTS-Africa results (Part M of notebook 01), including the external ablation (cell M4).
- `partN/`: outputs of notebook 05 (Part N).
- `revision/`: additional analyses for Tables S10-S19 (notebook 08 and `scripts/revision/`); `R2_mc_audit_*.csv` are the per-patient MC-dropout outputs of the seeded run of notebook 08, including the 188 validation patients.
- `efficiency/`: per-checkpoint latency (`efficiency_per_checkpoint.csv`) and the latency and memory summary.
- Top-level CSVs: internal full-volume per-patient rows, paired comparisons, MC-dropout uncertainty, UCSF-PDGM rows, alert-rate sensitivity and GFLOPs.
