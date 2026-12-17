# DCRB-Net
**Domain-Consistency and Reliability-Guided Boundary Fusion for Cross-Dataset Colorectal Polyp Segmentation**

Research code and verified experimental evidence accompanying the manuscript prepared for *SN Computer Science*. This repository documents the completed controlled experiment, not a claim of publication or state-of-the-art performance.

**Authors (manuscript):** Agus Perdana Windarto, Sobihatun Nur Abdul Salam, Mesran, Junhai Wang, and Titus Kristanto.

## Research questions and main contributions

**C1 — Source-only reliability-guided boundary fusion.** DCRB-Net integrates three encoder-only ReliabilityBoundarySkip modules, source EMA feature statistics, channel-calibrated reliability and a local boundary gate. Relative to pooled U-Net, its joint architecture and training objective improve external Dice by 4.29 pp, IoU by 4.83 pp and BF1 by 5.77 pp. This is not proof that every module helps.

**C2 — Controlled separation of source-pooling and configuration effects.** Nine matched-budget main runs separate source pooling from the additional full-configuration effect on the same held-out ETIS records. Pooling alone changes mean Dice by −0.98 pp. Grouping duplicate image hashes and frozen-prediction examples expose heterogeneous outcomes.

**C3 — Complete component and accuracy–cost assessment.** Fifteen one-component ablations, paired exploratory inference and forward-efficiency evaluation quantify positive and negative findings; the full model has 1.279 M parameters and 7.40 ms batch-one forward latency on Tesla T4. No variant was selected using ETIS.

| Research question | Contribution | Manuscript evidence |
|---|---|---|
| RQ1: Does source pooling improve external segmentation at matched optimizer-update budget? | C2 | Table 3, Figs. 5–7 |
| RQ2: Does the full configuration improve overlap and boundary fidelity beyond pooled U-Net? | C1 | Tables 3–4, Figs. 5–7 |
| RQ3: What are component effects and computational trade-offs? | C3 | Tables 5–7, Fig. 8 |

The primary motivation is de Araujo Junior et al. (2025), [Colorectal polyp segmentation with different dataset combinations](https://doi.org/10.1007/s42979-025-04177-w). The target-journal companion study is Sushama and Menon (2024), [Flexible colon polyp detection: A dual mode approach](https://doi.org/10.1007/s42979-024-02932-z). These are literature references, not independently reproduced experimental comparators. The actual controls are single-source and pooled U-Net.

## Research framework

1. Audit dataset provenance, pair identities and exact file hashes.
2. Create fixed source-wise training/validation partitions; reserve ETIS-Larib entirely for external evaluation.
3. Train U-Net Kvasir-only, U-Net pooled, and DCRB-Net pooled under the same optimizer-update budget and seeds.
4. Select checkpoints by validation Dice only; evaluate frozen checkpoints on ETIS-Larib.
5. Aggregate per-image Dice/IoU across three seeds and compare the two contrasts separately.
6. Evaluate frozen main-run predictions (boundary metrics, qualitative cases, paired inference and forward efficiency) and 15 component interventions. All 24 runs are verified.

## Data and partitions

| Dataset | Total | Train | Validation | External test |
|---|---:|---:|---:|---:|
| Kvasir-SEG | 1,000 | 800 | 200 | 0 |
| CVC-ClinicDB | 612 | 489 | 123 | 0 |
| ETIS-Larib | 196 | 0 | 0 | 196 |
| Total | 1,808 | 1,289 | 323 | 196 |

U-Net Kvasir-only uses 800 training and 200 validation images; both pooled arms use 1,289 training and 323 validation images. All nine runs use the same 196 external ETIS records. Source-wise image-level 80:20 splits use split seed 2025. The training seed does not change the split. Exact-byte cross-split duplicate checking passed; patient/video independence and perceptual near-duplicate exclusion remain unverified. ETIS contains 193 unique image hashes among 196 records, so the 196-record evaluation should not be represented as 196 independent patients.

Source mounts: [Kvasir-SEG](https://www.kaggle.com/datasets/ipythonx/kvasirseg), [CVC images](https://www.kaggle.com/datasets/doansang/cvc-clinicdb), [ETIS-Larib](https://www.kaggle.com/datasets/nguyenvoquocduong/etis-laribpolypdb). The public CVC mirror is used for **images only**; correct expert masks and original SHA256 manifest are provided through a restricted research-only CVC dataset. Obtain authorized access from the study team and respect source dataset terms. Raw images, private masks, credentials and machine-specific paths are intentionally excluded. The path-stripped public manifests are audit derivatives, not byte-identical copies of the private original manifest.

## Experimental protocol

| Item | Executed setting |
|---|---|
| Input and mask | RGB 256 × 256, scale RGB to [0,1], bilinear image / nearest-neighbor mask resize; mask intensity threshold ≥127 |
| Training seeds | 42, 123, 2025 |
| Optimizer | AdamW, learning rate 2e-4, weight decay 1e-4 |
| Batch and budget | Batch 8; 100 optimizer batches per epoch for each arm |
| Epochs and selection | Maximum 60; early-stopping patience 10; best validation Dice |
| LR scheduler | ReduceLROnPlateau, factor 0.5, patience 3 |
| Augmentation | Paired random horizontal/vertical flips |
| Baseline loss | BCEWithLogits + soft Dice loss |
| Proposed loss | Baseline loss + 0.20 boundary BCE + 0.10 photometric consistency every fourth mini-batch |
| EMA | 0.05; training-source mean stored in FP32 |
| Evaluation | Mean per-image Dice and IoU, sigmoid probability >0.5 |
| Checkpoint | Atomic latest state every 10 batches and epoch boundary; best state by validation Dice |

Each pooled epoch draws a deterministic shuffled subset of 800 training observations, rather than traversing all 1,289 images, to match the baseline's optimizer-update budget. The proposed consistency term adds an auxiliary forward pass; equal optimizer updates do not imply equal FLOPs. Training used Kaggle CUDA/Tesla T4, with original source notebook preserved. Proposed runs use the AMP/EMA dtype correction and pass an on-GPU regression check.

## Verified main results — 9/9 runs (24/24 total including ablations)

All values below are percentages, mean ± sample standard deviation across seeds (not confidence intervals).

| Model | Validation Dice | Validation IoU | ETIS Dice | ETIS IoU |
|---|---:|---:|---:|---:|
| U-Net Kvasir-only | 79.95 ± 0.86 | 69.84 ± 1.04 | 39.19 ± 1.16 | 31.10 ± 1.30 |
| U-Net pooled | 81.03 ± 0.62 | 71.16 ± 0.80 | 38.21 ± 1.39 | 29.96 ± 1.73 |
| **DCRB-Net pooled** | **83.52 ± 0.16** | **74.69 ± 0.17** | **42.50 ± 3.93** | **34.79 ± 3.87** |

![External ETIS Dice and IoU, mean and sample SD](figures/etis_comparison.png)

Compared with pooled U-Net, DCRB-Net improves mean external Dice by **4.29 percentage points** and mean external IoU by **4.83 points**. The external Dice improvement is observed for all three seeds, but cross-seed dispersion increases. Pooling alone changes mean external Dice by −0.98 points relative to the single-source control. The single-source validation set differs from the pooled validation set; direct comparisons between those internal validation averages are not equivalent. Exploratory conditional statistical comparisons are reported below; no patient-level significance, clinical readiness, or component-specific causal effect is claimed.

### Per-seed external Dice (%)

| Model | Seed 42 | Seed 123 | Seed 2025 |
|---|---:|---:|---:|
| U-Net Kvasir-only | 40.00 | 39.72 | 37.86 |
| U-Net pooled | 39.20 | 36.63 | 38.80 |
| DCRB-Net pooled | 47.03 | 40.50 | 39.98 |

Full-precision data: [per-seed CSV](results/per_seed.csv), [aggregate CSV](results/aggregate.csv), [all metrics JSON](results/DCRB_FINAL_AGGREGATE_9_RUNS.json), and [run provenance](results/run_index.json).

## Full per-seed evaluation

| Model | Seed | Validation Dice (%) | Validation IoU (%) | ETIS Dice (%) | ETIS IoU (%) |
|---|---:|---:|---:|---:|---:|
| U-Net Kvasir-only | 42 | 78.96 | 68.65 | 40.00 | 32.01 |
| U-Net Kvasir-only | 123 | 80.55 | 70.55 | 39.72 | 31.68 |
| U-Net Kvasir-only | 2025 | 80.32 | 70.32 | 37.86 | 29.61 |
| U-Net pooled | 42 | 80.57 | 70.58 | 39.20 | 30.95 |
| U-Net pooled | 123 | 80.79 | 70.84 | 36.63 | 27.96 |
| U-Net pooled | 2025 | 81.74 | 72.07 | 38.80 | 30.97 |
| DCRB-Net pooled | 42 | 83.36 | 74.54 | 47.03 | 39.25 |
| DCRB-Net pooled | 123 | 83.69 | 74.87 | 40.50 | 32.78 |
| DCRB-Net pooled | 2025 | 83.51 | 74.66 | 39.98 | 32.34 |

Each value is a mean over the corresponding validation or external records. The pooled validation comparisons share the same 323 records; the Kvasir-only validation results use 200 records. The external comparison uses identical 196 ETIS records for every run.

## Visual evidence and manuscript figure guide

The following diagrams and quantitative plots correspond to the December 2026 Springer manuscript preparation. Files in figures/manuscript use manuscript numbering. Original earlier plots remain available for provenance.

### A. Preprocessing, research framework and architecture (manuscript Figs. 1–4)

![Actual preprocessing summaries](figures/manuscript/Fig1.png)

**Fig. 1 — Actual preprocessing summaries.** One audited image–mask pair per dataset: normalized RGB intensity distributions after bilinear resizing and scaling, and binary foreground/background proportions after nearest-neighbor resizing and threshold ≥127. These are examples, not dataset-wide estimates. Full original RGB and expert-mask panels remain in the authorized local QA archive.

![Executed research framework](figures/manuscript/Fig2.png)

**Fig. 2 — Executed research framework.** Audited 1,808 image–mask pairs, source-wise fixed splits, three main configurations, five one-component interventions, validation-only selection, external evaluation, and RQ-aligned outputs. Solid arrows denote executed workflows; dashed arrows indicate literature motivation.

![Implemented baseline versus proposed method](figures/manuscript/Fig3.png)

**Fig. 3 — Implemented baseline versus proposed method.** U-Net (B1/B2) uses raw encoder skips; DCRB-Net inserts three RBS modules, an auxiliary edge head, and intermittent photometric consistency. Shared components, proposed fusion and auxiliary training are visually distinguished; core formulas and loss terms accompany the architecture.

![DCRB-Net architecture](figures/manuscript/Fig4.png)

**Fig. 4 — Expanded baseline and proposed DCRB-Net signal flow.** Three encoder/decoder stages with widths 24/48/96, a 192-channel bottleneck and three RBS modules. RBS uses only encoder features: normalized content C, local disagreement Q, appearance deviation A, and broadcast source dispersion V̂. The reliability branch estimates P and R = P/(1+V̂); the boundary gate G derives from Q. Fused skip output is the 1×1 projection of S·(0.5+0.5R)+0.5C·G. EMA updates use training sources only; frozen statistics are used during validation and testing. Named signal ports refer to the same tensors and avoid ambiguous crossings. The PNG is a preview of the updated vector artwork used in the local LaTeX submission. Older standalone Fig4 PDF/SVG and plotting script in this repository are historical, not the current submission artwork.

![Actual model-generated segmentation outputs](figures/manuscript/Fig7.png)

**Fig. 7 — Actual binary model-generated masks and Dice.** ETIS #40, #60 and #10 from the frozen seed-123 checkpoints, selected at the 10th, 50th and 90th percentile ranks of the paired DCRB-Net minus pooled U-Net Dice contrast. No original RGB or expert annotation pixels are reproduced.

### B. Quantitative results

![Manuscript Fig. 5](figures/manuscript/Fig5.png)

**Fig. 5.** External ETIS Dice and IoU, mean ± sample SD across three seeds. External Dice gains over pooled U-Net are 7.84, 3.88 and 1.17 pp for seeds 42, 123 and 2025.

![Manuscript Fig. 6](figures/manuscript/Fig6.png)

**Fig. 6.** Equal-image-hash-weighted paired external contrasts with pointwise 95% bootstrap intervals, conditional on the observed trained models. Not independent seed-level or patient-level confidence intervals.

![External scores per seed](figures/etis_per_seed.png)

**External performance across seeds.** DCRB-Net exceeds pooled U-Net in both overlap metrics for each seed; seed 42 has the strongest DCRB-Net external result. Lines connect categorical seed labels for readability, not a temporal trend. [SVG](figures/etis_per_seed.svg).

![Pooled validation learning curves](figures/pooled_validation_curves.png)

**Validation learning curves.** Epoch-wise mean ± sample SD across three seeds on the same 323 pooled validation records. The band represents seed dispersion, not a confidence interval. Checkpoint selection is based on validation Dice, not ETIS. [SVG](figures/pooled_validation_curves.svg).

![Training objective curves](figures/training_loss_by_model.png)

**Training objective trajectories.** All nine histories are shown in three model-specific panels. The proposed loss includes edge supervision and intermittent consistency regularization; its absolute training objective is not directly comparable to the baseline objective. [SVG](figures/training_loss_by_model.svg).

![ETIS per-image score distributions](figures/etis_per_image_distribution.png)

**External per-record distributions.** Boxplots use each ETIS record's average score over three training seeds (196 records per model); markers show means and outliers. This illustrates score heterogeneity rather than assuming independent patients. [SVG](figures/etis_per_image_distribution.svg).

![Paired external score differences](figures/etis_paired_differences.png)

**Paired external improvements and failures.** Seed-averaged DCRB-Net minus pooled U-Net for the same ETIS records: Dice improves on 128, worsens on 63 and ties on 5; IoU improves on 131, worsens on 60 and ties on 5 (numerical tie tolerance 1e-9 percentage points). These are descriptive paired differences, not significance tests. [SVG](figures/etis_paired_differences.svg).

### C. Duplicate-image sensitivity

Three ETIS image pairs share exact image hashes but have different annotations. The primary evaluation keeps all 196 records as originally evaluated. A supplementary sensitivity analysis averages annotation-specific scores within each identical image hash and then weights all 193 distinct hashes equally.

| Model | Dice, 196 records (%) | Dice, 193 hashes (%) | IoU, 196 records (%) | IoU, 193 hashes (%) |
|---|---:|---:|---:|---:|
| U-Net Kvasir-only | 39.19 | 39.08 | 31.10 | 31.08 |
| U-Net pooled | 38.21 | 37.75 | 29.96 | 29.60 |
| DCRB-Net pooled | 42.50 | 42.01 | 34.79 | 34.38 |

The descriptive ranking remains unchanged after equal weighting by unique image hash. This does not establish patient independence or statistical significance. See [duplicate audit](data_audit/ETIS_DUPLICATE_LABEL_AUDIT.md), [per-seed sensitivity CSV](results/etis_duplicate_sensitivity.csv), and [descriptive summary JSON](results/etis_descriptive_summary.json).

### D. Supplementary evidence — verified snapshot (30 November 2026)

Frozen evaluation of the nine validation-selected checkpoints reproduced all 4,302 archived per-image overlap records (1,764 ETIS and 2,538 validation). Full prediction archives remain in the authorized local archive; only the selected nine model-generated output masks are visualized in Fig. 7. No raw medical images or private expert masks are redistributed. Boundary F1 and normalized surface Dice (NSD) use a 2-pixel tolerance on the 256 × 256 grid. HD95 excludes one-empty cases; the counts are reported because missingness differs by model. DCRB-Net external BF1 is 30.80% versus 25.03% for pooled U-Net, but one-empty cases increase from 55 to 82 of 588 evaluations. Forward latency and Conv2d MACs quantify the cost, not end-to-end clinical throughput.

- [Boundary aggregate](results/supplementary_20261130/boundary_aggregate.csv)
- [Computational efficiency](results/supplementary_20261130/computational_efficiency.csv)
- [Evaluation protocol](results/supplementary_20261130/evaluation_protocol.json)
- [Frozen evaluation verification](results/supplementary_20261130/frozen_verification.json)
- [Paired exploratory statistics](results/supplementary_20261130/paired_statistics.csv)
- [Statistical protocol and outputs](results/supplementary_20261130/statistical_analysis.json)
- [Validated ablation ledger](results/supplementary_20261130/ablation_ledger.json) — 15/15 PASS; all planned supplementary training complete.

The exploratory analysis groups 196 ETIS records into 193 exact image hashes and conditions on the three trained seeds. The architecture Dice contrast is +4.25 percentage points (pointwise 95% bootstrap interval 2.34–6.20); the seed-level exact two-sided p-value is 0.25 before correction. Image-hash groups are not known to be independent patients. All 15 one-component interventions passed local artifact verification (11 files/run; 1,808 manifest pairs; same fixed split, three seeds, Tesla T4 CUDA). No TPU results were pooled. Full DCRB-Net remains the originally evaluated proposed configuration. Removal of source dispersion and boundary loss increases ETIS Dice at all three seeds; the boundary gate has a favorable mean association but not uniformly across seeds. Spatial reliability and photometric consistency have mixed effects. The exact paired seed sign-flip test (eight patterns, five Dice comparisons with Holm adjustment) is exploratory, with minimum unadjusted two-sided p=0.25. No ablation is selected on ETIS. Ablation overlap results cannot establish component-specific boundary improvements. Independent checkpoint inference is not part of the ablation verification; medical images and masks remain restricted.

### E. Complete component ablation (manuscript Table 5 and Fig. 8)

![Manuscript Fig. 8](figures/manuscript/Fig8.png)

**Manuscript Fig. 8.** Paired ablation-minus-full-model ETIS Dice differences in percentage points. Positive values favor the intervention on the fixed test records; diamonds denote seed means. [SVG](figures/DCRB_ablation_delta.svg) · [600 dpi PNG](figures/DCRB_ablation_delta.png). Regenerate with `python scripts/plot_ablation.py` from the repository root.

| Configuration | Seed 42 | Seed 123 | Seed 2025 | ETIS Dice mean ± SD (%) | ETIS IoU mean ± SD (%) | Δ Dice (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Full DCRB-Net | 47.03 | 40.50 | 39.98 | 42.50 ± 3.93 | 34.79 ± 3.87 | 0.00 |
| No Source Dispersion | 48.31 | 44.15 | 43.32 | 45.26 ± 2.67 | 37.00 ± 2.53 | 2.76 |
| No Spatial Reliability | 43.80 | 43.36 | 40.81 | 42.66 ± 1.61 | 34.82 ± 1.51 | 0.15 |
| No Boundary Gate | 43.39 | 40.22 | 40.15 | 41.25 ± 1.85 | 33.26 ± 1.13 | -1.25 |
| No Boundary Loss | 47.30 | 44.63 | 44.54 | 45.49 ± 1.57 | 37.47 ± 1.49 | 2.99 |
| No Photometric Consistency | 46.78 | 43.10 | 37.03 | 42.30 ± 4.92 | 34.01 ± 4.37 | -0.20 |

[Per-seed overlap CSV](results/supplementary_20261130/ablation_per_seed.csv) · [Aggregate CSV](results/supplementary_20261130/ablation_aggregate.csv) · [Paired seed statistics](results/supplementary_20261130/ablation_summary.json)

The revised manuscript Fig. 7 displays actual model-generated binary masks and archived Dice scores from real frozen-checkpoint predictions for ETIS #40, #60 and #10 (seed 123), illustrating negative, tied and positive paired Dice contrasts. The [numerical selection record](results/supplementary_20261130/qualitative_selection.json) is public; original image and expert annotation pixels remain in the authorized local archive.


### F. Extended statistical sensitivity and literature context

[Extended statistical results](results/supplementary_20261130/extended_ablation_statistics.json) use the 193 exact-image-hash groups, 100,000 bootstrap draws and 100,000 group sign-flips per contrast, with a separate Holm family of five ablation Dice tests. Removing source dispersion (+2.73 pp; pointwise 95% interval 1.32–4.21; adjusted group p=0.00092) or boundary loss (+2.94 pp; 1.53–4.43; adjusted group p=0.00045) improves conditional ETIS overlap; the other intervals span zero. These are retrospective, fixed-seed conditional results, not patient-level or seed-level superiority. All adjusted seed p-values equal 1. Leave-one-seed-out architecture Dice contrasts remain positive (+2.33 to +5.83 pp). Common-defined HD95 contrasts are negative in each seed (−31.57, −19.91, −5.03 px; n=162, 168, 157 paired records); empty predictions remain a limitation. [Reanalysis script](scripts/extended_statistics.py) requires the authorized local archive.

Literature context only (not matched experiments; excluded from quantitative comparison tables): FreqPolyp (Huang et al., 2026, DOI 10.1111/nyas.70399) reports ETIS Dice/IoU 83.1/71.1%; IECFNet (Liu et al., 2024, DOI 10.1038/s41598-024-62331-5) reports ETIS Dice 70.7% with 1,450 source training images and 352×352 inputs. These published values are higher than DCRB-Net's observed 42.50% Dice; protocol and metric equivalence has not been established. No cross-study ranking is presented. Quantitative comparisons are restricted to the three directly evaluated main configurations and five component interventions; DCRB-Net has the highest mean Dice among the three main configurations, not among all ablations or published methods. No SOTA superiority is claimed; matched contemporary retraining and independent external validation remain necessary.

## Repository layout and reproducibility

- `notebooks/`: nine exact executed-configuration notebooks and kernel metadata plus the preserved reference notebook.
- `results/runs/`: original per-image metrics, history, run configuration, preflight, metric JSON, original artifact checksum ledger and local verification report for each run.
- `data_audit/`: path-stripped source hash manifest, verified hash mapping, fixed split assignments and audit summary.
- `checkpoints/`: original validation-selected best checkpoints for the nine runs. Latest resume checkpoints remain in the local research archive; their SHA256 values are retained in the run index and original artifact ledgers. Checkpoints contain Python-serialized training state; only load from a trusted source after checking SHA256. Do not load arbitrary pickle files.
- `figures/`: plots generated from verified numerical results, not synthetic prediction examples.
- `scripts/`: independent result verification and plot generation.
- `references/`: manuscript bibliography.

To reproduce a run, create an authorized private Kaggle notebook, attach the four dataset sources specified in its kernel metadata, enable CUDA GPU, disable internet, and run the notebook for the chosen seed. A full SHA256 preflight must pass before training. The original research notebook is a reference, not the final Kaggle configuration. Executed notebooks are private, and reproduction requires appropriate dataset access. See the run index for exact kernel identifiers.

To verify the published result evidence without GPU or data downloads:

```bash
python scripts/verify_results.py
```

To regenerate the plots, install matplotlib and run `python scripts/plot_results.py`.

## Scope and outstanding evidence

The completed main study covers three controlled configurations × three seeds. Frozen prediction export, boundary metrics, efficiency and exploratory statistics are archived. All 15 ablations are verified (24/24 total); matched contemporary comparators and PolypGen remain untested. Patient/video independence and near-duplicate auditing remain unresolved. No clinical deployment or state-of-the-art claim is made.

## References and access

- de Araujo Junior et al. (2025), SN Computer Science 6, 678. DOI: 10.1007/s42979-025-04177-w.
- Sushama and Menon (2024), SN Computer Science 5, 641. DOI: 10.1007/s42979-024-02932-z.
- Bernal et al. (2015), Computerized Medical Imaging and Graphics 43, 99–111. DOI: 10.1016/j.compmedimag.2015.02.007.
- Ali et al. (2023), Scientific Data 10, 75. DOI: 10.1038/s41597-023-01981-y.

See [bibliography](references/DCRB_Net_References.bib), updated with the 36 cited manuscript records and the required [Kvasir-SEG dataset article](https://doi.org/10.1007/978-3-030-37734-2_37). Dataset ownership and terms remain with the original providers; no license for redistributing restricted medical images or annotations is granted by this repository. The manuscript is in preparation.
