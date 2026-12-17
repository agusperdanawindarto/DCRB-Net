# DCRB-Net
**Domain-Consistency and Reliability-Guided Boundary Fusion for Cross-Dataset Colorectal Polyp Segmentation**

**Latest experimental revision: 17 December 2026 — OSV-01 / QV-01.** Research evidence for the manuscript prepared for *Signal, Image and Video Processing* (SIVP). Not a publication, clinical-use, or universal state-of-the-art claim.

**Authors (manuscript):** Agus Perdana Windarto, Sobihatun Nur Abdul Salam, Mesran, Junhai Wang, and Titus Kristanto.

> The current proposed DCRB-Net is an extension of an independent MBRSNet reconstruction, **not** the earlier U-Net/RBS architecture. The previous 24 runs, code, figures and results are preserved as [historical evidence](README_LEGACY.md). Do not interpret their ablations as ablations of the revised method.

## Main results

On 196 retrospective ETIS-Larib records, the frozen proposed checkpoint achieved **74.62% mean Dice and 66.86% mean IoU**, versus 69.08% and 62.07% for the reconstructed MBRSNet. The full-precision gains are **+5.55 and +4.79 percentage points**. The 95% paired image-hash-group bootstrap interval for Dice gain is 2.76–8.58 pp; the Bonferroni-adjusted one-sided lower bound is +1.95 pp. All nine executed comparisons have positive conditional bounds. Seed-population or patient-level superiority is **not established**.

![Executed ETIS comparison, including historical configurations and revised proposed model](figures/revised_20261217/Fig3_ETIS_Comparison.png)


## Research questions and contributions

| RQ | Contribution / evidence | Interpretation |
|---|---|---|
| RQ1 | Joint domain consistency (DC) and reliability-guided boundary fusion (RB); matched source training, C4 selection, OSV-01 | Positive observed joint effect; not an independently isolated module effect |
| RQ2 | Nine executed comparators on common ETIS records; 193 hash-group bootstrap | Highest observed overlap among tested configurations, not universal SOTA |
| RQ3 | Precision, recall, FP/FN, empty masks, stability and parameter trade-offs | Fewer FP and only 129 additional parameters, but reduced recall and mixed stability |

## Research framework

![Executed research framework: historical, matched development and external evaluation pathways](figures/revised_20261217/Fig1_Research_Framework.png)


- Historical: Kvasir-SEG (800/200 train/validation), pooled with CVC-ClinicDB (489/123 additional); eight configurations × three seeds (42, 123, 2025).
- Revised: PolypGen C1–C3 positive-mask training (976: 251/269/456); C4 development (146). Of 1,241 candidates, 118 empty masks and one resize-loss mask were excluded; C4 attrition 81/227. C5–C6 locked.
- ETIS-Larib: 196 records, 193 exact image hashes, 392 image/mask file hashes verified, zero exact image-byte overlap with audited PolypGen C1–C4. Patient independence and near-duplicates not established. Historical ETIS reuse makes this retrospective, not a new prospective test.

## Proposed method

![Reconstructed MBRSNet baseline and proposed DCRB-Net with DC and RB](figures/revised_20261217/Fig2_Architecture.png)

The common reconstruction uses PVTv2-B2 (channels 64/128/320/512), cross-guided multi-branch (CGMB), region and signed-distance-field (SDF) decoders, boundary-aware weighting (BAWA) and semantic-guidance feature aggregation (SGFA). It is independently implemented, not official MBRSNet code.

Baseline BAWA blends fused features F and their elementwise square with attention A: G = A ⊙ F² + (1−A) ⊙ F. Proposed RB modifies only the finest blend: r = sigmoid(Wr * stopgrad(Z) + br), Ae = A ⊙ r, GP = Ae ⊙ F² + (1−Ae) ⊙ F. The detached SDF feature head adds 128 weights and one bias. Reliability is a supervised proxy, not a calibrated probability.

Both arms use paired appearance views (brightness and contrast U(0.8,1.2), geometry fixed) and Lpair = mean of two supervised BCE + soft Dice + SDF MSE objectives. Proposed adds LDC = mean absolute mask-probability difference + mean absolute SDF difference, and LR = symmetric reliability MSE. Target b = exp(−resize(|d*|)/τb); r* = stopgrad(exp(−|A−b|/τe−|A−A′|/τc)). P objective = Lpair + 0.1 LDC + 0.1 LR; τb=0.2, τe=τc=0.25. B1 uses Lpair only. Inference is single-view. No independent DC-only/RB-only superiority is established.

## Executed experimental protocol

| Setting | Matched B1 / P |
|---|---|
| Seed | 42 |
| Initialization | Shared ImageNet-pretrained PVTv2-B2 |
| Input | RGB 352 × 352, ImageNet normalization |
| Optimizer | Adam, LR 0.0001; microbatch 1, accumulation 4 |
| Precision | AMP FP16, initial scale 128 |
| Budget | 12 epochs / 2,928 optimizer updates per arm; 11,712 matched base-image draws |
| Checkpoint selection | C4 Dice only: B1 epoch 6 (step 1464); P epoch 10 (step 2440) |
| ETIS inference | Frozen 352 inputs; bilinear float32 probabilities to 256 × 256, align_corners=False; threshold >0.5; nearest GT, intensity ≥127 |
| Metrics | Macro per-record Dice/IoU, pooled pixel precision/recall; epsilon 1e-6 |
| Uncertainty | 20,000 bootstrap draws, seed 20261217; 193 exact-image-hash groups; Bonferroni one-sided quantile 0.05/9 |

OSV-01 performed 392 new frozen inference evaluations (196 × 2), reused 24 historical runs, and performed zero optimizer updates. Historical arms used different source data, 256-pixel inputs and AdamW; their comparisons do not isolate causal architecture effects. No ETIS threshold fitting or tuning.

## RQ1: Matched development

| C4 metric | B1 | Proposed |
|---|---:|---:|
| Final epoch Dice (%) | 59.71 | 61.33 |
| Final epoch IoU (%) | 50.93 | 52.12 |
| Best validation Dice (%) | 62.27 | 65.45 |
| Selected epoch | 6 | 10 |

![Matched development trajectories](figures/revised_20261217/Fig4_Development_Curve.png)

The original 80% C4 competency target was not met; proposed was 6.44 pp below B1 at epoch 6. Failed loss/calibration diagnostics were not adopted.

## RQ2: All executed ETIS configurations

Scores are percentages, averaged over per-image scores and available seeds; gains and conditional adjusted lower bounds (LB) are Dice percentage points relative to each comparator. The two revised arms are single-seed; legacy results are three-seed averages.

| Method | Dice (%) | IoU (%) | Seeds | P Dice gain (pp) | Adjusted LB (pp) |
|---|---:|---:|---:|---:|---:|
| U-Net Kvasir-only | 39.19 | 31.10 | 3 | +35.43 | +30.34 |
| U-Net pooled | 38.21 | 29.96 | 3 | +36.41 | +31.49 |
| Legacy DCRB-Net | 42.50 | 34.79 | 3 | +32.12 | +26.84 |
| Legacy: no source dispersion | 45.26 | 37.00 | 3 | +29.36 | +24.63 |
| Legacy: no spatial reliability | 42.66 | 34.82 | 3 | +31.97 | +26.88 |
| Legacy: no boundary gate | 41.25 | 33.26 | 3 | +33.37 | +28.17 |
| Legacy: no boundary loss | 45.49 | 37.47 | 3 | +29.13 | +24.26 |
| Legacy: no photometric consistency | 42.30 | 34.01 | 3 | +32.32 | +27.32 |
| MBRSNet reconstruction (B1) | 69.08 | 62.07 | 1 | +5.55 | +1.95 |
| **DCRB-Net (proposed P)** | 74.62 | 66.86 | 1 | — | — |

![Paired ETIS Dice differences and conditional evidence](figures/revised_20261217/Supplement_OSV01_Paired_ETIS_Evidence.png)

Against B1: 113 records improved, 69 worsened and 14 tied. The primary matched contrast is B1 vs P, not P vs historical variants. Removing source dispersion or boundary loss improved the legacy model; those negative findings remain archived.

### Published results — context only, not retrained comparators

| Method | ETIS Dice (%) | ETIS IoU (%) |
|---|---:|---:|
| Original MBRSNet (Lin & Ma, 2026) | 76.55 | 68.65 |
| MBRSNet Lite | 71.72 | 63.47 |
| FreqPolyp (Huang et al., 2026) | 83.10 | 71.10 |
| SAFNet (Jia et al., 2026) | NR | 75.87 |
| Reconstructed MBRSNet (B1) | 69.08 | 62.07 |
| DCRB-Net (P) | 74.62 | 66.86 |

NR = not reported in accessible SAFNet abstract. Original MBRSNet, FreqPolyp and SAFNet report higher overlap than our proposed result on available metrics. Training protocols are not equivalent; no direct ranking or SOTA superiority claim is made. SAFNet full text and implementation were not available in the source audit.

## RQ3: Error, stability and efficiency

| Metric | B1 | Proposed |
|---|---:|---:|
| Pixel precision (%) | 74.40 | 87.93 |
| Pixel recall (%) | 86.87 | 83.90 |
| FP pixels | 173,840 | 66,996 |
| FN pixels | 76,366 | 93,606 |
| Empty masks | 24 | 7 |
| Parameters | 36,097,034 | 36,097,163 |

FP reduced 61.46%, precision increased 13.53 pp, recall decreased 2.96 pp and FN increased by 17,240. The head adds 129 parameters (~0.00036%); this does not make the entire architecture lightweight. Selected C4 mask/SDF perturbation decreased (0.00915/0.01211 to 0.00411/0.00604), but final-epoch stability was worse relative to B1. No calibrated confidence or clinical utility claim.

## Qualitative segmentation evidence (QV-01)

![Actual binary model predictions: minimum and maximum paired Dice improvement](figures/revised_20261217/Qualitative_Prediction_Comparison.png)

![Actual binary predictions across all five rank-selected ETIS cases and five configurations](figures/revised_20261217/Fig_S4_All_Five_Qualitative_Cases.png)

All 25 displayed masks (five cases × five seed-42 models) were checked against recorded prediction SHA-256 hashes and their Dice/IoU and confusion counts recomputed in the source audit. The three legacy models are archived predictions, while B1/P are exact frozen-checkpoint replay. Cases were rank-selected, not a random sample. Case 32 shows a substantial failure of P relative to B1; case 103 shows recovery of a missed lesion. Original RGB images and ground truth remain restricted to internal review pending rights verification. No synthetic predictions.

| ETIS case | U-Net single | U-Net pooled | Legacy DCRB | B1 | Proposed |
|---|---:|---:|---:|---:|---:|
| 32 | 0.00 | 7.34 | 1.37 | 91.34 | 9.96 |
| 10 | 77.57 | 56.70 | 76.27 | 80.30 | 73.19 |
| 139 | 48.88 | 84.98 | 0.00 | 94.69 | 95.23 |
| 15 | 43.24 | 50.03 | 50.70 | 57.43 | 86.95 |
| 103 | 0.00 | 0.00 | 2.06 | 0.00 | 81.72 |

## Evidence and reproducibility

- [OSV-01 result audit (full precision)](results/revised_20261217/OSV01_RESULT_AUDIT.json) — aggregate metrics, nine paired comparisons, checkpoint SHA-256, inference counts and scope.
- [ETIS aggregate CSV](results/revised_20261217/etis_aggregate.csv) — all ten executed configurations; scores stored as fractions, gains as pp.
- [QV-01 qualitative mask audit](results/revised_20261217/QUALITATIVE_MASK_AUDIT.json) — derived public record; private runner identifiers omitted.
- [25 mask scores and checksums CSV](results/revised_20261217/qualitative_per_case.csv).
- [Legacy README and reproducibility instructions](README_LEGACY.md) — original 24 runs, notebooks, checkpoints, audit manifests, results and historical figures.

The revised model/training/evaluation sources and full checkpoints remain in the authorized project archive; this update publishes derived evidence and safe figures, not a complete executable release of the revised pipeline. The source audit reports exact frozen checkpoint identities (B1 and P); see JSON. No new experiments were performed for this documentation update.

## Limitations and data availability

One seed for new arms; independent approximate MBRSNet reconstruction; retrospective reused ETIS; patient/video independence and perceptual overlap not established; unequal C4 positive-mask cohort attrition; no independent module attribution. Published scores differ in training protocols. ETIS mirror license metadata is Unknown; original provider terms and reproduction permission require verification. Raw medical images, annotations, private data paths, and credentials are not redistributed.

## References

- Ronneberger et al., U-Net (2015), DOI [10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28).
- Lin & Ma, MBRSNet (2026), DOI [10.3390/jimaging12070278](https://doi.org/10.3390/jimaging12070278).
- Wang et al., PVT v2 (2022), DOI [10.1007/s41095-022-0274-8](https://doi.org/10.1007/s41095-022-0274-8).
- Jia et al., SAFNet (2026), DOI [10.1007/s11760-026-05473-5](https://doi.org/10.1007/s11760-026-05473-5).
- Huang et al., FreqPolyp (2026), DOI [10.1111/nyas.70399](https://doi.org/10.1111/nyas.70399).
- Ali et al., PolypGen (2023), DOI [10.1038/s41597-023-01981-y](https://doi.org/10.1038/s41597-023-01981-y).
- Jha et al., Kvasir-SEG (2020), DOI [10.1007/978-3-030-37734-2_37](https://doi.org/10.1007/978-3-030-37734-2_37).
- Bernal et al., CVC-ClinicDB (2015), DOI [10.1016/j.compmedimag.2015.02.007](https://doi.org/10.1016/j.compmedimag.2015.02.007).
- [ETIS-Larib benchmark](https://polyp.grand-challenge.org/EtisLarib/).

Manuscript reference numbers in the original figures correspond to the SIVP revision, not the list order here.
