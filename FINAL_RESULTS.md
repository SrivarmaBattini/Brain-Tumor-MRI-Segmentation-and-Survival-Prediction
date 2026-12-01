# Final experimental results

The frozen primary analysis and the separate secondary 3D comparison are complete. This is retrospective internal evaluation on the available BraTS 2019 release. The secondary comparison did not change model selection.

## Cohorts and training

The 335 patients include 259 HGG and 76 LGG cases. The locked train, validation and test groups contain 233, 51 and 51. The 210 eligible survival records comprise 178 development and 32 test cases. All 178 development masks and feature rows passed provenance checks. OOF fold training ended at epochs 50, 38 and 32.

Training used the Dell G15 RTX 3050 6 GB, Python 3.10.11, PyTorch 2.6.0+cu124 and torchvision 0.21.0+cu124. Core versions were NumPy 2.1.2, NiBabel 5.3.2, SciPy 1.15.3 and scikit-learn 1.5.1. Streamlit 1.53.1 was used for the demo.

| Model | Last epoch | Best epoch | Parameters | Recorded updates | Time | Validation inference per volume |
|---|---:|---:|---:|---:|---:|---:|
| 2D U-Net | 46 | 31 | 12,477,136 | 20,962 | 2.58 h | 1.35 s |
| 3D U-Net | 50 | 44 | 357,068 | 22,825 | 5.68 h | 2.13 s |

Recorded updates exclude the uninstrumented first epoch. Inference time includes preprocessing and mask export. The sequential process logged 306 MiB peak allocator reservation for each architecture, including retained allocations. Best and latest artifacts are under `outputs/corrected/checkpoints`.

| Model | Validation WT Dice | TC Dice | ET Dice | Mean Dice | Mean WT/TC/ET HD95 (mm) |
|---|---:|---:|---:|---:|---|
| 2D | 0.8993 | 0.8298 | 0.7586 | 0.8293 | 10.82 / 8.35 / 5.98 |
| 3D | 0.8560 | 0.8017 | 0.7460 | 0.8012 | 37.27 / 25.56 / 20.83 |

The 2D model was selected by higher mean development validation Dice. It also had lower boundary error and shorter inference time.

## Held-out segmentation

Both models exported all 51 predicted masks with zero failures.

| Model | Region | Mean Dice | Mean IoU | Mean HD95 |
|---|---|---:|---:|---:|
| 2D | WT | 0.900 | 0.828 | 7.17 mm |
| 2D | TC | 0.815 | 0.729 | 8.13 mm |
| 2D | ET | 0.701 | 0.598 | 6.05 mm |
| 3D | WT | 0.869 | 0.780 | 37.11 mm |
| 3D | TC | 0.818 | 0.725 | 26.65 mm |
| 3D | ET | 0.697 | 0.594 | 21.84 mm |

On the 42-case historical sensitivity cohort, 2D WT/TC/ET Dice was 0.903/0.804/0.693. Corresponding 3D Dice was 0.869/0.806/0.686. JSON summaries include medians, standard deviations, bootstrap intervals and undefined counts.

## Survival

Each model used the same 178 development patients and CV folds. MAE is in days.

| Candidate | Development MAE | Fold SD | Test MAE |
|---|---:|---:|---:|
| Median | 249.2 | 48.7 | 239.6 |
| Age-only Ridge | 242.0 | 46.1 | 247.0 |
| Age and volumes, Ridge | 241.9 | 40.4 | 241.2 |
| Age and volumes, Random Forest | 243.9 | 49.8 | 254.7 |
| Add composition, Ridge | 241.2 | 39.0 | 238.7 |
| Add composition, Random Forest | 245.2 | 47.4 | 253.4 |
| Add shape and intensity, Ridge | 246.4 | 37.8 | 231.9 |
| Add shape and intensity, Random Forest | 243.1 | 38.3 | 232.6 |

The selected P4 Ridge model returned estimates for all 32 test patients. It had MAE 238.7 days, RMSE 326.6 days, MSE 106,650.6 days², median squared error 42,315.8 days², R² 0.059, and Spearman correlation 0.291. Category accuracy was 31.25%, balanced accuracy 33.68%, and macro F1 0.291. Its MAE was 296.5 days for the 14 eligible GTR cases. After exclusion of the nine historical overlaps, 25 survival cases remained. On those cases, selected, age-only and median MAEs were 197.1, 216.0 and 205.2 days.

P4 was frozen using development MAE. The lower held-out P5 errors are descriptive and did not prompt reselection. The selected model improved on the median by only 0.9 days in the full test set, providing limited evidence of added value. Historical exposure of the remaining cases cannot be ruled out. The dataset lacks censoring indicators.

## Reproducibility and delivery

- Primary predictions and metrics are in `outputs/corrected/metrics/test`. The separate secondary results and plot are in `outputs/corrected/metrics/secondary_segmentation`.
- Ablation tables are in `outputs/corrected/survival_models`. The development ablation and permutation-importance plots are in `outputs/corrected/plots`.
- The original automated run recorded 13 passes and one skipped optional texture test. After the unused texture test and code were removed, the current suite passed all 13 tests. The Streamlit server responded locally during final verification. Running the upload inference path twice on a real validation case produced identical 240×240×155 masks and estimates. Exact Ridge contributions reconstructed the estimate. Original logs are under `outputs/final-*.log`.
- Texture features were excluded from the study and the unused extraction path was subsequently removed. The original evaluator hashes remain in the frozen lock, with a separate source cleanup record. SHAP, the optional oracle experiment and external validation remain unexecuted. The study includes measured permutation importance and exact Ridge contributions. The app is unsuitable for clinical use.

## Historical exposure and audit evidence

The original code shuffled the HGG and LGG folder inventory with seed 42 and evaluated its test loader during training. Replaying that split exactly matched the 51 legacy mask filenames. Those names overlap 38 corrected training, four validation and nine test patients. The archived weights lack the cohort and preprocessing fields needed to establish individual training provenance. Legacy survival scripts sourced rows from the exported masks, without patient assignments linking fitted artifacts to individual training or evaluation rows. Historical test scores were visible during training, and their effect on manual choices cannot be established.

The overlap can be reproduced from the locked split and `outputs/corrected/manifests/historical_export_inventory.json`, which records the 51 original exported patient IDs. The historical findings are retained in `phase2_historical_exposure.json` in the same folder. The survival eligibility reports record 259 matched clinical rows, 240 valid ages, 108 recorded resections, and 101 GTR-eligible survival records. See [README](README.md) for commands and [Methodology](METHODOLOGY.md) for the detailed implementation.

## Detailed terminal and output records

The tables below use the saved JSON and CSV records for the runs reported in PowerShell. Development and held-out scores refer to different patient groups. Rounded values are for display. The source artifacts retain full precision.

### Clinical eligibility

| Cohort | MRI matched | Valid duration | Valid age | Resection recorded | Eligible GTR | Event records |
| --- | --- | --- | --- | --- | --- | --- |
| All | 335 | 210 | 240 | 108 | 101 | 0 |
| Development | 284 | 178 | 203 | 93 | 87 | 0 |
| Test | 51 | 32 | 37 | 15 | 14 | 0 |

### Training and checkpoint results

The best epoch is the peak mean validation Dice for that run. The OOF scores use each fold's inner validation group. They are not scores on the development patients predicted by the fold.

| Run | Last epoch | Best epoch | Best Dice | Last Dice | Train loss at best | Validation loss at best | Logged hours | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2D main run | 46 | 31 | 0.8293 | 0.8074 | 0.3757 | 0.7966 | 2.58 | [Epoch history](outputs/corrected/checkpoints/resnet2d/history.json) |
| 3D main run | 50 | 44 | 0.8012 | 0.7978 | 0.6057 | 0.8373 | 5.68 | [Epoch history](outputs/corrected/checkpoints/residual3d/history.json) |
| OOF fold 1 | 50 | 45 | 0.7954 | 0.7794 | 0.3540 | 0.8407 | 1.86 | [Epoch history](outputs/corrected/checkpoints/oof/fold_1/history.json) |
| OOF fold 2 | 38 | 23 | 0.8290 | 0.8180 | 0.3950 | 0.8047 | 1.41 | [Epoch history](outputs/corrected/checkpoints/oof/fold_2/history.json) |
| OOF fold 3 | 32 | 17 | 0.7787 | 0.7762 | 0.4098 | 0.8277 | 1.08 | [Epoch history](outputs/corrected/checkpoints/oof/fold_3/history.json) |

### Full segmentation metric summaries

HD95 is reported in millimetres. All other metrics are unitless. Defined and undefined counts refer to patient-level metric values.

<details>
<summary>resnet2d validation</summary>

| Region | Metric | Defined | Undefined | Mean | Median | SD | 95% bootstrap CI of mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WT | dice | 51 | 0 | 0.8993 | 0.9265 | 0.0730 | 0.8776 to 0.9178 |
| WT | iou | 51 | 0 | 0.8241 | 0.8630 | 0.1077 | 0.7944 to 0.8514 |
| WT | hd95_mm | 51 | 0 | 10.8224 | 4.0000 | 14.2762 | 7.3688 to 14.5893 |
| WT | sensitivity | 51 | 0 | 0.8882 | 0.9213 | 0.1033 | 0.8554 to 0.9145 |
| WT | specificity | 51 | 0 | 0.9992 | 0.9994 | 0.0008 | 0.9990 to 0.9994 |
| WT | precision | 51 | 0 | 0.9196 | 0.9364 | 0.0659 | 0.8999 to 0.9357 |
| TC | dice | 51 | 0 | 0.8298 | 0.8977 | 0.1646 | 0.7731 to 0.8739 |
| TC | iou | 51 | 0 | 0.7366 | 0.8144 | 0.2015 | 0.6794 to 0.7885 |
| TC | hd95_mm | 51 | 0 | 8.3467 | 5.0000 | 9.2050 | 6.0844 to 11.1901 |
| TC | sensitivity | 51 | 0 | 0.8329 | 0.8985 | 0.1559 | 0.7868 to 0.8747 |
| TC | specificity | 51 | 0 | 0.9996 | 0.9997 | 0.0006 | 0.9994 to 0.9997 |
| TC | precision | 51 | 0 | 0.8691 | 0.9267 | 0.1887 | 0.8128 to 0.9164 |
| ET | dice | 51 | 0 | 0.7586 | 0.8182 | 0.2009 | 0.7019 to 0.8101 |
| ET | iou | 51 | 0 | 0.6448 | 0.6924 | 0.2164 | 0.5797 to 0.7044 |
| ET | hd95_mm | 50 | 1 | 5.9773 | 2.3428 | 7.2092 | 4.0213 to 7.8496 |
| ET | sensitivity | 50 | 1 | 0.7575 | 0.8248 | 0.2018 | 0.6996 to 0.8096 |
| ET | specificity | 51 | 0 | 0.9997 | 0.9999 | 0.0003 | 0.9997 to 0.9998 |
| ET | precision | 51 | 0 | 0.8143 | 0.8667 | 0.2058 | 0.7561 to 0.8656 |

</details>

<details>
<summary>residual3d validation</summary>

| Region | Metric | Defined | Undefined | Mean | Median | SD | 95% bootstrap CI of mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WT | dice | 51 | 0 | 0.8560 | 0.9120 | 0.1112 | 0.8253 to 0.8844 |
| WT | iou | 51 | 0 | 0.7629 | 0.8382 | 0.1537 | 0.7208 to 0.8031 |
| WT | hd95_mm | 51 | 0 | 37.2664 | 43.1161 | 26.4063 | 29.6663 to 44.5407 |
| WT | sensitivity | 51 | 0 | 0.8888 | 0.9209 | 0.1012 | 0.8563 to 0.9158 |
| WT | specificity | 51 | 0 | 0.9983 | 0.9992 | 0.0023 | 0.9977 to 0.9989 |
| WT | precision | 51 | 0 | 0.8427 | 0.8922 | 0.1451 | 0.8036 to 0.8835 |
| TC | dice | 51 | 0 | 0.8017 | 0.8642 | 0.1994 | 0.7386 to 0.8519 |
| TC | iou | 51 | 0 | 0.7052 | 0.7609 | 0.2249 | 0.6416 to 0.7622 |
| TC | hd95_mm | 51 | 0 | 25.5616 | 8.3666 | 28.8286 | 17.8300 to 33.7697 |
| TC | sensitivity | 51 | 0 | 0.8200 | 0.8859 | 0.1591 | 0.7749 to 0.8612 |
| TC | specificity | 51 | 0 | 0.9993 | 0.9997 | 0.0014 | 0.9989 to 0.9996 |
| TC | precision | 51 | 0 | 0.8408 | 0.9390 | 0.2270 | 0.7750 to 0.8962 |
| ET | dice | 51 | 0 | 0.7460 | 0.8437 | 0.2284 | 0.6860 to 0.8041 |
| ET | iou | 51 | 0 | 0.6372 | 0.7297 | 0.2410 | 0.5633 to 0.7029 |
| ET | hd95_mm | 50 | 1 | 20.8310 | 4.8947 | 26.2774 | 14.2636 to 27.6074 |
| ET | sensitivity | 50 | 1 | 0.8013 | 0.8682 | 0.1585 | 0.7608 to 0.8423 |
| ET | specificity | 51 | 0 | 0.9996 | 0.9997 | 0.0006 | 0.9994 to 0.9997 |
| ET | precision | 51 | 0 | 0.7591 | 0.8573 | 0.2605 | 0.6805 to 0.8238 |

</details>

<details>
<summary>2D held-out test (51)</summary>

| Region | Metric | Defined | Undefined | Mean | Median | SD | 95% bootstrap CI of mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WT | dice | 51 | 0 | 0.8996 | 0.9243 | 0.0969 | 0.8707 to 0.9222 |
| WT | iou | 51 | 0 | 0.8278 | 0.8593 | 0.1207 | 0.7918 to 0.8582 |
| WT | hd95_mm | 51 | 0 | 7.1655 | 4.0000 | 10.5807 | 4.6482 to 10.1201 |
| WT | sensitivity | 51 | 0 | 0.8930 | 0.9218 | 0.1144 | 0.8599 to 0.9196 |
| WT | specificity | 51 | 0 | 0.9993 | 0.9995 | 0.0004 | 0.9992 to 0.9994 |
| WT | precision | 51 | 0 | 0.9119 | 0.9354 | 0.0950 | 0.8827 to 0.9322 |
| TC | dice | 51 | 0 | 0.8151 | 0.8968 | 0.2159 | 0.7511 to 0.8698 |
| TC | iou | 51 | 0 | 0.7289 | 0.8129 | 0.2324 | 0.6623 to 0.7844 |
| TC | hd95_mm | 51 | 0 | 8.1329 | 4.1231 | 11.1400 | 5.4326 to 11.1966 |
| TC | sensitivity | 51 | 0 | 0.8253 | 0.8962 | 0.2202 | 0.7564 to 0.8765 |
| TC | specificity | 51 | 0 | 0.9996 | 0.9998 | 0.0005 | 0.9995 to 0.9997 |
| TC | precision | 51 | 0 | 0.8590 | 0.9125 | 0.1633 | 0.8105 to 0.8975 |
| ET | dice | 51 | 0 | 0.7008 | 0.8068 | 0.2936 | 0.6197 to 0.7769 |
| ET | iou | 51 | 0 | 0.5985 | 0.6762 | 0.2695 | 0.5188 to 0.6645 |
| ET | hd95_mm | 47 | 4 | 6.0472 | 2.2361 | 11.4475 | 3.3118 to 9.1933 |
| ET | sensitivity | 48 | 3 | 0.7251 | 0.8047 | 0.2566 | 0.6518 to 0.7922 |
| ET | specificity | 51 | 0 | 0.9997 | 0.9998 | 0.0003 | 0.9997 to 0.9998 |
| ET | precision | 50 | 1 | 0.7646 | 0.8710 | 0.2768 | 0.6881 to 0.8390 |

</details>

<details>
<summary>3D held-out test (51)</summary>

| Region | Metric | Defined | Undefined | Mean | Median | SD | 95% bootstrap CI of mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WT | dice | 51 | 0 | 0.8693 | 0.8984 | 0.0977 | 0.8409 to 0.8937 |
| WT | iou | 51 | 0 | 0.7797 | 0.8156 | 0.1305 | 0.7421 to 0.8121 |
| WT | hd95_mm | 51 | 0 | 37.1125 | 41.4126 | 29.1606 | 28.9630 to 45.1843 |
| WT | sensitivity | 51 | 0 | 0.8949 | 0.9168 | 0.0717 | 0.8737 to 0.9152 |
| WT | specificity | 51 | 0 | 0.9988 | 0.9992 | 0.0010 | 0.9985 to 0.9991 |
| WT | precision | 51 | 0 | 0.8604 | 0.9066 | 0.1365 | 0.8209 to 0.8944 |
| TC | dice | 51 | 0 | 0.8177 | 0.8928 | 0.1926 | 0.7629 to 0.8648 |
| TC | iou | 51 | 0 | 0.7247 | 0.8063 | 0.2102 | 0.6624 to 0.7777 |
| TC | hd95_mm | 51 | 0 | 26.6536 | 9.2195 | 27.4734 | 19.2047 to 33.8667 |
| TC | sensitivity | 51 | 0 | 0.8240 | 0.8796 | 0.1864 | 0.7699 to 0.8677 |
| TC | specificity | 51 | 0 | 0.9995 | 0.9998 | 0.0005 | 0.9994 to 0.9997 |
| TC | precision | 51 | 0 | 0.8458 | 0.9093 | 0.2027 | 0.7864 to 0.8961 |
| ET | dice | 51 | 0 | 0.6967 | 0.8104 | 0.2929 | 0.6180 to 0.7730 |
| ET | iou | 51 | 0 | 0.5941 | 0.6812 | 0.2739 | 0.5137 to 0.6652 |
| ET | hd95_mm | 48 | 3 | 21.8360 | 3.9324 | 28.7622 | 14.2430 to 30.1310 |
| ET | sensitivity | 48 | 3 | 0.7594 | 0.8243 | 0.2258 | 0.6946 to 0.8188 |
| ET | specificity | 51 | 0 | 0.9997 | 0.9998 | 0.0003 | 0.9996 to 0.9998 |
| ET | precision | 51 | 0 | 0.7195 | 0.8454 | 0.3025 | 0.6363 to 0.7929 |

</details>

<details>
<summary>2D exposure sensitivity subset (42)</summary>

| Region | Metric | Defined | Undefined | Mean | Median | SD | 95% bootstrap CI of mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WT | dice | 42 | 0 | 0.9033 | 0.9244 | 0.0975 | 0.8709 to 0.9258 |
| WT | iou | 42 | 0 | 0.8338 | 0.8595 | 0.1175 | 0.7931 to 0.8634 |
| WT | hd95_mm | 42 | 0 | 7.3984 | 4.0616 | 11.3312 | 4.3790 to 11.0430 |
| WT | sensitivity | 42 | 0 | 0.8986 | 0.9206 | 0.1071 | 0.8636 to 0.9243 |
| WT | specificity | 42 | 0 | 0.9993 | 0.9995 | 0.0005 | 0.9992 to 0.9995 |
| WT | precision | 42 | 0 | 0.9112 | 0.9277 | 0.1008 | 0.8765 to 0.9350 |
| TC | dice | 42 | 0 | 0.8045 | 0.8941 | 0.2277 | 0.7350 to 0.8658 |
| TC | iou | 42 | 0 | 0.7173 | 0.8085 | 0.2418 | 0.6426 to 0.7849 |
| TC | hd95_mm | 42 | 0 | 7.0370 | 4.2068 | 6.5132 | 5.1411 to 9.0420 |
| TC | sensitivity | 42 | 0 | 0.8248 | 0.8976 | 0.2277 | 0.7518 to 0.8875 |
| TC | specificity | 42 | 0 | 0.9996 | 0.9998 | 0.0005 | 0.9994 to 0.9997 |
| TC | precision | 42 | 0 | 0.8436 | 0.9046 | 0.1741 | 0.7863 to 0.8917 |
| ET | dice | 42 | 0 | 0.6932 | 0.8060 | 0.2990 | 0.5979 to 0.7772 |
| ET | iou | 42 | 0 | 0.5914 | 0.6751 | 0.2760 | 0.5025 to 0.6750 |
| ET | hd95_mm | 38 | 4 | 4.6969 | 2.1180 | 7.0325 | 2.8708 to 7.2388 |
| ET | sensitivity | 39 | 3 | 0.7293 | 0.8122 | 0.2552 | 0.6501 to 0.8047 |
| ET | specificity | 42 | 0 | 0.9997 | 0.9998 | 0.0003 | 0.9996 to 0.9998 |
| ET | precision | 41 | 1 | 0.7612 | 0.8672 | 0.2740 | 0.6714 to 0.8354 |

</details>

<details>
<summary>3D exposure sensitivity subset (42)</summary>

| Region | Metric | Defined | Undefined | Mean | Median | SD | 95% bootstrap CI of mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WT | dice | 42 | 0 | 0.8689 | 0.9001 | 0.1046 | 0.8347 to 0.8966 |
| WT | iou | 42 | 0 | 0.7805 | 0.8184 | 0.1380 | 0.7389 to 0.8201 |
| WT | hd95_mm | 42 | 0 | 37.3004 | 37.3613 | 29.7941 | 28.2359 to 45.9739 |
| WT | sensitivity | 42 | 0 | 0.8973 | 0.9176 | 0.0725 | 0.8752 to 0.9169 |
| WT | specificity | 42 | 0 | 0.9988 | 0.9992 | 0.0011 | 0.9985 to 0.9991 |
| WT | precision | 42 | 0 | 0.8588 | 0.9078 | 0.1440 | 0.8150 to 0.8978 |
| TC | dice | 42 | 0 | 0.8058 | 0.8820 | 0.2095 | 0.7468 to 0.8600 |
| TC | iou | 42 | 0 | 0.7132 | 0.7888 | 0.2276 | 0.6413 to 0.7743 |
| TC | hd95_mm | 42 | 0 | 24.5959 | 8.9109 | 27.6391 | 16.7764 to 32.7956 |
| TC | sensitivity | 42 | 0 | 0.8224 | 0.8900 | 0.2019 | 0.7569 to 0.8749 |
| TC | specificity | 42 | 0 | 0.9995 | 0.9997 | 0.0006 | 0.9993 to 0.9997 |
| TC | precision | 42 | 0 | 0.8280 | 0.8955 | 0.2179 | 0.7530 to 0.8865 |
| ET | dice | 42 | 0 | 0.6864 | 0.8029 | 0.2999 | 0.5892 to 0.7686 |
| ET | iou | 42 | 0 | 0.5845 | 0.6708 | 0.2820 | 0.4934 to 0.6758 |
| ET | hd95_mm | 39 | 3 | 22.1123 | 4.5826 | 29.3480 | 13.0530 to 31.1128 |
| ET | sensitivity | 39 | 3 | 0.7713 | 0.8259 | 0.2172 | 0.7031 to 0.8310 |
| ET | specificity | 42 | 0 | 0.9997 | 0.9998 | 0.0004 | 0.9995 to 0.9998 |
| ET | precision | 42 | 0 | 0.6923 | 0.8310 | 0.3214 | 0.5927 to 0.7778 |

</details>

### Survival development cross-validation and held-out metrics

| Candidate | CV MAE (days) | CV RMSE (days) | CV R² | CV Spearman |
| --- | --- | --- | --- | --- |
| P1_median | 249.17 ± 48.66 | 358.62 ± 94.53 | -0.117 ± 0.078 | Undefined |
| P2_ridge | 241.99 ± 46.09 | 331.28 ± 68.48 | -0.012 ± 0.297 | 0.409 ± 0.165 |
| P3_ridge | 241.89 ± 40.44 | 334.38 ± 68.69 | -0.037 ± 0.334 | 0.419 ± 0.217 |
| P3_forest | 243.94 ± 49.76 | 328.67 ± 72.13 | 0.009 ± 0.285 | 0.416 ± 0.142 |
| P4_ridge | 241.18 ± 38.95 | 335.20 ± 65.83 | -0.057 ± 0.394 | 0.413 ± 0.258 |
| P4_forest | 245.25 ± 47.42 | 332.03 ± 69.28 | -0.019 ± 0.313 | 0.417 ± 0.160 |
| P5_ridge | 246.42 ± 37.80 | 342.57 ± 60.10 | -0.130 ± 0.502 | 0.387 ± 0.149 |
| P5_forest | 243.07 ± 38.31 | 330.43 ± 57.97 | -0.039 ± 0.416 | 0.413 ± 0.099 |

| Candidate or subgroup | n | MAE | MSE | RMSE | Median squared error | R² | Spearman | Accuracy | Balanced accuracy | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1_median | 32 | 239.62 | 117653.00 | 343.01 | 28092.25 | -0.0378 | Undefined | 0.2812 | 0.3333 | 0.1463 |
| P2_ridge | 32 | 246.98 | 106417.84 | 326.22 | 59015.24 | 0.0613 | 0.2863 | 0.3438 | 0.3661 | 0.3349 |
| P3_ridge | 32 | 241.16 | 107135.38 | 327.32 | 43791.44 | 0.0550 | 0.2782 | 0.3125 | 0.3405 | 0.2944 |
| P3_forest | 32 | 254.65 | 110516.66 | 332.44 | 58660.33 | 0.0251 | 0.1239 | 0.3438 | 0.3812 | 0.3143 |
| P4_ridge | 32 | 238.73 | 106650.59 | 326.57 | 42315.77 | 0.0592 | 0.2911 | 0.3125 | 0.3368 | 0.2912 |
| P4_forest | 32 | 253.37 | 107672.37 | 328.13 | 60941.25 | 0.0502 | 0.1558 | 0.2812 | 0.3071 | 0.2630 |
| P5_ridge | 32 | 231.88 | 100510.35 | 317.03 | 37768.68 | 0.1134 | 0.4773 | 0.3438 | 0.3473 | 0.3346 |
| P5_forest | 32 | 232.59 | 104697.98 | 323.57 | 55493.11 | 0.0765 | 0.4417 | 0.3438 | 0.3661 | 0.3452 |
| P4 Ridge, GTR subgroup | 14 | 296.55 | 173982.31 | 417.11 | 49970.99 | -0.0100 | 0.2835 | 0.3571 | 0.2083 | 0.2222 |
| P4 Ridge, exposure sensitivity | 25 | 197.11 | 86298.45 | 293.77 | 13052.00 | 0.0488 | 0.3000 | 0.3600 | 0.3611 | 0.3360 |

MAE and RMSE are in days. MSE and median squared error are in days squared. A constant predictor makes Spearman correlation undefined.

For the selected model, the table below gives survival-category counts on the full test cohort. Rows are observed categories and columns are predicted categories.

| Observed | Short | Intermediate | Long |
| --- | --- | --- | --- |
| Short | 1 | 10 | 2 |
| Intermediate | 0 | 3 | 6 |
| Long | 0 | 4 | 6 |

### Source records

- [PowerShell training log](outputs/phase2-session.log)
- [Development CV folds](outputs/corrected/survival_models/development_folds.csv)
- [Development model comparison and selected parameters](outputs/corrected/survival_models/development_comparison.csv)
- [Per-patient segmentation results](outputs/corrected/metrics/test/segmentation_per_patient.csv)
- [Per-patient survival results](outputs/corrected/metrics/test/survival_per_patient.csv)
- [Full survival summaries and confusion matrices](outputs/corrected/metrics/test/survival_summary.json)
- [Historical-exposure sensitivity analysis](outputs/corrected/metrics/test/historical_exposure_sensitivity.json)
- [Secondary 3D held-out results](outputs/corrected/metrics/secondary_segmentation/segmentation_summary.json)
- [Environment and CUDA report](outputs/hardware_report.json)
- [Original automated test log](outputs/final-pytest.log)
- [Final artifact verification](outputs/final-artifact-verification.log)
- [Real-case demo verification](outputs/final-demo-verification.log)
