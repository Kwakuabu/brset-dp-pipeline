# Manuscript Tables

Tables 1-5 as they appear in `manuscript_draft.md`, extracted here for independent editing. Every caption below is copied verbatim from the main draft, not retyped.

**Table 1. Dataset characteristics. Population: all BRSET v1.0.2 patients with at least one eligible eye-level record; not track- or threshold-specific.**

| Characteristic                                    |      Value |
|:--------------------------------------------------|-----------:|
| Total images (raw CSV)                            | 16266      |
| Unique patients (raw)                             |  8524      |
| Patients after complete-case filter               |  8524      |
| Patients dropped (missing feature values)         |     0      |
| DR positive prevalence (post-filter)              |     0.0745 |
| Patients with inconsistent eye-level demographics |    45      |

**Table 2. Track 1 utility. Population: 8,524 BRSET patients, 25 patient-level cross-validation folds, predictions pooled across 3 independent noise seeds. Track 1 (formal DP-SGD) and its non-private comparator, both architectures, both threshold policies (rows labelled).**

| Architecture        | Config      | Achieved epsilon   | Threshold policy   |   ROC-AUC |   PR-AUC |   Brier |   Sensitivity |   Specificity |
|:--------------------|:------------|:-------------------|:-------------------|----------:|---------:|--------:|--------------:|--------------:|
| Logistic Regression | Non-private | --                 | Fixed (0.5)        |     0.882 |    0.479 |   0.051 |         0.213 |         0.997 |
| Logistic Regression | Non-private | --                 | Youden-calibrated  |     0.882 |    0.479 |   0.051 |         0.791 |         0.821 |
| Logistic Regression | eps=1       | 0.9984             | Fixed (0.5)        |     0.851 |    0.432 |   0.063 |         0     |         1     |
| Logistic Regression | eps=1       | 0.9984             | Youden-calibrated  |     0.851 |    0.432 |   0.063 |         0.784 |         0.805 |
| Logistic Regression | eps=2       | 1.9947             | Fixed (0.5)        |     0.852 |    0.434 |   0.063 |         0     |         1     |
| Logistic Regression | eps=2       | 1.9947             | Youden-calibrated  |     0.852 |    0.434 |   0.063 |         0.799 |         0.799 |
| Logistic Regression | eps=4       | 3.9955             | Fixed (0.5)        |     0.853 |    0.435 |   0.063 |         0     |         1     |
| Logistic Regression | eps=4       | 3.9955             | Youden-calibrated  |     0.853 |    0.435 |   0.063 |         0.801 |         0.799 |
| Logistic Regression | eps=8       | 7.9936             | Fixed (0.5)        |     0.853 |    0.436 |   0.063 |         0     |         1     |
| Logistic Regression | eps=8       | 7.9936             | Youden-calibrated  |     0.853 |    0.436 |   0.063 |         0.805 |         0.799 |
| MLP                 | Non-private | --                 | Fixed (0.5)        |     0.893 |    0.526 |   0.049 |         0.232 |         0.996 |
| MLP                 | Non-private | --                 | Youden-calibrated  |     0.893 |    0.526 |   0.049 |         0.71  |         0.861 |
| MLP                 | eps=1       | 0.9984             | Fixed (0.5)        |     0.871 |    0.451 |   0.065 |         0     |         1     |
| MLP                 | eps=1       | 0.9984             | Youden-calibrated  |     0.871 |    0.451 |   0.065 |         0.851 |         0.754 |
| MLP                 | eps=2       | 1.9947             | Fixed (0.5)        |     0.872 |    0.452 |   0.065 |         0     |         1     |
| MLP                 | eps=2       | 1.9947             | Youden-calibrated  |     0.872 |    0.452 |   0.065 |         0.85  |         0.768 |
| MLP                 | eps=4       | 3.9955             | Fixed (0.5)        |     0.872 |    0.453 |   0.065 |         0     |         1     |
| MLP                 | eps=4       | 3.9955             | Youden-calibrated  |     0.872 |    0.453 |   0.065 |         0.84  |         0.781 |
| MLP                 | eps=8       | 7.9936             | Fixed (0.5)        |     0.872 |    0.453 |   0.064 |         0     |         1     |
| MLP                 | eps=8       | 7.9936             | Youden-calibrated  |     0.872 |    0.453 |   0.064 |         0.834 |         0.786 |

**Table 3. Primary corrected fairness comparison. Population: 8,524 patients, patient-level bootstrap (300 replicates), Youden-calibrated threshold, both DP and non-private, both architectures. Track 1.**

| Axis            | Architecture        | Non-private gap [95% CI]   | DP gap, mean (range) across eps 1-8   |   Non-private Holm-adj. p | DP Holm-adj. p, range   |   Stable groups |
|:----------------|:--------------------|:---------------------------|:--------------------------------------|--------------------------:|:------------------------|----------------:|
| sex             | Logistic Regression | 0.086 [0.035, 0.139]       | 0.073 (0.072-0.076)                   |                    0.0332 | 0.0831-0.1163           |               2 |
| sex             | MLP                 | 0.083 [0.029, 0.132]       | 0.069 (0.064-0.073)                   |                    0.0797 | 0.0399-0.0598           |               2 |
| age_band        | Logistic Regression | 0.203 [0.134, 0.259]       | 0.230 (0.228-0.232)                   |                    0.0233 | 0.0233-0.0233           |               3 |
| age_band        | MLP                 | 0.158 [0.096, 0.221]       | 0.171 (0.164-0.183)                   |                    0.0233 | 0.0233-0.0233           |               3 |
| diabetes_status | Logistic Regression | 0.026 [0.002, 0.084]       | 0.054 (0.050-0.061)                   |                    0.5249 | 0.2458-0.3123           |               2 |
| diabetes_status | MLP                 | 0.012 [0.001, 0.067]       | 0.025 (0.022-0.030)                   |                    0.7973 | 0.3920-0.4751           |               2 |

**Table 4. Intersectional fairness. Population: 8,524 patients, same design as Table 3. Track 1, Youden-calibrated threshold, the prespecified three-way scheme (12 subgroups).**

| Architecture        | Scheme                           | Non-private gap [95% CI]   | DP gap, mean (range)   | Best-performing subgroup (non-priv.)   | Worst-performing subgroup (non-priv.)   |   Stable groups / 12 |
|:--------------------|:---------------------------------|:---------------------------|:-----------------------|:---------------------------------------|:----------------------------------------|---------------------:|
| Logistic Regression | Sex x Age x Diabetes (12 groups) | 0.512 [0.415, 1.000]       | 0.522 (0.500-0.540)    | Male_<50_Diabetic                      | Male_60+_NonDiabetic                    |                   12 |
| MLP                 | Sex x Age x Diabetes (12 groups) | 0.420 [0.323, 0.989]       | 0.490 (0.474-0.500)    | Male_<50_Diabetic                      | Male_60+_NonDiabetic                    |                   12 |

**Table 5. Track 2 discrimination and calibration summary. Population: 8,524 patients, 25 folds, 5 replicates per configuration, averaged across both perturbation mechanisms and all 15 epsilon values (0.1-10.0). Track 2 (input-perturbation robustness), fixed 0.5 threshold, all four architectures.**

| Architecture       |   Mean ROC-AUC |   Mean PR-AUC |   Mean Brier |   Fixed-thresh. sensitivity |   Fixed-thresh. specificity |   Balanced accuracy |
|:-------------------|---------------:|--------------:|-------------:|----------------------------:|----------------------------:|--------------------:|
| LogisticRegression |          0.566 |         0.123 |        0.247 |                       0.062 |                       0.988 |               0.525 |
| MLP                |          0.48  |         0.071 |        0.188 |                       0.13  |                       0.862 |               0.496 |
| RandomForest       |          0.517 |         0.083 |        0.074 |                       0     |                       1     |               0.5   |
| SVM                |          0.495 |         0.079 |        0.069 |                       0.791 |                       0.221 |               0.506 |
