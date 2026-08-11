# BRSET Secure ETL + Differential Privacy Pipeline

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research-orange)](README.md)

A production-grade, privacy-preserving ETL pipeline for ophthalmological
retinal image data with differential privacy enforcement, designed for
hospital-grade healthcare cybersecurity research.

---

## Overview

Built on the BRSET dataset (16,266 retinal images, Brazilian Multilabel
Ophthalmological Dataset), this pipeline implements a full data engineering
stack with privacy-by-design architecture suitable for clinical deployment.

### Pipeline Architecture

```
labels_brset.csv
      ↓
[1] Extract     — Schema validation, business rule checks, Fernet encryption,
                  row fingerprinting for incremental loading
      ↓
[2] Transform   — 8-step transformation: standardisation, comorbidity parsing,
                  stratified imputation, quality filtering, feature engineering,
                  de-identification, sensitivity computation
      ↓
[3] Load        — DP-gated ML feature layer; ML training blocked unless
                  privacy budget approved
      ↓
[4] DP Experiments — Laplace/Gaussian mechanisms, privacy-utility tradeoff,
                     subgroup fairness analysis (Bagdasaryan et al. 2019)
```

---

## Key Features

| Feature | Implementation |
|---|---|
| **Encryption at rest** | Fernet symmetric encryption on 5 sensitive columns |
| **Envelope encryption** | PBKDF2-HMAC-SHA256 key wrapping via env var (simulated KMS) |
| **Incremental loading** | SHA-256 row fingerprinting — only changed rows reprocessed |
| **Data lineage** | Full row provenance from CSV line → analytics DB |
| **Checkpoint/retry** | Exponential backoff, resume from last completed step |
| **Business rule validation** | Range checks, allowed-value checks, nullability enforcement |
| **Privacy budget ledger** | Architectural DP gate — ML layer blocked when budget exceeded |
| **Subgroup fairness** | Disparate impact analysis across sex, age, diabetes status |
| **Drift detection** | Chi-square (categorical) + KS test (numeric) with baseline comparison |
| **Alerting** | Desktop notifications + email (optional SMTP) + audit DB |
| **Live dashboard** | Flask web UI with real-time log streaming |
| **Concurrent access** | SQLite WAL mode for safe multi-reader access |

---

## Experimental Results

Four classifiers (Logistic Regression, Random Forest, SVM, MLP) were evaluated
under Laplace and Gaussian DP across 15 ε levels (0.1–10.0) with 5×5 repeated
stratified k-fold cross-validation and 2,000-resample bootstrap 95% CIs.

### Experiment A — Privacy-Utility Tradeoff (DR binary detection, Laplace)

| ε | MLP F1 [95% CI] | MLP Util. Loss | LR F1 | LR Util. Loss |
|---|---|---|---|---|
| Baseline | 0.7522 | — | 0.6856 | — |
| 0.1 | 0.4829 [0.4821, 0.4841] | 35.8% | 0.6857 | <0.1% |
| 0.5 | 0.6089 [0.5777, 0.6387] | 19.1% | 0.6855 | <0.1% |
| 1.0 | 0.6617 [0.6400, 0.6821] | 12.0% | 0.6856 | <0.1% |
| 2.0 | 0.6957 [0.6796, 0.7103] | 7.5% | 0.6856 | <0.1% |
| 5.0 | 0.7187 [0.6987, 0.7344] | 4.5% | 0.6857 | <0.1% |
| 10.0 | 0.7488 [0.7400, 0.7578] | 0.5% | 0.6856 | <0.1% |

**Recommended operating point: ε = 2.0** — MLP retains AUC=0.9320 (7.5% F1 loss);
Logistic Regression is mechanism-agnostic with near-zero utility loss at all budgets.

### Experiment B — Laplace vs Gaussian (DR binary, 4 models × 15 ε = 60 comparisons)

Laplace outperformed Gaussian in **34 of 60** comparisons (57%, Wilcoxon p<0.05),
with large effect sizes for MLP (Cohen's d=3.47 at ε=1.0) and SVM (d=3.17 at ε=0.5).
Gaussian outperformed Laplace for SVM at intermediate budgets (ε=1.5–3.0; d up to 5.46),
indicating SVM's decision boundary is sensitive to noise distribution in this range.
Logistic Regression showed no significant difference between mechanisms at any ε level.

### Experiment C — Subgroup Fairness (6 demographic groups)

Fairness gap (max − min subgroup F1) at baseline: **0.3182**
(Male Diabetic F1=0.8734 vs Female Non-Diabetic F1=0.5552).

The gap is **structurally invariant** across all 15 ε levels:
0.3174 at ε=0.1 → 0.3176 at ε=10.0 (Δ=0.0002, within bootstrap CI bounds).

This **directly contradicts** Bagdasaryan et al. (2019) for classical ML on structured
clinical data: DP noise does not amplify demographic performance disparities here.
The gap is structural (driven by near-zero DR prevalence in Female Non-Diabetic patients)
and cannot be remediated by privacy budget adjustment alone.

---

## Installation

```bash
git clone https://github.com/[0;36m[INPUT][0m Your GitHub username: Kwakuabu/[0;36m[INPUT][0m Repository name (e.g. brset-dp-pipeline): .git
cd [0;36m[INPUT][0m Repository name (e.g. brset-dp-pipeline): 
pip install -r requirements.txt
```

Obtain the BRSET dataset via PhysioNet (PhysioNet credentialing required):
https://physionet.org/content/brset/

```bash
cp /path/to/labels_brset.csv data/

# Optional: activate envelope encryption
export BRSET_MASTER_KEY="your-32-char-passphrase"

# Run full pipeline
python3 pipeline.py --mode full --epsilon 1.0 --experiment-id run_001

# Start dashboard
python3 dashboard.py
# Open http://localhost:5000
```

---

## Project Structure

```
brset_pipeline/
├── pipeline.py                    # CLI orchestrator
├── dashboard.py                   # Flask web dashboard
├── config/config.py               # Centralised configuration
├── src/
│   ├── security/security.py       # Encryption, audit trail, budget ledger
│   ├── extract/extractor.py       # CSV → source DB (encrypted, incremental)
│   ├── transform/transformer.py   # 8-step transformation pipeline
│   ├── load/loader.py             # DP-gated analytics loader
│   ├── dp/dp_engine.py            # DP mechanisms + experiments
│   ├── analytics/analytics.py     # Query interface
│   ├── validation/validator.py    # Business rule validation
│   ├── checkpoint/checkpoint.py   # Checkpoint and retry logic
│   ├── alerts/alerter.py          # Desktop + email alerting
│   └── drift/drift_detector.py    # Statistical drift detection
└── requirements.txt
```

---

## Security Notes

- Patient data (CSV + databases) is excluded from this repository via .gitignore
- The BRSET dataset must be obtained independently via PhysioNet
- Encryption keys are never committed — generate fresh keys on each deployment
- For production deployment, replace file-based key storage with AWS KMS or HashiCorp Vault

---

## Research Context

Developed as part of MSc research in Cybersecurity and Digital Forensics at
Wisconsin International University College. Associated with the thesis:
*"Privacy-Preserving Machine Learning Framework for EMR Threat Detection"*

**Author:** [0;36m[INPUT][0m Your full name (for README attribution): 
**Award:** Best MSc Research in Machine Learning, 2025
**Institution:** Wisconsin International University College / 37 Military Hospital, Ghana Armed Forces

---

## References

- Dwork, C. & Roth, A. (2014). The Algorithmic Foundations of Differential Privacy.
- Bagdasaryan, E. et al. (2019). Differential Privacy Has Disparate Impact on Model Accuracy.
- Mironov, I. (2017). Rényi Differential Privacy of the Sampled Gaussian Mechanism.
- Nakayama, L.F. et al. (2022). BRSET: A Brazilian Multilabel Ophthalmological Dataset.

---

## License

MIT License — code only. Data not included. See LICENSE for details.
