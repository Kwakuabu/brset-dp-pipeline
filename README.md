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

### Experiment A — Privacy-Utility Tradeoff

| ε | DR Binary F1 | Utility Loss | Diabetes F1 | Utility Loss |
|---|---|---|---|---|
| Baseline | 0.9983 | — | 0.5997 | — |
| 0.1 | 0.8014 | 19.7% | 0.4634 | 22.7% |
| 0.5 | 0.8945 | 10.4% | 0.5799 | 3.3% |
| 1.0 | 0.9220 | 7.6% | 0.5975 | 0.4% |
| 2.0 | 0.9696 | 2.9% | 0.5972 | 0.4% |
| 5.0 | 0.9983 | 0.0% | 0.5970 | 0.5% |

**Recommended operating point: ε = 2.0** (2.9% utility loss, meaningful privacy guarantee)

### Experiment B — Laplace vs Gaussian

Laplace mechanism consistently outperforms Gaussian across all ε levels tested,
with F1 advantage ranging from 3.0 to 7.3 percentage points.

### Experiment C — Subgroup Fairness

Fairness gap at ε=0.1: **0.344** (34.4pp between best and worst subgroup).
Gap collapses to 0.003 at ε=10.0. Diabetic and under-50 patients most affected
at tight privacy budgets — consistent with Bagdasaryan et al. (2019).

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
