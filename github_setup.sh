#!/bin/bash
# ============================================================
#  BRSET Pipeline — GitHub Setup Script
#  Run from inside your project folder:
#    cd ~/Documents/brset_pipeline
#    bash github_setup.sh
# ============================================================

set -e  # Exit immediately on any error

# ── Colours ──────────────────────────────────────────────────
GREEN='\033[0;32m'
TEAL='\033[0;36m'
AMBER='\033[0;33m'
RED='\033[0;31m'
BOLD='\033[1m'
NC='\033[0m'

info()  { echo -e "${TEAL}[INFO]${NC}  $1"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $1"; }
warn()  { echo -e "${AMBER}[WARN]${NC}  $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }
step()  { echo -e "\n${BOLD}── $1 ──────────────────────────────────────────${NC}"; }

# ── Prompt helpers ────────────────────────────────────────────
ask() {
  echo -ne "${TEAL}[INPUT]${NC} $1: "
  read -r REPLY
  echo "$REPLY"
}

confirm() {
  echo -ne "${AMBER}[CONFIRM]${NC} $1 (y/n): "
  read -r YN
  [[ "$YN" =~ ^[Yy]$ ]]
}

# ============================================================
echo ""
echo -e "${BOLD}╔════════════════════════════════════════════════════╗${NC}"
echo -e "${BOLD}║   BRSET Pipeline — GitHub Setup                    ║${NC}"
echo -e "${BOLD}╚════════════════════════════════════════════════════╝${NC}"
echo ""

# ── Step 0: Verify we are in the right directory ─────────────
step "Step 0: Verifying project directory"

if [[ ! -f "pipeline.py" ]]; then
  error "pipeline.py not found. Please run this script from inside your brset_pipeline folder.\n  cd ~/Documents/brset_pipeline && bash github_setup.sh"
fi
ok "Found pipeline.py — correct directory confirmed"

PROJECT_DIR=$(pwd)
info "Project directory: $PROJECT_DIR"

# ── Step 1: Safety check — make sure patient data won't leak ─
step "Step 1: Patient data safety check"

DANGEROUS_FILES=()
[[ -f "data/labels_brset.csv" ]]        && DANGEROUS_FILES+=("data/labels_brset.csv")
[[ -d "databases" ]]                    && DANGEROUS_FILES+=("databases/")
[[ -f "config/.encryption_key" ]]       && DANGEROUS_FILES+=("config/.encryption_key")
[[ -f "config/.encryption_key.wrapped" ]] && DANGEROUS_FILES+=("config/.encryption_key.wrapped")

if [[ ${#DANGEROUS_FILES[@]} -gt 0 ]]; then
  warn "The following sensitive files/folders exist and must NOT be pushed to GitHub:"
  for f in "${DANGEROUS_FILES[@]}"; do
    echo -e "   ${RED}✗${NC}  $f"
  done
  echo ""
  info "These will be added to .gitignore and kept off GitHub."
else
  ok "No sensitive files detected"
fi

# ── Step 2: Create .gitignore ─────────────────────────────────
step "Step 2: Creating .gitignore"

cat > .gitignore << 'EOF'
# ── Patient data — NEVER commit ──────────────────────────────
data/
databases/

# ── Encryption keys ───────────────────────────────────────────
config/.encryption_key
config/.encryption_key.wrapped
.env
*.key
*.pem

# ── Logs ──────────────────────────────────────────────────────
logs/

# ── Python ────────────────────────────────────────────────────
__pycache__/
*.py[cod]
*$py.class
*.so
.venv/
venv/
env/
.Python
build/
dist/
*.egg-info/
.eggs/

# ── macOS ─────────────────────────────────────────────────────
.DS_Store
.AppleDouble
.LSOverride
._*

# ── IDE ───────────────────────────────────────────────────────
.vscode/
.idea/
*.swp
*.swo

# ── Jupyter ───────────────────────────────────────────────────
.ipynb_checkpoints/
*.ipynb

# ── Test artifacts ────────────────────────────────────────────
.pytest_cache/
htmlcov/
.coverage
EOF

ok ".gitignore created"

# Verify dangerous files are covered
for f in "data/" "databases/" "config/.encryption_key"; do
  if git check-ignore -q "$f" 2>/dev/null; then
    ok "$f is protected by .gitignore"
  else
    warn "$f may not be fully ignored — double-check before pushing"
  fi
done

# ── Step 3: Create README.md ──────────────────────────────────
step "Step 3: Creating README.md"

GH_USERNAME=$(ask "Your GitHub username")
REPO_NAME=$(ask "Repository name (e.g. brset-dp-pipeline)")
AUTHOR_NAME=$(ask "Your full name (for README attribution)")

cat > README.md << EOF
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

\`\`\`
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
\`\`\`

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

\`\`\`bash
git clone https://github.com/${GH_USERNAME}/${REPO_NAME}.git
cd ${REPO_NAME}
pip install -r requirements.txt
\`\`\`

Obtain the BRSET dataset via PhysioNet (PhysioNet credentialing required):
https://physionet.org/content/brset/

\`\`\`bash
cp /path/to/labels_brset.csv data/

# Optional: activate envelope encryption
export BRSET_MASTER_KEY="your-32-char-passphrase"

# Run full pipeline
python3 pipeline.py --mode full --epsilon 1.0 --experiment-id run_001

# Start dashboard
python3 dashboard.py
# Open http://localhost:5000
\`\`\`

---

## Project Structure

\`\`\`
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
\`\`\`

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

**Author:** ${AUTHOR_NAME}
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
EOF

ok "README.md created"

# ── Step 4: Create LICENSE ────────────────────────────────────
step "Step 4: Creating LICENSE"

YEAR=$(date +%Y)

cat > LICENSE << EOF
MIT License

Copyright (c) ${YEAR} ${AUTHOR_NAME}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

───────────────────────────────────────────────────────────────────────────────
DATA NOTICE

This repository contains no patient data. The BRSET dataset used in this
research must be obtained independently via PhysioNet with appropriate
credentialing: https://physionet.org/content/brset/

Users are responsible for complying with all applicable data use agreements,
institutional ethics requirements, and data protection regulations (HIPAA,
GDPR, etc.) when using this pipeline with clinical data.
EOF

ok "LICENSE created"

# ── Step 5: Initialise Git ────────────────────────────────────
step "Step 5: Initialising Git repository"

if [[ -d ".git" ]]; then
  warn ".git already exists — skipping git init"
else
  git init
  ok "Git repository initialised"
fi

# Set default branch to main
git checkout -b main 2>/dev/null || git checkout main 2>/dev/null || true

# Configure git identity if not set
GIT_EMAIL=$(git config --global user.email 2>/dev/null || echo "")
GIT_NAME=$(git config --global user.name 2>/dev/null || echo "")

if [[ -z "$GIT_EMAIL" ]]; then
  GIT_EMAIL=$(ask "Your git email address")
  git config --global user.email "$GIT_EMAIL"
fi
if [[ -z "$GIT_NAME" ]]; then
  git config --global user.name "$AUTHOR_NAME"
fi

ok "Git identity: $AUTHOR_NAME <$GIT_EMAIL>"

# ── Step 6: Stage and verify ──────────────────────────────────
step "Step 6: Staging files (safety verification)"

git add .

# Critical safety check — make sure no patient data is staged
STAGED_DANGEROUS=()
git diff --cached --name-only | grep -E "^data/|^databases/|\.encryption_key|labels_brset" | while read -r f; do
  STAGED_DANGEROUS+=("$f")
  echo -e "   ${RED}DANGER: $f is staged — removing${NC}"
  git reset HEAD "$f" 2>/dev/null || true
done

# Double check
if git diff --cached --name-only | grep -qE "^data/|^databases/|\.encryption_key|labels_brset"; then
  error "Patient data or encryption keys are staged. Aborting for safety."
fi

ok "Safety check passed — no patient data staged"

# Show what will be committed
echo ""
info "Files to be committed:"
git diff --cached --name-only | head -40 | while read -r f; do
  echo -e "   ${GREEN}+${NC}  $f"
done
STAGED_COUNT=$(git diff --cached --name-only | wc -l | tr -d ' ')
echo ""
info "Total: $STAGED_COUNT files"

# ── Step 7: First commit ──────────────────────────────────────
step "Step 7: Creating initial commit"

git commit -m "Initial commit: BRSET secure ETL pipeline with differential privacy

- Fernet encryption + envelope key wrapping (PBKDF2-HMAC-SHA256)
- Incremental loading with SHA-256 row fingerprinting
- Full data lineage tracking (HIPAA/ISO 27799 aligned)
- Checkpoint/retry with exponential backoff
- Business rule validation with range checks
- Laplace + Gaussian DP mechanisms
- Subgroup fairness analysis (Bagdasaryan et al. 2019)
- Privacy budget ledger with architectural ML gating
- Data drift detection (chi-square + KS tests)
- Desktop/email alerting system
- Flask live dashboard with SSE log streaming
- SQLite WAL mode for concurrent access

Experimental results: DR binary F1=0.9983 baseline, ε=2.0 recommended
operating point (2.9% utility loss). Fairness gap 0.344 at ε=0.1.
Best MSc Research in Machine Learning Award 2025."

ok "Initial commit created"

# ── Step 8: Push to GitHub ────────────────────────────────────
step "Step 8: Pushing to GitHub"

echo ""
info "Before continuing, create an empty repository on GitHub:"
echo "   1. Go to https://github.com/new"
echo "   2. Repository name: ${REPO_NAME}"
echo "   3. Set to Public or Private (your choice)"
echo "   4. Do NOT initialise with README, .gitignore, or license"
echo "      (we already have all of these)"
echo ""

if confirm "Have you created the empty GitHub repository?"; then
  REMOTE_URL="https://github.com/${GH_USERNAME}/${REPO_NAME}.git"
  info "Setting remote to: $REMOTE_URL"

  # Remove existing remote if present
  git remote remove origin 2>/dev/null || true
  git remote add origin "$REMOTE_URL"

  info "Pushing to GitHub..."
  if git push -u origin main; then
    echo ""
    echo -e "${GREEN}${BOLD}╔════════════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}${BOLD}║   SUCCESS — Pipeline is live on GitHub             ║${NC}"
    echo -e "${GREEN}${BOLD}╚════════════════════════════════════════════════════╝${NC}"
    echo ""
    ok "Repository URL: https://github.com/${GH_USERNAME}/${REPO_NAME}"
    echo ""
  else
    warn "Push failed. This is usually an authentication issue."
    echo ""
    echo "  To fix, generate a Personal Access Token on GitHub:"
    echo "  https://github.com/settings/tokens/new"
    echo "  → Tick 'repo' scope → Copy the token"
    echo ""
    echo "  Then run:"
    echo "  git remote set-url origin https://${GH_USERNAME}:<TOKEN>@github.com/${GH_USERNAME}/${REPO_NAME}.git"
    echo "  git push -u origin main"
  fi
else
  echo ""
  info "No problem. When you're ready, run:"
  echo ""
  echo "  git remote add origin https://github.com/${GH_USERNAME}/${REPO_NAME}.git"
  echo "  git push -u origin main"
fi

# ── Summary ───────────────────────────────────────────────────
echo ""
step "Summary"
echo ""
echo -e "  ${GREEN}✓${NC}  .gitignore          — patient data + keys protected"
echo -e "  ${GREEN}✓${NC}  README.md           — full documentation with results"
echo -e "  ${GREEN}✓${NC}  LICENSE             — MIT + data notice"
echo -e "  ${GREEN}✓${NC}  git init + commit   — repository ready"
echo -e "  ${GREEN}✓${NC}  Safety check        — no patient data in history"
echo ""
echo -e "  ${TEAL}Repository:${NC} https://github.com/${GH_USERNAME}/${REPO_NAME}"
echo ""
echo -e "  ${AMBER}Reminder:${NC} data/ and databases/ are local only."
echo -e "           Your CSV and patient records never left this machine."
echo ""