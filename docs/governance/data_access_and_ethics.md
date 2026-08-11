# Data Access and Ethics

Documents BRSET's access requirements and ethics provenance as
reported by the dataset's own authors/publisher (Problem L). This is
not a legal determination of this repository's or its authors'
compliance obligations — it is a factual summary to inform reviewers
and downstream users, sourced and dated below.

## 1. Source and verification

The information in Sec 2 was retrieved directly from the dataset's
official PhysioNet listing on **2026-08-11**:
<https://physionet.org/content/brazilian-ophthalmological/>

**Note on the README's prior link:** the previous README pointed to
`https://physionet.org/content/brset/`, which returns HTTP 404 (not
found) as of this verification. The corrected URL above is used
throughout this repository going forward. This is a factual correction
to a broken reference, not a claim about the dataset's terms.

**Scope of this verification:** the PhysioNet listing page was
fetched and its stated metadata (title, version, citation, license
name, access requirements, ethics statement, publication date)
recorded below. The full legal text of the PhysioNet Credentialed
Health Data License 1.5.0 / Data Use Agreement 1.5.0 was **not**
independently read clause-by-clause as part of this remediation —
anyone relying on this document for a compliance decision should read
the DUA in full via the PhysioNet listing before doing so.

## 2. Dataset facts (as reported by PhysioNet / the dataset authors)

| Field | Value |
|---|---|
| Title | A Brazilian Multilabel Ophthalmological Dataset (BRSET) |
| Version | 1.0.2 |
| Publisher | PhysioNet |
| Publication / last-updated date | 2026-07-27 |
| Required citation | Nakayama, L. F., Goncalves, M., Zago Ribeiro, L., Santos, H., Ferraz, D., Malerbi, F., Celi, L. A., & Regatieri, C. (2026). *A Brazilian Multilabel Ophthalmological Dataset (BRSET)* (version 1.0.2). PhysioNet. |
| Licence / Data Use Agreement | PhysioNet Credentialed Health Data License 1.5.0, under the PhysioNet Credentialed Health Data Use Agreement 1.5.0 |
| Access requirement | **Credentialed access required.** Users must be PhysioNet-credentialed, complete CITI "Data or Specimens Only Research" training, and sign the Data Use Agreement before download. |
| Original ethics approval (as reported by dataset authors) | Approved by the São Paulo Federal University (UNIFESP) institutional review board, CAAE 33842220.7.0000.5505. Individual patient consent was waived by that IRB; images were anonymized with identifiable information removed prior to release. |

**This dataset is not "publicly available" in the open-access sense.**
It requires credentialed access, training completion, and a signed DUA
— this repository's documentation (README, this file) must not
describe it as simply "public."

## 3. This repository's data handling

- `data/`, `databases/`, `backups/` are git-ignored at the repository
  root (verified with `git check-ignore`, `.gitignore` anchored to
  `/data/`, `/databases/`, `/backups/` since Phase 1 — see
  `docs/audit/remediation_plan.md` "Repository engineering").
- No BRSET row-level data, derived database file, or reversible
  patient identifier has been committed to git at any point in this
  remediation — verified by the repository scan in Sec 5.
- `patient_group_id` (`brset_dp_pipeline/data/patient_group_id.py`) is
  a salted HMAC-SHA256 hash of the raw `patient_id`, used only for
  grouping/fold-assignment, never as a feature (enforced by
  `brset_dp_pipeline/data/feature_provenance.assert_no_leakage`) and
  never exported outside the local analysis environment.
- Synthetic fixtures used throughout `tests/` (`tests/fixtures/
  synthetic_brset.py`) contain no real patient data — every value is
  drawn from a `numpy` random generator.

## 4. Whether this analysis required institutional review

**This document does not make a legal determination.** The dataset's
own IRB approval (Sec 2) covers the original data collection and
release; whether a *secondary analysis* using this repository's
pipeline requires separate institutional review is an institution-
and jurisdiction-specific determination that depends on factors this
repository cannot assess (e.g. the analyst's institutional
affiliation, local human-subjects-research policy for secondary use of
de-identified, credentialed-access data). Authors and users of this
repository should consult their own institution's IRB/ethics office
before treating results as ready for publication or clinical
discussion, rather than relying on this document as clearance.

## 5. Repository scan for data/secrets/credentials

Run as part of this remediation (2026-08-11) and re-run in CI (Phase
7 CI workflow, `synthetic-and-scan` job):

```bash
git ls-files | grep -iE '\.(db|sqlite|sqlite3)$'          # databases
git ls-files | grep -iE '\.(key|pem|p12|pfx)$'             # keys
git ls-files -- 'data/*' 'databases/*' 'backups/*'          # data dirs
git log --all --full-history -- '*.db' '*.key' 'data/*'     # historical commits
```

Result at time of writing: no matches for any of the above in the
tracked file list or git history of the `methodology-v2` branch.
`config/.encryption_key` is git-ignored (`.gitignore` line
`config/.encryption_key`) and was never committed.

## 6. Pre-commit protection

`.pre-commit-config.yaml` (added in Phase 7) runs a local hook
(`scripts/check_no_data_or_secrets.py`) before every commit that
blocks: files under `data/`, `databases/`, `backups/`; files matching
`*.db`, `*.sqlite*`, `*.key`, `*.pem`; and any file whose path or
content trips a basic high-entropy/credential-pattern check. This is a
defense-in-depth measure alongside `.gitignore`, not a replacement for
it — `.gitignore` prevents untracked files from being staged at all,
while the pre-commit hook catches the case where a file was explicitly
`git add -f`'d despite being ignored.
