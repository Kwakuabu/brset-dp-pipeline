"""Non-reversible patient grouping identifier.

Used ONLY for grouping, deduplication, fold assignment, auditing, and
privacy-unit definition -- never as a predictive feature. Enforcement of
that boundary lives in feature_provenance.assert_no_leakage(), which
treats every GROUPING_ONLY-status column (including this one) as
forbidden in any feature matrix.

Threat model note (documented, not silently assumed): BRSET's patient_id
is a small-integer identifier (~1..8500 in the current dataset). A plain
unsalted hash of a small identifier space is reversible by brute force
regardless of the hash function used. HMAC with a project-secret salt
(never committed) closes that gap as long as the salt itself stays
secret; this is a materially stronger guarantee than the legacy
unsalted sha256 truncation in src/security/security.py
(EncryptionManager.hash_identifier), which this module intentionally
does not reuse. See docs/methodology/patient_unit_definition.md.
"""

import hashlib
import hmac
import os

_DEFAULT_SALT_ENV_VAR = "BRSET_PATIENT_GROUP_ID_SALT"
_FALLBACK_SALT = (
    "brset-dp-pipeline-methodology-v2-default-salt-DO-NOT-USE-IN-PRODUCTION"
)


def _resolve_salt(salt: str | None) -> str:
    if salt is not None:
        return salt
    env_salt = os.environ.get(_DEFAULT_SALT_ENV_VAR)
    if env_salt:
        return env_salt
    return _FALLBACK_SALT


def compute_patient_group_id(
    patient_id, salt: str | None = None, length: int = 16
) -> str:
    """Deterministic, non-reversible (given a secret salt) patient
    grouping identifier. Same patient_id + same salt -> same id, always;
    different patient_id -> different id (collision probability
    negligible at BRSET's scale for length>=16 hex chars)."""
    resolved_salt = _resolve_salt(salt)
    digest = hmac.new(
        resolved_salt.encode("utf-8"),
        str(patient_id).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest[:length]


def compute_patient_group_id_series(
    patient_ids, salt: str | None = None, length: int = 16
):
    """Vectorised convenience wrapper for a pandas Series / iterable of
    patient_id values."""
    return [
        compute_patient_group_id(pid, salt=salt, length=length) for pid in patient_ids
    ]
