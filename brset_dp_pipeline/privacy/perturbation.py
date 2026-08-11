"""Track 2: calibrated input-perturbation robustness analysis.

This is the corrected, relabeled successor to the legacy
src/dp/dp_engine_v2.inject_dp_noise (frozen legacy — see
docs/audit/current_methodology_audit.md Sec 3.4 and
docs/methodology/privacy_threat_model.md Sec 11). Per the task
instructions behind this remediation program: "Rename it throughout as
'calibrated input-perturbation robustness' unless a complete formal
local-DP proof is supplied." No such proof is supplied here, so this
module and everything downstream of it uses that name, never "DP-
trained model," and its results are never combined with a Track 1
privacy conclusion.

Three defects in the legacy mechanism are fixed here:

1. Sensitivity: the legacy code hardcoded sensitivity=1.0 for features
   standardized by a non-privately-fit StandardScaler (unbounded,
   arbitrary variance) -- an unjustified assumption. Here, features are
   scaled to [0, 1] using the SAME fixed, training-fold-independent
   bounds as Track 1 (brset_dp_pipeline.privacy.bounds), so
   sensitivity=1.0 is the actual declared range, not a default applied
   to data that was never bounded.
2. RNG seed reuse: the legacy code reconstructed each feature's noise
   mechanism with the SAME fixed random_state inside a per-feature loop
   (confirmed bug, see tests/unit/test_phase1_known_issues.py::
   test_inject_dp_noise_reuses_seed_across_features). Here, every
   (fold, architecture, target_epsilon, mechanism, feature, replicate)
   combination gets its own independently derived seed via
   derive_child_seed().
3. Composition: the legacy code split epsilon across features
   (per_feature_epsilon = epsilon / n_features, correct basic
   composition for epsilon) but passed the FULL delta to every one of
   the n_features independent Gaussian mechanisms -- the effective
   composed delta for the released feature vector was therefore
   n_features times the nominal delta, never reported. Here, delta is
   also split evenly across features (per_feature_delta = delta /
   n_features), so the released vector's TOTAL composed (epsilon,
   delta) under basic composition equals the requested
   (target_epsilon, target_delta) exactly, and both the total and the
   per-feature values are recorded.
"""

import hashlib

import numpy as np
from diffprivlib.mechanisms import GaussianAnalytic, Laplace

from brset_dp_pipeline.privacy.bounds import bounded_scale

SEED_MODULUS = 2**31 - 1


def derive_child_seed(master_seed: int, *key_parts) -> int:
    """Deterministic, independent child seed for a given key tuple.
    Same master_seed + same key_parts -> same seed, always; any
    difference in key_parts (fold, architecture, epsilon, mechanism,
    feature, replicate) -> a different seed. Hash-based rather than a
    fixed SeedSequence.spawn() order because callers need to look up a
    seed for an arbitrary (fold, feature, replicate, ...) combination
    without maintaining a predetermined spawn hierarchy."""
    payload = f"{master_seed}|" + "|".join(str(k) for k in key_parts)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % SEED_MODULUS


def inject_calibrated_perturbation(
    X: np.ndarray,
    feature_cols: list,
    target_epsilon: float,
    mechanism: str,
    master_seed: int,
    fold_id: str,
    architecture: str,
    replicate_idx: int,
    target_delta: float = 1e-5,
    bounds: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Bounds X to [0,1] per feature (fixed, fold-independent bounds --
    see brset_dp_pipeline.privacy.bounds), then adds independently
    seeded Laplace or Gaussian noise to each feature with
    sensitivity=1.0 (the true post-scaling range). Returns
    (X_noised, metadata) where metadata records every seed and
    mechanism parameter used."""
    if mechanism not in ("laplace", "gaussian"):
        raise ValueError(f"Unknown mechanism: {mechanism!r}")

    n_features = len(feature_cols)
    per_feature_epsilon = target_epsilon / n_features
    per_feature_delta = target_delta / n_features if mechanism == "gaussian" else 0.0

    X_bounded = bounded_scale(X, feature_cols, bounds)
    X_noised = X_bounded.copy()
    feature_seeds = {}

    for j, col in enumerate(feature_cols):
        seed = derive_child_seed(
            master_seed,
            fold_id,
            architecture,
            target_epsilon,
            mechanism,
            col,
            replicate_idx,
        )
        feature_seeds[col] = seed
        if mechanism == "laplace":
            mech = Laplace(
                epsilon=per_feature_epsilon, sensitivity=1.0, random_state=seed
            )
        else:
            # GaussianAnalytic (not the classic Gaussian mechanism): the
            # classic diffprivlib Gaussian mechanism refuses epsilon > 1
            # (its tail bound only holds there); GaussianAnalytic is the
            # exact analytic calibration valid for any epsilon > 0, which
            # per-feature epsilon can exceed with few features / large
            # target_epsilon. Numerically safer, not merely a workaround.
            mech = GaussianAnalytic(
                epsilon=per_feature_epsilon,
                delta=per_feature_delta,
                sensitivity=1.0,
                random_state=seed,
            )
        noise = np.array([mech.randomise(0.0) for _ in range(X_noised.shape[0])])
        X_noised[:, j] = X_bounded[:, j] + noise

    metadata = {
        "mechanism": mechanism,
        "target_epsilon": target_epsilon,
        "target_delta": target_delta if mechanism == "gaussian" else 0.0,
        "n_features": n_features,
        "per_feature_epsilon": per_feature_epsilon,
        "per_feature_delta": per_feature_delta,
        "composed_epsilon": per_feature_epsilon
        * n_features,  # == target_epsilon, reported for auditability
        "composed_delta": per_feature_delta
        * n_features,  # == target_delta, reported for auditability
        "sensitivity": 1.0,
        "master_seed": master_seed,
        "fold_id": fold_id,
        "architecture": architecture,
        "replicate_idx": replicate_idx,
        "feature_seeds": feature_seeds,
    }
    return X_noised, metadata
