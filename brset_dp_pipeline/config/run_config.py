"""Resolved run configuration and deterministic run identifier.

Repository engineering requirements: "Add a deterministic run
identifier based on configuration plus code commit" and "Save the
resolved configuration beside every run." privacy_track is deliberately
a free string here rather than an enum tied to Phase 4/5 internals,
which don't exist yet -- Phase 3 only needs "none" (the harness
baseline, no privacy mechanism applied).
"""
import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RunConfig:
    privacy_track: str          # "none" | "track1_formal_dp" | "track2_perturbation"
    feature_set: str            # brset_dp_pipeline.data.feature_provenance named set
    model_architecture: str
    n_splits: int
    n_repeats: int
    random_seed: int
    target_column: str = "DR_binary_patient"

    def to_dict(self) -> dict:
        return asdict(self)


def compute_run_id(config: RunConfig, git_commit: str | None) -> str:
    payload = json.dumps({**config.to_dict(), "git_commit": git_commit}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
