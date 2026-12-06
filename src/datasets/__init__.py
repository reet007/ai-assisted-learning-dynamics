"""Dataset verification, holdout anti-leakage guard, and synthetic CI fixture generation."""

from .acquisition_and_synthetic import (
    UPSTREAM_DATASETS_MANIFEST,
    DataLeakageGuardError,
    compute_file_sha256,
    generate_synthetic_cluster_rct,
    verify_holdout_access_allowed,
    verify_upstream_sha256_manifest,
)

__all__ = [
    "UPSTREAM_DATASETS_MANIFEST",
    "DataLeakageGuardError",
    "compute_file_sha256",
    "generate_synthetic_cluster_rct",
    "verify_holdout_access_allowed",
    "verify_upstream_sha256_manifest",
]
