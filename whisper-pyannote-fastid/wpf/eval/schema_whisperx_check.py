"""Thin alias kept for the C3/C4 tests: the validator now lives in :mod:`wpf.eval.schema`.

    from wpf.eval.schema_whisperx_check import validate_sdr_file   # == wpf.eval.schema.validate_sdr_file
"""

from __future__ import annotations

from wpf.eval.schema import (  # noqa: F401  (re-exports)
    BASELINE_IDS,
    END_TOLERANCE_S,
    MODES,
    OURS_IDS,
    REGIST_MODES,
    SYSTEM_IDS,
    TIMING_KEYS,
    TOP_KEYS,
    load_sdr,
    validate_identification,
    validate_rttm,
    validate_sdr,
    validate_sdr_file,
)

__all__ = [
    "BASELINE_IDS", "END_TOLERANCE_S", "MODES", "OURS_IDS", "REGIST_MODES", "SYSTEM_IDS", "TIMING_KEYS",
    "TOP_KEYS", "load_sdr", "validate_identification", "validate_rttm", "validate_sdr", "validate_sdr_file",
]
