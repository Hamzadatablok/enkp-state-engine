"""
ENKP State Engine
=================

Probabilistic hidden-state estimation for wearable biosignals.

A compact, transparent demonstration of the mathematics behind consumer
health wearables (Oura / Whoop / Apple Health): inferring a hidden
physiological state from noisy proxy signals, with personal-baseline
normalization, Hidden Markov phase tracking, and Bayesian uncertainty.

Part of the ENKP / NCWP research programme (H. El Ouahdani).
"""
from .bayesian_recovery import BayesianRecoveryModel, build_recovery_target
from .hmm import GaussianHMM
from .metrics import interval_coverage, phase_agreement
from .logs import DailyLog, read_daily_log_csv
from .quality import DataQualityError, QualityReport, check_quality
from .normalization import (
    PersonalNormalizer,
    delta_from_baseline,
    ewma_baseline,
    personal_zscore,
    rolling_baseline,
)
from .pipeline import DayEstimate, StateEstimationPipeline
from .signals import (
    PHASES,
    SubjectProfile,
    generate_cohort,
    generate_hand_logged,
    generate_subject,
    impute_missing,
    smooth,
    stack_features,
)

__version__ = "0.3.0"
__all__ = [
    "GaussianHMM",
    "PHASES",
    "BayesianRecoveryModel",
    "build_recovery_target",
    "PersonalNormalizer",
    "rolling_baseline",
    "ewma_baseline",
    "delta_from_baseline",
    "personal_zscore",
    "StateEstimationPipeline",
    "DayEstimate",
    "phase_agreement",
    "interval_coverage",
    "check_quality",
    "QualityReport",
    "DataQualityError",
    "read_daily_log_csv",
    "DailyLog",
    "generate_hand_logged",
    "SubjectProfile",
    "generate_subject",
    "generate_cohort",
    "impute_missing",
    "smooth",
    "stack_features",
]
