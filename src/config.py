"""Configuration dataclasses and defaults for experiments."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Literal
import copy


@dataclass
class PreprocessConfig:
    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 40.0
    filter_order: int = 4
    fs_hz: float = 128.0  # from record; validated against header
    window_seconds: float = 30.0
    window_position: str = "end"  # 'end' of record
    channel: str = "ECG0"  # or ECG1


@dataclass
class RPeakConfig:
    method: str = "pan_tompkins"  # 'pan_tompkins' or 'qrs_annotation'
    min_rr_sec: float = 0.25  # refractory
    max_rr_sec: float = 2.5


@dataclass
class PWaveConfig:
    wavelet: str = "db4"
    dwt_level: int = 5
    # P-wave search window relative to R peak (seconds)
    p_search_pre_r_start_sec: float = 0.28
    p_search_pre_r_end_sec: float = 0.06
    # minimum samples required to consider a P-wave detected
    min_p_samples: int = 4
    # amplitude extraction: mean absolute amplitude of isolated P-wave in window
    amplitude_stat: str = "mean_abs"  # mean_abs


@dataclass
class FeatureConfig:
    features: List[str] = field(default_factory=lambda: ["p_amplitude_mean", "p_spectral_ratio_10_15", "rr_kurtosis"])
    kurtosis_type: str = "fisher_excess"  # 'fisher_excess' or 'pearson'
    # spectral ratio: band 10-15 Hz over total (0 to Nyquist)
    spectral_band_low_hz: float = 10.0
    spectral_band_high_hz: float = 15.0
    spectral_total_low_hz: float = 0.0
    spectral_total_high_hz: float = 64.0  # up to Nyquist at 128Hz
    # behavior when detection fails
    on_detection_failure: str = "exclude_sample"  # exclude_sample; never silently zero-fill


@dataclass
class FCMConfig:
    n_clusters: int = 4
    m: float = 2.0
    tolerance: float = 1e-5
    max_iter: int = 1000
    seed: int = 42
    # cluster selection experiment
    cluster_candidates: List[int] = field(default_factory=lambda: [2, 3, 4, 5, 6])
    run_cluster_selection: bool = True


@dataclass
class ANFISConfig:
    n_rules: int = 4  # tied to n_clusters
    mf_type: str = "gaussian"
    tsk_order: int = 1
    and_operator: str = "product"
    lse_lambda: float = 1e-4
    max_epochs: int = 100
    learning_rate: float = 0.01
    target_low: float = 0.0
    target_high: float = 1.0
    loss: str = "mse"
    # Gaussian init
    sigma_min: float = 0.05
    # training stability
    firing_strength_eps: float = 1e-9
    clip_output: bool = False  # if True, clip to [0,1] for presentation only; raw stored
    classification_threshold: float = 0.5
    seed: int = 42


@dataclass
class SplitConfig:
    strategy: str = "StratifiedGroupKFold"
    n_splits: int = 5
    shuffle: bool = True
    seed: int = 42
    group_by: str = "subject_id"  # p01..p25


@dataclass
class ExperimentConfig:
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    rpeak: RPeakConfig = field(default_factory=RPeakConfig)
    pwave: PWaveConfig = field(default_factory=PWaveConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    fcm: FCMConfig = field(default_factory=FCMConfig)
    anfis: ANFISConfig = field(default_factory=ANFISConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    # data selection
    dataset_dir: str = ""
    include_groups: List[str] = field(default_factory=lambda: ["p"])
    exclude_continuation: bool = True
    exclude_test_records: bool = True
    exclude_control_records_from_main: bool = True
    # baselines
    run_baselines: bool = True
    baseline_models: List[str] = field(default_factory=lambda: ["majority", "logistic_regression"])

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ExperimentConfig":
        cfg = ExperimentConfig()
        for k, v in d.items():
            if hasattr(cfg, k) and isinstance(v, dict):
                setattr(cfg, k, type(getattr(cfg, k))(**{kk: vv for kk, vv in v.items() if kk in type(getattr(cfg, k))().__dataclass_fields__}))
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
        # keep n_rules in sync with n_clusters by default if not explicitly different
        return cfg
