"""Feature extraction for the 30-second window."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import kurtosis as scipy_kurtosis

from .signal_processing import (
    bandpass_filter,
    detect_r_peaks_pan_tompkins,
    detect_r_peaks_from_annotation,
    compute_rr_intervals,
    isolate_p_wave_windows,
    dwt_subband,
)


def p_amplitude_mean(signal_window: np.ndarray, p_windows: List[Dict], dwt_signal: Optional[np.ndarray] = None) -> Tuple[Optional[float], Dict]:
    """Mean absolute amplitude of detected P-wave segments.

    Uses the DWT-reconstructed signal if provided, else filtered signal.
    """
    src = dwt_signal if dwt_signal is not None else signal_window
    vals = []
    used = 0
    for w in p_windows:
        if not w.get("valid"):
            continue
        s, e = int(w["p_start"]), int(w["p_end"])
        seg = src[s:e]
        if len(seg) == 0:
            continue
        vals.append(float(np.mean(np.abs(seg))))
        used += 1
    if not vals:
        return None, {"name": "p_amplitude_mean", "n_p_windows_used": 0, "status": "missing_no_valid_p_window"}
    return float(np.mean(vals)), {"name": "p_amplitude_mean", "n_p_windows_used": used, "status": "ok", "unit": "mV (signal units)"}


def p_spectral_ratio(signal_window: np.ndarray, p_windows: List[Dict], fs: float,
                     band_low: float = 10.0, band_high: float = 15.0,
                     total_low: float = 0.0, total_high: Optional[float] = None,
                     dwt_signal: Optional[np.ndarray] = None) -> Tuple[Optional[float], Dict]:
    """Ratio of P-wave spectral energy in [10,15] Hz to total [0,Nyquist/total_high]."""
    src = dwt_signal if dwt_signal is not None else signal_window
    if total_high is None:
        total_high = fs / 2.0
    segments = []
    for w in p_windows:
        if not w.get("valid"):
            continue
        s, e = int(w["p_start"]), int(w["p_end"])
        seg = src[s:e]
        if len(seg) >= 4 and np.all(np.isfinite(seg)):
            segments.append(seg.astype(float))
    if not segments:
        return None, {"name": "p_spectral_ratio_10_15", "status": "missing_no_valid_p_window", "n_p_windows_used": 0}
    # concatenate P-wave segments for spectral estimate
    concat = np.concatenate(segments)
    n = len(concat)
    # DFT
    fft = np.fft.rfft(concat)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    power = (np.abs(fft) ** 2)
    band_mask = (freqs >= band_low) & (freqs <= band_high)
    total_mask = (freqs >= total_low) & (freqs <= total_high)
    band_energy = float(np.sum(power[band_mask]))
    total_energy = float(np.sum(power[total_mask]))
    if total_energy <= 0:
        return None, {"name": "p_spectral_ratio_10_15", "status": "missing_zero_total_energy", "n_p_windows_used": len(segments)}
    ratio = band_energy / total_energy
    return float(ratio), {
        "name": "p_spectral_ratio_10_15",
        "status": "ok",
        "n_p_windows_used": len(segments),
        "band_hz": [band_low, band_high],
        "total_hz": [total_low, total_high],
        "band_energy": band_energy,
        "total_energy": total_energy,
        "n_fft": int(n),
    }


def rr_kurtosis(rr_intervals_sec: np.ndarray, kurtosis_type: str = "fisher_excess") -> Tuple[Optional[float], Dict]:
    """Kurtosis of RR intervals in the window."""
    rr = np.asarray(rr_intervals_sec, dtype=float)
    rr = rr[np.isfinite(rr)]
    if len(rr) < 4:
        return None, {"name": "rr_kurtosis", "status": "missing_too_few_rr", "n_rr": int(len(rr))}
    fisher = kurtosis_type.lower() in ("fisher", "fisher_excess", "excess")
    val = float(scipy_kurtosis(rr, fisher=fisher, bias=False))
    # also report both for transparency
    val_fisher = float(scipy_kurtosis(rr, fisher=True, bias=False))
    val_pearson = float(scipy_kurtosis(rr, fisher=False, bias=False))
    return val, {
        "name": "rr_kurtosis",
        "status": "ok",
        "n_rr": int(len(rr)),
        "kurtosis_type_used": kurtosis_type,
        "fisher_excess": val_fisher,
        "pearson": val_pearson,
        "rr_mean_sec": float(np.mean(rr)),
        "rr_std_sec": float(np.std(rr, ddof=1)) if len(rr) > 1 else 0.0,
    }


def extract_features_for_window(signal_raw: np.ndarray, fs: float, cfg_pre, cfg_rpeak, cfg_pwave, cfg_feat,
                                qrs_annotation: Optional[np.ndarray] = None,
                                window_start_sample: int = 0) -> Dict:
    """Extract features from a raw 30s window. Returns dict with features and QC."""
    result = {
        "fs": fs,
        "n_samples": int(len(signal_raw)),
        "qc_status": "ok",
        "qc_notes": [],
    }
    # filter
    try:
        filtered = bandpass_filter(signal_raw, fs, cfg_pre.bandpass_low_hz, cfg_pre.bandpass_high_hz, cfg_pre.filter_order)
    except Exception as e:
        filtered = signal_raw.astype(float)
        result["qc_notes"].append(f"filter_failed:{e}")
    result["filtered_signal"] = filtered

    # R peaks
    if cfg_rpeak.method == "qrs_annotation" and qrs_annotation is not None:
        r_peaks, r_info = detect_r_peaks_from_annotation(qrs_annotation, fs, window_start=window_start_sample,
                                                         window_end=window_start_sample + len(signal_raw),
                                                         signal_len=window_start_sample + len(signal_raw))
        # but peaks are relative to window already; also try to ensure
    else:
        r_peaks, r_info = detect_r_peaks_pan_tompkins(filtered, fs, cfg_rpeak.min_rr_sec, cfg_rpeak.max_rr_sec)
    result["r_peaks"] = r_peaks
    result["r_peak_info"] = r_info
    result["n_r_peaks"] = int(len(r_peaks))

    # RR
    rr = compute_rr_intervals(r_peaks, fs)
    result["rr_intervals_sec"] = rr
    result["n_rr"] = int(len(rr))

    # P-wave windows
    p_windows = isolate_p_wave_windows(filtered, r_peaks, fs,
                                       cfg_pwave.p_search_pre_r_start_sec,
                                       cfg_pwave.p_search_pre_r_end_sec,
                                       cfg_pwave.min_p_samples)
    result["p_windows"] = p_windows
    result["n_p_windows_valid"] = int(sum(1 for w in p_windows if w.get("valid")))

    # DWT reconstruction for P-wave analysis
    try:
        dwt_rec, dwt_info = dwt_subband(filtered, cfg_pwave.wavelet, cfg_pwave.dwt_level)
    except Exception as e:
        dwt_rec, dwt_info = filtered.copy(), {"error": str(e)}
        result["qc_notes"].append(f"dwt_failed:{e}")
    result["dwt_signal"] = dwt_rec
    result["dwt_info"] = dwt_info

    # Features
    x1, x1_info = p_amplitude_mean(filtered, p_windows, dwt_signal=dwt_rec)
    x2, x2_info = p_spectral_ratio(filtered, p_windows, fs,
                                   cfg_feat.spectral_band_low_hz, cfg_feat.spectral_band_high_hz,
                                   cfg_feat.spectral_total_low_hz, cfg_feat.spectral_total_high_hz,
                                   dwt_signal=dwt_rec)
    x3, x3_info = rr_kurtosis(rr, cfg_feat.kurtosis_type)

    result["p_amplitude_mean"] = x1
    result["p_spectral_ratio_10_15"] = x2
    result["rr_kurtosis"] = x3
    result["feature_info"] = {"p_amplitude_mean": x1_info, "p_spectral_ratio_10_15": x2_info, "rr_kurtosis": x3_info}

    missing = [name for name, val in [("p_amplitude_mean", x1), ("p_spectral_ratio_10_15", x2), ("rr_kurtosis", x3)] if val is None or (isinstance(val, float) and not np.isfinite(val))]
    if missing:
        result["qc_status"] = "missing_features"
        result["qc_notes"].append(f"missing:{','.join(missing)}")
    if result["n_r_peaks"] < 2:
        result["qc_notes"].append("too_few_r_peaks")
    if result["n_p_windows_valid"] < 1:
        result["qc_notes"].append("no_valid_p_windows")
    return result
