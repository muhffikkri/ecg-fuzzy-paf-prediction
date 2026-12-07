"""Signal processing: filtering, R-peak detection, P-wave isolation."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


def bandpass_filter(signal: np.ndarray, fs: float, low_hz: float = 0.5, high_hz: float = 40.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter."""
    if low_hz <= 0 or high_hz <= 0:
        raise ValueError("Cutoff frequencies must be > 0")
    if low_hz >= high_hz:
        raise ValueError("low_hz must be < high_hz")
    nyq = 0.5 * fs
    if high_hz >= nyq:
        high_hz = nyq * 0.99
    low = low_hz / nyq
    high = high_hz / nyq
    b, a = butter(order, [low, high], btype="band")
    # padlen guard
    padlen = 3 * (max(len(a), len(b)) - 1)
    if len(signal) <= padlen:
        # fallback: shorter pad
        padlen = max(3, len(signal) // 3)
    filtered = filtfilt(b, a, signal, padlen=padlen)
    return np.asarray(filtered, dtype=float)


def detect_r_peaks_pan_tompkins(signal: np.ndarray, fs: float, min_rr_sec: float = 0.25, max_rr_sec: float = 2.5) -> Tuple[np.ndarray, Dict]:
    """Simplified Pan-Tompkins-like R-peak detector.

    This is a documented, lightweight implementation for the experiment UI.
    Steps: derivative -> squaring -> moving-window integration -> peak picking.
    It is not a clinical-grade detector; the UI labels it as such.
    """
    x = np.asarray(signal, dtype=float)
    if len(x) < int(0.5 * fs):
        return np.array([], dtype=int), {"method": "pan_tompkins", "n_peaks": 0, "note": "signal too short"}

    # 1) bandpass 5-15 Hz for QRS enhancement (internal)
    try:
        y = bandpass_filter(x, fs, 5.0, min(15.0, fs * 0.45), order=2)
    except Exception:
        y = x.copy()
    # 2) derivative
    dy = np.diff(y, prepend=y[0])
    # 3) squaring
    sq = dy ** 2
    # 4) moving window integration (~150 ms)
    win = max(1, int(0.150 * fs))
    kernel = np.ones(win) / win
    mwi = np.convolve(sq, kernel, mode="same")
    # 5) peak picking
    min_dist = int(min_rr_sec * fs)
    # threshold: adaptive based on mean + std
    thr = float(np.mean(mwi) + 0.5 * np.std(mwi))
    peaks, props = find_peaks(mwi, distance=min_dist, height=thr)
    # refine peaks to local maximum in original filtered signal within small window
    refined = []
    search = max(1, int(0.05 * fs))
    for p in peaks:
        lo = max(0, p - search)
        hi = min(len(x), p + search + 1)
        # use absolute max on bandpassed signal as R location
        local = lo + int(np.argmax(np.abs(y[lo:hi])))
        refined.append(local)
    refined = np.array(sorted(set(int(p) for p in refined)), dtype=int)
    fallback_used = False
    fallback_note = ""
    # Fallback: if the MWI threshold is too aggressive (e.g. high-amplitude
    # artifacts), use a percentile threshold on the absolute 5-15 Hz signal.
    if len(refined) < 2:
        try:
            absy = np.abs(y)
            thr2 = float(np.percentile(absy, 95))
            peaks2, _ = find_peaks(absy, distance=min_dist, height=thr2)
            if len(peaks2) >= 2:
                refined = np.array(sorted(set(int(p) for p in peaks2)), dtype=int)
                fallback_used = True
                fallback_note = "percentile_95_abs_5_15Hz"
                thr = thr2
        except Exception as e:
            fallback_note = f"fallback_failed:{e}"
    # enforce max_rr by not adding false peaks; but we can report gaps
    rr = np.diff(refined) / fs if len(refined) > 1 else np.array([])
    info = {
        "method": "pan_tompkins_simplified",
        "n_peaks": int(len(refined)),
        "threshold": thr,
        "min_rr_sec": min_rr_sec,
        "max_rr_sec": max_rr_sec,
        "fallback_used": bool(fallback_used),
        "fallback_note": fallback_note,
        "mean_rr_sec": float(np.mean(rr)) if len(rr) else None,
        "min_rr_observed_sec": float(np.min(rr)) if len(rr) else None,
        "max_rr_observed_sec": float(np.max(rr)) if len(rr) else None,
    }
    return refined, info


def detect_r_peaks_from_annotation(annotation_samples: Optional[np.ndarray], fs: float, window_start: int = 0, window_end: Optional[int] = None, signal_len: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
    if annotation_samples is None:
        return np.array([], dtype=int), {"method": "qrs_annotation", "n_peaks": 0, "note": "annotation not available"}
    ann = np.asarray(annotation_samples, dtype=int)
    if window_end is None:
        window_end = signal_len if signal_len is not None else int(ann.max()) + 1
    mask = (ann >= window_start) & (ann < window_end)
    peaks = ann[mask] - int(window_start)  # relative to window
    peaks = peaks[(peaks >= 0)]
    peaks = np.array(sorted(set(int(p) for p in peaks)), dtype=int)
    rr = np.diff(peaks) / fs if len(peaks) > 1 else np.array([])
    info = {
        "method": "qrs_annotation_unaudited",
        "n_peaks": int(len(peaks)),
        "note": "Annotation is unaudited and used only as comparison/reference.",
        "mean_rr_sec": float(np.mean(rr)) if len(rr) else None,
    }
    return peaks, info


def compute_rr_intervals(r_peaks: np.ndarray, fs: float) -> np.ndarray:
    if r_peaks is None or len(r_peaks) < 2:
        return np.array([], dtype=float)
    rr = np.diff(np.asarray(r_peaks, dtype=float)) / float(fs)
    return rr


def isolate_p_wave_windows(signal: np.ndarray, r_peaks: np.ndarray, fs: float,
                           pre_r_start_sec: float = 0.28, pre_r_end_sec: float = 0.06,
                           min_samples: int = 4) -> List[Dict]:
    """Return list of P-wave candidate windows relative to each R peak.

    Window is [R - pre_r_start_sec, R - pre_r_end_sec].
    """
    out = []
    start_off = int(round(pre_r_start_sec * fs))
    end_off = int(round(pre_r_end_sec * fs))
    for i, r in enumerate(r_peaks):
        s = int(r) - start_off
        e = int(r) - end_off
        item = {
            "r_peak": int(r),
            "p_start": s,
            "p_end": e,
            "valid": False,
            "reason": "",
        }
        if end_off < 0 or start_off <= end_off:
            item["reason"] = "invalid window config"
            out.append(item)
            continue
        if s < 0 or e > len(signal) or s >= e:
            item["reason"] = "window out of bounds"
            out.append(item)
            continue
        seg = signal[s:e]
        if len(seg) < min_samples:
            item["reason"] = "too few samples"
            out.append(item)
            continue
        if not np.all(np.isfinite(seg)):
            item["reason"] = "non-finite values"
            out.append(item)
            continue
        item["valid"] = True
        item["n_samples"] = int(len(seg))
        out.append(item)
    return out


def dwt_subband(signal: np.ndarray, wavelet: str = "db4", level: int = 5, mode: str = "symmetric") -> Tuple[np.ndarray, Dict]:
    """Reconstruct a DWT detail/approx combination for P-wave isolation.

    For practical extraction we return a denoised/reconstructed signal using
    selected detail coefficients. The exact choice is configurable in UI/code.
    Here we use details from levels 3..level (when available) which tends to
    capture P-wave frequency content at 128 Hz; this is a heuristic and must be
    reported in config.
    """
    import pywt

    x = np.asarray(signal, dtype=float)
    max_lev = pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len)
    use_level = min(int(level), int(max_lev)) if max_lev > 0 else 0
    if use_level < 1:
        return x.copy(), {"wavelet": wavelet, "level": 0, "note": "signal too short for DWT"}
    coeffs = pywt.wavedec(x, wavelet=wavelet, level=use_level, mode=mode)
    # zero approximation and very fine detail to emphasize mid-band
    new_coeffs = [np.zeros_like(c) for c in coeffs]
    # coeffs structure: [cA_n, cD_n, ..., cD_1]
    # keep mid details: for 128Hz, D4-D5 often around P-wave; keep D3..D_use_level
    keep = set()
    for d_idx in range(3, use_level + 1):
        keep.add(d_idx)
    if not keep:
        keep = set(range(1, use_level + 1))
    for d_idx in keep:
        # position in coeffs list
        pos = use_level - d_idx + 1
        if 0 <= pos < len(coeffs):
            new_coeffs[pos] = coeffs[pos].copy()
    rec = pywt.waverec(new_coeffs, wavelet=wavelet, mode=mode)
    rec = np.asarray(rec, dtype=float)
    if len(rec) > len(x):
        rec = rec[:len(x)]
    elif len(rec) < len(x):
        rec = np.pad(rec, (0, len(x) - len(rec)))
    info = {
        "wavelet": wavelet,
        "level_requested": int(level),
        "level_used": int(use_level),
        "kept_detail_levels": sorted(list(keep)),
        "mode": mode,
        "max_level": int(max_lev),
    }
    return rec, info
