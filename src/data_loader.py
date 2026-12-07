"""Load and validate AFPDB records."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

try:
    import wfdb
except Exception:  # pragma: no cover
    wfdb = None


@dataclass
class RecordInfo:
    record_name: str
    file_path: str
    subject_id: str
    pair_id: str
    record_index: int  # odd/even number
    label: str  # 'paf_distant' or 'pre_paf' or 'control' or 'test' or 'continuation'
    label_int: Optional[int]  # 0 for paf_distant, 1 for pre_paf, None otherwise
    group: str  # 'p','n','t'
    is_continuation: bool
    fs: Optional[float]
    sig_len: Optional[int]
    n_sig: Optional[int]
    sig_names: List[str]
    duration_sec: Optional[float]
    readable: bool
    error: str = ""


def parse_record_name(name: str) -> Dict:
    base = Path(name).stem.lower()
    is_cont = base.endswith("c")
    core = base[:-1] if is_cont else base
    group = core[0] if core else ""
    num = None
    if len(core) > 1 and core[1:].isdigit():
        num = int(core[1:])
    subject_id = core or base
    pair_id = core or base
    if group == "p" and num is not None:
        # both records of a pair (odd/even) share the same subject/pair identity
        base_num = num if num % 2 == 1 else num - 1
        subject_id = f"p{base_num:02d}"
        pair_id = f"pair_{base_num:02d}_{base_num + 1:02d}"
    # for p records: odd = distant (0), even = pre-paf (1)
    label = "unknown"
    label_int = None
    if group == "p" and num is not None and not is_cont:
        if num % 2 == 1:
            label = "paf_distant"
            label_int = 0
        else:
            label = "pre_paf"
            label_int = 1
    elif group == "p" and is_cont:
        label = "continuation"
    elif group == "n":
        label = "control"
    elif group == "t":
        label = "test"
    return {
        "base": base,
        "core": core,
        "group": group,
        "num": num,
        "subject_id": subject_id,
        "pair_id": pair_id,
        "is_continuation": is_cont,
        "label": label,
        "label_int": label_int,
    }


def scan_dataset(dataset_dir: str) -> pd.DataFrame:
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    # find .hea files
    hea_files = sorted(root.glob("*.hea"))
    if not hea_files:
        # maybe nested
        hea_files = sorted(root.rglob("*.hea"))
    records: List[Dict] = []
    for hea in hea_files:
        name = hea.stem
        meta = parse_record_name(name)
        info = {
            "record_name": name,
            "file_path": str(hea.with_suffix("")),
            "hea_path": str(hea),
            "subject_id": meta["subject_id"],
            "pair_id": meta["pair_id"],
            "record_index": meta["num"],
            "label": meta["label"],
            "label_int": meta["label_int"],
            "group": meta["group"],
            "is_continuation": meta["is_continuation"],
            "fs": None,
            "sig_len": None,
            "n_sig": None,
            "sig_names": [],
            "duration_sec": None,
            "readable": False,
            "error": "",
            "has_dat": hea.with_suffix(".dat").exists(),
            "has_qrs": hea.with_suffix(".qrs").exists(),
        }
        try:
            if wfdb is None:
                raise ImportError("wfdb package is not installed")
            hdr = wfdb.rdheader(str(hea.with_suffix("")))
            info["fs"] = float(hdr.fs)
            info["sig_len"] = int(hdr.sig_len)
            info["n_sig"] = int(hdr.n_sig)
            info["sig_names"] = list(hdr.sig_name) if hdr.sig_name else []
            info["duration_sec"] = float(hdr.sig_len) / float(hdr.fs) if hdr.fs else None
            info["readable"] = True
        except Exception as e:
            info["error"] = str(e)
        records.append(info)
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(["group", "record_index", "is_continuation", "record_name"]).reset_index(drop=True)
    return df


def build_pair_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Build pair-level manifest for p records (non-continuation)."""
    p = manifest[(manifest["group"] == "p") & (~manifest["is_continuation"])].copy()
    rows = []
    # expected pairs p01-p50 (25 pairs)
    for num in range(1, 51, 2):
        odd = f"p{num:02d}"
        even = f"p{num+1:02d}"
        pair_id = f"pair_{num:02d}_{num+1:02d}"
        r_odd = p[p["record_name"] == odd]
        r_even = p[p["record_name"] == even]
        row = {
            "pair_id": pair_id,
            "subject_id": f"p{num:02d}",  # convention: pair identified by odd record
            "distant_record": odd,
            "pre_paf_record": even,
            "distant_found": len(r_odd) > 0,
            "pre_paf_found": len(r_even) > 0,
            "distant_readable": bool(r_odd.iloc[0]["readable"]) if len(r_odd) > 0 else False,
            "pre_paf_readable": bool(r_even.iloc[0]["readable"]) if len(r_even) > 0 else False,
            "distant_fs": r_odd.iloc[0]["fs"] if len(r_odd) > 0 else None,
            "pre_paf_fs": r_even.iloc[0]["fs"] if len(r_even) > 0 else None,
            "distant_sig_len": r_odd.iloc[0]["sig_len"] if len(r_odd) > 0 else None,
            "pre_paf_sig_len": r_even.iloc[0]["sig_len"] if len(r_even) > 0 else None,
            "distant_sig_names": ";".join(r_odd.iloc[0]["sig_names"]) if len(r_odd) > 0 else "",
            "pre_paf_sig_names": ";".join(r_even.iloc[0]["sig_names"]) if len(r_even) > 0 else "",
        }
        row["complete"] = row["distant_found"] and row["pre_paf_found"]
        row["usable"] = row["complete"] and row["distant_readable"] and row["pre_paf_readable"]
        row["fs_match"] = row["distant_fs"] == row["pre_paf_fs"] and row["distant_fs"] is not None
        row["len_match"] = row["distant_sig_len"] == row["pre_paf_sig_len"] and row["distant_sig_len"] is not None
        rows.append(row)
    return pd.DataFrame(rows)


def validate_manifest(manifest: pd.DataFrame, pair_manifest: pd.DataFrame, expected_fs: float = 128.0) -> List[Dict]:
    issues: List[Dict] = []
    if manifest.empty:
        issues.append({"level": "error", "message": "Manifest kosong. Tidak ada file .hea ditemukan."})
        return issues
    # unreadable
    bad = manifest[~manifest["readable"]]
    for _, r in bad.iterrows():
        issues.append({"level": "error", "message": f"Rekaman {r['record_name']} tidak dapat dibaca: {r['error']}"})
    # missing dat
    no_dat = manifest[(manifest["readable"]) & (~manifest["has_dat"])]
    for _, r in no_dat.iterrows():
        issues.append({"level": "warning", "message": f"Rekaman {r['record_name']} tidak memiliki file .dat."})
    # fs mismatch
    for _, r in manifest[manifest["readable"]].iterrows():
        if r["fs"] is not None and abs(float(r["fs"]) - expected_fs) > 1e-6:
            issues.append({"level": "warning", "message": f"{r['record_name']}: fs={r['fs']} Hz (ekspektasi {expected_fs} Hz)."})
    # pair issues
    for _, r in pair_manifest.iterrows():
        if not r["complete"]:
            issues.append({"level": "warning", "message": f"Pasangan {r['pair_id']} tidak lengkap (distant={r['distant_found']}, pre_paf={r['pre_paf_found']})."})
        elif not r["usable"]:
            issues.append({"level": "error", "message": f"Pasangan {r['pair_id']} lengkap tapi tidak dapat dibaca."})
        if r["complete"] and not r["fs_match"]:
            issues.append({"level": "warning", "message": f"Pasangan {r['pair_id']}: fs tidak sama antara odd/even."})
        if r["complete"] and not r["len_match"]:
            issues.append({"level": "warning", "message": f"Pasangan {r['pair_id']}: panjang sinyal tidak sama antara odd/even."})
    # unexpected groups
    known = manifest[manifest["group"].isin(["p", "n", "t"])]
    if len(known) != len(manifest):
        unk = manifest[~manifest["group"].isin(["p", "n", "t"])]
        for _, r in unk.iterrows():
            issues.append({"level": "info", "message": f"File {r['record_name']} memiliki prefix tidak dikenal; akan diabaikan."})
    return issues


def load_record_signal(record_path: str, channel: Optional[str] = None, channel_index: int = 0) -> Tuple[np.ndarray, Dict]:
    """Load signal from wfdb record. Returns (signal_1d, meta)."""
    if wfdb is None:
        raise ImportError("wfdb package is not installed. Install with: pip install wfdb")
    rec = wfdb.rdrecord(record_path)
    sig_names = list(rec.sig_name)
    if channel is not None and channel in sig_names:
        idx = sig_names.index(channel)
    else:
        idx = channel_index
        if idx >= rec.n_sig:
            idx = 0
    signal = rec.p_signal[:, idx].astype(float)
    meta = {
        "record_name": rec.record_name,
        "fs": float(rec.fs),
        "sig_len": int(rec.sig_len),
        "n_sig": int(rec.n_sig),
        "sig_names": sig_names,
        "channel_used": sig_names[idx] if idx < len(sig_names) else str(idx),
        "channel_index": idx,
        "units": list(rec.units) if rec.units else [],
        "duration_sec": float(rec.sig_len) / float(rec.fs),
    }
    return signal, meta


def read_qrs_annotation(record_path: str, extension: str = "qrs") -> Optional[np.ndarray]:
    """Read QRS annotation sample indices if available. Returns None on failure."""
    if wfdb is None:
        return None
    try:
        ann = wfdb.rdann(record_path, extension)
        return np.asarray(ann.sample, dtype=int)
    except Exception:
        return None


def extract_window(signal: np.ndarray, fs: float, window_seconds: float = 30.0, position: str = "end") -> Tuple[np.ndarray, Dict]:
    n = len(signal)
    win_n = int(round(window_seconds * fs))
    if win_n <= 0:
        raise ValueError("window_seconds must be > 0")
    if win_n > n:
        raise ValueError(f"Window length ({win_n} samples) exceeds signal length ({n}).")
    if position == "end":
        end = n
        start = n - win_n
    elif position == "start":
        start = 0
        end = win_n
    else:
        # center
        start = max(0, (n - win_n) // 2)
        end = start + win_n
    window = signal[start:end].copy()
    info = {
        "window_start_sample": int(start),
        "window_end_sample": int(end),  # exclusive
        "window_start_sec": float(start / fs),
        "window_end_sec": float(end / fs),
        "window_duration_sec": float((end - start) / fs),
        "window_n_samples": int(end - start),
        "position": position,
    }
    return window, info
