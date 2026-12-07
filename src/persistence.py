"""Persistence: run directories, config, CSV/JSON artifacts."""
from __future__ import annotations

import json
import shutil
import sys
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def get_package_versions() -> Dict[str, str]:
    mods = ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "pywt", "wfdb", "streamlit"]
    out = {}
    for m in mods:
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "unknown")
        except Exception:
            out[m] = "not_installed"
    out["python"] = sys.version.split()[0]
    out["platform"] = platform.platform()
    out["executable"] = sys.executable
    return out


def git_commit_hash(repo_dir: str = ".") -> Optional[str]:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def create_run_dir(results_root: str, run_id: Optional[str] = None) -> Path:
    now = datetime.now()
    stamp = now.strftime("%Y%m%d_%H%M%S")
    if run_id is None:
        run_id = now.strftime("%f")
    p = Path(results_root) / f"{stamp}_{run_id}"
    if p.exists():
        p = Path(results_root) / f"{stamp}_{run_id}_{datetime.now().strftime('%f')}"
    p.mkdir(parents=True, exist_ok=False)
    (p / "model").mkdir(exist_ok=True)
    (p / "figures").mkdir(exist_ok=True)
    return p


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str, ensure_ascii=False)


def write_csv(path, df: pd.DataFrame) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_text(path, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def list_runs(results_root: str) -> pd.DataFrame:
    root = Path(results_root)
    if not root.exists():
        return pd.DataFrame()
    rows = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        cfg_path = d / "config.json"
        summ_path = d / "metrics_summary.csv"
        row = {"run_id": d.name, "run_dir": str(d), "has_config": cfg_path.exists(), "has_summary": summ_path.exists()}
        if cfg_path.exists():
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                row.update({
                    "created_at": cfg.get("created_at"),
                    "experiment_name": cfg.get("experiment_name"),
                    "dataset_dir": (cfg.get("config", {}).get("dataset_dir")),
                    "n_clusters": cfg.get("config", {}).get("fcm", {}).get("n_clusters"),
                    "n_splits": cfg.get("config", {}).get("split", {}).get("n_splits"),
                    "seed": cfg.get("config", {}).get("fcm", {}).get("seed"),
                })
            except Exception as e:
                row["config_error"] = str(e)
        if summ_path.exists():
            try:
                df = pd.read_csv(summ_path)
                if not df.empty:
                    r = df.iloc[0]
                    row["accuracy_mean"] = r.get("accuracy_mean")
                    row["f1_mean"] = r.get("f1_score_mean")
                    row["roc_auc_mean"] = r.get("roc_auc_mean")
            except Exception:
                pass
        rows.append(row)
    return pd.DataFrame(rows)
