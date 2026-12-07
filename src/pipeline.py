"""End-to-end experiment pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time
import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data_loader import (
    scan_dataset, build_pair_manifest, validate_manifest, load_record_signal,
    extract_window, read_qrs_annotation,
)
from .feature_extraction import extract_features_for_window
from .fcm import fcm_fit, fcm_predict_membership, fcm_hard_labels, gaussian_params_from_fcm, cluster_validation_indices
from .anfis import fit_anfis, anfis_predict, ANFISParams
from .evaluation import make_group_split, assign_group_folds, compute_classification_metrics, aggregate_metrics, baseline_predictions
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix


FEATURE_COLUMNS = ["p_amplitude_mean", "p_spectral_ratio_10_15", "rr_kurtosis"]
FEATURE_LABELS = ["x1: mean P amplitude", "x2: P spectral ratio 10–15 Hz", "x3: RR kurtosis"]


@dataclass
class ExperimentResult:
    config: Dict
    manifest: pd.DataFrame
    pair_manifest: pd.DataFrame
    validation_issues: List[Dict]
    features: pd.DataFrame
    fold_assignments: pd.DataFrame
    predictions: pd.DataFrame
    per_fold: pd.DataFrame
    summary: Dict
    baselines_per_fold: pd.DataFrame
    baselines_summary: pd.DataFrame
    cluster_selection: pd.DataFrame
    cluster_centers: pd.DataFrame
    cluster_composition: pd.DataFrame
    membership_params: pd.DataFrame
    consequent_params: pd.DataFrame
    training_history: pd.DataFrame
    inference_trace: pd.DataFrame
    figures: Dict[str, List[str]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_sec: Optional[float] = None


def prepare_feature_table(cfg: ExperimentConfig, progress_cb=None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[Dict], pd.DataFrame]:
    manifest = scan_dataset(cfg.dataset_dir)
    pair_manifest = build_pair_manifest(manifest)
    issues = validate_manifest(manifest, pair_manifest)
    usable_pairs = pair_manifest[pair_manifest["usable"]].copy()
    rows = []
    total = len(usable_pairs)
    for idx, (_, pair) in enumerate(usable_pairs.iterrows()):
        if progress_cb:
            progress_cb(idx, total, f"Memproses pasangan {pair['pair_id']}")
        for rec_name, label_name, label_int in [
            (pair["distant_record"], "paf_distant", 0),
            (pair["pre_paf_record"], "pre_paf", 1),
        ]:
            rec_row = manifest[manifest["record_name"] == rec_name]
            if rec_row.empty:
                continue
            rec_path = rec_row.iloc[0]["file_path"]
            try:
                signal_full, meta = load_record_signal(rec_path, channel=cfg.preprocess.channel)
                fs = meta["fs"]
                window, win_info = extract_window(signal_full, fs, cfg.preprocess.window_seconds, cfg.preprocess.window_position)
                qrs = read_qrs_annotation(rec_path) if cfg.rpeak.method == "qrs_annotation" else None
                feats = extract_features_for_window(
                    window, fs, cfg.preprocess, cfg.rpeak, cfg.pwave, cfg.features,
                    qrs_annotation=qrs, window_start_sample=win_info["window_start_sample"],
                )
                row = {
                    "record_name": rec_name,
                    "pair_id": pair["pair_id"],
                    "subject_id": pair["subject_id"],
                    "label_name": label_name,
                    "label": label_int,
                    "group": pair["subject_id"],
                    "file_path": rec_path,
                    "channel": meta["channel_used"],
                    "fs": fs,
                    "duration_sec": meta["duration_sec"],
                    "window_start_sample": win_info["window_start_sample"],
                    "window_end_sample": win_info["window_end_sample"],
                    "window_start_sec": win_info["window_start_sec"],
                    "window_end_sec": win_info["window_end_sec"],
                    "window_duration_sec": win_info["window_duration_sec"],
                    "n_r_peaks": feats["n_r_peaks"],
                    "n_rr": feats["n_rr"],
                    "n_p_windows_valid": feats["n_p_windows_valid"],
                    "p_amplitude_mean": feats["p_amplitude_mean"],
                    "p_spectral_ratio_10_15": feats["p_spectral_ratio_10_15"],
                    "rr_kurtosis": feats["rr_kurtosis"],
                    "rr_kurtosis_fisher": feats["feature_info"].get("rr_kurtosis", {}).get("fisher_excess"),
                    "rr_kurtosis_pearson": feats["feature_info"].get("rr_kurtosis", {}).get("pearson"),
                    "qc_status": feats["qc_status"],
                    "qc_notes": ";".join(feats["qc_notes"]),
                    "r_peak_method": feats["r_peak_info"].get("method", ""),
                    "r_peak_fallback": feats["r_peak_info"].get("fallback_used", False),
                    "r_peak_threshold": feats["r_peak_info"].get("threshold"),
                    "dwt_wavelet": feats["dwt_info"].get("wavelet", ""),
                    "dwt_level_used": feats["dwt_info"].get("level_used", None),
                }
                rows.append(row)
                # keep raw signals for previews (first record per label maybe)
                if not hasattr(prepare_feature_table, "_cache"):
                    prepare_feature_table._cache = {}
                key = f"{rec_name}:{meta['channel_used']}"
                prepare_feature_table._cache[key] = {
                    "raw": window, "filtered": feats["filtered_signal"], "dwt": feats["dwt_signal"],
                    "r_peaks": feats["r_peaks"], "p_windows": feats["p_windows"],
                    "window_info": win_info, "fs": fs, "meta": meta,
                }
            except Exception as e:
                rows.append({
                    "record_name": rec_name, "pair_id": pair["pair_id"], "subject_id": pair["subject_id"],
                    "label_name": label_name, "label": label_int, "group": pair["subject_id"],
                    "file_path": rec_path, "channel": cfg.preprocess.channel, "fs": None,
                    "duration_sec": None, "window_start_sample": None, "window_end_sample": None,
                    "window_start_sec": None, "window_end_sec": None, "window_duration_sec": None,
                    "n_r_peaks": 0, "n_rr": 0, "n_p_windows_valid": 0,
                    "p_amplitude_mean": None, "p_spectral_ratio_10_15": None, "rr_kurtosis": None,
                    "rr_kurtosis_fisher": None, "rr_kurtosis_pearson": None,
                    "qc_status": "load_error", "qc_notes": f"load_error:{e}", "r_peak_method": "",
                    "r_peak_fallback": None, "r_peak_threshold": None,
                    "dwt_wavelet": "", "dwt_level_used": None,
                })
    features = pd.DataFrame(rows)
    return manifest, pair_manifest, issues, features, pd.DataFrame()


def get_cached_signal(record_name: str, channel: str) -> Optional[Dict]:
    cache = getattr(prepare_feature_table, "_cache", {})
    return cache.get(f"{record_name}:{channel}")


def _fit_predict_fold(cfg: ExperimentConfig, X_train: np.ndarray, y_train: np.ndarray, X_valid: np.ndarray,
                      y_valid: np.ndarray, fold: int) -> Dict:
    scaler = MinMaxScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xva = scaler.transform(X_valid)
    # FCM on training data
    fcm_res = fcm_fit(Xtr, c=cfg.fcm.n_clusters, m=cfg.fcm.m, max_iter=cfg.fcm.max_iter, tol=cfg.fcm.tolerance, seed=cfg.fcm.seed)
    centers_init, sigmas_init = gaussian_params_from_fcm(Xtr, fcm_res.U, fcm_res.centers, m=cfg.fcm.m, sigma_min=cfg.anfis.sigma_min)
    # ANFIS
    params, history = fit_anfis(
        Xtr, y_train, centers_init, sigmas_init,
        and_operator=cfg.anfis.and_operator, lam=cfg.anfis.lse_lambda,
        max_epochs=cfg.anfis.max_epochs, lr=cfg.anfis.learning_rate,
        sigma_min=cfg.anfis.sigma_min, firing_eps=cfg.anfis.firing_strength_eps,
    )
    y_score_raw, trace = anfis_predict(Xva, params, and_operator=cfg.anfis.and_operator,
                                       eps=cfg.anfis.firing_strength_eps, clip_output=False)
    y_score = np.clip(y_score_raw, 0.0, 1.0) if cfg.anfis.clip_output else y_score_raw
    # thresholding the raw score is equivalent to thresholding its clipped version;
    # clipping only affects presentation if enabled.
    y_pred = (y_score_raw >= cfg.anfis.classification_threshold).astype(int)

    # cluster selection on TRAIN only
    selection_rows = []
    if cfg.fcm.run_cluster_selection:
        for c in cfg.fcm.cluster_candidates:
            if c < 2 or c > len(Xtr):
                continue
            try:
                r = fcm_fit(Xtr, c=c, m=cfg.fcm.m, max_iter=cfg.fcm.max_iter, tol=cfg.fcm.tolerance, seed=cfg.fcm.seed)
                hard = fcm_hard_labels(r.U)
                val = cluster_validation_indices(Xtr, hard, r.centers)
                selection_rows.append({"fold": fold, "n_clusters": c, "silhouette": val["silhouette"], "davies_bouldin": val["davies_bouldin"],
                                       "objective": r.objective_history[-1] if r.objective_history else None, "n_iter": r.n_iter})
            except Exception as e:
                selection_rows.append({"fold": fold, "n_clusters": c, "silhouette": None, "davies_bouldin": None, "error": str(e)})

    return {
        "fold": fold,
        "params": params,
        "fcm": fcm_res,
        "centers_init": centers_init,
        "sigmas_init": sigmas_init,
        "history": history,
        "scaler": scaler,
        "y_score": y_score,
        "y_score_raw": y_score_raw,
        "y_pred": y_pred,
        "trace": trace,
        "selection": selection_rows,
        "X_train_normalized": Xtr,
        "X_valid_normalized": Xva,
        "hard_train": fcm_hard_labels(fcm_res.U),
    }


def run_experiment(cfg: ExperimentConfig, progress_cb=None, log_cb=None,
                   features_override: Optional[pd.DataFrame] = None) -> ExperimentResult:
    t_start = time.time()
    started_at = datetime.now().isoformat()
    if log_cb:
        log_cb("Memindai dataset dan memvalidasi rekaman…")
    if features_override is not None:
        features_all = features_override.copy()
        # still scan manifest for traceability if dataset dir exists
        try:
            manifest = scan_dataset(cfg.dataset_dir)
            pair_manifest = build_pair_manifest(manifest)
            issues = validate_manifest(manifest, pair_manifest)
        except Exception:
            manifest = pd.DataFrame()
            pair_manifest = pd.DataFrame()
            issues = [{"level": "warning", "message": "Manifest dataset tidak dapat dipindai; menggunakan tabel fitur yang dimuat."}]
    else:
        manifest, pair_manifest, issues, features_all, _ = prepare_feature_table(cfg, progress_cb=progress_cb)
    if features_all.empty:
        raise RuntimeError("Tidak ada fitur yang dapat diekstrak/dimuat. Periksa dataset dan konfigurasi.")

    # QC filtering: exclude samples with missing features (no silent zero fill)
    feat = features_all.copy()
    for c in FEATURE_COLUMNS:
        feat[c] = pd.to_numeric(feat[c], errors="coerce")
    if len(feat) == 0:
        raise RuntimeError("Tabel fitur kosong.")
    feat_numeric = feat[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    valid_mask = feat_numeric.notna().all(axis=1) & np.isfinite(feat_numeric).all(axis=1)
    excluded = feat[~valid_mask].copy()
    feat_valid = feat[valid_mask].copy().reset_index(drop=True)
    if len(feat_valid) < 6:
        raise RuntimeError(f"Terlalu sedikit sampel valid setelah QC: {len(feat_valid)} (dari {len(feat)}).")

    y = feat_valid["label"].to_numpy(dtype=int)
    groups = feat_valid["subject_id"].to_numpy()
    X = feat_valid[FEATURE_COLUMNS].to_numpy(dtype=float)

    splitter, groups, actual_strategy = make_group_split(y, groups, n_splits=cfg.split.n_splits,
                                                          strategy=cfg.split.strategy, shuffle=cfg.split.shuffle,
                                                          seed=cfg.split.seed)
    fold_map = assign_group_folds(groups, splitter, y)
    feat_valid = feat_valid.merge(fold_map.rename(columns={"group": "subject_id"}), on="subject_id", how="left")
    # record-level fold assignment (both records of a pair share the group fold)
    fold_assignments = feat_valid[["record_name", "pair_id", "subject_id", "label_name", "label", "fold"]].copy()
    fold_assignments = fold_assignments.rename(columns={"subject_id": "group"})
    fold_assignments["included_in_training"] = True
    if len(excluded) > 0:
        ex_fold = excluded[["record_name", "pair_id", "subject_id", "label_name", "label"]].copy()
        ex_fold = ex_fold.rename(columns={"subject_id": "group"})
        ex_fold["fold"] = None
        ex_fold["included_in_training"] = False
        fold_assignments = pd.concat([fold_assignments, ex_fold[fold_assignments.columns]], ignore_index=True)
    fold_assignments = fold_assignments.sort_values(["fold", "group", "record_name"], na_position="last").reset_index(drop=True)

    predictions_rows = []
    per_fold_rows = []
    baseline_rows = []
    selection_rows = []
    centers_rows = []
    composition_rows = []
    membership_rows = []
    consequent_rows = []
    history_rows = []
    trace_rows = []
    pooled_true, pooled_score = [], []
    model_store = {}

    folds = list(splitter.split(np.zeros((len(y), 1)), y, groups))
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue
        if log_cb:
            log_cb(f"Fold {fold_idx}: latih={len(tr_idx)}, validasi={len(va_idx)}")
        res = _fit_predict_fold(cfg, X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], fold_idx)
        selection_rows.extend(res["selection"])
        model_store[fold_idx] = res

        # ANFIS predictions
        for j, idx in enumerate(va_idx):
            row = feat_valid.iloc[idx]
            score = float(res["y_score"][j])
            raw = float(res["y_score_raw"][j])
            pred = int(res["y_pred"][j])
            predictions_rows.append({
                "fold": fold_idx,
                "record_name": row["record_name"],
                "pair_id": row["pair_id"],
                "subject_id": row["subject_id"],
                "label_name": row["label_name"],
                "y_true": int(row["label"]),
                "y_score_raw": raw,
                "y_score": score,
                "y_pred": pred,
                "threshold": cfg.anfis.classification_threshold,
                "qc_status": row["qc_status"],
                "model": "fcm_anfis",
            })
            pooled_true.append(int(row["label"]))
            pooled_score.append(score)
        metrics = compute_classification_metrics(y[va_idx], res["y_score"], res["y_pred"], cfg.anfis.classification_threshold)
        metrics["fold"] = fold_idx
        metrics["strategy"] = actual_strategy
        per_fold_rows.append(metrics)

        # baselines on same split
        for baseline in cfg.baseline_models:
            try:
                b_score, b_pred = baseline_predictions(X[tr_idx], y[tr_idx], X[va_idx], baseline, seed=cfg.split.seed)
                bm = compute_classification_metrics(y[va_idx], b_score, b_pred, 0.5)
                bm["fold"] = fold_idx
                bm["model"] = baseline
                baseline_rows.append(bm)
                for j, idx in enumerate(va_idx):
                    row = feat_valid.iloc[idx]
                    predictions_rows.append({
                        "fold": fold_idx,
                        "record_name": row["record_name"],
                        "pair_id": row["pair_id"],
                        "subject_id": row["subject_id"],
                        "label_name": row["label_name"],
                        "y_true": int(row["label"]),
                        "y_score_raw": float(b_score[j]),
                        "y_score": float(b_score[j]),
                        "y_pred": int(b_pred[j]),
                        "threshold": 0.5,
                        "qc_status": row["qc_status"],
                        "model": baseline,
                    })
            except Exception as e:
                baseline_rows.append({"fold": fold_idx, "model": baseline, "error": str(e)})

        # FCM centers (normalized units) + raw units for readability
        raw_centers = res["scaler"].inverse_transform(res["fcm"].centers)
        for r in range(res["fcm"].centers.shape[0]):
            d = {"fold": fold_idx, "cluster": r}
            for k, name in enumerate(FEATURE_COLUMNS):
                d[f"center_{name}"] = float(res["fcm"].centers[r, k])
                d[f"center_raw_{name}"] = float(raw_centers[r, k])
            centers_rows.append(d)
        # cluster composition on training fold (hard assignment)
        hard_train = res["hard_train"]
        y_train = y[tr_idx]
        for c_idx in range(cfg.fcm.n_clusters):
            m = hard_train == c_idx
            composition_rows.append({
                "fold": fold_idx,
                "cluster": c_idx,
                "n_train": int(m.sum()),
                "n_pre_paf": int(y_train[m].sum()),
                "n_paf_distant": int((1 - y_train[m]).sum()),
                "frac_train": float(m.mean()) if len(m) else None,
            })
        # membership before/after
        for r in range(cfg.fcm.n_clusters):
            row = {"fold": fold_idx, "rule": r}
            for k, name in enumerate(FEATURE_COLUMNS):
                row[f"center_before_{name}"] = float(res["centers_init"][r, k])
                row[f"sigma_before_{name}"] = float(res["sigmas_init"][r, k])
                row[f"center_after_{name}"] = float(res["params"].centers[r, k])
                row[f"sigma_after_{name}"] = float(res["params"].sigmas[r, k])
            membership_rows.append(row)
        # consequents
        for r in range(res["params"].consequent.shape[0]):
            row = {"fold": fold_idx, "rule": r, "a0_intercept": float(res["params"].consequent[r, 0])}
            for k, name in enumerate(FEATURE_COLUMNS):
                row[f"a{k+1}_{name}"] = float(res["params"].consequent[r, k + 1])
            consequent_rows.append(row)
        # history
        hist = res["history"]
        if hist:
            final_loss = float(hist[-1]["loss_mse"])
            initial_loss = float(hist[0]["loss_mse"])
            last_delta = float(hist[-1]["loss_mse"] - hist[-2]["loss_mse"]) if len(hist) >= 2 else None
            for h in hist:
                history_rows.append({
                    "fold": fold_idx, **h,
                    "n_epochs": int(len(hist)),
                    "initial_loss": initial_loss,
                    "final_loss": final_loss,
                    "last_epoch_loss_delta": last_delta,
                })
        # inference trace for every validation sample (enables correct/incorrect examples)
        trace = res["trace"]
        for j in range(len(va_idx)):
            row = feat_valid.iloc[va_idx[j]]
            mu = trace["membership"][j]  # (R,D)
            rec = {
                "fold": fold_idx,
                "record_name": row["record_name"],
                "pair_id": row["pair_id"],
                "subject_id": row["subject_id"],
                "y_true": int(row["label"]),
                "y_score_raw": float(res["y_score_raw"][j]),
                "y_score": float(res["y_score"][j]),
                "threshold": cfg.anfis.classification_threshold,
                "y_pred": int(res["y_pred"][j]),
                "correct": bool(int(res["y_pred"][j]) == int(row["label"])),
                "mean_mu": float(np.mean(mu)),
                "w": ",".join(f"{v:.6g}" for v in trace["w"][j]),
                "wbar": ",".join(f"{v:.6g}" for v in trace["wbar"][j]),
                "rule_output": ",".join(f"{v:.6g}" for v in trace["rule_outputs"][j]),
            }
            for r in range(mu.shape[0]):
                for k in range(mu.shape[1]):
                    rec[f"mu_rule{r}_feature{k+1}"] = float(mu[r, k])
            for k, name in enumerate(FEATURE_COLUMNS):
                rec[f"{name}_raw"] = float(row[name])
                rec[f"{name}_normalized"] = float(res["X_valid_normalized"][j, k])
            trace_rows.append(rec)

    predictions = pd.DataFrame(predictions_rows)
    per_fold = pd.DataFrame(per_fold_rows)
    # aggregate summary for main model
    model_pred = predictions[predictions["model"] == "fcm_anfis"] if not predictions.empty else pd.DataFrame()
    summary = aggregate_metrics([r for r in per_fold_rows])
    summary["n_folds"] = len(per_fold)
    summary["strategy"] = actual_strategy
    summary["n_groups"] = int(len(np.unique(groups)))
    summary["n_records_total"] = int(len(features_all))
    summary["n_records_used"] = int(len(feat_valid))
    summary["n_excluded"] = int(len(excluded))
    summary["n_subjects_pairs"] = int(feat_valid["subject_id"].nunique())
    if len(model_pred) > 0 and len(np.unique(model_pred["y_true"])) == 2:
        try:
            from sklearn.metrics import roc_auc_score
            summary["roc_auc_pooled"] = float(roc_auc_score(model_pred["y_true"], model_pred["y_score"]))
        except Exception:
            summary["roc_auc_pooled"] = None
    else:
        summary["roc_auc_pooled"] = None
    # pooled confusion
    if len(model_pred) > 0:
        cm = confusion_matrix(model_pred["y_true"], model_pred["y_pred"], labels=[0, 1])
        summary["tn_pooled"], summary["fp_pooled"], summary["fn_pooled"], summary["tp_pooled"] = [int(x) for x in cm.ravel()]
    baselines_per_fold = pd.DataFrame(baseline_rows)
    baseline_summary_rows = []
    if not baselines_per_fold.empty:
        for model_name, grp in baselines_per_fold.groupby("model"):
            agg = aggregate_metrics(grp.to_dict(orient="records"))
            agg["model"] = model_name
            baseline_summary_rows.append(agg)
    baselines_summary = pd.DataFrame(baseline_summary_rows)
    cluster_selection = pd.DataFrame(selection_rows)
    cluster_centers = pd.DataFrame(centers_rows)
    cluster_composition = pd.DataFrame(composition_rows)
    membership_params = pd.DataFrame(membership_rows)
    consequent_params = pd.DataFrame(consequent_rows)
    training_history = pd.DataFrame(history_rows)
    inference_trace = pd.DataFrame(trace_rows)

    # feature table with fold assignment
    features_out = feat_valid.copy()
    features_out["included_in_training"] = True
    # ensure excluded rows preserved with status
    if len(excluded) > 0:
        excluded = excluded.copy()
        excluded["subject_id"] = excluded["subject_id"].astype(str)
        if not fold_map.empty:
            excluded = excluded.merge(fold_map.rename(columns={"group": "subject_id"}), on="subject_id", how="left")
        excluded["included_in_training"] = False
        common_cols = [c for c in features_out.columns if c in excluded.columns]
        features_out = pd.concat([features_out[common_cols], excluded[common_cols]], ignore_index=True)

    # summary rows
    summary_df = pd.DataFrame([summary])
    result = ExperimentResult(
        config=cfg.to_dict(),
        manifest=manifest,
        pair_manifest=pair_manifest,
        validation_issues=issues,
        features=features_out,
        fold_assignments=fold_assignments,
        predictions=predictions,
        per_fold=per_fold,
        summary=summary,
        baselines_per_fold=baselines_per_fold,
        baselines_summary=baselines_summary,
        cluster_selection=cluster_selection,
        cluster_centers=cluster_centers,
        cluster_composition=cluster_composition,
        membership_params=membership_params,
        consequent_params=consequent_params,
        training_history=training_history,
        inference_trace=inference_trace,
        notes=[],
        started_at=started_at,
        finished_at=datetime.now().isoformat(),
        duration_sec=time.time() - t_start,
    )
    result._summary_df = summary_df
    result._model_store = model_store
    result._excluded = excluded
    return result
