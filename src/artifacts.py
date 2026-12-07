"""Save all run artifacts and figures."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from .pipeline import ExperimentResult, get_cached_signal, FEATURE_COLUMNS, FEATURE_LABELS
from .config import ExperimentConfig
from .anfis import save_anfis_params
from . import plotting
from .persistence import (
    write_json, write_csv, write_text, get_package_versions, git_commit_hash,
)


def save_run(result: ExperimentResult, cfg: ExperimentConfig, run_dir: str) -> Dict[str, List[str]]:
    rd = Path(run_dir)
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "model").mkdir(exist_ok=True)
    (rd / "figures").mkdir(exist_ok=True)

    # config + metadata
    meta = {
        "created_at": datetime.now().isoformat(),
        "started_at": result.started_at,
        "finished_at": result.finished_at,
        "duration_sec": result.duration_sec,
        "experiment_name": f"FCM-ANFIS {cfg.fcm.n_clusters} clusters, {cfg.split.n_splits}-fold {cfg.split.strategy}",
        "config": cfg.to_dict(),
        "versions": get_package_versions(),
        "git_commit": git_commit_hash(str(Path(__file__).resolve().parent.parent)),
        "notes": result.notes,
    }
    write_json(rd / "config.json", meta)

    # tables
    write_csv(rd / "data_manifest.csv", result.manifest)
    write_csv(rd / "pair_manifest.csv", result.pair_manifest)
    write_csv(rd / "validation_issues.csv", pd.DataFrame(result.validation_issues))
    write_csv(rd / "features.csv", result.features)
    write_csv(rd / "fold_assignments.csv", result.fold_assignments)
    write_csv(rd / "predictions.csv", result.predictions)
    write_csv(rd / "metrics_per_fold.csv", result.per_fold)
    summary_df = getattr(result, "_summary_df", pd.DataFrame([result.summary]))
    write_csv(rd / "metrics_summary.csv", summary_df)
    # confusion matrices per fold
    cm_rows = []
    for _, r in result.per_fold.iterrows():
        if all(k in r and pd.notna(r[k]) for k in ["tn", "fp", "fn", "tp"]):
            cm_rows.append({"fold": int(r["fold"]), "tn": int(r["tn"]), "fp": int(r["fp"]), "fn": int(r["fn"]), "tp": int(r["tp"])})
    write_csv(rd / "confusion_matrices.csv", pd.DataFrame(cm_rows))
    write_csv(rd / "cluster_centers.csv", result.cluster_centers)
    write_csv(rd / "membership_parameters.csv", result.membership_params)
    write_csv(rd / "consequent_parameters.csv", result.consequent_params)
    write_csv(rd / "training_history.csv", result.training_history)
    write_csv(rd / "inference_trace.csv", result.inference_trace)
    write_csv(rd / "baselines_per_fold.csv", result.baselines_per_fold)
    write_csv(rd / "baselines_summary.csv", result.baselines_summary)
    write_csv(rd / "cluster_selection.csv", result.cluster_selection)
    write_csv(rd / "cluster_composition.csv", result.cluster_composition)

    # models
    model_store = getattr(result, "_model_store", {})
    for fold, res in model_store.items():
        save_anfis_params(res["params"], str(rd / "model" / f"anfis_fold_{fold}.json"))
        np.save(rd / "model" / f"scaler_fold_{fold}.npy", np.array([res["scaler"].data_min_, res["scaler"].data_max_]))
        np.save(rd / "model" / f"fcm_centers_fold_{fold}.npy", res["fcm"].centers)
        with open(rd / "model" / f"fold_{fold}_meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "fold": fold,
                "fcm_n_clusters": int(res["fcm"].centers.shape[0]),
                "fcm_m": float(res["fcm"].m),
                "fcm_seed": int(res["fcm"].seed),
                "fcm_n_iter": int(res["fcm"].n_iter),
                "fcm_converged": bool(res["fcm"].converged),
                "anfis_and": cfg.anfis.and_operator,
                "anfis_lambda": cfg.anfis.lse_lambda,
                "anfis_epochs": cfg.anfis.max_epochs,
            }, f, indent=2)

    # figures
    figures: Dict[str, List[str]] = {}
    # choose one representative pair for signal preview
    try:
        feats = result.features[result.features["included_in_training"].astype(bool)] if "included_in_training" in result.features else result.features
        if feats.empty:
            feats = result.features
        first = feats.iloc[0]
        cache = get_cached_signal(first["record_name"], first["channel"])
        if cache is not None:
            figures["signal_raw_filtered"] = plotting.plot_signal_raw_filtered(
                cache["raw"], cache["filtered"], cache["fs"], cache["r_peaks"], cache["p_windows"],
                cache["window_info"], str(rd / "figures" / "signal_raw_filtered"),
            )
    except Exception as e:
        result.notes.append(f"signal_raw_filtered gagal: {e}")
    try:
        figures["feature_distributions"] = plotting.plot_feature_distributions(result.features, str(rd / "figures" / "feature_distributions"))
    except Exception as e:
        result.notes.append(f"feature_distributions gagal: {e}")
    try:
        # use fold 0 FCM
        if model_store:
            f0 = sorted(model_store.keys())[0]
            res0 = model_store[f0]
            figures["fcm_cluster_projection"] = plotting.plot_fcm_projection(
                res0["X_train_normalized"], np.argmax(res0["fcm"].U, axis=1), res0["fcm"].centers,
                FEATURE_COLUMNS, str(rd / "figures" / "fcm_cluster_projection"),
            )
    except Exception as e:
        result.notes.append(f"fcm_cluster_projection gagal: {e}")
    try:
        if not result.cluster_selection.empty:
            # average over folds
            agg = result.cluster_selection.groupby("n_clusters", as_index=False).mean(numeric_only=True)
            figures["fcm_cluster_validation"] = plotting.plot_cluster_validation(agg, str(rd / "figures" / "fcm_cluster_validation"))
    except Exception as e:
        result.notes.append(f"fcm_cluster_validation gagal: {e}")
    try:
        if model_store:
            f0 = sorted(model_store.keys())[0]
            res0 = model_store[f0]
            figures["membership_before_after"] = plotting.plot_membership_before_after(
                res0["centers_init"], res0["sigmas_init"], res0["params"].centers, res0["params"].sigmas,
                FEATURE_COLUMNS, str(rd / "figures" / "membership_before_after"),
            )
    except Exception as e:
        result.notes.append(f"membership_before_after gagal: {e}")
    try:
        if not result.training_history.empty:
            # plot fold 0 history
            h = result.training_history
            f0 = sorted(h["fold"].unique())[0]
            hist = h[h["fold"] == f0][["epoch", "loss_mse"]].to_dict(orient="records")
            figures["training_loss"] = plotting.plot_training_history(hist, str(rd / "figures" / "training_loss"))
    except Exception as e:
        result.notes.append(f"training_loss gagal: {e}")
    try:
        cm_list = []
        for _, r in result.per_fold.iterrows():
            if all(k in r and pd.notna(r[k]) for k in ["tn", "fp", "fn", "tp"]):
                cm_list.append((np.array([[int(r["tn"]), int(r["fp"])], [int(r["fn"]), int(r["tp"])]]), int(r["fold"])))
        figures["confusion_matrix_per_fold"] = plotting.plot_confusion_matrices(cm_list, str(rd / "figures" / "confusion_matrix_per_fold"))
    except Exception as e:
        result.notes.append(f"confusion_matrix_per_fold gagal: {e}")
    try:
        # aggregate CM
        from sklearn.metrics import confusion_matrix
        mp = result.predictions[result.predictions["model"] == "fcm_anfis"]
        if len(mp) > 0:
            cm = confusion_matrix(mp["y_true"], mp["y_pred"], labels=[0, 1])
            figures["confusion_matrix_aggregate"] = plotting.plot_confusion_matrices([(cm, -1)], str(rd / "figures" / "confusion_matrix_aggregate"))
    except Exception as e:
        result.notes.append(f"confusion_matrix_aggregate gagal: {e}")
    try:
        mp = result.predictions[result.predictions["model"] == "fcm_anfis"]
        if len(mp) > 0:
            figures["roc_curve"] = plotting.plot_roc_curve(mp["y_true"].to_numpy(), mp["y_score"].to_numpy(), str(rd / "figures" / "roc_curve"))
    except Exception as e:
        result.notes.append(f"roc_curve gagal: {e}")
    try:
        comparison_rows = [{"model": "fcm_anfis", **{k: result.summary.get(k) for k in ["accuracy_mean", "precision_mean", "recall_sensitivity_mean", "f1_score_mean", "roc_auc_mean"]}}]
        if not result.baselines_summary.empty:
            for _, r in result.baselines_summary.iterrows():
                comparison_rows.append({"model": r["model"], **{k: r.get(k) for k in ["accuracy_mean", "precision_mean", "recall_sensitivity_mean", "f1_score_mean", "roc_auc_mean"]}})
        comparison = pd.DataFrame(comparison_rows)
        figures["metric_comparison"] = plotting.plot_metric_comparison(comparison, str(rd / "figures" / "metric_comparison"))
        write_csv(rd / "model_comparison.csv", comparison)
    except Exception as e:
        result.notes.append(f"metric_comparison gagal: {e}")
    try:
        if not result.inference_trace.empty:
            tr = result.inference_trace.iloc[0].to_dict()
            for key in ["w", "wbar", "rule_output"]:
                val = tr.get(key)
                if isinstance(val, str):
                    tr[key] = [float(x) for x in val.split(",") if x != ""]
                elif val is None:
                    tr[key] = []
            figures["inference_trace"] = plotting.plot_inference_trace(tr, str(rd / "figures" / "inference_trace"))
    except Exception as e:
        result.notes.append(f"inference_trace gagal: {e}")
    try:
        if not result.inference_trace.empty:
            figures["inference_examples"] = plotting.plot_inference_examples(
                result.inference_trace, str(rd / "figures" / "inference_examples"))
    except Exception as e:
        result.notes.append(f"inference_examples gagal: {e}")

    # re-save notes if new failures appended
    if result.notes:
        meta["notes"] = result.notes
        write_json(rd / "config.json", meta)

    # write figures manifest
    fig_rows = []
    for name, paths in figures.items():
        for p in (paths or []):
            fig_rows.append({"figure": name, "path": str(Path(p).relative_to(rd)), "exists": Path(p).exists()})
    write_csv(rd / "figures_manifest.csv", pd.DataFrame(fig_rows))

    # report
    write_text(rd / "report_summary.md", build_report(result, cfg, figures))
    write_text(rd / "README.md", build_readme(result, cfg, rd))

    return figures


def build_report(result: ExperimentResult, cfg: ExperimentConfig, figures: Dict[str, List[str]]) -> str:
    s = result.summary
    lines = []
    lines.append("# Ringkasan Hasil Run\n")
    lines.append("> **Batas interpretasi.** Aplikasi ini adalah perangkat penelitian/pembelajaran, bukan alat diagnosis klinis. "
                 "Label melekat pada rekaman asal (pre-PAF vs PAF-distant); hasil adalah klasifikasi jendela 30 detik dari rekaman tersebut, "
                 "bukan prediksi onset 30 detik sebelum PAF. Dataset kecil; hindari klaim generalisasi luas.\n")
    lines.append("## Konfigurasi utama\n")
    lines.append(f"- Strategi CV: **{s.get('strategy')}**, {s.get('n_folds')} fold")
    lines.append(f"- Jumlah grup/subjek: **{s.get('n_groups')}**")
    lines.append(f"- Rekaman total: {s.get('n_records_total')}, dipakai: {s.get('n_records_used')}, dikeluarkan: {s.get('n_excluded')}")
    lines.append(f"- Klaster FCM c={cfg.fcm.n_clusters}, m={cfg.fcm.m}, seed={cfg.fcm.seed}")
    lines.append(f"- ANFIS: {cfg.anfis.n_rules} aturan, Gauss, AND={cfg.anfis.and_operator}, Ridge λ={cfg.anfis.lse_lambda}, epoch={cfg.anfis.max_epochs}, lr={cfg.anfis.learning_rate}")
    lines.append(f"- Ambang klasifikasi: {cfg.anfis.classification_threshold}")
    lines.append(f"- Filter: Butterworth band-pass {cfg.preprocess.bandpass_low_hz}–{cfg.preprocess.bandpass_high_hz} Hz, orde {cfg.preprocess.filter_order}")
    lines.append(f"- Jendela: {cfg.preprocess.window_seconds} s dari posisi **{cfg.preprocess.window_position}** (indeks sampel tercatat di `features.csv`)")
    lines.append(f"- Kanal: {cfg.preprocess.channel}; fs tervalidasi dari header")
    lines.append(f"- Deteksi R: `{cfg.rpeak.method}` (Pan–Tompkins disederhanakan; anotasi QRS berlabel unaudited bila dipakai)")
    lines.append(f"- DWT P-wave: {cfg.pwave.wavelet}, level {cfg.pwave.dwt_level}, jendela R-[{cfg.pwave.p_search_pre_r_start_sec}, {cfg.pwave.p_search_pre_r_end_sec}] s")
    lines.append(f"- Kurtosis RR: `{cfg.features.kurtosis_type}` (Pearson vs excess; keduanya disimpan di `features.csv`)")
    lines.append(f"- Rasio spektral P: DFT pada segmen P valid yang digabung, pita {cfg.features.spectral_band_low_hz}–{cfg.features.spectral_band_high_hz} Hz dibagi total {cfg.features.spectral_total_low_hz}–{cfg.features.spectral_total_high_hz} Hz")
    lines.append("- x1 (amplitudo P) dan x2 (rasio spektral) dihitung dari sinyal hasil rekonstruksi DWT pada jendela P; x3 dari interval RR sinyal terfilter.")
    lines.append("- Satuan: x1 dalam satuan sinyal (mV pada dataset ini), x2 dan x3 tak berdimensi. Sampel dengan fitur hilang dikeluarkan, tidak diisi nol.")
    lines.append("\n## Metrik agregat (mean ± std antar fold)\n")
    lines.append("| Metrik | Mean | Std | Jumlah fold valid |")
    lines.append("|---|---|---|---|")
    for k in ["accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc"]:
        lines.append(f"| {k} | {fmt(s.get(k + '_mean'))} | {fmt(s.get(k + '_std'))} | {s.get(k + '_n_folds')} |")
    if s.get("roc_auc_pooled") is not None:
        lines.append(f"\nROC-AUC pooled: **{fmt(s.get('roc_auc_pooled'))}**")
    lines.append("\n## Distribusi dan metrik per fold\n")
    lines.append("| Fold | n | Pos | Neg | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in result.per_fold.iterrows():
        lines.append(
            f"| {int(r['fold'])} | {int(r.get('n_samples', 0))} | {int(r.get('n_pos', 0))} | {int(r.get('n_neg', 0))} | "
            f"{fmt(r.get('accuracy'))} | {fmt(r.get('precision'))} | {fmt(r.get('recall_sensitivity'))} | "
            f"{fmt(r.get('specificity'))} | {fmt(r.get('f1_score'))} | {fmt(r.get('roc_auc'))} |"
        )
    lines.append("\n## Confusion matrix agregat (dari prediksi pooled FCM–ANFIS)\n")
    lines.append(f"| | Prediksi 0 (distant) | Prediksi 1 (pre-PAF) |")
    lines.append(f"|---|---|---|")
    lines.append(f"| Aktual 0 (distant) | {s.get('tn_pooled', 'n/a')} | {s.get('fp_pooled', 'n/a')} |")
    lines.append(f"| Aktual 1 (pre-PAF) | {s.get('fn_pooled', 'n/a')} | {s.get('tp_pooled', 'n/a')} |")
    if not result.baselines_summary.empty:
        lines.append("\n## Perbandingan baseline (split yang sama)\n")
        lines.append("| Model | Accuracy | F1 | ROC-AUC |")
        lines.append("|---|---|---|---|")
        lines.append(f"| FCM–ANFIS | {fmt(s.get('accuracy_mean'))} | {fmt(s.get('f1_score_mean'))} | {fmt(s.get('roc_auc_mean'))} |")
        for _, r in result.baselines_summary.iterrows():
            lines.append(f"| {r['model']} | {fmt(r.get('accuracy_mean'))} | {fmt(r.get('f1_score_mean'))} | {fmt(r.get('roc_auc_mean'))} |")
        lines.append("\n**Cara menghitung F1 dan baseline mayoritas.** F1 dihitung untuk kelas positif pre-PAF (label 1) "
                     "sebagai F1 = 2·precision·recall/(precision+recall) per fold, lalu dilaporkan sebagai mean ± std antar fold. "
                     "Baseline mayoritas memilih label dengan proporsi terbanyak pada data latih. Karena setiap fold seimbang "
                     "(5 pre-PAF dan 5 PAF-distant), proporsi bernilai tepat 0,5 sehingga terjadi seri dan kode memilih label 1. "
                     "Akibatnya baseline mayoritas menjadi pengklasifikasi konstan positif: recall 1, spesifisitas 0, akurasi 0,5. "
                     "F1-nya dapat terlihat tinggi karena F1 mengabaikan true negative; angka itu bukan bukti performa yang lebih baik.")
    if not result.cluster_selection.empty:
        cs = result.cluster_selection
        sil = cs.groupby("n_clusters")["silhouette"].mean()
        db = cs.groupby("n_clusters")["davies_bouldin"].mean()
        lines.append("\n## Klaster FCM (data latih per fold)\n")
        lines.append(f"- c utama = {cfg.fcm.n_clusters}; kandidat yang dievaluasi = "
                     f"{', '.join(str(int(x)) for x in cfg.fcm.cluster_candidates)}.")
        lines.append(f"- Silhouette rata-rata tertinggi: c={int(sil.idxmax())} ({fmt(sil.max())}); "
                     f"Davies–Bouldin rata-rata terendah: c={int(db.idxmin())} ({fmt(db.min())}). "
                     "Model utama tetap memakai c sesuai konfigurasi, bukan hasil optimasi indeks.")
    if not result.cluster_composition.empty:
        comp = result.cluster_composition
        both = int(((comp["n_pre_paf"] > 0) & (comp["n_paf_distant"] > 0)).sum())
        major = comp[["n_pre_paf", "n_paf_distant"]].max(axis=1) / comp["n_train"]
        lines.append(f"- Ukuran klaster {int(comp['n_train'].min())}–{int(comp['n_train'].max())} rekaman latih; "
                     f"{both}/{len(comp)} kombinasi fold–cluster memuat kedua kelas; porsi kelas terbanyak "
                     f"rata-rata {major.mean():.3f} (maksimum {major.max():.3f}). "
                     "Klaster tidak diberi makna klinis; lihat `cluster_composition.csv`.")
    lines.append("\n## Gambar yang dihasilkan\n")
    for name in figures:
        lines.append(f"- `figures/{name}.png` (dan `.svg` bila tersedia)")
    if result.notes:
        lines.append("\n## Catatan kegagalan/peringatan\n")
        for n in result.notes:
            lines.append(f"- {n}")
    lines.append("\n## Artefak\n")
    lines.append("Lihat `config.json`, `features.csv`, `fold_assignments.csv`, `predictions.csv`, `metrics_per_fold.csv`, `metrics_summary.csv`, "
                 "`cluster_centers.csv`, `cluster_composition.csv`, `cluster_selection.csv`, `membership_parameters.csv`, "
                 "`consequent_parameters.csv`, `training_history.csv`, `inference_trace.csv`, dan folder `model/`.")
    return "\n".join(lines) + "\n"


def build_readme(result: ExperimentResult, cfg: ExperimentConfig, rd: Path) -> str:
    lines = []
    lines.append(f"# Run {rd.name}\n")
    lines.append("Direktori ini berisi satu run eksperimen FCM–ANFIS untuk klasifikasi jendela EKG pre-PAF vs PAF-distant.\n")
    lines.append("## Cara membaca artefak\n")
    lines.append("- `config.json` — parameter lengkap, seed, versi paket, waktu, hash git.")
    lines.append("- `data_manifest.csv` / `pair_manifest.csv` — rekaman dan pasangan yang dikenali.")
    lines.append("- `validation_issues.csv` — masalah data yang ditemukan.")
    lines.append("- `features.csv` — fitur, label, ID, indeks jendela, status QC.")
    lines.append("- `fold_assignments.csv` — grup/subjek dan fold.")
    lines.append("- `predictions.csv` — y aktual/skor/prediksi per model dan fold.")
    lines.append("- `metrics_per_fold.csv`, `metrics_summary.csv`, `confusion_matrices.csv`.")
    lines.append("- `baselines_per_fold.csv`, `baselines_summary.csv`, `model_comparison.csv` — baseline pada split yang sama.")
    lines.append("- `cluster_centers.csv`, `cluster_composition.csv`, `cluster_selection.csv` — pusat/ukuran/komposisi klaster dan validasi c.")
    lines.append("- `membership_parameters.csv`, `consequent_parameters.csv`, `training_history.csv`, `inference_trace.csv`.")
    lines.append("- `report_summary.md` — ringkasan tabel dan angka untuk Bab Hasil.")
    lines.append("- `figures_manifest.csv` — daftar berkas gambar dan status keberadaannya.")
    lines.append("- `model/` — parameter ANFIS, scaler, dan pusat FCM per fold untuk dimuat kembali.")
    lines.append("- `figures/` — 12 gambar PNG 300 dpi + SVG (11 gambar wajib dan 1 contoh inferensi).\n")
    lines.append("## Batas interpretasi\n")
    lines.append("Bukan alat diagnosis klinis. Label berasal dari rekaman asal; ini klasifikasi jendela 30 detik, bukan prediksi onset. ")
    lines.append("FCM tidak memberi makna klinis otomatis pada klaster. Jangan mencampur hasil dari konfigurasi/split berbeda tanpa penanda.\n")
    return "\n".join(lines)


def fmt(v) -> str:
    if v is None:
        return "n/a"
    try:
        if isinstance(v, float) and not np.isfinite(v):
            return "n/a"
        return f"{float(v):.4f}"
    except Exception:
        return str(v)
