"""Streamlit GUI for FCM–ANFIS ECG pre-PAF vs PAF-distant experiments.

Run with:
    streamlit run app.py

This is a research/learning instrument, not a clinical diagnostic tool.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    ExperimentConfig, PreprocessConfig, RPeakConfig, PWaveConfig,
    FeatureConfig, FCMConfig, ANFISConfig, SplitConfig,
)
from src.data_loader import scan_dataset, build_pair_manifest, validate_manifest
from src.pipeline import (
    run_experiment, prepare_feature_table, get_cached_signal,
    FEATURE_COLUMNS, FEATURE_LABELS,
)
from src.artifacts import save_run
from src.persistence import create_run_dir, list_runs, write_json
from src import plotting

APP_TITLE = "Eksperimen FCM–ANFIS: Pre-PAF vs PAF-distant (AFPDB)"
DISCLAIMER = (
    "**Batas interpretasi.** Perangkat penelitian/pembelajaran, bukan alat diagnosis klinis. "
    "Label melekat pada rekaman asal: jendela 30 detik dari rekaman genap (pre-PAF) vs ganjil pasangannya (PAF-distant). "
    "Hasil **bukan** prediksi onset PAF 30 detik sebelumnya. Dataset kecil; jangan mengklaim generalisasi luas. "
    "FCM tidak memiliki makna klinis otomatis."
)

DEFAULT_DATASET = str(Path(__file__).resolve().parent / "paf-prediction-challenge-database-1.0.0")
DEFAULT_RESULTS = str(Path(__file__).resolve().parent / "results")


def _read_csv_safe(path) -> pd.DataFrame:
    """Read a CSV artifact, returning an empty frame for missing or empty files."""
    try:
        p = Path(path)
        return pd.read_csv(p) if p.exists() and p.stat().st_size > 0 else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def init_state():
    ss = st.session_state
    ss.setdefault("manifest", None)
    ss.setdefault("pair_manifest", None)
    ss.setdefault("issues", None)
    ss.setdefault("features", None)
    ss.setdefault("result", None)
    ss.setdefault("run_dir", None)
    ss.setdefault("logs", [])
    ss.setdefault("dataset_scanned", False)
    ss.setdefault("cfg", ExperimentConfig(dataset_dir=DEFAULT_DATASET))


def log(msg: str):
    st.session_state["logs"].append(msg)


def build_config_from_ui(ss, dataset_dir: str) -> ExperimentConfig:
    cfg = ss["cfg"]
    cfg.dataset_dir = dataset_dir
    return cfg


def render_sidebar():
    st.sidebar.title("Navigasi")
    st.sidebar.caption("Hasil disimpan di folder unik; run lama tidak ditimpa.")
    results_root = st.sidebar.text_input("Folder hasil", value=st.session_state.get("results_root", DEFAULT_RESULTS))
    st.session_state["results_root"] = results_root
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Ringkas alur")
    st.sidebar.markdown("1. Pilih data dan validasi.\n2. Periksa sinyal/fitur.\n3. Atur eksperimen dan jalankan.\n4. Tinjau metrik dan inferensi.\n5. Bandingkan run.")
    st.sidebar.markdown("---")
    st.sidebar.warning("Bukan alat diagnosis klinis.")


def tab_data():
    st.header("1. Data")
    st.info(DISCLAIMER)
    dataset_dir = st.text_input("Direktori dataset AFPDB", value=st.session_state["cfg"].dataset_dir)
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        scan = st.button("Pindai & Validasi Dataset", type="primary")
    with col2:
        use_feature_file = st.checkbox("Muat tabel fitur (CSV) — opsional", value=False)
    if scan:
        try:
            with st.spinner("Memindai file .hea dan memvalidasi…"):
                manifest = scan_dataset(dataset_dir)
                pair_manifest = build_pair_manifest(manifest)
                issues = validate_manifest(manifest, pair_manifest)
                st.session_state["manifest"] = manifest
                st.session_state["pair_manifest"] = pair_manifest
                st.session_state["issues"] = issues
                st.session_state["dataset_scanned"] = True
                st.session_state["cfg"].dataset_dir = dataset_dir
                st.success(f"Ditemukan {len(manifest)} rekaman; {len(pair_manifest)} pasangan (konvensi p01–p50).")
        except Exception as e:
            st.error(f"Gagal memindai dataset: {e}")
    if use_feature_file:
        feat_file = st.file_uploader("Pilih features.csv (sudah diekstrak)", type=["csv"])
        if feat_file is not None:
            try:
                df = pd.read_csv(feat_file)
                required = {"record_name", "pair_id", "label", "p_amplitude_mean", "p_spectral_ratio_10_15", "rr_kurtosis"}
                missing = required - set(df.columns)
                if missing:
                    st.error(f"Kolom wajib tidak ditemukan: {sorted(missing)}")
                else:
                    if "subject_id" not in df.columns:
                        df["subject_id"] = df["pair_id"].astype(str)
                    if "label_name" not in df.columns:
                        df["label_name"] = df["label"].map({0: "paf_distant", 1: "pre_paf"}).fillna("unknown")
                    if "channel" not in df.columns:
                        df["channel"] = st.session_state["cfg"].preprocess.channel
                    if "qc_status" not in df.columns:
                        df["qc_status"] = "ok"
                    st.session_state["features"] = df
                    st.session_state["features_source"] = "upload"
                    st.success(f"Tabel fitur dimuat: {len(df)} baris. Eksperimen akan memakai tabel ini.")
            except Exception as e:
                st.error(f"Gagal membaca CSV: {e}")

    manifest = st.session_state.get("manifest")
    if manifest is not None:
        st.subheader("Ringkasan rekaman")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total file .hea", len(manifest))
        c2.metric("Grup p (PAF)", int((manifest["group"] == "p").sum()))
        c3.metric("Grup n (kontrol)", int((manifest["group"] == "n").sum()))
        c4.metric("Rekaman test t", int((manifest["group"] == "t").sum()))
        st.caption("Grup `n*` dan `t*` TIDAK dimasukkan ke eksperimen utama. Continuation (`*c`) juga tidak.")
        try:
            all_channels = sorted({c for lst in manifest["sig_names"] for c in (lst if isinstance(lst, list) else [])})
            if all_channels:
                st.caption(f"Kanal terdeteksi di header: {', '.join(all_channels)}")
        except Exception:
            pass
        label_counts = manifest.groupby(["group", "label", "is_continuation"], dropna=False).size().reset_index(name="jumlah")
        st.markdown("**Jumlah rekaman per kelompok/kelas**")
        st.dataframe(label_counts, use_container_width=True, height=180)
        bad = manifest[~manifest["readable"]]
        if len(bad):
            st.error(f"{len(bad)} rekaman gagal dibaca header-nya.")
            st.dataframe(bad[["record_name", "file_path", "error"]], use_container_width=True, height=140)
        with st.expander("Manifest rekaman", expanded=False):
            show_cols = ["record_name", "group", "subject_id", "pair_id", "label", "is_continuation", "fs", "duration_sec", "n_sig", "sig_names", "readable", "error"]
            st.dataframe(manifest[[c for c in show_cols if c in manifest.columns]], use_container_width=True, height=320)

        pair_manifest = st.session_state.get("pair_manifest")
        if pair_manifest is not None:
            st.subheader("Manifest pasangan & validasi aturan")
            st.dataframe(pair_manifest, use_container_width=True, height=320)
            st.download_button(
                "Unduh manifest pasangan (CSV)",
                pair_manifest.to_csv(index=False).encode("utf-8"),
                file_name="pair_manifest.csv", mime="text/csv",
            )
        issues = st.session_state.get("issues") or []
        if issues:
            st.subheader("Masalah validasi")
            issues_df = pd.DataFrame(issues)
            errs = issues_df[issues_df["level"] == "error"]
            warns = issues_df[issues_df["level"] == "warning"]
            infos = issues_df[issues_df["level"] == "info"]
            if len(errs):
                st.error(f"{len(errs)} error — periksa sebelum menjalankan eksperimen.")
            if len(warns):
                st.warning(f"{len(warns)} peringatan.")
            if len(infos):
                st.info(f"{len(infos)} info.")
            st.dataframe(issues_df, use_container_width=True, height=220)
    else:
        st.caption("Belum ada dataset dipindai. Pilih folder lalu klik tombol di atas.")


def get_pair_for_preview() -> Optional[str]:
    pm = st.session_state.get("pair_manifest")
    if pm is None or pm.empty:
        return None
    usable = pm[pm["usable"]]
    if usable.empty:
        return None
    return str(usable.iloc[0]["pair_id"])


def tab_signal_features():
    st.header("2. Pengolahan sinyal & fitur")
    st.info(DISCLAIMER)
    cfg: ExperimentConfig = st.session_state["cfg"]
    if st.session_state.get("manifest") is None:
        st.warning("Pindai dataset terlebih dahulu pada tab Data.")
        return

    with st.expander("Pengaturan preprocessing, R-peak, P-wave, dan fitur", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            cfg.preprocess.channel = st.selectbox("Kanal EKG", ["ECG0", "ECG1"], index=0 if cfg.preprocess.channel == "ECG0" else 1)
            cfg.preprocess.bandpass_low_hz = st.number_input("Band-pass low (Hz)", min_value=0.1, max_value=20.0, value=float(cfg.preprocess.bandpass_low_hz), step=0.1)
            cfg.preprocess.bandpass_high_hz = st.number_input("Band-pass high (Hz)", min_value=1.0, max_value=64.0, value=float(cfg.preprocess.bandpass_high_hz), step=1.0)
        with c2:
            cfg.preprocess.filter_order = st.number_input("Orde filter Butterworth", min_value=1, max_value=8, value=int(cfg.preprocess.filter_order), step=1)
            cfg.preprocess.window_seconds = st.number_input("Durasi jendela (s)", min_value=5.0, max_value=120.0, value=float(cfg.preprocess.window_seconds), step=5.0)
            cfg.preprocess.window_position = st.selectbox("Posisi jendela", ["end", "start", "center"], index=["end", "start", "center"].index(cfg.preprocess.window_position))
        with c3:
            cfg.rpeak.method = st.selectbox("Deteksi R", ["pan_tompkins", "qrs_annotation"], index=["pan_tompkins", "qrs_annotation"].index(cfg.rpeak.method),
                                            help="Anotasi QRS afpdb berlabel unaudited dan hanya pembanding.")
            cfg.pwave.wavelet = st.selectbox("Wavelet DWT", ["db4", "db6", "sym4", "coif3"], index=["db4", "db6", "sym4", "coif3"].index(cfg.pwave.wavelet))
            cfg.pwave.dwt_level = st.number_input("Level DWT", min_value=1, max_value=8, value=int(cfg.pwave.dwt_level), step=1)
        c4, c5, c6 = st.columns(3)
        with c4:
            cfg.pwave.p_search_pre_r_start_sec = st.number_input("P search: R − start (s)", min_value=0.05, max_value=0.6, value=float(cfg.pwave.p_search_pre_r_start_sec), step=0.01)
            cfg.pwave.p_search_pre_r_end_sec = st.number_input("P search: R − end (s)", min_value=0.0, max_value=0.5, value=float(cfg.pwave.p_search_pre_r_end_sec), step=0.01)
        with c5:
            cfg.features.kurtosis_type = st.selectbox("Tipe kurtosis", ["fisher_excess", "pearson"], index=["fisher_excess", "pearson"].index(cfg.features.kurtosis_type))
            cfg.features.spectral_band_low_hz = st.number_input("Pita spektral P low (Hz)", min_value=1.0, max_value=30.0, value=float(cfg.features.spectral_band_low_hz), step=0.5)
            cfg.features.spectral_band_high_hz = st.number_input("Pita spektral P high (Hz)", min_value=2.0, max_value=40.0, value=float(cfg.features.spectral_band_high_hz), step=0.5)
        with c6:
            st.caption("Perilaku deteksi gagal")
            st.code("exclude_sample (tidak diisi nol)", language=None)
            st.caption("Kurtosis: `fisher_excess` = excess (normal 0); `pearson` = non-excess (normal 3).")

    if st.button("Ekstrak fitur untuk pratinjau", type="primary"):
        with st.spinner("Mengekstrak fitur dari seluruh pasangan…"):
            logs = []
            try:
                manifest, pair_manifest, issues, features, _ = prepare_feature_table(cfg, progress_cb=None)
                st.session_state["features"] = features
                st.session_state["features_source"] = "extracted"
                st.session_state["manifest"] = manifest
                st.session_state["pair_manifest"] = pair_manifest
                st.session_state["issues"] = issues
                st.success(f"Fitur diekstrak: {len(features)} baris.")
            except Exception as e:
                st.error(f"Ekstraksi gagal: {e}")

    features = st.session_state.get("features")
    if features is None:
        st.caption("Klik *Ekstrak fitur untuk pratinjau* untuk melihat nilai dan QC fitur.")
        return

    st.subheader("Pratinjau sinyal mentah, terfilter, R-peak, dan jendela P")
    pair_id = get_pair_for_preview()
    if pair_id:
        pm = st.session_state["pair_manifest"]
        row = pm[pm["pair_id"] == pair_id].iloc[0]
        which_label = st.radio("Rekaman", ["pre-PAF (genap)", "PAF-distant (ganjil)"], horizontal=True)
        which = "pre_paf" if which_label.startswith("pre-PAF") else "paf_distant"
        rec = row["pre_paf_record"] if which == "pre_paf" else row["distant_record"]
        cache = get_cached_signal(rec, cfg.preprocess.channel)
        if cache is None:
            st.warning("Pratinjau sinyal tidak tersedia (cache tidak ditemukan). Coba ekstrak ulang.")
        else:
            fig_path = Path(st.session_state.get("results_root", DEFAULT_RESULTS)) / "_preview"
            fig_path.mkdir(parents=True, exist_ok=True)
            try:
                plotting.plot_signal_raw_filtered(
                    cache["raw"], cache["filtered"], cache["fs"], cache["r_peaks"], cache["p_windows"],
                    cache["window_info"], str(fig_path / f"preview_{rec}_{which}"), dpi=150,
                )
                st.image(str(fig_path / f"preview_{rec}_{which}.png"), use_container_width=True)
            except Exception as e:
                st.error(f"Gagal membuat pratinjau: {e}")
            st.caption(
                f"{rec}: kanal {cache['meta']['channel_used']}, fs={cache['fs']} Hz, "
                f"jendela {cache['window_info']['window_start_sec']:.1f}–{cache['window_info']['window_end_sec']:.1f} s, "
                f"R-peak={len(cache['r_peaks'])}, jendela P valid={sum(1 for w in cache['p_windows'] if w.get('valid'))}."
            )
            with st.expander("Contoh isolasi gelombang P (sinyal DWT)"):
                if cache["p_windows"]:
                    for i, w in enumerate(cache["p_windows"][:5]):
                        if not w.get("valid"):
                            continue
                        s, e = w["p_start"], w["p_end"]
                        seg = cache["dwt"][s:e]
                        t = np.arange(len(seg)) / cache["fs"]
                        st.line_chart(pd.DataFrame({"waktu (s)": t, "DWT (mV)": seg}).set_index("waktu (s)"), height=160)
                    st.caption("Jendela P: R−start sampai R−end. Gelombang P diasumsikan sebelum R; kegagalan terlihat dari sinyal.")
                else:
                    st.warning("Tidak ada jendela P valid untuk ditampilkan.")

    st.subheader("Tabel fitur & QC")
    st.caption("Satuan: x1 = satuan sinyal (mV), x2 = rasio tak berdimensi, x3 = kurtosis tak berdimensi. Fitur hilang dikeluarkan, tidak diisi nol.")
    show_cols = ["record_name", "pair_id", "subject_id", "label_name", "label", "channel", "fs", "window_start_sec", "window_end_sec",
                 "n_r_peaks", "n_rr", "n_p_windows_valid", "p_amplitude_mean", "p_spectral_ratio_10_15", "rr_kurtosis",
                 "rr_kurtosis_fisher", "rr_kurtosis_pearson", "qc_status", "qc_notes"]
    st.dataframe(features[[c for c in show_cols if c in features.columns]], use_container_width=True, height=360)
    miss = features[features["qc_status"] != "ok"]
    if len(miss):
        st.warning(f"{len(miss)} sampel berstatus QC tidak ok dan akan dikeluarkan dari pelatihan (tidak diisi nol).")
        st.dataframe(miss[["record_name", "label_name", "qc_status", "qc_notes"]], use_container_width=True, height=180)
    else:
        st.success("Semua sampel berstatus QC ok.")
    st.download_button("Unduh tabel fitur (CSV)", features.to_csv(index=False).encode("utf-8"),
                       file_name="features_preview.csv", mime="text/csv")
    valid_feats = features[features["qc_status"] == "ok"] if "qc_status" in features.columns else features
    if len(valid_feats) > 0:
        st.subheader("Distribusi fitur (sampel QC ok)")
        preview_dir = Path(st.session_state.get("results_root", DEFAULT_RESULTS)) / "_preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        try:
            plotting.plot_feature_distributions(valid_feats, str(preview_dir / "feature_distributions_preview"), dpi=150)
            st.image(str(preview_dir / "feature_distributions_preview.png"), use_container_width=True)
        except Exception as e:
            st.caption(f"Distribusi fitur tidak dapat digambar: {e}")


def tab_experiment():
    st.header("3. Eksperimen")
    st.info(DISCLAIMER)
    cfg: ExperimentConfig = st.session_state["cfg"]
    if st.session_state.get("manifest") is None:
        st.warning("Pindai dataset terlebih dahulu pada tab Data.")
        return
    issues = st.session_state.get("issues") or []
    errs = [i for i in issues if i.get("level") == "error"]
    warns = [i for i in issues if i.get("level") == "warning"]
    if errs:
        st.error(f"{len(errs)} error validasi data. Periksa tab Data sebelum menjalankan.")
    elif warns:
        st.warning(f"{len(warns)} peringatan validasi data; eksperimen masih dapat dijalankan tetapi periksa tab Data.")
    with st.expander("Split, FCM, ANFIS, dan baseline", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            cfg.split.strategy = st.selectbox("Strategi CV", ["StratifiedGroupKFold", "GroupKFold"], index=0)
            cfg.split.n_splits = st.number_input("Jumlah fold", min_value=2, max_value=10, value=int(cfg.split.n_splits), step=1)
            cfg.split.seed = st.number_input("Seed split", min_value=0, max_value=99999, value=int(cfg.split.seed), step=1)
        with c2:
            cfg.fcm.n_clusters = st.number_input("Jumlah klaster FCM c", min_value=2, max_value=8, value=int(cfg.fcm.n_clusters), step=1)
            cfg.fcm.m = st.number_input("Eksponen m", min_value=1.1, max_value=4.0, value=float(cfg.fcm.m), step=0.1)
            cfg.fcm.tolerance = st.number_input("Toleransi FCM", min_value=1e-9, max_value=1e-2, value=float(cfg.fcm.tolerance), format="%.2e")
        with c3:
            cfg.fcm.max_iter = st.number_input("Maks iterasi FCM", min_value=10, max_value=5000, value=int(cfg.fcm.max_iter), step=10)
            cfg.fcm.seed = st.number_input("Seed FCM", min_value=0, max_value=99999, value=int(cfg.fcm.seed), step=1)
            cfg.fcm.run_cluster_selection = st.checkbox("Eksperimen pemilihan c (Silhouette/DB, data latih saja)", value=bool(cfg.fcm.run_cluster_selection))
        c4, c5, c6 = st.columns(3)
        with c4:
            cfg.anfis.n_rules = int(cfg.fcm.n_clusters)
            st.number_input("Jumlah aturan ANFIS (mengikuti c)", value=int(cfg.fcm.n_clusters), disabled=True)
            cfg.anfis.lse_lambda = st.number_input("Ridge LSE λ", min_value=1e-8, max_value=1.0, value=float(cfg.anfis.lse_lambda), format="%.1e")
            cfg.anfis.and_operator = st.selectbox("Operator AND", ["product", "min"], index=0)
        with c5:
            cfg.anfis.max_epochs = st.number_input("Maks epoch ANFIS", min_value=5, max_value=1000, value=int(cfg.anfis.max_epochs), step=5)
            cfg.anfis.learning_rate = st.number_input("Learning rate", min_value=1e-5, max_value=1.0, value=float(cfg.anfis.learning_rate), format="%.4f")
            cfg.anfis.sigma_min = st.number_input("Sigma minimum", min_value=1e-4, max_value=1.0, value=float(cfg.anfis.sigma_min), format="%.3f")
        with c6:
            cfg.anfis.classification_threshold = st.number_input("Ambang klasifikasi", min_value=0.0, max_value=1.0, value=float(cfg.anfis.classification_threshold), step=0.05)
            cfg.anfis.clip_output = st.checkbox("Clip skor ke [0,1] hanya untuk presentasi", value=bool(cfg.anfis.clip_output))
            cfg.run_baselines = st.checkbox("Sertakan baseline", value=bool(cfg.run_baselines))
            cfg.baseline_models = st.multiselect("Baseline", ["majority", "logistic_regression"], default=cfg.baseline_models)

    st.caption("Normalisasi Min–Max di-fit hanya pada data latih setiap fold, lalu diterapkan ke validasi fold tersebut. Tidak ada normalisasi global sebelum split.")
    features_override = None
    if st.session_state.get("features_source") == "upload":
        use_upload = st.checkbox("Gunakan tabel fitur yang dimuat (tanpa ekstraksi ulang)", value=True)
        if use_upload:
            features_override = st.session_state.get("features")
        else:
            st.caption("Tabel fitur yang dimuat diabaikan; fitur akan diekstrak ulang dari dataset.")
    if st.button("Jalankan Eksperimen", type="primary"):
        st.session_state["logs"] = []
        progress = st.progress(0.0, text="Menyiapkan…")
        status = st.empty()
        try:
            # prepare features (uses cache for previews)
            logs = st.session_state["logs"]
            def log_cb(m):
                logs.append(m)
            def prog_cb(i, n, msg=""):
                try:
                    progress.progress(min(0.95, (i + 1) / max(1, n)), text=msg)
                except Exception:
                    pass
            with st.spinner("Mengekstrak fitur dan menjalankan CV…"):
                result = run_experiment(cfg, progress_cb=prog_cb, log_cb=log_cb, features_override=features_override)
            progress.progress(1.0, text="Menyimpan artefak…")
            results_root = st.session_state.get("results_root", DEFAULT_RESULTS)
            run_dir = create_run_dir(results_root)
            save_run(result, cfg, str(run_dir))
            st.session_state["result"] = result
            st.session_state["run_dir"] = str(run_dir)
            st.session_state["features"] = result.features
            st.success(f"Run selesai dan disimpan: `{run_dir}`")
            progress.empty()
            with st.expander("Log eksekusi", expanded=False):
                st.text("\n".join(logs) if logs else "(tidak ada log)")
            st.info("Buka tab **Hasil** untuk metrik, gambar, dan jejak inferensi. Folder hasil dapat dibuka dari tab Data atau eksplorer.")
        except Exception as e:
            progress.empty()
            st.error(f"Eksperimen gagal: {e}")
            with st.expander("Log", expanded=True):
                st.text("\n".join(st.session_state.get("logs", [])))


def show_result_overview(result, cfg: ExperimentConfig):
    s = result.summary
    st.subheader("Metrik agregat (mean ± std antar fold)")
    c = st.columns(6)
    metrics = [
        ("Accuracy", s.get("accuracy_mean"), s.get("accuracy_std")),
        ("Precision", s.get("precision_mean"), s.get("precision_std")),
        ("Recall/Sens.", s.get("recall_sensitivity_mean"), s.get("recall_sensitivity_std")),
        ("Specificity", s.get("specificity_mean"), s.get("specificity_std")),
        ("F1", s.get("f1_score_mean"), s.get("f1_score_std")),
        ("ROC-AUC", s.get("roc_auc_mean"), s.get("roc_auc_std")),
    ]
    for col, (name, mean, std) in zip(c, metrics):
        if mean is None:
            col.metric(name, "n/a")
        else:
            col.metric(name, f"{mean:.3f}", delta=f"± {std:.3f}" if std is not None else None)
    st.caption(
        f"Grup: {s.get('n_groups')} • rekaman dipakai: {s.get('n_records_used')}/{s.get('n_records_total')} • "
        f"dikeluarkan: {s.get('n_excluded')} • fold: {s.get('n_folds')} • strategi: {s.get('strategy')} • "
        f"subjek/pasangan: {s.get('n_subjects_pairs')} • ambang: {cfg.anfis.classification_threshold}"
    )
    if s.get("roc_auc_pooled") is not None:
        st.caption(f"ROC-AUC pooled (dari prediksi semua fold): {s['roc_auc_pooled']:.3f}")

    st.subheader("Metrik per fold")
    st.dataframe(result.per_fold, use_container_width=True, height=260)

    st.subheader("Confusion matrix agregat (FCM–ANFIS, pooled)")
    tn, fp, fn, tp = s.get("tn_pooled"), s.get("fp_pooled"), s.get("fn_pooled"), s.get("tp_pooled")
    if None not in (tn, fp, fn, tp):
        cm = np.array([[tn, fp], [fn, tp]])
        st.dataframe(pd.DataFrame(cm, index=["Aktual 0 (distant)", "Aktual 1 (pre-PAF)"],
                                  columns=["Prediksi 0 (distant)", "Prediksi 1 (pre-PAF)"]), use_container_width=True)
    else:
        st.warning("Confusion matrix agregat tidak tersedia.")

    st.subheader("Baseline pada split yang sama")
    if not result.baselines_summary.empty:
        st.dataframe(result.baselines_summary, use_container_width=True)
        st.caption("Baseline adalah pembanding eksperimen, bukan pengganti model utama.")
        st.caption(
            "F1 dihitung untuk kelas positif pre-PAF (label 1): F1 = 2·P·R/(P+R), lalu dirata-ratakan antar fold. "
            "Mayoritas memilih label dengan proporsi terbanyak pada data latih; karena tiap fold seimbang (5 positif/5 negatif), "
            "pemilihan menjadi seri dan kode memilih label 1, sehingga baseline mayoritas berperilaku sebagai pengklasifikasi konstan "
            "positif (recall 1, spesifisitas 0, akurasi 0,5). F1-nya (0,667) terlihat tinggi semata karena F1 mengabaikan true negative; "
            "jangan menafsirkannya sebagai performa yang lebih baik daripada model."
        )
    else:
        st.caption("Baseline tidak dijalankan.")

    st.subheader("Fold assignment (dapat diekspor)")
    if not result.fold_assignments.empty:
        st.dataframe(result.fold_assignments, use_container_width=True, height=220)
        st.download_button("Unduh fold assignment (CSV)", result.fold_assignments.to_csv(index=False).encode("utf-8"),
                           file_name="fold_assignments.csv", mime="text/csv")
    else:
        st.caption("Fold assignment tidak tersedia.")

    st.subheader("Pemilihan jumlah klaster (data latih saja)")
    if not result.cluster_selection.empty:
        st.dataframe(result.cluster_selection, use_container_width=True, height=220)
        st.caption("Silhouette (maks lebih baik) dan Davies–Bouldin (min lebih baik). Tidak ada fold uji yang dipakai untuk memilih c.")
    else:
        st.caption("Eksperimen pemilihan c tidak dijalankan.")

    st.subheader("Ukuran dan komposisi klaster (data latih per fold)")
    if not result.cluster_composition.empty:
        st.dataframe(result.cluster_composition, use_container_width=True, height=240)
        st.caption("Komposisi label dihitung dari penugasan keras (membership maksimum) pada data latih. Ini bukti data, bukan makna klinis klaster.")
    else:
        st.caption("Komposisi klaster tidak tersedia.")

    st.subheader("Gambar utama run")
    rd = Path(st.session_state["run_dir"]) if st.session_state.get("run_dir") else None
    if rd:
        names = [
            ("signal_raw_filtered", "Sinyal mentah/terfilter"),
            ("feature_distributions", "Distribusi fitur"),
            ("fcm_cluster_projection", "Proyeksi klaster FCM"),
            ("fcm_cluster_validation", "Validasi klaster"),
            ("membership_before_after", "Fungsi keanggotaan sebelum/sesudah"),
            ("training_loss", "Loss pelatihan"),
            ("confusion_matrix_per_fold", "Confusion matrix per fold"),
            ("confusion_matrix_aggregate", "Confusion matrix agregat"),
            ("roc_curve", "Kurva ROC"),
            ("metric_comparison", "Perbandingan metrik"),
            ("inference_trace", "Jejak inferensi"),
            ("inference_examples", "Contoh inferensi benar vs salah"),
        ]
        for key, label in names:
            p = rd / "figures" / f"{key}.png"
            if p.exists():
                st.markdown(f"**{label}**")
                st.image(str(p), use_container_width=True)
        st.download_button("Unduh ringkasan (Markdown)", (rd / "report_summary.md").read_text(encoding="utf-8"),
                           file_name="report_summary.md", mime="text/markdown")


def tab_results():
    st.header("4. Hasil dan inferensi")
    st.info(DISCLAIMER)
    result = st.session_state.get("result")
    if result is None:
        st.caption("Belum ada run di sesi ini. Jalankan eksperimen atau muat run tersimpan di tab Perbandingan.")
        return
    cfg: ExperimentConfig = st.session_state["cfg"]
    show_result_overview(result, cfg)

    run_dir = st.session_state.get("run_dir")
    if run_dir:
        st.markdown(f"**Direktori run:** `{run_dir}`")
        if st.button("Buka folder hasil"):
            try:
                import os as _os
                _os.startfile(run_dir)  # Windows Explorer; no-op/error on other OS
                st.success("Folder hasil dibuka di explorer.")
            except Exception as e:
                st.info(f"Tidak dapat membuka folder otomatis: {e}. Silakan buka manual: {run_dir}")
        if Path(run_dir).exists() and (Path(run_dir) / "report_summary.md").exists():
            st.download_button("Unduh ringkasan run (Markdown)",
                               (Path(run_dir) / "report_summary.md").read_text(encoding="utf-8"),
                               file_name="report_summary.md", mime="text/markdown")

    st.header("Jejak inferensi sampel tunggal")
    tr = result.inference_trace
    if tr.empty:
        st.warning("Jejak inferensi tidak tersedia.")
        return
    idx = st.selectbox(
        "Pilih sampel",
        list(range(len(tr))),
        format_func=lambda i: (
            f"{'✓ benar' if bool(tr.iloc[i].get('correct', tr.iloc[i]['y_true'] == tr.iloc[i]['y_pred'])) else '✗ salah'} | "
            f"{tr.iloc[i]['record_name']} (fold {tr.iloc[i]['fold']}, y={tr.iloc[i]['y_true']}, ŷ={tr.iloc[i]['y_pred']})"
        ),
    )
    row = tr.iloc[idx]
    st.markdown("**Fitur mentah dan ternormalisasi**")
    fcols = []
    for name in FEATURE_COLUMNS:
        fcols.append({
            "fitur": name,
            "mentah": row.get(f"{name}_raw"),
            "ternormalisasi": row.get(f"{name}_normalized"),
        })
    st.dataframe(pd.DataFrame(fcols), use_container_width=True)
    st.markdown("**Derajat keanggotaan Gaussian per aturan/fitur**")
    mu_rows = []
    n_rules = len(str(row["w"]).split(","))
    for r in range(n_rules):
        rec_mu = {"aturan": r}
        for k, name in enumerate(FEATURE_COLUMNS):
            col = f"mu_rule{r}_feature{k+1}"
            rec_mu[name] = row.get(col, None)
        mu_rows.append(rec_mu)
    if mu_rows:
        st.dataframe(pd.DataFrame(mu_rows), use_container_width=True)
    st.markdown("**Firing strength, firing strength ternormalisasi, dan keluaran lokal**")
    trace_df = pd.DataFrame({
        "aturan": list(range(n_rules)),
        "firing_w": [float(x) for x in str(row["w"]).split(",")],
        "wbar": [float(x) for x in str(row["wbar"]).split(",")],
        "rule_output": [float(x) for x in str(row["rule_output"]).split(",")],
    })
    st.dataframe(trace_df, use_container_width=True)
    st.markdown(f"**Skor akhir (raw):** {row['y_score_raw']:.6f}  |  **Skor presentasi:** {row['y_score']:.6f}  |  **Ambang:** {row['threshold']}  |  **Prediksi:** {row['y_pred']}  |  **Label aktual:** {row['y_true']}")
    status = "BENAR" if int(row['y_pred']) == int(row['y_true']) else "SALAH"
    st.caption(f"Status klasifikasi sampel ini: **{status}**. Keluaran ANFIS bukan risiko klinis terkalibrasi.")
    st.caption("Keluaran ANFIS bukan risiko klinis terkalibrasi. Jika skor di luar [0,1], nilai mentah dilaporkan; clipping hanya untuk presentasi jika diaktifkan.")

    st.header("Penjelasan aturan (parameter numerik)")
    rd = Path(st.session_state["run_dir"]) if st.session_state.get("run_dir") else None
    if rd and (rd / "membership_parameters.csv").exists():
        mp = pd.read_csv(rd / "membership_parameters.csv")
        st.dataframe(mp[mp["fold"] == int(row["fold"])], use_container_width=True)
    if rd and (rd / "consequent_parameters.csv").exists():
        cp = pd.read_csv(rd / "consequent_parameters.csv")
        st.dataframe(cp[cp["fold"] == int(row["fold"])], use_container_width=True)
    st.caption("Pusat/lebar/koefisien hanya parameter numerik. Klaster FCM tidak memiliki makna klinis otomatis; jangan memberi nama 'risiko tinggi' dari urutan klaster.")

    st.subheader("Sampel salah klasifikasi")
    mp = result.predictions[(result.predictions["model"] == "fcm_anfis") & (result.predictions["y_true"] != result.predictions["y_pred"])]
    if len(mp):
        feat_cols = ["record_name"] + [c for c in FEATURE_COLUMNS if c in result.features.columns]
        feat_small = result.features[feat_cols].drop_duplicates("record_name") if "record_name" in result.features.columns else pd.DataFrame()
        if not feat_small.empty:
            mp = mp.merge(feat_small, on="record_name", how="left")
        cols = ["fold", "record_name", "pair_id", "subject_id", "label_name", "y_true", "y_score", "y_pred"] + [c for c in FEATURE_COLUMNS if c in mp.columns]
        st.dataframe(mp[[c for c in cols if c in mp.columns]], use_container_width=True)
    else:
        st.success("Tidak ada salah klasifikasi pada pooled predictions.")


def tab_compare():
    st.header("5. Perbandingan run")
    st.info(DISCLAIMER)
    results_root = st.session_state.get("results_root", DEFAULT_RESULTS)
    runs = list_runs(results_root)
    if runs.empty:
        st.caption("Belum ada run tersimpan.")
        return
    st.dataframe(runs, use_container_width=True)
    selectable = runs["run_id"].tolist()
    chosen = st.multiselect("Pilih run untuk dibandingkan", selectable, default=selectable[-2:])
    loaded = []
    for run_id in chosen:
        path = Path(results_root) / run_id
        cfg_path = path / "config.json"
        if not cfg_path.exists():
            continue
        with open(cfg_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        summ = pd.read_csv(path / "metrics_summary.csv") if (path / "metrics_summary.csv").exists() else pd.DataFrame()
        loaded.append((run_id, meta, summ))
    if not loaded:
        st.warning("Tidak ada run valid yang dipilih.")
        return
    rows = []
    for run_id, meta, summ in loaded:
        cfg = meta.get("config", {})
        row = {"run_id": run_id, "created_at": meta.get("created_at"),
               "n_clusters": cfg.get("fcm", {}).get("n_clusters"),
               "m": cfg.get("fcm", {}).get("m"),
               "fold": cfg.get("split", {}).get("n_splits"),
               "strategy": cfg.get("split", {}).get("strategy"),
               "seed": cfg.get("fcm", {}).get("seed"),
               "channel": cfg.get("preprocess", {}).get("channel"),
               "low_hz": cfg.get("preprocess", {}).get("bandpass_low_hz"),
               "high_hz": cfg.get("preprocess", {}).get("bandpass_high_hz")}
        if not summ.empty:
            for k in ["accuracy_mean", "precision_mean", "recall_sensitivity_mean", "specificity_mean", "f1_score_mean", "roc_auc_mean"]:
                row[k] = summ.iloc[0].get(k)
        rows.append(row)
    st.subheader("Perbandingan konfigurasi & metrik")
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.caption("Jangan menggabungkan hasil dari konfigurasi/split berbeda tanpa penanda. Bandingkan hanya run dengan protokol serupa.")

    st.subheader("Metrik per fold untuk run terpilih")
    for run_id, meta, summ in loaded:
        p = Path(results_root) / run_id / "metrics_per_fold.csv"
        if p.exists():
            st.markdown(f"**{run_id}**")
            st.dataframe(pd.read_csv(p), use_container_width=True, height=200)
    if chosen:
        fig_dir = Path(results_root) / chosen[0] / "figures"
        for fname in ["metric_comparison.png", "roc_curve.png", "confusion_matrix_aggregate.png"]:
            if (fig_dir / fname).exists():
                st.markdown(f"**{fname}** (dari {chosen[0]})")
                st.image(str(fig_dir / fname), use_container_width=True)
    # load a run into session for viewing
    if not chosen:
        st.caption("Pilih minimal satu run untuk memuat/membandingkan detail.")
    if st.button("Muat run terpilih ke tab Hasil"):
        if not chosen:
            st.warning("Pilih minimal satu run terlebih dahulu.")
            return
        run_id = chosen[0]
        path = Path(results_root) / run_id
        try:
            from src.pipeline import ExperimentResult
            from src.config import ExperimentConfig as EC
            with open(path / "config.json", "r", encoding="utf-8") as f:
                meta = json.load(f)
            cfg_d = meta["config"]
            cfg = ExperimentConfig(dataset_dir=cfg_d.get("dataset_dir", ""))
            # populate simple config values
            for section in ["preprocess", "rpeak", "pwave", "features", "fcm", "anfis", "split"]:
                if section in cfg_d and hasattr(cfg, section):
                    target = getattr(cfg, section)
                    for k, v in cfg_d[section].items():
                        if hasattr(target, k):
                            setattr(target, k, v)
            st.session_state["cfg"] = cfg
            summary_df = _read_csv_safe(path / "metrics_summary.csv")
            r = ExperimentResult(
                config=cfg_d,
                manifest=_read_csv_safe(path / "data_manifest.csv"),
                pair_manifest=_read_csv_safe(path / "pair_manifest.csv"),
                validation_issues=_read_csv_safe(path / "validation_issues.csv").to_dict(orient="records"),
                features=_read_csv_safe(path / "features.csv"),
                fold_assignments=_read_csv_safe(path / "fold_assignments.csv"),
                predictions=_read_csv_safe(path / "predictions.csv"),
                per_fold=_read_csv_safe(path / "metrics_per_fold.csv"),
                summary=summary_df.iloc[0].to_dict() if not summary_df.empty else {},
                baselines_per_fold=_read_csv_safe(path / "baselines_per_fold.csv"),
                baselines_summary=_read_csv_safe(path / "baselines_summary.csv"),
                cluster_selection=_read_csv_safe(path / "cluster_selection.csv"),
                cluster_centers=_read_csv_safe(path / "cluster_centers.csv"),
                cluster_composition=_read_csv_safe(path / "cluster_composition.csv"),
                membership_params=_read_csv_safe(path / "membership_parameters.csv"),
                consequent_params=_read_csv_safe(path / "consequent_parameters.csv"),
                training_history=_read_csv_safe(path / "training_history.csv"),
                inference_trace=_read_csv_safe(path / "inference_trace.csv"),
            )
            st.session_state["result"] = r
            st.session_state["run_dir"] = str(path)
            st.success(f"Run {run_id} dimuat. Buka tab Hasil.")
        except Exception as e:
            st.error(f"Gagal memuat run: {e}")

    st.subheader("Buka direktori hasil")
    chosen_dir = Path(results_root) / chosen[0] if chosen else None
    if chosen_dir:
        st.code(str(chosen_dir))
        st.caption("Di Windows, buka lewat Explorer. Aplikasi tidak membuka shell otomatis demi keamanan.")


def main():
    st.set_page_config(page_title="FCM–ANFIS EKG PAF", page_icon="🫀", layout="wide")
    init_state()
    st.title(APP_TITLE)
    render_sidebar()
    tabs = st.tabs(["Data", "Sinyal & Fitur", "Eksperimen", "Hasil & Inferensi", "Perbandingan Run"])
    with tabs[0]:
        tab_data()
    with tabs[1]:
        tab_signal_features()
    with tabs[2]:
        tab_experiment()
    with tabs[3]:
        tab_results()
    with tabs[4]:
        tab_compare()
    st.divider()
    st.caption("Aplikasi penelitian. Tidak untuk diagnosis klinis. Data uji t* tidak digunakan untuk evaluasi terawasi.")


if __name__ == "__main__":
    main()
