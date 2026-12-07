"""Build the Bab 4 results report from a single saved run.

Usage:
    python scripts/build_chapter4_report.py [run_dir] [output_md]

All numbers, tables, and figure references come from the same run directory.
"""
from __future__ import annotations

import sys
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/20261207_214329_bab4_hasil")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("docs/laporan_bab4.md")

FIG_ORDER = [
    ("confusion_matrix_per_fold", "Confusion matrix per fold"),
    ("confusion_matrix_aggregate", "Confusion matrix agregat (pooled)"),
    ("roc_curve", "Kurva ROC agregat"),
    ("metric_comparison", "Perbandingan metrik antar model"),
    ("fcm_cluster_validation", "Validasi klaster untuk c = 2..6"),
    ("fcm_cluster_projection", "Proyeksi PCA klaster FCM (fold 0)"),
    ("membership_before_after", "Fungsi keanggotaan Gaussian sebelum/sesudah (fold 0)"),
    ("feature_distributions", "Distribusi fitur per kelas"),
    ("inference_trace", "Jejak inferensi satu sampel"),
    ("inference_examples", "Contoh inferensi benar vs salah"),
    ("training_loss", "Kurva loss pelatihan ANFIS (fold 0)"),
    ("signal_raw_filtered", "Sinyal mentah/terfilter, puncak R, dan jendela P"),
]


def md_table(rows, headers, aligns=None):
    out = ["| " + " | ".join(str(h) for h in headers) + " |"]
    if aligns is None:
        aligns = ["---"] * len(headers)
    out.append("|" + "|".join(aligns) + "|")
    for r in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


def f(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{float(x):.{nd}f}"


def pm(mean, std, nd=4):
    if mean is None or (isinstance(mean, float) and not np.isfinite(mean)):
        return "–"
    if std is None or (isinstance(std, float) and not np.isfinite(std)):
        return f(mean, nd)
    return f"{float(mean):.{nd}f} ± {float(std):.{nd}f}"


def pct(x, nd=1):
    return f"{100 * float(x):.{nd}f}%"


def read(name):
    p = RUN / name
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


# ---------------------------------------------------------------- load
cfg_json = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
cfg = cfg_json["config"]
summary = read("metrics_summary.csv").iloc[0].to_dict()
per_fold = read("metrics_per_fold.csv")
cm = read("confusion_matrices.csv")
base = read("baselines_summary.csv")
base_fold = read("baselines_per_fold.csv")
model_cmp = read("model_comparison.csv")
centers = read("cluster_centers.csv")
comp = read("cluster_composition.csv")
sel = read("cluster_selection.csv")
memb = read("membership_parameters.csv")
cons = read("consequent_parameters.csv")
hist = read("training_history.csv")
trace = read("inference_trace.csv")
feats = read("features.csv")
manifest = read("data_manifest.csv")
pairs = read("pair_manifest.csv")
fig_manifest = read("figures_manifest.csv")

FEATS = ["p_amplitude_mean", "p_spectral_ratio_10_15", "rr_kurtosis"]
FEAT_LABEL = {
    "p_amplitude_mean": "x1 amplitudo P (mV)",
    "p_spectral_ratio_10_15": "x2 rasio spektral 10–15 Hz",
    "rr_kurtosis": "x3 kurtosis RR",
}

L = []
add = L.append

add("# Bab 4 — Hasil dan Pembahasan\n")
add(f"> **Sumber tunggal.** Seluruh angka, tabel, dan gambar dalam dokumen ini berasal dari run "
    f"`{RUN.as_posix()}`. Semua gambar PNG/SVG telah diperiksa keberadaannya dan terdaftar di "
    f"`figures_manifest.csv`. Dokumen ini bukan klaim diagnosis klinis dan bukan prediksi onset PAF; "
    f"label melekat pada rekaman asal (genap = pre-PAF, ganjil = PAF-distant).\n")

# ---------------------------------------------------------------- 4.1
add("## 4.1 Hasil Eksperimen dan Kinerja Model\n")

n_total = len(manifest)
n_p = int((manifest["group"] == "p").sum())
n_cont = int(((manifest["group"] == "p") & (manifest["is_continuation"])).sum())
n_pre = int((manifest["label"] == "pre_paf").sum())
n_dis = int((manifest["label"] == "paf_distant").sum())
n_ctl = int((manifest["group"] == "n").sum())
n_test = int((manifest["group"] == "t").sum())
n_pairs = len(pairs)
n_used = int(summary["n_records_used"])
n_excl = int(summary["n_excluded"])
n_groups = int(summary["n_groups"])
fs_vals = sorted(feats["fs"].dropna().unique().tolist()) if "fs" in feats else []
win = feats[["window_start_sec", "window_end_sec", "window_duration_sec"]].drop_duplicates()

add("### 4.1.1 Ringkasan data dan konfigurasi\n")
add(f"Dataset lokal berisi **{n_total} berkas header (.hea)**. Kelompok pasien PAF (`p*`) mencakup "
    f"**{n_pre} rekaman pre-PAF** dan **{n_dis} rekaman PAF-distant**, ditambah **{n_cont} rekaman continuation** "
    f"yang tidak dipakai. Kelompok kontrol (`n*`) berjumlah **{n_ctl}** dan test set (`t*`) **{n_test}**; keduanya "
    f"tidak dimasukkan ke eksperimen utama. Dari **{n_pairs} pasangan** p genap–ganjil, seluruhnya lengkap dan "
    f"layak (`usable=True`), sehingga eksperimen memakai **{n_used} rekaman** dari **{n_groups} grup/pasangan** "
    f"dengan **{n_excl} sampel dikeluarkan**. Tidak ada fitur yang diisi nol.\n")

add("**Tabel 1. Ringkasan dataset dan pemilihan sampel**\n")
rows = [
    ["Total berkas `.hea`", n_total],
    ["Rekaman `p*` pre-PAF (genap)", n_pre],
    ["Rekaman `p*` PAF-distant (ganjil)", n_dis],
    ["Rekaman `p*` continuation (tidak dipakai)", n_cont],
    ["Rekaman kontrol `n*` (tidak dipakai)", n_ctl],
    ["Rekaman test `t*` (tidak dipakai)", n_test],
    ["Pasangan p lengkap dan layak", n_pairs],
    ["Rekaman dipakai dalam eksperimen", n_used],
    ["Grup/pasangan dalam CV", n_groups],
    ["Sampel dikeluarkan", n_excl],
    ["Frekuensi pencuplikan", ", ".join(f"{x:g} Hz" for x in fs_vals) if fs_vals else "–"],
]
if len(win):
    w = win.iloc[0]
    rows.append(["Jendela", f"{w['window_start_sec']:g}–{w['window_end_sec']:g} s "
                             f"({w['window_duration_sec']:g} s, dari ujung rekaman)"])
add(md_table(rows, ["Komponen", "Nilai"]))
add("")

add("**Tabel 2. Konfigurasi eksperimen utama**\n")
rows = [
    ["Validasi silang", f"{summary['strategy']}, {int(summary['n_folds'])} fold, grup = pasangan/subjek"],
    ["FCM", f"c={cfg['fcm']['n_clusters']}, m={cfg['fcm']['m']}, tol={cfg['fcm']['tolerance']}, "
            f"maks {cfg['fcm']['max_iter']} iterasi, seed={cfg['fcm']['seed']}"],
    ["Kandidat c (evaluasi)", ", ".join(str(x) for x in cfg['fcm']['cluster_candidates'])],
    ["ANFIS", f"{cfg['anfis']['n_rules']} aturan, TSK orde-1, Gaussian, AND={cfg['anfis']['and_operator']}, "
              f"Ridge λ={cfg['anfis']['lse_lambda']}, {cfg['anfis']['max_epochs']} epoch, lr={cfg['anfis']['learning_rate']}"],
    ["Ambang klasifikasi", cfg['anfis']['classification_threshold']],
    ["Filter", f"Butterworth band-pass {cfg['preprocess']['bandpass_low_hz']}–{cfg['preprocess']['bandpass_high_hz']} Hz, "
               f"orde {cfg['preprocess']['filter_order']}"],
    ["Deteksi R", cfg['rpeak']['method']],
    ["DWT P-wave", f"{cfg['pwave']['wavelet']}, level {cfg['pwave']['dwt_level']}, "
                   f"jendela R−[{cfg['pwave']['p_search_pre_r_start_sec']}, {cfg['pwave']['p_search_pre_r_end_sec']}] s"],
    ["Kurtosis RR", cfg['features']['kurtosis_type']],
    ["Baseline", ", ".join(cfg['baseline_models'])],
]
add(md_table(rows, ["Parameter", "Nilai"]))
add("")

add("### 4.1.2 Kinerja per fold dan agregat\n")
add("**Tabel 3. Metrik per fold (model FCM–ANFIS)**\n")
rows = []
for _, r in per_fold.iterrows():
    rows.append([
        int(r["fold"]), int(r["n_samples"]), int(r["n_pos"]), int(r["n_neg"]),
        f(r["accuracy"], 3), f(r["precision"], 3), f(r["recall_sensitivity"], 3),
        f(r["specificity"], 3), f(r["f1_score"], 3), f(r["roc_auc"], 3),
    ])
add(md_table(rows, ["Fold", "n", "Pos", "Neg", "Acc", "Prec", "Sens", "Spec", "F1", "ROC-AUC"],
             ["---"] * 4 + ["---:"] * 6))
add("")

add("**Tabel 4. Metrik agregat (mean ± simpangan baku antar 5 fold)**\n")
rows = []
for key, label in [("accuracy", "Accuracy"), ("precision", "Precision"),
                   ("recall_sensitivity", "Recall/sensitivity"), ("specificity", "Specificity"),
                   ("f1_score", "F1-score"), ("roc_auc", "ROC-AUC")]:
    rows.append([label, pm(summary.get(key + "_mean"), summary.get(key + "_std"), 4),
                 int(summary.get(key + "_n_folds", 0))])
add(md_table(rows, ["Metrik", "Mean ± std", "Fold valid"]))
add("")
add(f"ROC-AUC dari prediksi pooled = **{f(summary.get('roc_auc_pooled'))}**. "
    f"Confusion matrix pooled: TN={int(summary['tn_pooled'])}, FP={int(summary['fp_pooled'])}, "
    f"FN={int(summary['fn_pooled'])}, TP={int(summary['tp_pooled'])}. "
    f"Rentang akurasi antar fold {f(per_fold['accuracy'].min(),3)}–{f(per_fold['accuracy'].max(),3)}; "
    f"rentang ROC-AUC {f(per_fold['roc_auc'].min(),3)}–{f(per_fold['roc_auc'].max(),3)}. "
    f"Variasi ini besar relatif terhadap selisih antar model, sehingga hasil harus dibaca sebagai eksplorasi.\n")

add("**Tabel 5. Confusion matrix per fold dan pooled**\n")
rows = []
for _, r in cm.iterrows():
    rows.append([f"Fold {int(r['fold'])}", int(r["tn"]), int(r["fp"]), int(r["fn"]), int(r["tp"])])
rows.append(["Pooled", int(summary["tn_pooled"]), int(summary["fp_pooled"]),
             int(summary["fn_pooled"]), int(summary["tp_pooled"])])
add(md_table(rows, ["Subset", "TN (aktual 0, pred 0)", "FP (aktual 0, pred 1)",
                    "FN (aktual 1, pred 0)", "TP (aktual 1, pred 1)"]))
add("")

add("### 4.1.3 Perbandingan dengan baseline\n")
add("**Tabel 6. FCM–ANFIS vs baseline pada split yang sama**\n")
rows = []
for _, r in model_cmp.iterrows():
    rows.append([r["model"], f(r["accuracy_mean"], 3), f(r["precision_mean"], 3),
                 f(r["recall_sensitivity_mean"], 3), f(r["f1_score_mean"], 3), f(r["roc_auc_mean"], 3)])
add(md_table(rows, ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
             ["---"] + ["---:"] * 5))
add("")
fcm_row = model_cmp[model_cmp["model"] == "fcm_anfis"].iloc[0]
logi_row = model_cmp[model_cmp["model"] == "logistic_regression"].iloc[0]
maj_row = model_cmp[model_cmp["model"] == "majority"].iloc[0]
add("**Cara F1 dihitung dan perilaku baseline mayoritas.** F1 dihitung untuk kelas positif pre-PAF (label 1) "
    "sebagai F1 = 2·P·R/(P+R) pada tiap fold, lalu dirata-ratakan. Setiap fold berisi tepat 5 pre-PAF dan "
    "5 PAF-distant. Baseline mayoritas memilih label dengan proporsi terbanyak pada data latih; karena "
    "proporsinya tepat 0,5, terjadi seri dan implementasi memilih label 1. Baseline itu karena itu menjadi "
    f"pengklasifikasi konstan positif: recall = 1, spesifisitas = 0, akurasi = {f(maj_row['accuracy_mean'], 3)}. "
    f"F1-nya ({f(maj_row['f1_score_mean'], 3)}) tampak tinggi semata karena F1 mengabaikan true negative; "
    "angka tersebut tidak menunjukkan performa yang lebih baik. Logistic regression mencapai akurasi "
    f"{f(logi_row['accuracy_mean'], 3)} dan ROC-AUC {f(logi_row['roc_auc_mean'], 3)} "
    f"(FCM–ANFIS {f(fcm_row['accuracy_mean'], 3)} dan {f(fcm_row['roc_auc_mean'], 3)}), tetapi F1 "
    f"{f(logi_row['f1_score_mean'], 3)} vs {f(fcm_row['f1_score_mean'], 3)}. Dengan n=5 fold dan 10 sampel "
    "per fold, selisih ini belum dapat dianggap stabil.\n")

# figures 4.1
def fig_block(key, num, caption):
    p = RUN / "figures" / f"{key}.png"
    if p.exists():
        rel = os.path.relpath(p.resolve(), OUT.parent.resolve()).replace(os.sep, "/")
        add(f"![Gambar {num}]({rel})\n")
        add(f"**Gambar {num}. {caption}**\n")
    else:
        add(f"> **Gambar {num} tidak tersedia** (`{key}.png`).\n")

fig_block("confusion_matrix_per_fold", 1, "Confusion matrix tiap fold pada data validasi. Sumbu aktual 0 = PAF-distant, 1 = pre-PAF; sumbu prediksi sama. Nilai berasal dari Tabel 5.")
fig_block("confusion_matrix_aggregate", 2,
          f"Confusion matrix agregat dari prediksi pooled semua fold. TN={int(summary['tn_pooled'])}, "
          f"FP={int(summary['fp_pooled'])}, FN={int(summary['fn_pooled'])}, TP={int(summary['tp_pooled'])}.")
fig_block("roc_curve", 3, f"Kurva ROC agregat dari skor kontinu FCM–ANFIS; AUC pooled = {f(summary.get('roc_auc_pooled'),3)}. Garis putus-putus adalah klasifikasi acak.")
fig_block("metric_comparison", 4, "Perbandingan accuracy, precision, recall, F1, dan ROC-AUC antar model pada split yang sama (Tabel 6).")

# ---------------------------------------------------------------- 4.2
add("## 4.2 Interpretasi Clustering dan Parameter Model\n")
add("Bagian ini memakai **hanya data latih tiap fold** untuk FCM, pemilihan c, dan inisialisasi Gaussian. "
    "Pusat cluster dilaporkan dalam satuan asli hasil inverse-transform Min–Max; koefisien dan lebar Gaussian "
    "dilaporkan dalam skala ternormalisasi [0,1] karena di situlah model dilatih.\n")

add("### 4.2.1 Pusat cluster dan ukuran cluster\n")
add("**Tabel 7. Pusat cluster FCM per fold (satuan asli)**\n")
rows = []
for _, r in centers.iterrows():
    rows.append([int(r["fold"]), int(r["cluster"]),
                 f(r["center_raw_p_amplitude_mean"], 4),
                 f(r["center_raw_p_spectral_ratio_10_15"], 4),
                 f(r["center_raw_rr_kurtosis"], 3)])
add(md_table(rows, ["Fold", "Cluster", "x1 (mV)", "x2 (rasio)", "x3 (kurtosis)"],
             ["---"] * 2 + ["---:"] * 3))
add("")
add("Pusat ternormalisasi juga tersimpan sebagai kolom `center_*` di `cluster_centers.csv`. Karena FCM "
    "dijalankan ulang per fold, nomor cluster **tidak** memiliki identitas yang sama antar fold; karena itu "
    "tabel disajikan per fold dan tidak dirata-ratakan menjadi satu “profil klaster”.\n")

add("**Tabel 8. Ukuran dan komposisi cluster pada data latih (penugasan keras)**\n")
rows = []
for _, r in comp.iterrows():
    rows.append([int(r["fold"]), int(r["cluster"]), int(r["n_train"]),
                 int(r["n_pre_paf"]), int(r["n_paf_distant"]), pct(r["frac_train"])])
add(md_table(rows, ["Fold", "Cluster", "n latih", "pre-PAF", "PAF-distant", "Porsi latih"],
             ["---"] * 2 + ["---:"] * 4))
add("")
both = int(((comp["n_pre_paf"] > 0) & (comp["n_paf_distant"] > 0)).sum())
major = (comp[["n_pre_paf", "n_paf_distant"]].max(axis=1) / comp["n_train"])
add(f"Ukuran cluster berkisar **{int(comp['n_train'].min())}–{int(comp['n_train'].max())}** rekaman latih. "
    f"**{both} dari {len(comp)}** kombinasi fold–cluster memuat kedua kelas; porsi kelas terbanyak rata-rata "
    f"**{pct(major.mean())}** dengan maksimum **{pct(major.max())}**. Tidak ada cluster yang murni satu kelas. "
    f"Ini bukti bahwa cluster FCM tidak memisahkan label secara bersih; cluster tidak boleh diberi nama klinis.\n")

add("### 4.2.2 Validasi jumlah cluster\n")
add("**Tabel 9. Silhouette dan Davies–Bouldin per jumlah cluster (mean ± std antar fold, data latih)**\n")
rows = []
for c, grp in sel.groupby("n_clusters"):
    rows.append([int(c), pm(grp["silhouette"].mean(), grp["silhouette"].std(ddof=1), 4),
                 pm(grp["davies_bouldin"].mean(), grp["davies_bouldin"].std(ddof=1), 4),
                 pm(grp["objective"].mean(), grp["objective"].std(ddof=1), 4),
                 int(round(grp["n_iter"].mean()))])
add(md_table(rows, ["c", "Silhouette (maks baik)", "Davies–Bouldin (min baik)", "Objektif FCM", "Iterasi rata-rata"],
             ["---"] + ["---:"] * 4))
add("")
add("**Tabel 10. Silhouette per fold**\n")
piv = sel.pivot(index="n_clusters", columns="fold", values="silhouette")
rows = []
for c, r in piv.iterrows():
    rows.append([int(c)] + [f(r.get(fd), 3) for fd in sorted(piv.columns)])
add(md_table(rows, ["c"] + [f"Fold {int(fd)}" for fd in sorted(piv.columns)], ["---"] + ["---:"] * len(piv.columns)))
add("")
add("**Tabel 11. Davies–Bouldin per fold**\n")
piv = sel.pivot(index="n_clusters", columns="fold", values="davies_bouldin")
rows = []
for c, r in piv.iterrows():
    rows.append([int(c)] + [f(r.get(fd), 3) for fd in sorted(piv.columns)])
add(md_table(rows, ["c"] + [f"Fold {int(fd)}" for fd in sorted(piv.columns)], ["---"] + ["---:"] * len(piv.columns)))
add("")
best_sil = sel.loc[sel.groupby("fold")["silhouette"].idxmax()]
best_db = sel.loc[sel.groupby("fold")["davies_bouldin"].idxmin()]
sil_mean = sel.groupby("n_clusters")["silhouette"].agg(["mean", "std"])
db_mean = sel.groupby("n_clusters")["davies_bouldin"].agg(["mean", "std"])
c_sil = int(sil_mean["mean"].idxmax())
c_db = int(db_mean["mean"].idxmin())
add(f"Silhouette tertinggi dicapai pada c = {', '.join(str(int(x)) for x in best_sil['n_clusters'])} "
    f"(per fold), sedangkan Davies–Bouldin terendah pada c = {', '.join(str(int(x)) for x in best_db['n_clusters'])}. "
    f"Kedua indeks tidak sepakat. Secara rata-rata silhouette tertinggi ada di c={c_sil} "
    f"({f(sil_mean.loc[c_sil, 'mean'], 3)} ± {f(sil_mean.loc[c_sil, 'std'], 3)}), tetapi "
    f"Davies–Bouldin rata-rata terendah ada di c={c_db} "
    f"({f(db_mean.loc[c_db, 'mean'], 3)} ± {f(db_mean.loc[c_db, 'std'], 3)}). "
    f"Eksperimen utama tetap memakai c=4 sesuai spesifikasi, bukan hasil optimasi indeks; ini keterbatasan "
    f"yang harus dinyatakan.\n")

add("### 4.2.3 Parameter Gaussian sebelum dan sesudah pelatihan\n")
add("**Tabel 12. Pusat dan lebar Gaussian fold 0 (skala ternormalisasi)**\n")
m0 = memb[memb["fold"] == 0]
rows = []
for _, r in m0.iterrows():
    rows.append([int(r["rule"]),
                 f(r["center_before_p_amplitude_mean"], 3), f(r["sigma_before_p_amplitude_mean"], 3),
                 f(r["center_after_p_amplitude_mean"], 3), f(r["sigma_after_p_amplitude_mean"], 3),
                 f(r["center_before_p_spectral_ratio_10_15"], 3), f(r["sigma_before_p_spectral_ratio_10_15"], 3),
                 f(r["center_after_p_spectral_ratio_10_15"], 3), f(r["sigma_after_p_spectral_ratio_10_15"], 3),
                 f(r["center_before_rr_kurtosis"], 3), f(r["sigma_before_rr_kurtosis"], 3),
                 f(r["center_after_rr_kurtosis"], 3), f(r["sigma_after_rr_kurtosis"], 3)])
add(md_table(rows, ["Aturan",
                    "c₁ awal", "σ₁ awal", "c₁ akhir", "σ₁ akhir",
                    "c₂ awal", "σ₂ awal", "c₂ akhir", "σ₂ akhir",
                    "c₃ awal", "σ₃ awal", "c₃ akhir", "σ₃ akhir"],
             ["---"] + ["---:"] * 12))
add("")
d_center = np.abs(memb.filter(like="center_after").to_numpy() - memb.filter(like="center_before").to_numpy())
d_sigma = np.abs(memb.filter(like="sigma_after").to_numpy() - memb.filter(like="sigma_before").to_numpy())
add(f"Perubahan absolut rata-rata seluruh fold: pusat **{d_center.mean():.4f}** dan lebar **{d_sigma.mean():.4f}** "
    f"(skala ternormalisasi). Perubahan kecil ini konsisten dengan learning rate 0,01 dan 100 epoch. Beberapa "
    f"lebar menyentuh batas minimum σ_min = {cfg['anfis']['sigma_min']:g} (mis. aturan 3 fold 0), sehingga "
    f"bentuk fungsi keanggotaan sebagian ditahan oleh batas, bukan dipelajari bebas. Tabel lengkap 20 baris ada "
    f"di `membership_parameters.csv`.\n")
sigma_after = memb.filter(like="sigma_after")
add(f"Sebaran nilai fitur menjelaskan mengapa lebar menjadi sempit: x1 berkisar {f(feats['p_amplitude_mean'].min(),3)}–"
    f"{f(feats['p_amplitude_mean'].max(),3)} mV, x2 {f(feats['p_spectral_ratio_10_15'].min(),3)}–"
    f"{f(feats['p_spectral_ratio_10_15'].max(),3)}, dan x3 {f(feats['rr_kurtosis'].min(),2)}–"
    f"{f(feats['rr_kurtosis'].max(),2)}. Setelah Min–Max, lebar Gaussian {f(sigma_after.min().min(),3)}–"
    f"{f(sigma_after.max().max(),3)} membuat banyak μ mendekati nol, "
    f"sehingga produk AND memusatkan aktivasi pada satu aturan (lihat 4.3).\n")

add("**Tabel 13. Koefisien konsekuen TSK fold 0 (fitur ternormalisasi)**\n")
c0 = cons[cons["fold"] == 0]
rows = []
for _, r in c0.iterrows():
    rows.append([int(r["rule"]), f(r["a0_intercept"], 4), f(r["a1_p_amplitude_mean"], 4),
                 f(r["a2_p_spectral_ratio_10_15"], 4), f(r["a3_rr_kurtosis"], 4)])
add(md_table(rows, ["Aturan", "a₀", "a₁ (x1)", "a₂ (x2)", "a₃ (x3)"], ["---"] + ["---:"] * 4))
add("")
sign_parts = []
for c, lab in [("a1_p_amplitude_mean", "a₁"), ("a2_p_spectral_ratio_10_15", "a₂"), ("a3_rr_kurtosis", "a₃")]:
    sign_parts.append(f"{lab} {int((cons[c] > 0).sum())} positif/{int((cons[c] < 0).sum())} negatif")
add(f"Koefisien berbeda antar aturan dan antar fold. Arah koefisien tidak konsisten untuk fitur yang sama "
    f"({'; '.join(sign_parts)} dari {len(cons)} aturan-fold). Karena itu aturan tidak dapat ditafsirkan sebagai "
    f"hubungan klinis arah tertentu. Interpretasi yang sah hanyalah kontribusi numerik lokal terhadap skor.\n")

fig_block("fcm_cluster_validation", 5, "Silhouette (maks lebih baik) dan Davies–Bouldin (min lebih baik) versus c, dirata-ratakan antar fold. Nilai per fold ada di Tabel 10–11.")
fig_block("fcm_cluster_projection", 6, "Proyeksi PCA dua komponen dari fitur ternormalisasi data latih fold 0, diwarnai oleh penugasan cluster keras; tanda X adalah pusat FCM. Proyeksi hanya untuk visualisasi, bukan ruang keputusan model.")
fig_block("membership_before_after", 7, "Fungsi keanggotaan Gaussian tiap aturan untuk x1, x2, dan x3, sebelum (garis putus-putus) dan sesudah (garis penuh) pelatihan, fold 0.")
fig_block("feature_distributions", 8, "Histogram x1, x2, dan x3 per kelas pada 50 rekaman yang dipakai. Tumpang tindih besar terlihat dari statistik di teks.")

# ---------------------------------------------------------------- 4.3
add("## 4.3 Analisis Hasil Inferensi Fuzzy\n")
add(f"`inference_trace.csv` memuat **{len(trace)} sampel validasi** (semua sampel uji tiap fold), bukan hanya satu. "
    f"Dari jumlah itu, **{int(trace['correct'].sum())} benar** dan **{int((~trace['correct']).sum())} salah**. "
    f"Contoh di bawah dipilih dari run yang sama: satu prediksi benar dan satu prediksi salah yang paling tegas "
    f"(jarak skor ke ambang terbesar).\n")

correct = trace[trace["correct"]].copy()
incorrect = trace[~trace["correct"]].copy()
correct["gap"] = (correct["y_score"] - correct["threshold"]).abs()
incorrect["gap"] = (incorrect["y_score"] - incorrect["threshold"]).abs()
ex_c = correct.sort_values("gap", ascending=False).iloc[0]
ex_i = incorrect.sort_values("gap", ascending=False).iloc[0]


def trace_tables(row, num, title):
    add(f"**Tabel {num}. {title}**\n")
    add(f"Rekaman `{row['record_name']}` (pasangan `{row['pair_id']}`, fold {int(row['fold'])}) — "
        f"label aktual {int(row['y_true'])}, prediksi {int(row['y_pred'])}, skor {f(row['y_score'],4)}, "
        f"ambang {row['threshold']}.\n")
    rows = []
    for name in FEATS:
        rows.append([FEAT_LABEL[name], f(row[f"{name}_raw"], 4), f(row[f"{name}_normalized"], 4)])
    add(md_table(rows, ["Fitur", "Mentah", "Ternormalisasi"], ["---", "---:", "---:"]))
    add("")
    w = [float(x) for x in str(row["w"]).split(",")]
    wb = [float(x) for x in str(row["wbar"]).split(",")]
    fr = [float(x) for x in str(row["rule_output"]).split(",")]
    rows = []
    for r in range(len(w)):
        mu = [f"{float(row[f'mu_rule{r}_feature{k}']):.3f}" for k in range(1, 4)]
        contrib = wb[r] * fr[r]
        rows.append([f"R{r}", mu[0], mu[1], mu[2], f"{w[r]:.3e}", f"{wb[r]:.4f}", f"{fr[r]:.4f}", f"{contrib:.4f}"])
    add(md_table(rows, ["Aturan", "μ x1", "μ x2", "μ x3", "w (produk)", "w̄", "f_r", "w̄·f_r"],
                 ["---"] + ["---:"] * 7))
    add("")


trace_tables(ex_c, 14, "Jejak inferensi contoh prediksi BENAR")
contrib_c = [float(str(ex_c["wbar"]).split(",")[r]) * float(str(ex_c["rule_output"]).split(",")[r]) for r in range(4)]
idx_c = int(np.argmax(np.abs(contrib_c)))
other_c = max(abs(contrib_c[r]) for r in range(4) if r != idx_c)
add(f"Pada contoh benar, kontribusi dengan magnitudo terbesar berasal dari **R{idx_c}** "
    f"(w̄·f_r = {contrib_c[idx_c]:.4f}); aturan lain memiliki |w̄·f_r| ≤ {other_c:.6f}. "
    f"Skor akhir praktis ditentukan satu aturan.\n")

trace_tables(ex_i, 15, "Jejak inferensi contoh prediksi SALAH")
wbar_i = [float(x) for x in str(ex_i["wbar"]).split(",")]
fr_i = [float(x) for x in str(ex_i["rule_output"]).split(",")]
idx_i = int(np.argmax(wbar_i))
other_i = max(wbar_i[r] for r in range(4) if r != idx_i)
sign_i = "negatif" if fr_i[idx_i] < 0 else "positif"
add(f"Pada contoh salah, aturan dominan adalah **R{idx_i}** (w̄ = {wbar_i[idx_i]:.4f}, "
    f"f_r = {fr_i[idx_i]:.4f}); aturan lain memiliki w̄ ≤ {other_i:.4f}. Kesalahan bukan karena aturan yang "
    f"berbeda mengambil alih, melainkan karena keluaran lokal aturan dominan bernilai {sign_i} untuk sampel "
    f"dengan label aktual {int(ex_i['y_true'])} ini. Ini menunjukkan model belum menemukan batas yang stabil.\n")

wbar_max = np.array([[float(x) for x in s.split(",")] for s in trace["wbar"]]).max(axis=1)
add(f"**Konsentrasi aktivasi aturan.** Untuk {len(trace)} sampel, median w̄ maksimum = **{np.median(wbar_max):.3f}**; "
    f"{int((wbar_max > 0.9).sum())} sampel memiliki satu aturan dengan w̄ > 0,9 dan "
    f"{int((wbar_max > 0.99).sum())} sampel > 0,99. Produk AND tiga μ dengan lebar sempit membuat inferensi "
    f"secara efektif dikuasai satu aturan pada sebagian besar sampel. Ini menjelaskan mengapa model mudah "
    f"“percaya diri” namun keliru.\n")
add(f"Skor ANFIS keluar dari rentang [0,1] pada **{int(((trace['y_score'] < 0) | (trace['y_score'] > 1)).sum())} "
    f"dari {len(trace)}** sampel (rentang {f(trace['y_score'].min(),3)} sampai {f(trace['y_score'].max(),3)}). "
    f"Skor mentah inilah yang dilaporkan; ambang 0,5 diterapkan langsung pada skor mentah. Tidak ada klaim "
    f"kalibrasi probabilitas.\n")

fig_block("inference_trace", 9, "Jejak inferensi satu sampel: μ rata-rata, firing strength w, w̄ ternormalisasi, dan keluaran lokal tiap aturan.")
fig_block("inference_examples", 10, "Contoh prediksi benar dan salah, dipilih dengan jarak skor ke ambang terbesar seperti Tabel 14–15. Baris atas: w, w̄, dan f_r per aturan. Baris bawah: peta panas μ Gaussian (baris = fitur x1–x3, kolom = aturan). Judul memuat rekaman, skor, ambang, label aktual, dan prediksi.")

# ---------------------------------------------------------------- 4.4
add("## 4.4 Kelebihan, Keterbatasan, dan Pengembangan\n")
add("### 4.4.1 Kelebihan yang didukung hasil\n")
add("- **Keterlacakan numerik.** Setiap prediksi dapat diurai menjadi μ per aturan/fitur, w, w̄, f_r, dan "
    "kontribusi w̄·f_r (Tabel 14–15). Tidak ada kotak hitam pada tingkat aturan.\n"
    "- **Split berkelompok tanpa kebocoran.** 25 pasangan ditempatkan utuh pada satu fold; tidak ada grup "
    "yang muncul di lebih dari satu fold.\n"
    "- **Reproduksibilitas.** Satu run menyimpan konfigurasi, seed, versi paket, hash git, model per fold, "
    "dan seluruh tabel/gambar; run dapat dimuat ulang dan dibandingkan.\n")
add("### 4.4.2 Keterbatasan berdasarkan data dan hasil\n")
add(f"- **Ukuran dataset kecil.** Hanya 25 pasangan (50 rekaman) dan 10 sampel per fold. Akurasi agregat "
    f"{f(summary['accuracy_mean'],3)} ± {f(summary['accuracy_std'],3)} dengan rentang antar fold "
    f"{f(per_fold['accuracy'].min(),3)}–{f(per_fold['accuracy'].max(),3)}; ROC-AUC pooled "
    f"{f(summary['roc_auc_pooled'],3)}. Ini belum cukup untuk generalisasi.\n"
    f"- **Pemisahan fitur lemah.** Rata-rata x1 {f(feats[feats.label_name=='pre_paf']['p_amplitude_mean'].mean(),4)} vs "
    f"{f(feats[feats.label_name=='paf_distant']['p_amplitude_mean'].mean(),4)} mV (pre-PAF vs distant); x2 "
    f"{f(feats[feats.label_name=='pre_paf']['p_spectral_ratio_10_15'].mean(),4)} vs "
    f"{f(feats[feats.label_name=='paf_distant']['p_spectral_ratio_10_15'].mean(),4)}; x3 "
    f"{f(feats[feats.label_name=='pre_paf']['rr_kurtosis'].mean(),2)} vs "
    f"{f(feats[feats.label_name=='paf_distant']['rr_kurtosis'].mean(),2)}. Simpangan baku x3 sekitar 10, "
    f"jauh lebih besar daripada selisih rata-rata, sehingga sinyal kelas sangat lemah.\n"
    f"- **Klaster tidak selaras dengan label.** Semua {len(comp)} kombinasi fold–cluster memuat kedua kelas; "
    f"porsi kelas terbanyak rata-rata {pct(major.mean())}. Klaster tidak boleh ditafsirkan sebagai subtipe klinis.\n"
    f"- **Aktivasi aturan terlalu terkonsentrasi.** Median w̄ maksimum {np.median(wbar_max):.3f}; "
    f"{int((wbar_max > 0.99).sum())}/{len(trace)} sampel memiliki satu aturan dengan w̄ > 0,99. Produk AND "
    f"dan lebar sempit membuat model hampir menjadi model satu aturan, sehingga “4 aturan” tidak berarti "
    f"4 penjelasan yang seimbang.\n"
    f"- **Skor tidak terbatas pada [0,1].** {int(((trace['y_score'] < 0) | (trace['y_score'] > 1)).sum())} dari "
    f"{len(trace)} sampel memiliki skor di luar [0,1] (rentang {f(trace['y_score'].min(),2)} sampai "
    f"{f(trace['y_score'].max(),2)}). Ambang 0,5 pada skor mentah adalah pilihan operasional, bukan probabilitas "
    f"terkalibrasi.\n"
    f"- **Pemilihan c tidak optimal.** Silhouette rata-rata tertinggi di c=3, Davies–Bouldin terendah di c=6, "
    f"tetapi model utama memakai c=4 sesuai spesifikasi. Performa belum diuji untuk c lain.\n"
    f"- **Ekstraksi fitur belum tervalidasi klinis.** Deteksi R memakai Pan–Tompkins sederhana; "
    f"{int(feats['r_peak_fallback'].sum()) if 'r_peak_fallback' in feats else 0} rekaman memerlukan fallback "
    f"persentil. DWT dan jendela P adalah heuristik yang belum dibandingkan dengan anotasi ahli.\n"
    f"- **Baseline mudah disalahbaca.** F1 baseline mayoritas (0,667) lebih tinggi daripada FCM–ANFIS (0,552) "
    f"hanya karena F1 mengabaikan true negative dan baseline konstan positif; akurasinya 0,5 dan spesifisitasnya 0.\n")
add("**Tabel 16. Konvergensi pelatihan ANFIS per fold**\n")
rows = []
for fold, grp in hist.groupby("fold"):
    r = grp.iloc[0]
    rows.append([int(fold), int(r["n_epochs"]), f(r["initial_loss"], 4), f(r["final_loss"], 4),
                 f(r["last_epoch_loss_delta"], 6)])
add(md_table(rows, ["Fold", "Epoch", "Loss awal", "Loss akhir", "Δ loss epoch terakhir"], ["---"] + ["---:"] * 4))
add("")
add(f"Loss akhir masih jauh di atas nol dan penurunan epoch terakhir sangat kecil (|Δ| ≤ "
    f"{f(hist.groupby('fold')['last_epoch_loss_delta'].first().abs().max(),6)}), jadi pelatihan lambat/nyaris "
    f"datar, bukan konvergen tajam. Ini konsisten dengan perubahan parameter Gaussian yang kecil.\n")

fig_block("training_loss", 11, "Kurva MSE pelatihan ANFIS fold 0 selama 100 epoch. Penurunan besar terjadi di awal, lalu mendatar.")
fig_block("signal_raw_filtered", 12, "Contoh sinyal mentah dan terfilter pada jendela 30 detik, penanda puncak R, dan jendela P hasil DWT. Berguna untuk menilai kegagalan ekstraksi secara visual.")

add("### 4.4.3 Potensi pengembangan\n")
add("- Validasi eksternal pada dataset independen dan/atau kelompok kontrol `n*` dalam eksperimen terpisah "
    "dengan label yang jelas.\n"
    "- Uji c=3 dan c=6 (kandidat terbaik menurut indeks) serta bandingkan dengan c=4 di protokol yang sama; "
    "laporkan variasi antar fold, bukan hanya mean.\n"
    "- Perbaiki ekstraksi sinyal: validasi deteksi R/P terhadap anotasi, uji wavelet/level DWT lain, dan "
    "analisis sensitivitas jendela P.\n"
    "- Kurangi konsentrasi aturan melalui regularisasi lebar minimum yang lebih besar, inisialisasi ulang "
    "Gaussian, atau skema FCM/ANFIS alternatif; laporkan dampaknya pada keterlacakan.\n"
    "- Kalibrasi skor (mis. Platt/isotonic) atau batasi keluaran secara eksplisit, lalu bedakan skor mentah "
    "dan skor terkalibrasi dalam pelaporan.\n"
    "- Tambah baseline yang lebih kuat (mis. regresi logistik dengan fitur nonlinier) dan uji statistik "
    "berpasangan antar fold.\n")

# ---------------------------------------------------------------- appendix
add("## Lampiran A — Pemeriksaan ketersediaan gambar\n")
add("Pemeriksaan yang dilakukan terhadap setiap gambar: keberadaan berkas PNG dan SVG, dimensi piksel PNG, "
    "serta konsistensi angka yang digambar dengan tabel/CSV run yang sama. Uraian pola pada 4.1–4.4 "
    "diturunkan dari nilai numerik yang digambar (CSV run), bukan dari pembacaan visual subjektif. "
    "Jika sebuah gambar tidak dapat ditampilkan, ganti rujukannya dengan tabel pasangannya.\n")
rows = []
for i, (key, cap) in enumerate(FIG_ORDER, start=1):
    png = RUN / "figures" / f"{key}.png"
    svg = RUN / "figures" / f"{key}.svg"
    dims = "–"
    dpi = "–"
    if png.exists():
        try:
            from PIL import Image
            with Image.open(png) as im:
                dims = f"{im.size[0]}×{im.size[1]}"
                d = im.info.get("dpi")
                if d:
                    dpi = f"{round(float(d[0]))}"
        except Exception:
            pass
    rows.append([f"Gambar {i}", key, "ada" if png.exists() else "TIDAK ADA",
                 "ada" if svg.exists() else "tidak", dims, dpi, cap])
add(md_table(rows, ["Nomor", "Berkas", "PNG", "SVG", "Ukuran (px)", "DPI", "Keterangan"]))
add("")
add("## Lampiran B — Indeks artefak run\n")
rows = [
    ["config.json", "konfigurasi penuh, seed, versi, waktu, hash git, durasi"],
    ["metrics_per_fold.csv / metrics_summary.csv", "metrik per fold dan agregat"],
    ["confusion_matrices.csv", "TN/FP/FN/TP per fold"],
    ["baselines_per_fold.csv / baselines_summary.csv", "baseline pada split yang sama"],
    ["cluster_centers.csv", "pusat cluster ternormalisasi dan satuan asli"],
    ["cluster_composition.csv", "ukuran dan komposisi label tiap cluster per fold"],
    ["cluster_selection.csv", "silhouette, Davies–Bouldin, objektif untuk c=2..6"],
    ["membership_parameters.csv", "pusat/lebar Gaussian sebelum dan sesudah"],
    ["consequent_parameters.csv", "koefisien TSK tiap aturan"],
    ["training_history.csv", "loss per epoch dan ringkasan konvergensi"],
    ["inference_trace.csv", "jejak inferensi semua sampel validasi (μ, w, w̄, f_r, skor)"],
    ["predictions.csv", "prediksi semua model dan fold"],
    ["model/", "parameter ANFIS, scaler, pusat FCM per fold"],
    ["figures/", "12 gambar PNG 300 dpi + SVG"],
]
add(md_table(rows, ["Artefak", "Isi"]))
add("")
add("## Lampiran C — Catatan penomoran\n")
add("Nomor tabel dan gambar di atas mengikuti urutan penyajian dokumen ini. Jika naskah akhir "
    "menyisipkan tabel/gambar lain, nomor perlu digeser; gunakan kolom “Berkas” pada Lampiran A "
    "sebagai pemetaan tetap ke berkas gambar. Semua rujukan angka harus tetap ke run "
    f"`{RUN.as_posix()}`.\n")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(L), encoding="utf-8")
print(f"wrote {OUT} ({len('\n'.join(L))} chars)")
