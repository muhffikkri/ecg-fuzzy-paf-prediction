# Ringkasan Hasil Run

> **Batas interpretasi.** Aplikasi ini adalah perangkat penelitian/pembelajaran, bukan alat diagnosis klinis. Label melekat pada rekaman asal (pre-PAF vs PAF-distant); hasil adalah klasifikasi jendela 30 detik dari rekaman tersebut, bukan prediksi onset 30 detik sebelum PAF. Dataset kecil; hindari klaim generalisasi luas.

## Konfigurasi utama

- Strategi CV: **StratifiedGroupKFold**, 5 fold
- Jumlah grup/subjek: **25**
- Rekaman total: 50, dipakai: 50, dikeluarkan: 0
- Klaster FCM c=4, m=2.0, seed=42
- ANFIS: 4 aturan, Gauss, AND=product, Ridge λ=0.0001, epoch=100, lr=0.01
- Ambang klasifikasi: 0.5
- Filter: Butterworth band-pass 0.5–40.0 Hz, orde 4
- Jendela: 30.0 s dari posisi **end** (indeks sampel tercatat di `features.csv`)
- Kanal: ECG0; fs tervalidasi dari header
- Deteksi R: `pan_tompkins` (Pan–Tompkins disederhanakan; anotasi QRS berlabel unaudited bila dipakai)
- DWT P-wave: db4, level 5, jendela R-[0.28, 0.06] s
- Kurtosis RR: `fisher_excess` (Pearson vs excess; keduanya disimpan di `features.csv`)
- Rasio spektral P: DFT pada segmen P valid yang digabung, pita 10.0–15.0 Hz dibagi total 0.0–64.0 Hz
- x1 (amplitudo P) dan x2 (rasio spektral) dihitung dari sinyal hasil rekonstruksi DWT pada jendela P; x3 dari interval RR sinyal terfilter.
- Satuan: x1 dalam satuan sinyal (mV pada dataset ini), x2 dan x3 tak berdimensi. Sampel dengan fitur hilang dikeluarkan, tidak diisi nol.

## Metrik agregat (mean ± std antar fold)

| Metrik | Mean | Std | Jumlah fold valid |
|---|---|---|---|
| accuracy | 0.5800 | 0.0837 | 5 |
| precision | 0.6700 | 0.2110 | 5 |
| recall_sensitivity | 0.5600 | 0.2191 | 5 |
| specificity | 0.6000 | 0.3162 | 5 |
| f1_score | 0.5522 | 0.1297 | 5 |
| roc_auc | 0.5280 | 0.1180 | 5 |

ROC-AUC pooled: **0.5312**

## Distribusi dan metrik per fold

| Fold | n | Pos | Neg | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | 5 | 5 | 0.5000 | 0.5000 | 0.6000 | 0.4000 | 0.5455 | 0.5600 |
| 1 | 10 | 5 | 5 | 0.5000 | 0.5000 | 0.8000 | 0.2000 | 0.6154 | 0.4800 |
| 2 | 10 | 5 | 5 | 0.6000 | 1.0000 | 0.2000 | 1.0000 | 0.3333 | 0.3600 |
| 3 | 10 | 5 | 5 | 0.7000 | 0.7500 | 0.6000 | 0.8000 | 0.6667 | 0.6800 |
| 4 | 10 | 5 | 5 | 0.6000 | 0.6000 | 0.6000 | 0.6000 | 0.6000 | 0.5600 |

## Confusion matrix agregat (dari prediksi pooled FCM–ANFIS)

| | Prediksi 0 (distant) | Prediksi 1 (pre-PAF) |
|---|---|---|
| Aktual 0 (distant) | 15 | 10 |
| Aktual 1 (pre-PAF) | 11 | 14 |

## Perbandingan baseline (split yang sama)

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| FCM–ANFIS | 0.5800 | 0.5522 | 0.5280 |
| logistic_regression | 0.5800 | 0.4693 | 0.5920 |
| majority | 0.5000 | 0.6667 | 0.5000 |

**Cara menghitung F1 dan baseline mayoritas.** F1 dihitung untuk kelas positif pre-PAF (label 1) sebagai F1 = 2·precision·recall/(precision+recall) per fold, lalu dilaporkan sebagai mean ± std antar fold. Baseline mayoritas memilih label dengan proporsi terbanyak pada data latih. Karena setiap fold seimbang (5 pre-PAF dan 5 PAF-distant), proporsi bernilai tepat 0,5 sehingga terjadi seri dan kode memilih label 1. Akibatnya baseline mayoritas menjadi pengklasifikasi konstan positif: recall 1, spesifisitas 0, akurasi 0,5. F1-nya dapat terlihat tinggi karena F1 mengabaikan true negative; angka itu bukan bukti performa yang lebih baik.

## Klaster FCM (data latih per fold)

- c utama = 4; kandidat yang dievaluasi = 2, 3, 4, 5, 6.
- Silhouette rata-rata tertinggi: c=3 (0.4733); Davies–Bouldin rata-rata terendah: c=6 (0.7599). Model utama tetap memakai c sesuai konfigurasi, bukan hasil optimasi indeks.
- Ukuran klaster 3–20 rekaman latih; 20/20 kombinasi fold–cluster memuat kedua kelas; porsi kelas terbanyak rata-rata 0.562 (maksimum 0.750). Klaster tidak diberi makna klinis; lihat `cluster_composition.csv`.

## Gambar yang dihasilkan

- `figures/signal_raw_filtered.png` (dan `.svg` bila tersedia)
- `figures/feature_distributions.png` (dan `.svg` bila tersedia)
- `figures/fcm_cluster_projection.png` (dan `.svg` bila tersedia)
- `figures/fcm_cluster_validation.png` (dan `.svg` bila tersedia)
- `figures/membership_before_after.png` (dan `.svg` bila tersedia)
- `figures/training_loss.png` (dan `.svg` bila tersedia)
- `figures/confusion_matrix_per_fold.png` (dan `.svg` bila tersedia)
- `figures/confusion_matrix_aggregate.png` (dan `.svg` bila tersedia)
- `figures/roc_curve.png` (dan `.svg` bila tersedia)
- `figures/metric_comparison.png` (dan `.svg` bila tersedia)
- `figures/inference_trace.png` (dan `.svg` bila tersedia)
- `figures/inference_examples.png` (dan `.svg` bila tersedia)

## Artefak

Lihat `config.json`, `features.csv`, `fold_assignments.csv`, `predictions.csv`, `metrics_per_fold.csv`, `metrics_summary.csv`, `cluster_centers.csv`, `cluster_composition.csv`, `cluster_selection.csv`, `membership_parameters.csv`, `consequent_parameters.csv`, `training_history.csv`, `inference_trace.csv`, dan folder `model/`.
