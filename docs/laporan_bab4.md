# Bab 4 — Hasil dan Pembahasan

> **Sumber tunggal.** Seluruh angka, tabel, dan gambar dalam dokumen ini berasal dari run `results/20261207_214329_bab4_hasil`. Semua gambar PNG/SVG telah diperiksa keberadaannya dan terdaftar di `figures_manifest.csv`. Dokumen ini bukan klaim diagnosis klinis dan bukan prediksi onset PAF; label melekat pada rekaman asal (genap = pre-PAF, ganjil = PAF-distant).

## 4.1 Hasil Eksperimen dan Kinerja Model

### 4.1.1 Ringkasan data dan konfigurasi

Dataset lokal berisi **300 berkas header (.hea)**. Kelompok pasien PAF (`p*`) mencakup **25 rekaman pre-PAF** dan **25 rekaman PAF-distant**, ditambah **50 rekaman continuation** yang tidak dipakai. Kelompok kontrol (`n*`) berjumlah **100** dan test set (`t*`) **100**; keduanya tidak dimasukkan ke eksperimen utama. Dari **25 pasangan** p genap–ganjil, seluruhnya lengkap dan layak (`usable=True`), sehingga eksperimen memakai **50 rekaman** dari **25 grup/pasangan** dengan **0 sampel dikeluarkan**. Tidak ada fitur yang diisi nol.

**Tabel 1. Ringkasan dataset dan pemilihan sampel**

| Komponen | Nilai |
|---|---|
| Total berkas `.hea` | 300 |
| Rekaman `p*` pre-PAF (genap) | 25 |
| Rekaman `p*` PAF-distant (ganjil) | 25 |
| Rekaman `p*` continuation (tidak dipakai) | 50 |
| Rekaman kontrol `n*` (tidak dipakai) | 100 |
| Rekaman test `t*` (tidak dipakai) | 100 |
| Pasangan p lengkap dan layak | 25 |
| Rekaman dipakai dalam eksperimen | 50 |
| Grup/pasangan dalam CV | 25 |
| Sampel dikeluarkan | 0 |
| Frekuensi pencuplikan | 128 Hz |
| Jendela | 1770–1800 s (30 s, dari ujung rekaman) |

**Tabel 2. Konfigurasi eksperimen utama**

| Parameter | Nilai |
|---|---|
| Validasi silang | StratifiedGroupKFold, 5 fold, grup = pasangan/subjek |
| FCM | c=4, m=2.0, tol=1e-05, maks 1000 iterasi, seed=42 |
| Kandidat c (evaluasi) | 2, 3, 4, 5, 6 |
| ANFIS | 4 aturan, TSK orde-1, Gaussian, AND=product, Ridge λ=0.0001, 100 epoch, lr=0.01 |
| Ambang klasifikasi | 0.5 |
| Filter | Butterworth band-pass 0.5–40.0 Hz, orde 4 |
| Deteksi R | pan_tompkins |
| DWT P-wave | db4, level 5, jendela R−[0.28, 0.06] s |
| Kurtosis RR | fisher_excess |
| Baseline | majority, logistic_regression |

### 4.1.2 Kinerja per fold dan agregat

**Tabel 3. Metrik per fold (model FCM–ANFIS)**

| Fold | n | Pos | Neg | Acc | Prec | Sens | Spec | F1 | ROC-AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 0 | 10 | 5 | 5 | 0.500 | 0.500 | 0.600 | 0.400 | 0.545 | 0.560 |
| 1 | 10 | 5 | 5 | 0.500 | 0.500 | 0.800 | 0.200 | 0.615 | 0.480 |
| 2 | 10 | 5 | 5 | 0.600 | 1.000 | 0.200 | 1.000 | 0.333 | 0.360 |
| 3 | 10 | 5 | 5 | 0.700 | 0.750 | 0.600 | 0.800 | 0.667 | 0.680 |
| 4 | 10 | 5 | 5 | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 | 0.560 |

**Tabel 4. Metrik agregat (mean ± simpangan baku antar 5 fold)**

| Metrik | Mean ± std | Fold valid |
|---|---|---|
| Accuracy | 0.5800 ± 0.0837 | 5 |
| Precision | 0.6700 ± 0.2110 | 5 |
| Recall/sensitivity | 0.5600 ± 0.2191 | 5 |
| Specificity | 0.6000 ± 0.3162 | 5 |
| F1-score | 0.5522 ± 0.1297 | 5 |
| ROC-AUC | 0.5280 ± 0.1180 | 5 |

ROC-AUC dari prediksi pooled = **0.5312**. Confusion matrix pooled: TN=15, FP=10, FN=11, TP=14. Rentang akurasi antar fold 0.500–0.700; rentang ROC-AUC 0.360–0.680. Variasi ini besar relatif terhadap selisih antar model, sehingga hasil harus dibaca sebagai eksplorasi.

**Tabel 5. Confusion matrix per fold dan pooled**

| Subset | TN (aktual 0, pred 0) | FP (aktual 0, pred 1) | FN (aktual 1, pred 0) | TP (aktual 1, pred 1) |
|---|---|---|---|---|
| Fold 0 | 2 | 3 | 2 | 3 |
| Fold 1 | 1 | 4 | 1 | 4 |
| Fold 2 | 5 | 0 | 4 | 1 |
| Fold 3 | 4 | 1 | 2 | 3 |
| Fold 4 | 3 | 2 | 2 | 3 |
| Pooled | 15 | 10 | 11 | 14 |

### 4.1.3 Perbandingan dengan baseline

**Tabel 6. FCM–ANFIS vs baseline pada split yang sama**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| fcm_anfis | 0.580 | 0.670 | 0.560 | 0.552 | 0.528 |
| logistic_regression | 0.580 | 0.498 | 0.480 | 0.469 | 0.592 |
| majority | 0.500 | 0.500 | 1.000 | 0.667 | 0.500 |

**Cara F1 dihitung dan perilaku baseline mayoritas.** F1 dihitung untuk kelas positif pre-PAF (label 1) sebagai F1 = 2·P·R/(P+R) pada tiap fold, lalu dirata-ratakan. Setiap fold berisi tepat 5 pre-PAF dan 5 PAF-distant. Baseline mayoritas memilih label dengan proporsi terbanyak pada data latih; karena proporsinya tepat 0,5, terjadi seri dan implementasi memilih label 1. Baseline itu karena itu menjadi pengklasifikasi konstan positif: recall = 1, spesifisitas = 0, akurasi = 0.500. F1-nya (0.667) tampak tinggi semata karena F1 mengabaikan true negative; angka tersebut tidak menunjukkan performa yang lebih baik. Logistic regression mencapai akurasi 0.580 dan ROC-AUC 0.592 (FCM–ANFIS 0.580 dan 0.528), tetapi F1 0.469 vs 0.552. Dengan n=5 fold dan 10 sampel per fold, selisih ini belum dapat dianggap stabil.

![Gambar 1](../results/20261207_214329_bab4_hasil/figures/confusion_matrix_per_fold.png)

**Gambar 1. Confusion matrix tiap fold pada data validasi. Sumbu aktual 0 = PAF-distant, 1 = pre-PAF; sumbu prediksi sama. Nilai berasal dari Tabel 5.**

![Gambar 2](../results/20261207_214329_bab4_hasil/figures/confusion_matrix_aggregate.png)

**Gambar 2. Confusion matrix agregat dari prediksi pooled semua fold. TN=15, FP=10, FN=11, TP=14.**

![Gambar 3](../results/20261207_214329_bab4_hasil/figures/roc_curve.png)

**Gambar 3. Kurva ROC agregat dari skor kontinu FCM–ANFIS; AUC pooled = 0.531. Garis putus-putus adalah klasifikasi acak.**

![Gambar 4](../results/20261207_214329_bab4_hasil/figures/metric_comparison.png)

**Gambar 4. Perbandingan accuracy, precision, recall, F1, dan ROC-AUC antar model pada split yang sama (Tabel 6).**

## 4.2 Interpretasi Clustering dan Parameter Model

Bagian ini memakai **hanya data latih tiap fold** untuk FCM, pemilihan c, dan inisialisasi Gaussian. Pusat cluster dilaporkan dalam satuan asli hasil inverse-transform Min–Max; koefisien dan lebar Gaussian dilaporkan dalam skala ternormalisasi [0,1] karena di situlah model dilatih.

### 4.2.1 Pusat cluster dan ukuran cluster

**Tabel 7. Pusat cluster FCM per fold (satuan asli)**

| Fold | Cluster | x1 (mV) | x2 (rasio) | x3 (kurtosis) |
|---|---|---:|---:|---:|
| 0 | 0 | 0.0499 | 0.0318 | 31.651 |
| 0 | 1 | 0.1913 | 0.0157 | 3.992 |
| 0 | 2 | 0.0612 | 0.0409 | 1.765 |
| 0 | 3 | 0.0291 | 0.0899 | 1.116 |
| 1 | 0 | 0.0591 | 0.0367 | 0.952 |
| 1 | 1 | 0.2066 | 0.0126 | 1.732 |
| 1 | 2 | 0.0506 | 0.0242 | 33.119 |
| 1 | 3 | 0.0331 | 0.0873 | 0.960 |
| 2 | 0 | 0.2061 | 0.0171 | 0.908 |
| 2 | 1 | 0.0435 | 0.0562 | -0.169 |
| 2 | 2 | 0.0873 | 0.1503 | 19.794 |
| 2 | 3 | 0.0719 | 0.0388 | 7.927 |
| 3 | 0 | 0.1936 | 0.0166 | 0.519 |
| 3 | 1 | 0.0549 | 0.0348 | 1.946 |
| 3 | 2 | 0.0440 | 0.0211 | 33.368 |
| 3 | 3 | 0.0294 | 0.0863 | 0.690 |
| 4 | 0 | 0.0335 | 0.2569 | 2.693 |
| 4 | 1 | 0.2020 | 0.0145 | 1.504 |
| 4 | 2 | 0.0570 | 0.0261 | 31.084 |
| 4 | 3 | 0.0553 | 0.0415 | 1.078 |

Pusat ternormalisasi juga tersimpan sebagai kolom `center_*` di `cluster_centers.csv`. Karena FCM dijalankan ulang per fold, nomor cluster **tidak** memiliki identitas yang sama antar fold; karena itu tabel disajikan per fold dan tidak dirata-ratakan menjadi satu “profil klaster”.

**Tabel 8. Ukuran dan komposisi cluster pada data latih (penugasan keras)**

| Fold | Cluster | n latih | pre-PAF | PAF-distant | Porsi latih |
|---|---|---:|---:|---:|---:|
| 0 | 0 | 6 | 3 | 3 | 15.0% |
| 0 | 1 | 7 | 4 | 3 | 17.5% |
| 0 | 2 | 17 | 8 | 9 | 42.5% |
| 0 | 3 | 10 | 5 | 5 | 25.0% |
| 1 | 0 | 17 | 8 | 9 | 42.5% |
| 1 | 1 | 12 | 6 | 6 | 30.0% |
| 1 | 2 | 4 | 3 | 1 | 10.0% |
| 1 | 3 | 7 | 3 | 4 | 17.5% |
| 2 | 0 | 9 | 5 | 4 | 22.5% |
| 2 | 1 | 20 | 8 | 12 | 50.0% |
| 2 | 2 | 3 | 2 | 1 | 7.5% |
| 2 | 3 | 8 | 5 | 3 | 20.0% |
| 3 | 0 | 9 | 4 | 5 | 22.5% |
| 3 | 1 | 19 | 10 | 9 | 47.5% |
| 3 | 2 | 4 | 2 | 2 | 10.0% |
| 3 | 3 | 8 | 4 | 4 | 20.0% |
| 4 | 0 | 3 | 2 | 1 | 7.5% |
| 4 | 1 | 11 | 6 | 5 | 27.5% |
| 4 | 2 | 6 | 3 | 3 | 15.0% |
| 4 | 3 | 20 | 9 | 11 | 50.0% |

Ukuran cluster berkisar **3–20** rekaman latih. **20 dari 20** kombinasi fold–cluster memuat kedua kelas; porsi kelas terbanyak rata-rata **56.2%** dengan maksimum **75.0%**. Tidak ada cluster yang murni satu kelas. Ini bukti bahwa cluster FCM tidak memisahkan label secara bersih; cluster tidak boleh diberi nama klinis.

### 4.2.2 Validasi jumlah cluster

**Tabel 9. Silhouette dan Davies–Bouldin per jumlah cluster (mean ± std antar fold, data latih)**

| c | Silhouette (maks baik) | Davies–Bouldin (min baik) | Objektif FCM | Iterasi rata-rata |
|---|---:|---:|---:|---:|
| 2 | 0.3745 ± 0.0293 | 1.1258 ± 0.1763 | 3.2064 ± 0.2760 | 39 |
| 3 | 0.4733 ± 0.0364 | 0.8006 ± 0.0762 | 1.7724 ± 0.2144 | 46 |
| 4 | 0.4176 ± 0.0677 | 0.8330 ± 0.1236 | 1.1611 ± 0.1559 | 43 |
| 5 | 0.3664 ± 0.0502 | 0.8495 ± 0.0458 | 0.8302 ± 0.1055 | 48 |
| 6 | 0.3948 ± 0.0387 | 0.7599 ± 0.0624 | 0.6125 ± 0.1048 | 68 |

**Tabel 10. Silhouette per fold**

| c | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| 2 | 0.415 | 0.382 | 0.336 | 0.381 | 0.360 |
| 3 | 0.502 | 0.482 | 0.414 | 0.503 | 0.465 |
| 4 | 0.340 | 0.435 | 0.400 | 0.391 | 0.522 |
| 5 | 0.323 | 0.356 | 0.334 | 0.369 | 0.450 |
| 6 | 0.353 | 0.425 | 0.368 | 0.383 | 0.444 |

**Tabel 11. Davies–Bouldin per fold**

| c | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| 2 | 1.252 | 1.003 | 1.373 | 0.988 | 1.012 |
| 3 | 0.824 | 0.845 | 0.853 | 0.667 | 0.815 |
| 4 | 0.964 | 0.865 | 0.833 | 0.872 | 0.630 |
| 5 | 0.825 | 0.925 | 0.862 | 0.814 | 0.822 |
| 6 | 0.850 | 0.678 | 0.754 | 0.739 | 0.779 |

Silhouette tertinggi dicapai pada c = 3, 3, 3, 3, 4 (per fold), sedangkan Davies–Bouldin terendah pada c = 3, 6, 6, 3, 4. Kedua indeks tidak sepakat. Secara rata-rata silhouette tertinggi ada di c=3 (0.473 ± 0.036), tetapi Davies–Bouldin rata-rata terendah ada di c=6 (0.760 ± 0.062). Eksperimen utama tetap memakai c=4 sesuai spesifikasi, bukan hasil optimasi indeks; ini keterbatasan yang harus dinyatakan.

### 4.2.3 Parameter Gaussian sebelum dan sesudah pelatihan

**Tabel 12. Pusat dan lebar Gaussian fold 0 (skala ternormalisasi)**

| Aturan | c₁ awal | σ₁ awal | c₁ akhir | σ₁ akhir | c₂ awal | σ₂ awal | c₂ akhir | σ₂ akhir | c₃ awal | σ₃ awal | c₃ akhir | σ₃ akhir |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.156 | 0.122 | 0.155 | 0.122 | 0.093 | 0.173 | 0.096 | 0.175 | 0.799 | 0.199 | 0.797 | 0.202 |
| 1 | 0.825 | 0.195 | 0.837 | 0.160 | 0.036 | 0.107 | 0.032 | 0.103 | 0.129 | 0.150 | 0.130 | 0.150 |
| 2 | 0.210 | 0.107 | 0.216 | 0.097 | 0.125 | 0.117 | 0.102 | 0.105 | 0.075 | 0.098 | 0.073 | 0.100 |
| 3 | 0.058 | 0.081 | -0.014 | 0.050 | 0.299 | 0.190 | 0.314 | 0.170 | 0.059 | 0.109 | 0.055 | 0.093 |

Perubahan absolut rata-rata seluruh fold: pusat **0.0088** dan lebar **0.0145** (skala ternormalisasi). Perubahan kecil ini konsisten dengan learning rate 0,01 dan 100 epoch. Beberapa lebar menyentuh batas minimum σ_min = 0.05 (mis. aturan 3 fold 0), sehingga bentuk fungsi keanggotaan sebagian ditahan oleh batas, bukan dipelajari bebas. Tabel lengkap 20 baris ada di `membership_parameters.csv`.

Sebaran nilai fitur menjelaskan mengapa lebar menjadi sempit: x1 berkisar 0.017–0.319 mV, x2 0.005–0.288, dan x3 -1.34–39.94. Setelah Min–Max, lebar Gaussian 0.050–0.231 membuat banyak μ mendekati nol, sehingga produk AND memusatkan aktivasi pada satu aturan (lihat 4.3).

**Tabel 13. Koefisien konsekuen TSK fold 0 (fitur ternormalisasi)**

| Aturan | a₀ | a₁ (x1) | a₂ (x2) | a₃ (x3) |
|---|---:|---:|---:|---:|
| 0 | 1.5481 | -3.1178 | 0.5480 | -0.7193 |
| 1 | -1.5817 | 1.9407 | 12.3201 | 1.7841 |
| 2 | -0.1387 | 1.6463 | 1.5440 | 2.3654 |
| 3 | 0.7226 | -17.4544 | 0.4905 | 3.4458 |

Koefisien berbeda antar aturan dan antar fold. Arah koefisien tidak konsisten untuk fitur yang sama (a₁ 8 positif/12 negatif; a₂ 13 positif/7 negatif; a₃ 15 positif/5 negatif dari 20 aturan-fold). Karena itu aturan tidak dapat ditafsirkan sebagai hubungan klinis arah tertentu. Interpretasi yang sah hanyalah kontribusi numerik lokal terhadap skor.

![Gambar 5](../results/20261207_214329_bab4_hasil/figures/fcm_cluster_validation.png)

**Gambar 5. Silhouette (maks lebih baik) dan Davies–Bouldin (min lebih baik) versus c, dirata-ratakan antar fold. Nilai per fold ada di Tabel 10–11.**

![Gambar 6](../results/20261207_214329_bab4_hasil/figures/fcm_cluster_projection.png)

**Gambar 6. Proyeksi PCA dua komponen dari fitur ternormalisasi data latih fold 0, diwarnai oleh penugasan cluster keras; tanda X adalah pusat FCM. Proyeksi hanya untuk visualisasi, bukan ruang keputusan model.**

![Gambar 7](../results/20261207_214329_bab4_hasil/figures/membership_before_after.png)

**Gambar 7. Fungsi keanggotaan Gaussian tiap aturan untuk x1, x2, dan x3, sebelum (garis putus-putus) dan sesudah (garis penuh) pelatihan, fold 0.**

![Gambar 8](../results/20261207_214329_bab4_hasil/figures/feature_distributions.png)

**Gambar 8. Histogram x1, x2, dan x3 per kelas pada 50 rekaman yang dipakai. Tumpang tindih besar terlihat dari statistik di teks.**

## 4.3 Analisis Hasil Inferensi Fuzzy

`inference_trace.csv` memuat **50 sampel validasi** (semua sampel uji tiap fold), bukan hanya satu. Dari jumlah itu, **29 benar** dan **21 salah**. Contoh di bawah dipilih dari run yang sama: satu prediksi benar dan satu prediksi salah yang paling tegas (jarak skor ke ambang terbesar).

**Tabel 14. Jejak inferensi contoh prediksi BENAR**

Rekaman `p21` (pasangan `pair_21_22`, fold 3) — label aktual 0, prediksi 0, skor -1.7702, ambang 0.5.

| Fitur | Mentah | Ternormalisasi |
|---|---:|---:|
| x1 amplitudo P (mV) | 0.0876 | 0.2346 |
| x2 rasio spektral 10–15 Hz | 0.1414 | 0.4813 |
| x3 kurtosis RR | 20.7814 | 0.5355 |

| Aturan | μ x1 | μ x2 | μ x3 | w (produk) | w̄ | f_r | w̄·f_r |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 | 0.136 | 0.000 | 0.000 | 1.000e-09 | 0.0001 | 4.0846 | 0.0002 |
| R1 | 0.232 | 0.000 | 0.000 | 1.000e-09 | 0.0001 | 2.6080 | 0.0001 |
| R2 | 0.390 | 0.000 | 0.280 | 1.773e-05 | 0.9998 | -1.7708 | -1.7705 |
| R3 | 0.000 | 0.593 | 0.000 | 1.000e-09 | 0.0001 | -1.7125 | -0.0001 |

Pada contoh benar, kontribusi dengan magnitudo terbesar berasal dari **R2** (w̄·f_r = -1.7705); aturan lain memiliki |w̄·f_r| ≤ 0.000230. Skor akhir praktis ditentukan satu aturan.

**Tabel 15. Jejak inferensi contoh prediksi SALAH**

Rekaman `p04` (pasangan `pair_03_04`, fold 3) — label aktual 1, prediksi 0, skor -1.6746, ambang 0.5.

| Fitur | Mentah | Ternormalisasi |
|---|---:|---:|
| x1 amplitudo P (mV) | 0.1726 | 0.5161 |
| x2 rasio spektral 10–15 Hz | 0.0056 | 0.0004 |
| x3 kurtosis RR | 23.2171 | 0.5945 |

| Aturan | μ x1 | μ x2 | μ x3 | w (produk) | w̄ | f_r | w̄·f_r |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 | 0.924 | 0.924 | 0.000 | 1.000e-09 | 0.0000 | 4.5715 | 0.0001 |
| R1 | 0.000 | 0.521 | 0.000 | 1.000e-09 | 0.0000 | 1.6073 | 0.0000 |
| R2 | 0.000 | 0.873 | 0.438 | 5.898e-05 | 0.9999 | -1.6747 | -1.6746 |
| R3 | 0.000 | 0.245 | 0.000 | 1.000e-09 | 0.0000 | -6.5062 | -0.0001 |

Pada contoh salah, aturan dominan adalah **R2** (w̄ = 0.9999, f_r = -1.6747); aturan lain memiliki w̄ ≤ 0.0000. Kesalahan bukan karena aturan yang berbeda mengambil alih, melainkan karena keluaran lokal aturan dominan bernilai negatif untuk sampel dengan label aktual 1 ini. Ini menunjukkan model belum menemukan batas yang stabil.

**Konsentrasi aktivasi aturan.** Untuk 50 sampel, median w̄ maksimum = **0.977**; 33 sampel memiliki satu aturan dengan w̄ > 0,9 dan 24 sampel > 0,99. Produk AND tiga μ dengan lebar sempit membuat inferensi secara efektif dikuasai satu aturan pada sebagian besar sampel. Ini menjelaskan mengapa model mudah “percaya diri” namun keliru.

Skor ANFIS keluar dari rentang [0,1] pada **11 dari 50** sampel (rentang -1.770 sampai 1.858). Skor mentah inilah yang dilaporkan; ambang 0,5 diterapkan langsung pada skor mentah. Tidak ada klaim kalibrasi probabilitas.

![Gambar 9](../results/20261207_214329_bab4_hasil/figures/inference_trace.png)

**Gambar 9. Jejak inferensi satu sampel: μ rata-rata, firing strength w, w̄ ternormalisasi, dan keluaran lokal tiap aturan.**

![Gambar 10](../results/20261207_214329_bab4_hasil/figures/inference_examples.png)

**Gambar 10. Contoh prediksi benar dan salah, dipilih dengan jarak skor ke ambang terbesar seperti Tabel 14–15. Baris atas: w, w̄, dan f_r per aturan. Baris bawah: peta panas μ Gaussian (baris = fitur x1–x3, kolom = aturan). Judul memuat rekaman, skor, ambang, label aktual, dan prediksi.**

## 4.4 Kelebihan, Keterbatasan, dan Pengembangan

### 4.4.1 Kelebihan yang didukung hasil

- **Keterlacakan numerik.** Setiap prediksi dapat diurai menjadi μ per aturan/fitur, w, w̄, f_r, dan kontribusi w̄·f_r (Tabel 14–15). Tidak ada kotak hitam pada tingkat aturan.
- **Split berkelompok tanpa kebocoran.** 25 pasangan ditempatkan utuh pada satu fold; tidak ada grup yang muncul di lebih dari satu fold.
- **Reproduksibilitas.** Satu run menyimpan konfigurasi, seed, versi paket, hash git, model per fold, dan seluruh tabel/gambar; run dapat dimuat ulang dan dibandingkan.

### 4.4.2 Keterbatasan berdasarkan data dan hasil

- **Ukuran dataset kecil.** Hanya 25 pasangan (50 rekaman) dan 10 sampel per fold. Akurasi agregat 0.580 ± 0.084 dengan rentang antar fold 0.500–0.700; ROC-AUC pooled 0.531. Ini belum cukup untuk generalisasi.
- **Pemisahan fitur lemah.** Rata-rata x1 0.0926 vs 0.0811 mV (pre-PAF vs distant); x2 0.0505 vs 0.0486; x3 6.50 vs 3.64. Simpangan baku x3 sekitar 10, jauh lebih besar daripada selisih rata-rata, sehingga sinyal kelas sangat lemah.
- **Klaster tidak selaras dengan label.** Semua 20 kombinasi fold–cluster memuat kedua kelas; porsi kelas terbanyak rata-rata 56.2%. Klaster tidak boleh ditafsirkan sebagai subtipe klinis.
- **Aktivasi aturan terlalu terkonsentrasi.** Median w̄ maksimum 0.977; 24/50 sampel memiliki satu aturan dengan w̄ > 0,99. Produk AND dan lebar sempit membuat model hampir menjadi model satu aturan, sehingga “4 aturan” tidak berarti 4 penjelasan yang seimbang.
- **Skor tidak terbatas pada [0,1].** 11 dari 50 sampel memiliki skor di luar [0,1] (rentang -1.77 sampai 1.86). Ambang 0,5 pada skor mentah adalah pilihan operasional, bukan probabilitas terkalibrasi.
- **Pemilihan c tidak optimal.** Silhouette rata-rata tertinggi di c=3, Davies–Bouldin terendah di c=6, tetapi model utama memakai c=4 sesuai spesifikasi. Performa belum diuji untuk c lain.
- **Ekstraksi fitur belum tervalidasi klinis.** Deteksi R memakai Pan–Tompkins sederhana; 4 rekaman memerlukan fallback persentil. DWT dan jendela P adalah heuristik yang belum dibandingkan dengan anotasi ahli.
- **Baseline mudah disalahbaca.** F1 baseline mayoritas (0,667) lebih tinggi daripada FCM–ANFIS (0,552) hanya karena F1 mengabaikan true negative dan baseline konstan positif; akurasinya 0,5 dan spesifisitasnya 0.

**Tabel 16. Konvergensi pelatihan ANFIS per fold**

| Fold | Epoch | Loss awal | Loss akhir | Δ loss epoch terakhir |
|---|---:|---:|---:|---:|
| 0 | 100 | 0.1696 | 0.1289 | -0.000032 |
| 1 | 100 | 0.1933 | 0.1719 | -0.000237 |
| 2 | 100 | 0.1992 | 0.1918 | -0.000046 |
| 3 | 100 | 0.1985 | 0.1450 | -0.000225 |
| 4 | 100 | 0.1746 | 0.1708 | -0.000002 |

Loss akhir masih jauh di atas nol dan penurunan epoch terakhir sangat kecil (|Δ| ≤ 0.000237), jadi pelatihan lambat/nyaris datar, bukan konvergen tajam. Ini konsisten dengan perubahan parameter Gaussian yang kecil.

![Gambar 11](../results/20261207_214329_bab4_hasil/figures/training_loss.png)

**Gambar 11. Kurva MSE pelatihan ANFIS fold 0 selama 100 epoch. Penurunan besar terjadi di awal, lalu mendatar.**

![Gambar 12](../results/20261207_214329_bab4_hasil/figures/signal_raw_filtered.png)

**Gambar 12. Contoh sinyal mentah dan terfilter pada jendela 30 detik, penanda puncak R, dan jendela P hasil DWT. Berguna untuk menilai kegagalan ekstraksi secara visual.**

### 4.4.3 Potensi pengembangan

- Validasi eksternal pada dataset independen dan/atau kelompok kontrol `n*` dalam eksperimen terpisah dengan label yang jelas.
- Uji c=3 dan c=6 (kandidat terbaik menurut indeks) serta bandingkan dengan c=4 di protokol yang sama; laporkan variasi antar fold, bukan hanya mean.
- Perbaiki ekstraksi sinyal: validasi deteksi R/P terhadap anotasi, uji wavelet/level DWT lain, dan analisis sensitivitas jendela P.
- Kurangi konsentrasi aturan melalui regularisasi lebar minimum yang lebih besar, inisialisasi ulang Gaussian, atau skema FCM/ANFIS alternatif; laporkan dampaknya pada keterlacakan.
- Kalibrasi skor (mis. Platt/isotonic) atau batasi keluaran secara eksplisit, lalu bedakan skor mentah dan skor terkalibrasi dalam pelaporan.
- Tambah baseline yang lebih kuat (mis. regresi logistik dengan fitur nonlinier) dan uji statistik berpasangan antar fold.

## Lampiran A — Pemeriksaan ketersediaan gambar

Pemeriksaan yang dilakukan terhadap setiap gambar: keberadaan berkas PNG dan SVG, dimensi piksel PNG, serta konsistensi angka yang digambar dengan tabel/CSV run yang sama. Uraian pola pada 4.1–4.4 diturunkan dari nilai numerik yang digambar (CSV run), bukan dari pembacaan visual subjektif. Jika sebuah gambar tidak dapat ditampilkan, ganti rujukannya dengan tabel pasangannya.

| Nomor | Berkas | PNG | SVG | Ukuran (px) | DPI | Keterangan |
|---|---|---|---|---|---|---|
| Gambar 1 | confusion_matrix_per_fold | ada | ada | 3992×2367 | 300 | Confusion matrix per fold |
| Gambar 2 | confusion_matrix_aggregate | ada | ada | 1261×1167 | 300 | Confusion matrix agregat (pooled) |
| Gambar 3 | roc_curve | ada | ada | 1770×1468 | 300 | Kurva ROC agregat |
| Gambar 4 | metric_comparison | ada | ada | 2970×1467 | 300 | Perbandingan metrik antar model |
| Gambar 5 | fcm_cluster_validation | ada | ada | 2370×1468 | 300 | Validasi klaster untuk c = 2..6 |
| Gambar 6 | fcm_cluster_projection | ada | ada | 2210×1769 | 300 | Proyeksi PCA klaster FCM (fold 0) |
| Gambar 7 | membership_before_after | ada | ada | 2970×2668 | 300 | Fungsi keanggotaan Gaussian sebelum/sesudah (fold 0) |
| Gambar 8 | feature_distributions | ada | ada | 4469×1168 | 300 | Distribusi fitur per kelas |
| Gambar 9 | inference_trace | ada | ada | 2968×1469 | 300 | Jejak inferensi satu sampel |
| Gambar 10 | inference_examples | ada | ada | 3680×2367 | 300 | Contoh inferensi benar vs salah |
| Gambar 11 | training_loss | ada | ada | 2370×1468 | 300 | Kurva loss pelatihan ANFIS (fold 0) |
| Gambar 12 | signal_raw_filtered | ada | ada | 3569×1768 | 300 | Sinyal mentah/terfilter, puncak R, dan jendela P |

## Lampiran B — Indeks artefak run

| Artefak | Isi |
|---|---|
| config.json | konfigurasi penuh, seed, versi, waktu, hash git, durasi |
| metrics_per_fold.csv / metrics_summary.csv | metrik per fold dan agregat |
| confusion_matrices.csv | TN/FP/FN/TP per fold |
| baselines_per_fold.csv / baselines_summary.csv | baseline pada split yang sama |
| cluster_centers.csv | pusat cluster ternormalisasi dan satuan asli |
| cluster_composition.csv | ukuran dan komposisi label tiap cluster per fold |
| cluster_selection.csv | silhouette, Davies–Bouldin, objektif untuk c=2..6 |
| membership_parameters.csv | pusat/lebar Gaussian sebelum dan sesudah |
| consequent_parameters.csv | koefisien TSK tiap aturan |
| training_history.csv | loss per epoch dan ringkasan konvergensi |
| inference_trace.csv | jejak inferensi semua sampel validasi (μ, w, w̄, f_r, skor) |
| predictions.csv | prediksi semua model dan fold |
| model/ | parameter ANFIS, scaler, pusat FCM per fold |
| figures/ | 12 gambar PNG 300 dpi + SVG |

## Lampiran C — Catatan penomoran

Nomor tabel dan gambar di atas mengikuti urutan penyajian dokumen ini. Jika naskah akhir menyisipkan tabel/gambar lain, nomor perlu digeser; gunakan kolom “Berkas” pada Lampiran A sebagai pemetaan tetap ke berkas gambar. Semua rujukan angka harus tetap ke run `results/20261207_214329_bab4_hasil`.
