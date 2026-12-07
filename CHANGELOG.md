# Changelog

Semua perubahan penting pada proyek ini didokumentasikan di sini.

Format mengikuti [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), dan proyek ini
menggunakan [Semantic Versioning](https://semver.org/).

## [0.1.0] — 2026-12-07

Rilis awal aplikasi eksperimen FCM–ANFIS untuk klasifikasi jendela EKG pre-PAF vs PAF-distant
pada *PAF Prediction Challenge Database* (afpdb). Perangkat penelitian, bukan alat diagnosis.

### Added

- **Pipeline data**: pemindaian/validasi dataset afpdb, manifest pasangan, dan pemilihan hanya
  rekaman `p*` non-continuation (genap = pre-PAF, ganjil = PAF-distant). Kontrol `n*`,
  continuation `*c`, dan test `t*` dikecualikan dari eksperimen utama.
- **Pemrosesan sinyal**: filter Butterworth 0,5–40 Hz (orde dapat diatur), deteksi R
  Pan–Tompkins dengan fallback, anotasi QRS opsional (*unaudited*), dan isolasi gelombang P
  berbasis DWT.
- **Ekstraksi fitur**: `x1` amplitudo P rata-rata, `x2` rasio energi spektral 10–15 Hz,
  `x3` kurtosis RR (excess/Pearson), beserta status QC.
- **Model**: Fuzzy C-Means dengan validasi jumlah klaster, dan ANFIS TSK orde-1 (Gaussian,
  AND product, Ridge LSE, hybrid learning).
- **Evaluasi**: `StratifiedGroupKFold` berkelompok per pasangan/subjek (tanpa kebocoran),
  fallback `GroupKFold`, metrik per fold/agregat, confusion matrix, serta baseline
  majority-class dan logistic regression pada split yang sama.
- **Artefak run**: penyimpanan unik per run (`results/<timestamp>_<id>/`) berisi config,
  manifest, fitur, fold, prediksi, metrik, parameter klaster/keanggotaan/TSK, riwayat latihan,
  jejak inferensi, model per fold, dan gambar PNG/SVG.
- **Visualisasi**: confusion matrix per fold/agregat, distribusi fitur, proyeksi klaster,
  validasi klaster, keanggotaan sebelum/sesudah, kurva loss, contoh inferensi, dan sinyal
  mentah/terfilter.
- **UI Streamlit**: lima tab (Data, Sinyal & Fitur, Eksperimen, Hasil & Inferensi,
  Perbandingan Run) dengan pemuat run tersimpan.
- **Dokumentasi**: spesifikasi sistem (`docs/system-spec.md`), generator dan laporan Bab 4
  (`docs/laporan_bab4.md`), README, dan CHANGELOG ini.

### Changed

- Baseline mayoritas didokumentasikan eksplisit: pada kelas seimbang, seri diputus ke label 1
  sehingga menjadi pengklasifikasi konstan positif (recall 1, spesifisitas 0, akurasi 0,5);
  F1-nya tidak menunjukkan performa lebih baik.
- Perhitungan F1 dijelaskan: F1 kelas positif (pre-PAF) per fold, lalu dirata-ratakan.
- Contoh inferensi pada laporan dan gambar memakai sampel paling tegas (jarak skor ke ambang
  terbesar) agar konsisten antara tabel dan gambar.

### Fixed

- Pemuatan run dengan `validation_issues.csv` kosong tidak lagi gagal (pembacaan CSV aman).
- Penomoran tabel/gambar laporan mengikuti urutan manuskrip; Tabel 16 dan Gambar 11–12
  ditempatkan sebelum subbagian 4.4.3.
- Nilai laporan (baseline, indeks klaster, lebar Gaussian, tanda koefisien, confusion matrix
  pooled) dihitung dari artefak run, bukan ditulis manual.

[0.1.0]: https://github.com/muhffikkri/ecg-fuzzy-paf-prediction/releases/tag/v0.1.0
