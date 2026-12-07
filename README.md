# Eksperimen FCM–ANFIS: Pre-PAF vs PAF-distant (AFPDB)

Aplikasi penelitian berbasis **Python + Streamlit** untuk menjalankan eksperimen klasifikasi
jendela EKG 30 detik dari *PAF Prediction Challenge Database* (afpdb) menggunakan
**Fuzzy C-Means (FCM)** dan **Adaptive Neuro-Fuzzy Inference System (ANFIS)** TSK orde-1.

> **Bukan alat diagnosis klinis.** Aplikasi ini adalah perangkat penelitian/pembelajaran.
> Label melekat pada rekaman asal: rekaman genap `p*` berlabel **pre-PAF** dan rekaman ganjil
> pasangannya berlabel **PAF-distant**. Hasil adalah klasifikasi jendela 30 detik, **bukan**
> prediksi onset PAF 30 detik sebelum kejadian. Dataset kecil; hindari klaim generalisasi luas.

## Ringkasan protokol

- Sumber data: folder lokal dataset afpdb (file `.hea`/`.dat`/`.qrs`).
- Hanya rekaman pasien PAF `p*` non-continuation: ganjil = PAF-distant (0), genap = pre-PAF (1).
- Kedua rekaman dalam satu pasangan berada pada grup/subjek yang sama dan **selalu di fold yang sama**.
- Rekaman kontrol `n*`, continuation `*c`, dan test set `t*` tidak dimasukkan ke eksperimen utama.
- Satu jendela 30 detik diambil dari **ujung rekaman** (dapat diubah di UI) untuk kedua rekaman.
- Deteksi R dengan Pan–Tompkins sederhana (atau anotasi QRS `.qrs` sebagai pembanding berlabel
  *unaudited*), isolasi gelombang P dengan DWT, lalu ekstraksi:
  - `x1`: rata-rata amplitudo absolut gelombang P (satuan sinyal; mV pada dataset ini)
  - `x2`: rasio energi spektral P pita 10–15 Hz terhadap total (DFT)
  - `x3`: kurtosis interval RR (default *excess/Fisher*; varian Pearson juga disimpan)
- Normalisasi Min–Max **hanya di-fit pada data latih setiap fold**, tidak global.
- `StratifiedGroupKFold` berkelompok berdasarkan pasangan/subjek; fallback `GroupKFold`.
- FCM default `c=4`, `m=2`, toleransi `1e-5`, maks. 1000 iterasi, seed dicatat.
- ANFIS TSK orde-1, 4 aturan Gaussian, AND product, Ridge LSE `lambda=1e-4`,
  hybrid learning (LSE maju + gradient descent pusat/lebar), 100 epoch, lr `0.01`.
- Baseline pembanding: majority-class dan logistic regression pada split yang sama.
- Ambang klasifikasi default `0.5`; skor mentah dan skor presentasi dipisahkan.

## Struktur repositori

Yang di-*version control* adalah kode, konfigurasi, dokumentasi, skrip, dan hasil run eksperimen.
Dataset mentah sengaja **tidak** di-commit (lihat `.gitignore`):

- `paf-prediction-challenge-database-1.0.0/` — dataset mentah afpdb; unduh/letakkan sendiri.

Hasil eksperimen disimpan di `results/` (termasuk run kanonik
`results/20261207_214329_bab4_hasil/` yang menjadi sumber angka/gambar Bab 4).

Rincian folder kode ada di [Struktur kode](#struktur-kode). Riwayat perubahan ada di
[`CHANGELOG.md`](CHANGELOG.md).

## Instalasi

```powershell
python -m pip install -r requirements.txt
```

Dependensi utama: `streamlit`, `wfdb`, `numpy`, `pandas`, `scipy`, `scikit-learn`,
`matplotlib`, `PyWavelets`.

## Menjalankan

```powershell
streamlit run app.py
```

Lalu buka URL yang ditampilkan Streamlit (biasanya `http://localhost:8501`).

## Alur GUI

1. **Data** — pilih folder dataset, pindai/validasi file, lihat manifest pasangan, masalah data,
   dan jumlah rekaman per kelompok/kelas. Tabel fitur yang sudah diekstrak juga dapat dimuat (CSV).
2. **Sinyal & Fitur** — atur filter Butterworth, kanal, jendela, deteksi R, DWT P-wave, dan jenis
   kurtosis. Ekstrak fitur untuk pratinjau sinyal mentah/terfilter, R-peak, jendela P, dan QC.
3. **Eksperimen** — atur fold, FCM, ANFIS, baseline, lalu jalankan. Progres, log, dan ringkasan
   ditampilkan; run disimpan ke folder unik.
4. **Hasil & Inferensi** — metrik per fold/agregat, confusion matrix, baseline, fold assignment,
   validasi jumlah klaster, gambar, jejak inferensi satu sampel, parameter aturan, dan tabel
   salah klasifikasi (dengan fitur).
5. **Perbandingan Run** — muat run tersimpan, bandingkan konfigurasi/metrik/fold/grafik, dan
   muat run ke tab Hasil.

## Laporan Bab 4

Laporan hasil 4.1–4.4 beserta tabel dan gambar bernomor ada di
[`docs/laporan_bab4.md`](docs/laporan_bab4.md). Seluruh angka dan gambar di laporan itu berasal
dari satu run kanonik, `results/20261207_214329_bab4_hasil/`. Untuk membangun ulang laporan dari
run yang tersimpan:

```powershell
python scripts/build_chapter4_report.py results/20261207_214329_bab4_hasil docs/laporan_bab4.md
```

Laporan memuat metrik per fold/agregat, baseline, pusat dan komposisi klaster, validasi c,
parameter Gaussian/TSK, jejak inferensi benar dan salah, serta keterbatasan. Jangan mencampur
angka dari run lain tanpa penanda; label melekat pada rekaman asal dan ini bukan prediksi onset.

## Artefak run

Setiap run disimpan di `results/<timestamp>_<id>/`:

```text
config.json                 # konfigurasi penuh, seed, versi paket, waktu, git hash, durasi
README.md                   # ringkasan run
report_summary.md           # tabel/angka untuk Bab Hasil
data_manifest.csv           # rekaman, grup, label, file, fs, kanal, status baca
pair_manifest.csv           # manifest pasangan + validasi aturan
validation_issues.csv       # masalah data
features.csv                # fitur, label, ID, indeks jendela, status QC, varian kurtosis
fold_assignments.csv        # grup dan fold per rekaman
predictions.csv             # y aktual/skor/prediksi, model, fold
metrics_per_fold.csv
metrics_summary.csv         # agregat mean/std
confusion_matrices.csv
baselines_per_fold.csv
baselines_summary.csv        # baseline pada split yang sama
model_comparison.csv         # FCM–ANFIS vs baseline
cluster_centers.csv          # pusat ternormalisasi dan satuan asli
cluster_composition.csv      # ukuran + komposisi label klaster per fold
cluster_selection.csv        # silhouette/Davies–Bouldin untuk kandidat c
membership_parameters.csv   # Gaussian sebelum/sesudah pelatihan
consequent_parameters.csv
training_history.csv        # loss/epoch + info akhir pelatihan
inference_trace.csv         # fitur, μ per aturan/fitur, w, wbar, keluaran lokal, skor
figures_manifest.csv         # daftar gambar + status keberadaan
model/                      # ANFIS, scaler, pusat FCM per fold (dapat dimuat kembali)
figures/                    # 11 grafik wajib + 1 contoh inferensi, PNG 300 dpi + SVG
```

Gambar juga disimpan jika aplikasi ditutup. Jika sebuah grafik gagal dibuat, alasannya
dicatat di `config.json` dan `report_summary.md`.

## Struktur kode

```text
app.py                      # UI Streamlit
src/
  config.py                 # dataclass konfigurasi + default
  data_loader.py            # scan/validasi AFPDB, windowing
  signal_processing.py      # filter, R-peak, DWT, jendela P
  feature_extraction.py     # x1, x2, x3 + QC
  fcm.py                    # FCM + validasi klaster
  anfis.py                  # ANFIS TSK hybrid learning
  evaluation.py             # split berkelompok, metrik, baseline
  pipeline.py               # orkestrasi eksperimen
  plotting.py               # grafik PNG/SVG
  artifacts.py              # penyimpanan run + laporan
  persistence.py            # direktori run, daftar run, versi paket
results/                    # output run (tidak ditimpa)
```

## Asumsi teknis yang dapat dikonfigurasi

Karena beberapa parameter tidak ditetapkan di spesifikasi, nilai berikut dipilih sebagai default
dan selalu dicatat di `config.json`:

- Orde filter Butterworth: **4** (dapat diubah 1–8).
- Wavelet/level DWT P-wave: **db4 / level 5**; rekonstruksi memakai detail level 3..level
  sebagai heuristik untuk konten P-wave pada 128 Hz.
- Jendela pencarian P: **R−0,28 s sampai R−0,06 s**.
- Kurtosis RR default: **excess/Fisher**; varian Pearson disimpan untuk transparansi.
- Deteksi R default: **Pan–Tompkins sederhana** (bukan klinis). Anotasi `.qrs` opsional
  dan berlabel *unaudited*.
- DFT rasio spektral dihitung pada segmen P valid yang digabung; total pita 0–64 Hz
  (sampai Nyquist pada fs 128 Hz).

## Catatan integritas dan keterbatasan

- Tidak ada split acak per jendela; grup/pasangan tidak dipisah ke fold berbeda.
- Scaler, FCM, pemilihan klaster, dan pelatihan ANFIS hanya memakai data latih fold.
- FCM tidak memberikan makna klinis otomatis; jangan menamai klaster “risiko tinggi”.
- Sampel dengan fitur hilang **dikeluarkan**, tidak diisi nol.
- Skor ANFIS bukan risiko klinis terkalibrasi. Jika skor di luar [0,1], nilai mentah
  dilaporkan dan clipping hanya untuk presentasi bila diaktifkan.
- Data uji `t*` tidak memiliki label dan tidak dipakai untuk evaluasi terawasi.
- Semua tabel/gambar berasal dari objek hasil run yang sama dengan konfigurasi tersimpan.

## Reproduksibilitas

`config.json` mencatat versi Python/paket, hash git (bila tersedia), seed, seluruh parameter,
waktu mulai/selesai, dan durasi. Parameter model per fold disimpan di `model/`.
Gunakan seed yang sama dan dataset yang sama untuk mereproduksi run.

## Changelog

Riwayat versi ringkas (detail di [`CHANGELOG.md`](CHANGELOG.md)):

- **0.1.0** — rilis awal: pipeline FCM–ANFIS, eksperimen berkelompok, baseline, artefak run,
  UI Streamlit, generator laporan Bab 4, dan dokumentasi.
