# Run 20261207_214329_bab4_hasil

Direktori ini berisi satu run eksperimen FCM–ANFIS untuk klasifikasi jendela EKG pre-PAF vs PAF-distant.

## Cara membaca artefak

- `config.json` — parameter lengkap, seed, versi paket, waktu, hash git.
- `data_manifest.csv` / `pair_manifest.csv` — rekaman dan pasangan yang dikenali.
- `validation_issues.csv` — masalah data yang ditemukan.
- `features.csv` — fitur, label, ID, indeks jendela, status QC.
- `fold_assignments.csv` — grup/subjek dan fold.
- `predictions.csv` — y aktual/skor/prediksi per model dan fold.
- `metrics_per_fold.csv`, `metrics_summary.csv`, `confusion_matrices.csv`.
- `baselines_per_fold.csv`, `baselines_summary.csv`, `model_comparison.csv` — baseline pada split yang sama.
- `cluster_centers.csv`, `cluster_composition.csv`, `cluster_selection.csv` — pusat/ukuran/komposisi klaster dan validasi c.
- `membership_parameters.csv`, `consequent_parameters.csv`, `training_history.csv`, `inference_trace.csv`.
- `report_summary.md` — ringkasan tabel dan angka untuk Bab Hasil.
- `figures_manifest.csv` — daftar berkas gambar dan status keberadaannya.
- `model/` — parameter ANFIS, scaler, dan pusat FCM per fold untuk dimuat kembali.
- `figures/` — 12 gambar PNG 300 dpi + SVG (11 gambar wajib dan 1 contoh inferensi).

## Batas interpretasi

Bukan alat diagnosis klinis. Label berasal dari rekaman asal; ini klasifikasi jendela 30 detik, bukan prediksi onset. 
FCM tidak memberi makna klinis otomatis pada klaster. Jangan mencampur hasil dari konfigurasi/split berbeda tanpa penanda.
