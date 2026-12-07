# Spesifikasi Agen Coding: GUI Eksperimen FCM–ANFIS

## Tujuan

Buat aplikasi Python dengan GUI interaktif untuk menjalankan eksperimen klasifikasi rekaman EKG **pre-PAF versus PAF-distant** pada _PAF Prediction Challenge Database_ (afpdb), mengeksplorasi inferensi fuzzy, mengevaluasi model, dan menyimpan seluruh data turunan, konfigurasi, metrik, serta gambar/grafik untuk penyusunan Bab Hasil dan Pembahasan.

Aplikasi ini adalah perangkat penelitian dan pembelajaran, bukan alat diagnosis klinis. Jangan mengklaim validasi klinis atau kemampuan memprediksi onset tepat 30 detik sebelumnya.

## Konteks dan definisi eksperimen

- Gunakan _learning set_ afpdb. Untuk eksperimen utama, gunakan rekaman pasien PAF bernama `p*`: rekaman ganjil adalah PAF-distant dan rekaman genap pasangannya adalah pre-PAF. Pasangan ganjil-genap berasal dari subjek yang sama.
- Jangan campurkan rekaman kontrol `n*` ke eksperimen utama. Bila data kontrol kelak dianalisis, buat eksperimen terpisah dengan label dan laporan yang jelas.
- Gunakan satu jendela berdurasi 30 detik dari ujung rekaman yang dipilih. Jendela positif berasal dari rekaman genap pre-PAF. Jendela negatif berasal dari posisi relatif yang sama di rekaman ganjil pasangannya. Catat indeks sampel awal/akhir dan waktu relatifnya.
- Label melekat pada rekaman asal. Nyatakan di UI dan laporan bahwa hasil berarti klasifikasi jendela dari rekaman pre-PAF atau PAF-distant, bukan ground truth onset pada resolusi 30 detik.
- Identitas rekaman, subjek/pasangan, kelas, kanal, sampling rate, dan asal file harus dipertahankan dalam manifest. Jangan memperlakukan tiap detak sebagai sampel independen.

## Alur aplikasi

1. Pengguna memilih folder dataset afpdb lokal atau memuat tabel fitur yang sudah diekstrak.
2. Aplikasi memvalidasi file, header, frekuensi pencuplikan, kanal, nama dan pasangan rekaman; tampilkan ringkasan dan masalah sebelum eksperimen dijalankan.
3. Pengguna memilih kanal, parameter preprocessing, fitur, konfigurasi FCM/ANFIS, dan validasi silang.
4. Aplikasi membentuk jendela, mengekstrak/memvalidasi fitur, lalu menjalankan eksperimen yang dapat diulang.
5. UI menampilkan progres, log, visualisasi, metrik, dan jejak inferensi sampel.
6. Setiap run disimpan ke direktori unik. Sediakan tombol untuk membuka direktori hasil, mengunduh ringkasan, dan membandingkan run yang telah tersimpan.

## Antarmuka pengguna

Buat UI Streamlit berbahasa Indonesia dengan halaman atau tab berikut:

### 1. Data

- Pilih direktori dataset atau file fitur.
- Tampilkan jumlah rekaman yang dikenali per kelompok, pasangan, kelas, kanal, durasi, frekuensi pencuplikan, serta rekaman yang gagal dibaca.
- Tampilkan manifest pasangan dan validasi aturan pemilihan rekaman. Jangan diam-diam memasukkan `n*`, continuation record, atau test set `t*`.
- Berikan pratinjau sinyal mentah dan tersaring, penanda jendela yang dipakai, puncak R, serta contoh isolasi gelombang P.

### 2. Pengolahan sinyal dan fitur

- Pengaturan filter Butterworth band-pass, nilai awal 0,5–40 Hz; orde filter harus dapat dipilih dan disimpan di konfigurasi run.
- Panjang jendela awal 30 detik dan posisi akhir rekaman; tampilkan pilihan serta nilai waktu/sampel yang benar-benar digunakan.
- Deteksi puncak R dengan Pan–Tompkins atau implementasi yang terdokumentasi. Jika tersedia, sediakan opsi memakai anotasi QRS afpdb sebagai pembanding; anotasi tersebut harus diberi label sebagai unaudited dan tidak boleh dianggap ground truth.
- Isolasi gelombang P menggunakan DWT. Parameter wavelet, level, dan jendela relatif terhadap R harus eksplisit, dapat diubah, dan dicatat. Tampilkan sinyal dan jendela deteksi agar kegagalan terlihat.
- Ekstrak fitur awal berikut:
  - `x1`: rata-rata amplitudo gelombang P.
  - `x2`: rasio energi spektral gelombang P pada pita 10–15 Hz terhadap energi spektrum total, dihitung dengan DFT.
  - `x3`: kurtosis interval RR dalam jendela.
- Definisikan secara eksplisit pilihan kurtosis Pearson atau _excess kurtosis_, kanal, satuan, dan perilaku saat deteksi gagal. Tampilkan nilai fitur, distribusi, satuan, nilai hilang, dan jumlah sampel yang dikeluarkan.
- Jangan menerapkan normalisasi global sebelum split. Normalisasi Min–Max [0,1] harus di-fit hanya pada data latih dalam fold, lalu dipakai pada data validasi/uji fold tersebut.

### 3. Eksperimen

- Pilihan validasi silang berkelompok berdasarkan identitas pasien/pasangan. Default: `StratifiedGroupKFold` bila didukung dan layak terhadap jumlah grup; tampilkan jumlah fold dan distribusi kelas per fold. Seed dapat diatur.
- Pastikan kedua rekaman dalam satu pasangan tetap berada pada fold yang sama. Tampilkan fold assignment yang dapat diekspor.
- FCM default: `c=4`, `m=2`, toleransi `1e-5`, maksimum 1000 iterasi, seed yang dicatat. Sediakan eksperimen pemilihan cluster kandidat `c ∈ {2,3,4,5,6}` dengan Silhouette dan Davies–Bouldin yang dihitung pada data latih saja. Jangan gunakan fold uji untuk memilih konfigurasi.
- ANFIS default: 4 aturan (satu per pusat FCM multivariat), TSK orde-1, fungsi keanggotaan Gaussian, operator AND product, Ridge LSE `lambda=1e-4`, maksimum 100 epoch, laju gradient descent `0.01`, target biner 0/1, MSE.
- Parameter awal Gaussian: pusat berasal dari koordinat pusat cluster; lebar dari simpangan baku berbobot dalam cluster dengan batas minimum yang dapat dikonfigurasi. Simpan nilai sebelum dan sesudah pelatihan.
- Gunakan hybrid learning: estimasi konsekuen dengan Ridge LSE pada langkah maju; perbarui pusat dan lebar Gaussian dengan gradient descent pada langkah mundur. Jaga lebar positif dan tangani nilai firing strength yang mendekati nol dengan stabil.
- Terapkan ambang klasifikasi default `0.5`; catat ambang pada hasil. Jangan menyebut keluaran sebagai risiko klinis terkalibrasi. Jika skor keluar rentang [0,1], laporkan dan tangani hanya pada tahap klasifikasi/presentasi secara eksplisit.
- Tampilkan baseline sederhana (misalnya majority-class dan logistic regression) pada split yang sama agar hasil FCM–ANFIS memiliki pembanding. Baseline adalah pembanding eksperimen, bukan pengganti model utama.

### 4. Hasil dan inferensi

- Tampilkan metrik per fold dan agregat mean ± standard deviation: accuracy, precision, recall/sensitivity, specificity, F1-score, dan ROC-AUC. Sertakan confusion matrix per fold dan agregat. Tangani fold yang tidak memiliki kedua kelas untuk ROC-AUC dan jelaskan jika metrik tidak dapat dihitung.
- Tampilkan jumlah subjek/pasangan, rekaman, jendela, kelas, fold, dan sampel yang dikeluarkan di dekat metrik.
- Berikan _single-sample inference trace_: fitur mentah dan ternormalisasi, derajat keanggotaan Gaussian per aturan/fitur, firing strength, firing strength ternormalisasi, keluaran lokal tiap aturan, skor akhir, ambang, prediksi, dan label aktual bila diketahui.
- Tampilkan penjelasan aturan berdasarkan parameter numerik (pusat, lebar, koefisien konsekuen). FCM cluster tidak memiliki arti klinis otomatis. Jangan beri nama aturan seperti “risiko tinggi” atau “normal stabil” hanya dari urutan cluster.
- Sediakan tabel sampel salah klasifikasi dengan ID rekaman/pasangan dan fitur; hindari menampilkan data identitas personal yang tidak diperlukan.

### 5. Perbandingan run

- Muat run tersimpan dan bandingkan konfigurasi, fold, metrik, serta grafik.
- Jangan menggabungkan hasil dari konfigurasi atau split berbeda tanpa memberi penanda yang jelas.

## Definisi matematika yang harus digunakan

Untuk data latih \(x*i\), matriks keanggotaan \(U=[u*{ij}]\), pusat cluster \(v_j\), eksponen \(m\), dan jumlah cluster \(c\), FCM meminimalkan:

\[
J*m(U,V)=\sum*{i=1}^{N}\sum*{j=1}^{c}u*{ij}^{m}\lVert x*i-v_j\rVert^2,
\quad \sum*{j=1}^{c}u\_{ij}=1.
\]

Pembaruan standar:

\[
v*j=\frac{\sum_i u*{ij}^{m}x*i}{\sum_i u*{ij}^{m}},\qquad
u*{ij}=\left[\sum*{k=1}^{c}\left(\frac{\lVert x_i-v_j\rVert}{\lVert x_i-v_k\rVert}\right)^{2/(m-1)}\right]^{-1}.
\]

Fungsi keanggotaan Gaussian aturan \(r\), fitur \(k\):

\[
\mu*{rk}(x_k)=\exp\left[-\frac{(x_k-c*{rk})^2}{2\sigma*{rk}^2}\right],\quad
w_r=\prod*{k=1}^{3}\mu*{rk}(x_k),\quad
\bar w_r=\frac{w_r}{\sum*{q=1}^{4}w_q}.
\]

Konsekuen TSK orde-1 dan keluaran:

\[
f*r(x)=a*{r0}+a*{r1}x_1+a*{r2}x*2+a*{r3}x*3,\qquad
\hat y=\sum*{r=1}^{4}\bar w_r f_r(x).
\]

## Artefak yang wajib disimpan

Simpan setiap run pada direktori unik, misalnya `results/<timestamp>_<run_id>/`, dengan sekurangnya:

```text
results/<run_id>/
  config.json                 # seluruh parameter, seed, versi paket, waktu, sumber data
  README.md                   # ringkasan run dan cara membaca artefak
  data_manifest.csv           # rekaman, pasangan/subjek, label, file, sampling rate
  fold_assignments.csv        # grup dan fold untuk tiap rekaman/sampel
  features.csv                # fitur, label, ID, indeks jendela, status QC
  predictions.csv             # y aktual/skor/prediksi, fold, ID rekaman/pasangan
  metrics_per_fold.csv
  metrics_summary.csv         # agregat mean dan standard deviation
  confusion_matrices.csv
  cluster_centers.csv
  membership_parameters.csv   # Gaussian sebelum/sesudah pelatihan
  consequent_parameters.csv
  training_history.csv        # loss/epoch dan informasi konvergensi
  inference_trace.csv
  model/                      # parameter/model terlatih yang dapat dimuat kembali
  figures/
    signal_raw_filtered.png
    feature_distributions.png
    fcm_cluster_projection.png
    fcm_cluster_validation.png
    membership_before_after.png
    training_loss.png
    confusion_matrix_per_fold.png
    confusion_matrix_aggregate.png
    roc_curve.png
    metric_comparison.png
    inference_trace.png
  report_summary.md           # ringkasan tabel dan angka untuk Bab Hasil
```

Semua gambar harus disimpan sebagai PNG dengan resolusi yang layak untuk laporan (minimal 150 dpi; gunakan 300 dpi untuk grafik final). Simpan grafik utama juga sebagai SVG bila backend mendukung. Gambar harus tetap tersimpan walau aplikasi ditutup. Nama file gambar dan judul/label sumbu harus informatif, memiliki satuan bila relevan, serta menyebut fold atau agregasi. Jika grafik tidak dapat dibuat karena data/metrik tidak cukup, simpan status dan alasannya di laporan run.

Simpan hasil numerik dalam CSV/JSON, bukan hanya di dalam grafik atau memori aplikasi. Jangan menimpa run sebelumnya. Catat versi Python dan dependensi, commit/hash kode bila tersedia, seed, konfigurasi penuh, waktu eksekusi, serta manifest input agar run dapat direproduksi.

## Struktur kode yang disarankan

Pisahkan logika agar GUI tidak memuat seluruh implementasi:

```text
app.py
src/
  data_loader.py
  signal_processing.py
  feature_extraction.py
  fcm.py
  anfis.py
  evaluation.py
  plotting.py
  persistence.py
```

Implementasikan antarmuka fungsi yang terpisah untuk memuat/validasi data, ekstraksi fitur, pelatihan, evaluasi, visualisasi, dan penyimpanan. Gunakan konfigurasi eksplisit dan hindari nilai tersembunyi. Tampilkan pesan kesalahan yang dapat ditindaklanjuti bila file tidak lengkap, pasangan rekaman tidak ditemukan, sinyal tidak valid, atau suatu fold tidak layak dievaluasi.

## Batasan ilmiah dan penanganan data

- Data uji afpdb (`t*`) tidak memiliki label dalam paket challenge; jangan menggunakannya untuk evaluasi terawasi.
- File continuation (`*c`) bukan sampel utama eksperimen ini.
- Split acak per jendela tidak diperbolehkan. Semua transformasi yang belajar parameter dari data (scaler, FCM, pelatihan ANFIS, pemilihan konfigurasi) hanya di-fit pada data latih fold.
- Nilai FCM bersifat unsupervised dan tidak menetapkan label atau makna klinis.
- Dataset kecil. Laporkan jumlah grup dan variasi antar-fold; hindari klaim generalisasi luas.
- Simpan konfigurasi preprocessing karena filter, deteksi R/P, DWT, dan definisi kurtosis memengaruhi fitur. Tampilkan kegagalan ekstraksi, jangan diam-diam mengisi dengan nol.
- Lindungi integritas hasil: setiap tabel dan gambar harus berasal dari objek hasil run yang sama dengan konfigurasi tersimpan.

## Kriteria selesai

1. Pengguna dapat memilih data afpdb lokal, memeriksa pasangan dan kualitas rekaman, lalu menjalankan satu eksperimen tanpa mengedit kode.
2. Aplikasi menghasilkan fitur yang dapat ditinjau, melakukan split berkelompok tanpa kebocoran pasangan/subjek, dan menjalankan FCM–ANFIS dengan parameter yang terlihat.
3. GUI menampilkan metrik, visualisasi, serta jejak inferensi satu sampel.
4. Satu run lengkap tersimpan dalam direktori unik dengan konfigurasi, manifest, fitur, fold, prediksi, metrik, parameter model, ringkasan, dan seluruh gambar/grafik yang dihasilkan.
5. Run tersimpan dapat dimuat kembali untuk melihat hasil dan membandingkan konfigurasi.
6. UI dan laporan menyatakan batas interpretasi dataset dan tidak mengklaim alat diagnosis klinis.

## Instruksi pelaksanaan untuk agen

Mulai dengan memeriksa struktur proyek dan memakai dependensi yang sudah ada. Implementasikan lingkup di atas secara bertahap tanpa mengganti definisi eksperimen. Jika asumsi teknis yang belum ditetapkan—misalnya orde filter, jenis wavelet/level DWT, posisi jendela P terhadap R, atau versi pustaka—harus dipilih agar aplikasi berjalan, jadikan pilihan itu dapat dikonfigurasi, beri nilai default yang jelas, catat di `config.json`, dan tampilkan di UI. Jangan mengarang hasil atau mengisi angka performa sebelum eksperimen benar-benar dijalankan.
