# Ringkasan Revisi V2 — Prediksi Harga Rumah Yogyakarta

Revisi ini memfokuskan prediksi pada rumah dengan harga penawaran **maksimal Rp4 miliar**. Kandidat terbaik pada cakupan ini mencapai **MAPE validasi silang 19,98%** dan **MAPE uji 19,25%**. Kandidat tersebut tersedia di skrip eksperimen. Kalkulator Streamlit memakai Random Forest.

## 1. Cakupan data dan model aktif

- Filter harga diterapkan sebelum pembagian data. Dari **1.384 listing bersih**, **97 listing** di atas Rp4 miliar dikecualikan dari pemodelan. **1.287 listing** masuk pemodelan, dengan **1.030 latih** dan **257 uji**. Dataset lengkap tetap tersedia untuk EDA.
- Data dibagi dengan `StratifiedGroupKFold`, berdasarkan wilayah dan grup judul iklan. Judul yang sama setelah hurufnya dinormalkan ke huruf kecil masuk ke bagian yang sama.
- Random Forest dilatih ulang pada cakupan baru. Konfigurasinya memakai 200 pohon, `max_features=0.5`, `max_depth=None`, `min_samples_leaf=2`, dan `min_samples_split=5`. MAPE ujinya **21,82%**, dengan **R² 82,77% pada skala log10**.
- MAPE historis **21,56%** pada [ringkasan revisi sebelumnya](RINGKASAN_REVISI_TIM.md) memakai **277 listing uji** dan cakupan harga berbeda. Dampak kandidat baru dibandingkan pada **257 listing uji yang sama**.

## 2. Eksperimen penurunan MAPE

1. **Fitur rumah dan lokasi.** Kandidat Extra Trees memakai jumlah kamar, carport, rasio luas bangunan terhadap luas tanah, dan estimasi pengaruh `area` pada log harga setelah memperhitungkan luas. Estimasi dari area dengan sedikit listing ditarik mendekati nol.
2. **Pembobotan saat melatih model.** Listing berharga lebih rendah menerima bobot lebih besar karena selisih Rupiah yang sama menghasilkan galat persentase lebih besar pada rumah murah. Extra Trees pada gabungan akhir memakai kriteria `absolute_error`.
3. **Gabungan prediksi.** Harga akhir menggabungkan **55% Extra Trees**, **25% HistGradientBoosting**, dan **20% estimasi dari delapan listing pembanding** yang paling serupa berdasarkan spesifikasi dan lokasi.
4. **Validasi.** Kandidat dibandingkan dengan MAPE harga Rupiah pada `GroupKFold(5)` berdasarkan grup judul iklan. Imputasi dan estimasi lokasi dipelajari dari bagian latih setiap fold. Listing pembanding juga diambil dari bagian latih fold tersebut.

## 3. Hasil evaluasi

| Model | MAPE validasi silang | MAPE uji | MdAPE uji | R² uji (log10) |
|---|---:|---:|---:|---:|
| Random Forest aktif | 22,62% | 21,82% | 14,17% | 0,8277 |
| Extra Trees dengan rasio dan efek area | 20,81% | 19,46% | 13,80% | **0,8476** |
| Extra Trees, HistGradientBoosting, dan listing pembanding | **19,98%** | **19,25%** | **13,65%** | 0,8383 |

MAPE validasi silang gabungan model adalah **19,9752%**, sekitar 0,025 poin persentase di bawah target. Fold yang sama dipakai untuk memilih kandidat. Data uji juga sudah dipakai pada evaluasi sebelumnya. **Bantul** masih mencatat MAPE uji **23,40%** dari **43 listing**.

## 4. Alur presentasi

| Slide | Tampilkan | Narasi singkat |
|---|---|---|
| 1. Target dan cakupan | MAPE ≤20% · batas Rp4 miliar · 257 listing uji | “Kami mengukur rata-rata persentase selisih absolut terhadap harga penawaran. Semua angka sebelum dan sesudah di slide ini memakai listing uji yang sama.” |
| 2. Sebelum target tercapai | Random Forest · CV 22,62% · uji 21,82% | “Random Forest dipilih dari lima model awal karena CV RMSE log10 terendah. Saat kami menilai persentase galat dalam Rupiah, skornya masih 1,82 poin persentase di atas target.” |
| 3. Apa yang kami ubah | Lokasi yang lebih rinci, spesifikasi dan rasio luas, bobot harga, lalu gabungan tiga prediksi | “Kami menambah informasi tentang lingkungan dan bentuk rumah. Selisih Rp100 juta setara 20% untuk rumah Rp500 juta dan 5% untuk rumah Rp2 miliar. Karena itu, kami menguji bobot yang memberi perhatian lebih pada rumah murah.” |
| 4. Sesudah dan alasan memilih | CV 19,98% · uji 19,25% · turun 2,57 poin persentase | “Extra Trees tunggal mencapai 19,46% pada data uji, tetapi CV-nya masih 20,81%. Ensemble kami pilih sebagai kandidat riset karena MAPE CV terendah dan hasilnya di bawah 20% pada kedua evaluasi. Kalkulator tetap memakai Random Forest dengan empat input aktif. Kandidat riset memakai data area dan listing pembanding.” |
| 5. Batas kesimpulan | Margin CV 0,025 poin persentase · Bantul 23,40% (43 listing) | “Target tercapai pada eksperimen ini. Fold dipakai juga untuk memilih kandidat, split uji pernah diperiksa, dan hasil per wilayah masih berbeda. Untuk menguji apakah hasil bertahan, kami memerlukan data baru.” |

**Apa buktinya lokasi membantu?** Pada Random Forest, penambahan indikator area dengan konfigurasi model yang sama menurunkan MAPE CV dari **22,6204% ke 22,1399%**. Ini mendukung penggunaan lokasi yang lebih rinci pada eksperimen ini. Varian Extra Trees dan ensemble mengubah beberapa hal sekaligus. Selisih skornya menunjukkan manfaat konfigurasi gabungan, sedangkan kontribusi individual rasio luas, bobot harga, dan listing pembanding belum diukur dengan mematikan tiap komponen satu per satu.

**Mengapa ensemble dipilih walau R² Extra Trees lebih tinggi?** MAPE adalah metrik utama eksperimen. Ensemble memenuhi ambang R² ≥0,75 dan memiliki MAPE CV paling rendah. Extra Trees dan HistGradientBoosting mempelajari hubungan spesifikasi dan harga dengan cara berbeda. Estimasi pembanding memakai harga delapan listing latih yang mirip. Konfigurasi terpilih menggabungkan ketiganya dengan bobot 55% / 25% / 20%.

**Apakah batas Rp4 miliar membuat target tercapai?** Batas tersebut mendefinisikan segmen yang dimodelkan. Random Forest pada cakupan itu masih mencatat MAPE uji 21,82%. Skor historis 21,56% memakai split dan cakupan lain sehingga perbandingannya hanya memberi konteks.

## 5. Berkas yang diubah atau ditambahkan

| Berkas | Perubahan |
|---|---|
| `src/house_price/config.py`, `src/house_price/features/preprocessing.py` | Menetapkan batas Rp4 miliar, memfilter sebelum split, dan mencatat jumlah listing yang dikecualikan. |
| `src/house_price/models/train.py`, `model_artifacts/model_prediksi_rumah_jogja.joblib` | Menyesuaikan parameter model, memperbarui artefak Random Forest, serta menyimpan dan memvalidasi metadata cakupan harga. |
| `main.py`, `app.py`, `app_pages/03_metodologi.py`, `src/house_price/web/loaders.py` | Menampilkan atau memasok cakupan harga, ukuran split, dan hasil evaluasi Random Forest terbaru di CLI dan Streamlit. |
| `prediksi.ipynb`, `notebooks/03_preprocessing_feature_selection.ipynb`, `notebooks/04_modeling_evaluation.ipynb` | Menyelaraskan alur preprocessing, ukuran split, konfigurasi model, dan hasil evaluasi dengan cakupan baru. |
| `tests/test_preprocessing_and_leakage.py`, `tests/test_modeling_and_predict.py` | Memperbarui pemeriksaan ukuran split, jumlah listing yang dikecualikan, metrik, dan informasi model aktif. |
| [`scripts/experiment_mape.py`](scripts/experiment_mape.py) | Menambahkan eksperimen yang dapat diulang untuk membandingkan kandidat pada split yang sama. |
| [`README.md`](README.md) | Memperbarui cakupan proyek, hasil model aktif, hasil eksperimen, dan cara menjalankannya. |

## 6. Cara menjalankan ulang

Jalankan dari folder proyek di PowerShell. Virtual environment `.dsvenv` berada di folder induk.

```powershell
$env:PYTHONPATH = 'src'
..\.dsvenv\Scripts\python.exe scripts\experiment_mape.py
```

Skrip membaca CSV mentah dan menampilkan skor CV setiap kandidat, hasil uji untuk Random Forest, Extra Trees tunggal, dan kandidat terpilih, serta MAPE per wilayah untuk kandidat terpilih. Skor CV dihitung dengan menggabungkan prediksi validasi dari kelima fold berdasarkan judul iklan. Untuk pemeriksaan proyek, jalankan `..\.dsvenv\Scripts\python.exe -m unittest discover -s tests`.
