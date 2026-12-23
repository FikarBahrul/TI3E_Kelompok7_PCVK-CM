# Deteksi Parasit Malaria pada Apusan Darah Tipis

Proyek akhir **PCVK** untuk mendeteksi parasit malaria pada citra mikroskopis
apusan darah tipis. Sistem mengklasifikasikan citra sel darah ke dalam dua kelas:

- `Parasitized`: sel yang terinfeksi parasit malaria.
- `Uninfected`: sel yang tidak terinfeksi.

Eksperimen dilakukan di Kaggle Notebook melalui beberapa tahap, yaitu inventaris
dataset, identifikasi pasien, sampling, pemisahan data, preprocessing,
segmentasi, ekstraksi fitur, pelatihan tiga model, dan evaluasi.

## Identitas Kelompok

| Nama |
|---|
| Ghazwan Ababil |
| Fikar Bahrul Santoso |
| Risky Adi Prasetya |

## Dataset

Dataset yang digunakan adalah **Cell Images for Detecting Malaria** dari NIH,
yang tersedia melalui Kaggle dengan identifier:

```text
iarunava/cell-images-for-detecting-malaria
```

Dataset memiliki struktur kelas berikut:

```text
Parasitized/
Uninfected/
```

Jumlah data yang ditemukan pada notebook:

| Kelas | Jumlah citra |
|---|---:|
| Parasitized | 13.779 |
| Uninfected | 13.779 |
| **Total** | **27.558** |

Citra pada dataset berupa sel darah yang sudah dipotong dari apusan darah tipis.
Nama file memuat informasi yang dapat digunakan untuk mengidentifikasi pasien.
Informasi ini dipakai untuk mencegah citra dari pasien yang sama masuk ke data
training dan testing secara bersamaan.

Notebook memilih 3.000 citra dari setiap kelas, sehingga data eksperimen
berjumlah 6.000 citra. Sampling menggunakan metode *water-filling* agar pasien
dengan jumlah citra sangat banyak tidak mendominasi data.

## Skenario Eksperimen

Notebook membandingkan tiga pipeline klasifikasi berikut:

| Skenario | Model | Fitur/Input | Referensi metode |
|---|---|---|---|
| S1 | SVM RBF | LBPH | A1 |
| S2 | SVM Polynomial | PEMA + GLCM | A2 |
| S3 | CNN | Citra RGB + bilateral filter | A3 |

Ketiga skenario menggunakan data test yang sama. S1 berfokus pada tekstur lokal,
S2 menggunakan fitur bentuk dan tekstur orde dua, sedangkan S3 mempelajari fitur
langsung dari citra menggunakan CNN.

## Pencegahan Data Leakage

Split dilakukan berdasarkan `patient_id`, bukan berdasarkan citra. Dataset
memiliki 200 pasien unik:

- 150 pasien menyumbang citra ke kelas `Parasitized` dan `Uninfected`.
- 50 pasien hanya menyumbang citra `Uninfected`.
- 160 pasien digunakan untuk training.
- 40 pasien digunakan untuk testing.
- Tidak ada pasien yang overlap antara training dan testing.

Validasi internal SVM menggunakan `StratifiedGroupKFold` dengan group pasien.
Validation split pada CNN juga dilakukan berdasarkan pasien. Pendekatan ini
mengurangi risiko model menghafal karakteristik pasien yang sama pada data
training dan testing.

## Alur Notebook Berdasarkan Cell

### Cell 1 — Config & Reproducibility

Cell pertama menyiapkan konfigurasi eksperimen dan reproducibility:

- Seed global dikunci pada `42`.
- Ukuran citra ditetapkan menjadi `140 × 140` piksel.
- Jumlah sampel ditetapkan sebanyak `3.000` citra per kelas.
- Versi library utama ditampilkan.
- Ketersediaan GPU diperiksa.
- Lokasi dataset Kaggle dan direktori kerja ditetapkan.

### Cell 2 — Guard & Inventaris Dataset

Cell ini mencari file `.png` secara rekursif dari folder dataset. File dibagi
berdasarkan folder `Parasitized` dan `Uninfected`. Nama file duplikat dihapus
dengan menyimpan satu path untuk setiap nama unik.

Notebook juga melakukan validasi jumlah citra. Jika dataset tidak ditemukan,
proses dihentikan dan notebook menampilkan isi `/kaggle/input` sebagai bantuan
diagnosis.

Hasil inventaris:

```text
Parasitized : 13779
Uninfected  : 13779
Total PNG   : 27558
```

### Cell 3 — DataFrame & Identitas Pasien

Cell ini membangun DataFrame dengan kolom:

- `filepath`
- `label`
- `filename`
- `patient_id`

Identitas pasien diambil dari nama file menggunakan regex `P<number>`. File yang
tidak memiliki pola tersebut menggunakan fallback `C<number>`.

Validasi identitas menghasilkan:

```text
Total pasien unik               : 200
Pasien dengan sel parasitized   : 150
Pasien dengan sel uninfected    : 200
Pasien HANYA uninfected         : 50
Pasien muncul di KEDUA kelas    : 150
```

### Cell 4 — Sampling Water-Filling & Split

Cell ini melakukan dua proses utama.

#### Sampling

Notebook memilih 3.000 citra per kelas menggunakan metode *water-filling*.
Kuota dibagi lebih merata antar pasien. Pasien dengan jumlah citra sedikit tetap
diserap sesuai ketersediaannya, sedangkan sisa kuota dialokasikan kepada pasien
lain yang masih memiliki citra.

#### Split berbasis pasien

Pasien dibagi menjadi data training dan testing berdasarkan profilnya:

- 120 dari 150 pasien terinfeksi masuk training dan 30 masuk testing.
- 40 dari 50 donor sehat masuk training dan 10 masuk testing.

Cell ini juga menghasilkan `manifest.csv` yang berisi nama file, label, ID
pasien, split, dan path sumber sebagai bukti audit.

Komposisi data terpilih:

```text
Parasitized : 3000
Uninfected  : 3000
Total       : 6000
```

### Cell 5 — Verifikasi Split

Cell ini menjadi *quality gate* untuk memastikan tidak ada data leakage.
Notebook memeriksa:

- Jumlah pasien pada training dan testing.
- Overlap `patient_id` antar split.
- Jumlah citra setiap kelas pada setiap split.
- Jumlah pasien berdasarkan kelas dan split.

Hasil validasi:

```text
Pasien train : 160
Pasien test  : 40
Overlap      : 0
```

Komposisi citra:

| Kelas | Train | Test |
|---|---:|---:|
| Parasitized | 2.409 | 591 |
| Uninfected | 2.400 | 600 |
| **Total** | **4.809** | **1.191** |

### Cell 6 — Preprocessing & Cache

Setiap citra diproses dengan langkah berikut:

1. Dibaca menggunakan OpenCV.
2. Dikonversi dari BGR ke RGB.
3. Diubah ukurannya menjadi `140 × 140` menggunakan `INTER_AREA`.
4. Disimpan dalam format `uint8` sebagai cache `.npy`.

Bilateral filter belum diterapkan pada cache utama. Filter tersebut hanya
digunakan pada jalur CNN. Hal ini dilakukan agar tekstur mikro yang dipakai oleh
LBPH tidak ikut terhaluskan.

### Cell 7 — Segmentasi PCVK

Segmentasi digunakan untuk memperoleh mask yang dipakai oleh fitur bentuk dan
luas area. Urutan prosesnya:

1. Citra RGB dikonversi ke HSV.
2. Kanal Hue diambil.
3. Threshold Otsu diterapkan pada kanal Hue.
4. Polaritas mask dibalik jika foreground lebih dominan daripada background.
5. Morphological closing diterapkan menggunakan kernel `3 × 3` sebanyak 2 iterasi.
6. Morphological opening diterapkan menggunakan kernel `3 × 3` sebanyak 1 iterasi.
7. Jika mask kosong, digunakan fallback berupa full-image mask.

Hasil segmentasi:

```text
Mask kosong/fallback : 53 citra atau 0,9%
Rata-rata mask area  : 0,276
```

### Cell 8 — Ekstraksi Fitur Handcrafted

Cell ini mengekstraksi 2.900 fitur dari setiap citra.

| Blok fitur | Dimensi | Keterangan |
|---|---:|---|
| LBPH | 2.891 | Tekstur lokal pada grid `7 × 7` dengan 59 bin per blok |
| PEMA | 4 | Perimeter, eccentricity, metric, dan area region terbesar |
| GLCM | 4 | Contrast, energy, homogeneity, dan entropy |
| Mask area ratio | 1 | Rasio luas mask terhadap luas citra |
| **Total** | **2.900** | |

LBPH menggunakan `P=8` dan `R=1`. GLCM dihitung pada empat sudut dengan jarak
tetangga satu piksel dan delapan level intensitas.

### Cell 9 — S1: SVM RBF + LBPH

Skenario pertama menggunakan 2.891 fitur LBPH. Fitur distandardisasi menggunakan
`StandardScaler`, lalu diklasifikasikan dengan SVM kernel RBF.

Hyperparameter dicari menggunakan `GridSearchCV` dengan:

- 16 kombinasi parameter.
- 5-fold `StratifiedGroupKFold`.
- Group berdasarkan pasien.
- Model terbaik dipilih berdasarkan recall.

Hasil pada test set:

```text
Accuracy : 0,6944
F1       : 0,7447
AUC      : 0,7780
```

### Cell 10 — S2: SVM Polynomial + PEMA & GLCM

Skenario kedua menggunakan 8 fitur, yaitu 4 fitur PEMA dan 4 fitur GLCM.
Fitur diproses dengan `StandardScaler`, kemudian diklasifikasikan menggunakan
SVM kernel polynomial.

Prosedur validasi sama dengan S1, yaitu menggunakan 5-fold
`StratifiedGroupKFold` berbasis pasien dan pemilihan model berdasarkan recall.

Hasil pada test set:

```text
Accuracy : 0,7741
F1       : 0,7910
AUC      : 0,8447
```

### Cell 11 — S3: CNN + Bilateral Filter

Pada skenario ketiga, citra diproses menggunakan bilateral filter dengan
parameter:

```text
d           = 9
sigmaColor  = 75
sigmaSpace  = 75
```

Nilai piksel kemudian dinormalisasi ke rentang `0–1`.

Arsitektur CNN terdiri dari:

- 4 blok `Conv2D` dengan jumlah filter `32 → 64 → 128 → 128`.
- `BatchNormalization` pada setiap blok.
- `MaxPooling2D` pada setiap blok.
- `GlobalAveragePooling2D`.
- Dense layer dengan 128 unit.
- Dropout `0,5`.
- Output sigmoid untuk klasifikasi biner.

Augmentasi training dilakukan menggunakan:

- Rotasi hingga 15 derajat.
- Flip horizontal dan vertikal.
- Zoom hingga 10%.
- Translation hingga 10%.

Training menggunakan Adam dengan learning rate awal `0,001`, binary
cross-entropy, early stopping berdasarkan validation recall, dan penurunan
learning rate saat validation loss stagnan. Split fit-validation tetap dilakukan
berdasarkan pasien.

Hasil pada test set:

```text
Accuracy : 0,9563
F1       : 0,9556
AUC      : 0,9874
```

### Cell 12 — Evaluasi Model

Ketiga model dievaluasi pada test set identik yang berisi 1.191 citra dari 40
pasien. Metrik yang dihitung:

- Sensitivity/recall.
- Specificity.
- Precision.
- F1-score.
- ROC-AUC.
- Bootstrap confidence interval 95%.
- Uji McNemar antar pasangan model.
- Sensitivity pada specificity minimal 0,95.
- Galeri false negative dan false positive CNN.

Hasil perbandingan:

| Model | Sensitivity | Specificity | F1 | AUC |
|---|---:|---:|---:|---:|
| S1 — SVM RBF + LBPH | 0,8985 | 0,4933 | 0,7447 | 0,7780 |
| S2 — SVM Poly + PEMA+GLCM | 0,8613 | 0,6883 | 0,7910 | 0,8447 |
| S3 — CNN + Bilateral | **0,9475** | **0,9650** | **0,9556** | **0,9874** |

Sensitivity pada specificity minimal 0,95:

| Model | Sensitivity |
|---|---:|
| S1 — SVM RBF + LBPH | 0,2250 |
| S2 — SVM Poly + PEMA+GLCM | 0,2657 |
| S3 — CNN + Bilateral | **0,9509** |

Uji McNemar menunjukkan perbedaan performa yang signifikan pada setiap pasangan
model dengan `p < 0,05`.

Selain itu, `mask_area_ratio` diuji sebagai classifier diagnostik sederhana.
Hasilnya hanya mencapai AUC `0,5150`, sehingga rasio luas mask saja tidak cukup
untuk membedakan kedua kelas.

### Cell 13 — Ringkasan & Export

Cell terakhir menyimpan hasil dan model utama ke direktori `/kaggle/working/`:

- `manifest.csv`: manifest data, label, pasien, dan split.
- `results.csv`: metrik evaluasi dan confidence interval.
- `cnn.keras`: model CNN final.

Cache intermediate dan model SVM dihapus pada akhir notebook untuk mengurangi
ukuran direktori kerja.

## Hasil dan Kesimpulan

Pipeline **CNN + bilateral filter** menghasilkan performa terbaik pada eksperimen
ini, dengan sensitivity `94,75%`, specificity `96,50%`, F1-score `95,56%`, dan
AUC `98,74%`.

SVM RBF dengan LBPH memiliki sensitivity cukup tinggi, tetapi specificity rendah.
SVM polynomial dengan PEMA dan GLCM lebih seimbang daripada S1, tetapi masih
berada di bawah CNN pada seluruh metrik utama.

Kesimpulan yang digunakan dalam proyek ini adalah:

> Pipeline CNN dengan bilateral filter memberikan performa terbaik pada dataset
> dan skema evaluasi berbasis pasien yang digunakan.

Kesimpulan tersebut tidak berarti CNN selalu lebih baik dari semua metode
handcrafted, karena setiap skenario juga memiliki perbedaan pada preprocessing,
representasi fitur, augmentasi, dan konfigurasi model.

## Keterbatasan

Beberapa keterbatasan eksperimen:

- Bootstrap confidence interval dan uji McNemar dilakukan pada level citra,
  sedangkan beberapa citra berasal dari pasien yang sama.
- Tiga skenario berbeda tidak hanya pada jenis model, tetapi juga pada fitur dan
  preprocessing, sehingga hasilnya bukan ablation study penuh.
- Segmentasi berbasis Hue belum dibandingkan dengan ground-truth mask.
- Dataset berasal dari satu sumber, sehingga performa pada data rumah sakit atau
  perangkat mikroskop lain belum dapat dipastikan.
- Proyek ini merupakan eksperimen akademik dan bukan alat diagnosis klinis.

## Struktur Repository

```text
.
├── infected-blood-detection.ipynb
└── README.md
```

## Cara Menjalankan

1. Buka `infected-blood-detection.ipynb` di Kaggle Notebook.
2. Tambahkan dataset berikut melalui menu **Add Input**:

   ```text
   iarunava/cell-images-for-detecting-malaria
   ```

3. Jalankan notebook dari Cell 1 sampai Cell 13.
4. Periksa artefak hasil pada `/kaggle/working/`.
5. Baca `results.csv` untuk melihat metrik evaluasi final.

## Teknologi yang Digunakan

- Python.
- TensorFlow/Keras.
- OpenCV.
- NumPy dan pandas.
- scikit-image.
- scikit-learn.
- Matplotlib.
- statsmodels.
- Kaggle Notebook.
