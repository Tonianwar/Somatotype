# Somatotype Late Fusion

Folder eksperimen untuk membandingkan **late fusion** dengan model early-fusion
yang sudah dijalankan sebelumnya.

## Jawaban singkat

Implementasi `model_fusion.py` sebelumnya adalah **early fusion**. Cabang
MobileNetV2 menghasilkan fitur citra dan MLP menghasilkan fitur antropometri;
kedua representasi digabungkan dengan `Concatenate` sebelum classifier akhir.

Eksperimen ini memakai **late fusion tingkat probabilitas**: model tabular dan
model citra tetap terpisah, lalu probabilitas kelasnya dirata-ratakan dengan
bobot tetap 0,5 : 0,5. Bobot ditetapkan sebelum melihat hasil test; tidak ada
pelatihan meta-classifier atau penyetelan bobot menggunakan test set.

## Isi folder

- `colab_late_fusion.ipynb` — notebook Google Colab untuk merekonstruksi split,
  mengevaluasi model unimodal, membentuk ensemble late fusion, dan
  membandingkannya dengan model early-fusion.
- `model_late_fusion.py` — validasi probabilitas dan pembungkus model ensemble.
- `data_generator.py`, `requirements.txt` — salinan helper dan dependensi
  proyek asal agar notebook dapat dijalankan dari folder ini.
- `models/` — tempat menyalin model baseline, model early-fusion pembanding,
  dan menyimpan ensemble/hasil baru.

## Kondisi perbandingan

Notebook menetapkan seed 42, test fraction 0,20, validation fraction 0,08 dari
seluruh data (10% dari 80% training pool), batch size 16, ukuran citra
224 x 224, dan batas maksimum 20 epoch. Split dibuat dengan
`GroupShuffleSplit` berdasarkan `Nama`, memakai `split_by_group` yang sama.
Untuk data dan urutan baris yang sama, notebook memeriksa ukuran partisi
1.475/164/412 sebelum mengevaluasi model. Jika pemeriksaan gagal, hentikan
perbandingan dan periksa perubahan data atau split terlebih dahulu.

Model tabular dan citra yang sudah dilatih pada eksperimen pembanding diambil
dari `MyDrive/somatotype_model_output/`. Model early-fusion dibaca dari
`MyDrive/Colab Notebooks/model_joint_fusion.keras`. Notebook menyalin checkpoint
tersebut ke `models/` dan menyimpan ensemble `late_fusion_equal_weight_ensemble.keras`.

## Jalankan

1. Unggah file proyek ini ke `MyDrive/Colab Notebooks/Somatotype_Late_Fusion/`.
2. Pastikan workbook dan folder citra kelas tetap tersedia di
   `MyDrive/Colab Notebooks/`.
3. Pastikan model baseline ada di `MyDrive/somatotype_model_output/` dan model
   early-fusion ada di `MyDrive/Colab Notebooks/`.
4. Buka `colab_late_fusion.ipynb`, pilih runtime GPU bila tersedia, lalu jalankan
   cell dari atas ke bawah.

Notebook tidak melatih ulang baseline unimodal; ia menggunakan checkpoint
tabular/citra dari eksperimen sebelumnya untuk evaluasi pasangan probabilitas
yang sama. Jika checkpoint tidak ditemukan, notebook berhenti dengan pesan
yang menyebut lokasi file yang perlu diperiksa.

## Peringatan mutu data

Eksperimen harus menggunakan dataset dan partisi yang sama agar perbandingan
langsung dapat dilakukan, tetapi hasil tetap bersifat eksploratif. Audit
sebelumnya menemukan tujuh nilai `Nama` berulang dengan label yang berbeda
serta satu gambar identik pada train dan test. Temuan tersebut belum
diselesaikan. Jangan menafsirkan skor sebagai performa generalisasi final
sampai identitas/label diverifikasi, citra duplikat ditangani, dan eksperimen
diulang pada split berbasis participant ID yang bersih.
