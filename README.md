# Somatotype Multimodal Classification

Proyek riset klasifikasi tiga kelas somatotype (Endomorph, Mesomorph, dan
Ectomorph) dari data antropometri dan citra postur. Repositori ini mencakup
baseline multimodal **early fusion** dan eksperimen pembanding **late fusion**.

## Struktur

- `somatotype_multimodal.ipynb` — notebook eksplorasi awal.
- `colab_joint_fusion.ipynb` — notebook pelatihan dan evaluasi early fusion.
- `data_generator.py`, `model_fusion.py` — pemuatan data dan arsitektur model.
- `requirements.txt` — dependensi notebook utama.
- `Somatotype_Late_Fusion/` — notebook, kode, dan petunjuk eksperimen late fusion.

## Menjalankan di Google Colab

1. Buka notebook yang ingin dijalankan di Google Colab.
2. Simpan workbook dan subfolder citra `Endomorph`, `Mesomorph`, dan
   `Ectomorph` di Google Drive sesuai path yang dijelaskan di notebook.
3. Jalankan cell secara berurutan. Instalasi dependensi dilakukan dari file
   `requirements.txt`.
4. Untuk late fusion, siapkan checkpoint unimodal dan early-fusion yang
   dijelaskan di `Somatotype_Late_Fusion/README.md`.

Dataset, checkpoint model, hasil prediksi, dan dokumen penelitian tidak
disertakan dalam repositori ini. Jangan unggah data peserta atau bobot model
tanpa memastikan izin dan dasar pemrosesan yang sesuai.

## Batasan penelitian

Hasil model bersifat eksperimental, bukan diagnosis medis. Audit data
sebelumnya menemukan gambar duplikat lintas partisi dan nilai nama berulang
dengan label berbeda. Verifikasi identitas/label dan ulangi evaluasi pada split
berbasis participant ID yang bersih sebelum menarik kesimpulan generalisasi.
