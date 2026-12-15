# Prediksi hotspot Maluku Utara

Kelompok 5 membandingkan Random Forest dan regresi binomial negatif untuk memperkirakan jumlah hotspot harian dan mingguan di Maluku Utara selama 2012–2025.

- [AKM Final](AKM_Final.ipynb) memuat analisis, tabel, dan grafik dari eksekusi terakhir.
- [AKM Final dengan penjelasan](AKM_Final_dengan_Penjelasan.ipynb) memuat penjelasan untuk 51 sel kode yang sama. Jalankan notebook ini untuk menampilkan kembali hasilnya.

## Menjalankan analisis

1. Buka folder ini di VS Code dengan ekstensi Jupyter atau gunakan Google Colab.
2. Untuk eksekusi lokal, jalankan `python -m pip install -r requirements.txt` di lingkungan Python yang dipakai kernel notebook.
3. Siapkan enam berkas berikut di folder `data/` di samping notebook. Data mentah tidak disertakan di repositori. Di Colab, sel pencarian data akan meminta unggahan jika berkas belum ditemukan.
4. Pilih salah satu notebook dan jalankan seluruh sel secara berurutan dengan **Run All**.

## Berkas masukan

- `data_hotspot_Maluku_Utara_rapi_awal.xlsx`
- `batas_provinsi_maluku_utara.geojson`
- `dataNino.csv`
- `dataIod.csv`
- `curah_hujan_harian_CMORPH_maluku_utara_2012_2025.xlsx`
- `sst_harian_OISST_maluku_utara_2012_2025.xlsx`

## Keluaran dan batasan

Kedua notebook menggunakan lokasi keluaran yang sama. Tabel dan grafik tersimpan di `hasil/final/` dan arsip di `hasil/hasil_AKM_Final.zip`. Eksekusi ulang dapat menimpa hasil sebelumnya.

Hotspot adalah deteksi panas satelit yang perlu verifikasi lapangan. Berkas FIRMS pada analisis ini berisi tepat 10.000 baris dan mungkin terpotong. Periksa kelengkapan arsip sebelum memakai hasil untuk analisis lanjutan.
