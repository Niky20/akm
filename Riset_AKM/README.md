# Prediksi hotspot Maluku Utara

Gunakan AKM_Riset.ipynb dari direktori ini. Pilih kernel Python 3.12 dan jalankan semua sel berurutan. Keluaran eksekusi sudah tersimpan. Skrip analisis.py memuat kode yang sama untuk terminal. Tidak perlu menjalankan keduanya.

## Menjalankan ulang pada macOS atau Linux

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
MPLBACKEND=Agg python analisis.py
```

Gunakan kernel dari .venv jika membuka notebook di editor Jupyter. data/arsip.zip dibaca langsung. Eksekusi menulis ulang berkas di hasil/. Simpan salinan hasil sebelum mencoba parameter berbeda. Parameter acak 42. Jangan menjalankan dengan opsi -O karena pemeriksaan data menggunakan assert.

## Masukan dan atribusi

- Dua XLSX disalin utuh dari Dataset. Lembar Keterangan menyimpan sumber dan rincian grid. Hujan menggunakan [CMORPH CDR](https://www.ncei.noaa.gov/data/cmorph-high-resolution-global-precipitation-estimates/access/daily/0.25deg/). SST menggunakan [NOAA OISST v2.1](https://doi.org/10.25921/RE9P-PT57). Empat belas berkas NetCDF NOAA tanggal 15 Oktober, satu per tahun, menjadi sampel pemeriksaan.
- [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/download/) menyediakan arsip tahunan MODIS Indonesia. Data berasal dari sistem FIRMS NASA EOSDIS. Gunakan untuk penelitian retrospektif. Deteksi tidak membuktikan kebakaran.
- [geoBoundaries gbOpen](https://www.geoboundaries.org/api/current/gbOpen/IDN/ADM1/) menyediakan IDN-ADM1-65028918, batas 2017, © kontributor OpenStreetMap, Wambacher, [ODbL 1.0](https://www.openstreetmap.org/copyright). Metadata lengkap dan alamat versi tercantum dalam raw/metadata.json. Gunakan kode ID-MU.
- Indeks standar memakai [ONI CPC](https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt) dan [DMI HadISST PSL](https://psl.noaa.gov/data/timeseries/month/DMI/). Tidak diperlukan dataNino.csv dan dataIod.csv buatan lokal.
- Proksi lokasi dan awal operasi pembangkit kompleks nikel mengacu pada Global Energy Monitor untuk [Weda](https://www.gem.wiki/Weda_Bay_power_station) dan [Obi](https://www.gem.wiki/PT_Halmahera_Persada_Lygend_Nickel_Smelter_power_station). Penapisan menggunakan pusat proyek dan tahun kalender pertama, tanpa klaim mengenai sumber panas tiap titik.
- Sumber publik diakses pada 26 Desember 2026. Jalankan python unduh.py hanya untuk memperbarui arsip publik. Ubah ARSIP di analisis.py atau notebook menjadi DATA / "unduhan_baru.zip". Dua XLSX tetap diperlukan. Sumber dapat direvisi. Bandingkan sidik_input.csv dan metadata sebelum membandingkan model.

## Urutan analisis

Bagian 2–3 mencakup penyaringan dan verifikasi, bagian 6–8 memuat fitur, XGBoost serta validasi, dan bagian 11 membedakan waktu penerbitan prakiraan mingguan. Pada macOS, jika XGBoost melaporkan libomp.dylib tidak ditemukan, pasang pustaka OpenMP melalui Homebrew dengan `brew install libomp`.

## Menelusuri hasil

Semua berkas berikut berada di folder hasil/.

- audit_tahunan.csv dan titik_dan_jarak.csv memuat jumlah serta jarak deteksi ke proksi kawasan industri. Kolom r0, r1, r3 dan r5 memakai radius 0, 1, 3 dan 5 km. Hanya r3 digunakan untuk pelatihan.
- harian.csv memuat y (deteksi per tanggal UTC), hujan (mm/hari), SST, ONI dan DMI (°C). Kedua indeks sudah diberi jeda. cek_sst.csv membandingkan 14 tanggal sampel dengan NOAA.
- validasi_harian.csv dan validasi_mingguan.csv berisi masing-masing 75 evaluasi untuk 15 konfigurasi pada lima tahun validasi. Kombinasi dengan rerata RMSE terendah dipilih per keluarga model dan resolusi. RF adalah random forest, NB2 adalah regresi binomial negatif. XGBoost satu tahap memakai satu regresi Poisson untuk setiap target dengan seluruh observasi, termasuk nol.
- awal_harian.csv dan awal_mingguan.csv merekam konfigurasi awal. skor_harian.csv, skor_mingguan.csv dan skor_per_tahun.csv merangkum galat uji. MAE_puncak hanya mencakup enam hari dengan sedikitnya tiga deteksi. irr.csv dan penting.csv mendukung interpretasi model.
- prediksi_harian.csv memuat jumlah aktual dan prediksi harian ketiga model beserta pembanding. Pada prediksi_mingguan.csv, tanggal adalah Senin pertama tiap pekan. Nama model tanpa awalan menunjuk prakiraan langsung. Awalan H7 menandai jumlah tujuh prediksi yang diterbitkan sebelum Senin. Rinciannya terdapat di horizon_*.csv, dengan H7 di dalam berkas tersebut khusus untuk hari ketujuh. Awalan Update menandai jumlah yang memakai data baru setiap hari. bootstrap.csv memuat persentil selisih RMSE tujuh horizon dikurangi RMSE langsung.
- Pada uji 2023–2025, RMSE harian NB2 sebesar 0,425 dan XGBoost Poisson 0,452. Pada 156 pekan yang sama, RMSE mingguan XGBoost Poisson sebesar 1,537 untuk tujuh horizon dan 1,659 untuk prediksi langsung. Rentang bootstrap selisih mencakup nol. Lihat Tabel 14 untuk seluruh model dan bagian 4.11 untuk batasan penggunaan hasil.
