# P15 · Pemilihan Panjang Riwayat Adaptif pada TimesFM

Proyek Akhir Deep Learning S1 TIF-A, Universitas Brawijaya · Paket **P15 (TimesFM)** · Kelompok 5

**Tim:** Adidharma Dewabrata Kusumaputra, Fevoura Agnesia Tatontos, Auliya Rahman Ariyanto

> **Status:** Tahap 2 (Metode dan Hasil Awal), hanya data **validasi**. Data uji baru dipakai di Tahap 3.

## Repositori dan Versi Kode

**Repository:** https://github.com/Zeezoy/p15-timesfm-adaptive-context

**Branch:** `main`

**Commit acuan laporan Tahap 2:** `bad9b5d88d6422c887ee2442f6853eadd503db31`

**Tanggal commit:** 8 Desember 2026.

Repositori ini berisi notebook eksperimen, implementasi pemilihan panjang riwayat adaptif pada TimesFM, kode program, hasil validasi, log lingkungan, dan gambar pendukung yang digunakan dalam laporan Proyek Akhir Deep Learning Paket P15.

## Ringkasan

TimesFM v1 biasanya dijalankan dengan riwayat 512 titik. Repo ini menguji apakah **panjang riwayat (128/256/512) dapat dipilih per titik peramalan** dari galat ramalan masa lalu, tanpa mengubah bobot model, dan berapa biayanya.

**Aturan yang diuji.** Pada titik `t` dengan horizon `H = 96`, TimesFM dijalankan pada tiga titik probe `t−H`, `t−2H`, `t−3H` untuk tiap panjang. Panjang terpendek yang rata-rata MAE-nya ≤ 1,01 × MAE terbaik dipakai untuk meramal di `t`. Aturan ini hanya memakai data masa lalu (kausal).

## Temuan awal (30 titik validasi, ETTh1 kolom OT)

| Strategi | MAE | Total waktu (detik, 30 titik) |
|---|---:|---:|
| Tetap 512 (metode asli) | 2,763 | 124,5 |
| Tetap 128 (terbaik di validasi) | 2,507 | 33,5 |
| Acak (seed 0) | 2,856 | 66,4 |
| Adaptif, K = 1 | 2,7635 | 729,0 |
| Adaptif, K = 1 + simpan skor | 2,7635 | 301,0 |

1. **Padding terbukti.** Model 512 yang diberi masukan 128 titik tetap memproses tensor `(32, 512)` dan butuh waktu sama (≈3,97 vs 3,99 detik). Hanya model yang dimuat dengan konteks 128 yang lebih cepat (≈1,14 detik).
2. **Riwayat 512 bukan yang terbaik.** Pada validasi, 512 memberi MAE tertinggi dan waktu terlama; 128 terbaik.
3. **Aturan adaptif tidak menghemat.** Akurasinya setara 512, tetapi biaya ramalan probe membuat waktunya sekitar 5,9× lebih lama. Pilihan adaptif sama dengan panjang terbaik pada 36,7% titik (acak murni ≈ 33,3%).
4. **Hemat pada K = 15 dan 30 bukan hasil adaptasi.** MAE-nya identik dengan tetap 128.

Rincian dan keterbatasan ada di paper (`paper/`).

## Struktur Repositori

```text
├── README.md
├── notebooks/
│   └── P15_TimesFM_Tahap1_final.ipynb
├── src/
│   ├── sel_tahap2.py
│   └── sel_tahap2_lanjutan.py
├── results/
├── figures/
└── paper/
```

Keterangan:

- `notebooks/P15_TimesFM_Tahap1_final.ipynb`: notebook eksperimen lengkap dengan output tersimpan.
- `src/sel_tahap2.py`: sel Tahap 2, meliputi bentuk tensor, pemilih, dan tujuh strategi.
- `src/sel_tahap2_lanjutan.py`: statistik berpasangan, kontrol acak, dan pembuatan ZIP hasil.
- `results/`: keluaran CSV, JSON, dan teks.
- `figures/`: gambar yang digunakan dalam paper.
- `paper/`: PDF naskah Tahap 2.

### Isi `results/`

| Berkas | Isi |
|---|---|
| `hasil_validasi.csv` | Baseline: MAE, MASE, detik per (titik, panjang) |
| `bukti_padding.csv` | Waktu empat skenario padding |
| `bentuk_tensor.csv` | Bentuk tensor yang diproses model |
| `skor_validasi.csv` | Skor probe untuk pemilih |
| `hasil_tahap2_validasi.csv` | Ringkasan tujuh strategi |
| `pilihan_per_waktu.csv` | Panjang terpilih dan waktu per titik |
| `sensitivitas_validasi.csv` | MAE menurut toleransi dan jumlah probe |
| `titik_impas_K_validasi.csv` | Hasil pemakaian ulang pilihan untuk K titik |
| `perbandingan_berpasangan.csv` | Adaptif vs tetap 128 vs tetap 512 per titik |
| `statistik_t2_7.txt` | Bootstrap, kontrol acak 200 seed, akurasi pilihan |
| `env_log.json` | Versi pustaka, perangkat, hash data |

## Pengaturan Eksperimen

| Item | Nilai |
|---|---|
| Checkpoint | `google/timesfm-1.0-200m-pytorch` |
| Pustaka | `timesfm 1.3.0` (jalur PyTorch), backend CPU |
| Data | ETTh1 kolom `OT`, 17.420 baris per jam |
| Pembagian (indeks baris) | latih 0–8640, validasi 8640–11520, uji 11520–14400 |
| Horizon / frekuensi | H = 96, `freq = 0` |
| Titik peramalan | setiap 96 langkah, 30 titik validasi |
| Metrik | MAE, MASE (skala 2,5533: naif musiman m = 24 pada data latih) |
| Perangkat | Google Colab, Intel Xeon 2,20 GHz (2 vCPU), 1 thread torch |
| Lingkungan | Python 3.13.18, torch 2.14.1+cpu, `per_core_batch_size = 32`, seed 0 |

> `timesfm 1.3.0` resmi mendukung Python < 3.12. Di Colab (Python 3.13) paket dipasang dengan `--ignore-requires-python --no-deps`, cara yang **tidak didukung resmi** oleh pengembang. Detailnya ada di paper (Bagian 2.5).

## Cara Menjalankan Ulang

Semua dijalankan dalam **satu sesi Colab** (waktu antarsesi berbeda dan tidak boleh dicampur).

1. Buka `notebooks/P15_TimesFM_Tahap1_final.ipynb` di Google Colab, lalu pilih **Runtime → Change runtime type → CPU**.
2. Jalankan seluruh sel Tahap 1 dari atas ke bawah: pemasangan pustaka, contoh resmi, data ETTh1, fungsi inti, bukti padding, pembanding validasi, dan `env_log.json`.
3. Pada sesi yang sama, jalankan sel dari `src/sel_tahap2.py`, lalu `src/sel_tahap2_lanjutan.py`.
4. Unduh keluaran (sel terakhir membuat `hasil_tahap2.zip`).

### Pemasangan Pustaka

Jalankan perintah berikut pada sel instalasi notebook:

```bash
pip install "timesfm[torch]==1.3.0"

# Jika gagal (Python >= 3.12):
pip install --ignore-requires-python --no-deps timesfm==1.3.0

pip install einshape utilsforecast huggingface_hub safetensors \
            scikit-learn absl-py typer tqdm pandas matplotlib
```

Estimasi waktu di Colab CPU: ±10–15 menit untuk seluruh komputasi, ditambah unduhan bobot sekitar 800 MB saat model pertama dimuat.

## Rujukan Kode Sumber TimesFM

Klaim padding mengacu pada fungsi `_preprocess` di berkas `timesfm_base.py` pada repositori resmi Google Research TimesFM.

- **Berkas dan commit:** https://github.com/google-research/timesfm/blob/918df02c9d366b2145bc5876135fa2131d3ed2a6/v1/src/timesfm/timesfm_base.py#L257-L312
- **SHA-256 berkas:** `ac8b8ce3435b8e1a592cbc38a395b5a32787c8b75be3690eb76493d6674ebf64`

## Keterbatasan

- Satu variabel, satu horizon, 30 titik validasi: terlalu sedikit untuk menyusun peringkat strategi (tidak ada selisih yang signifikan menurut bootstrap).
- Setiap pasangan (titik, panjang) diukur sekali; simpangan baku waktu ≈ 0,5 detik pada ramalan ≈ 4 detik.
- Batch dipadding ke 32 baris, sehingga waktu absolut ikut menghitung baris isian. Pengaruh ukuran batch belum diukur.

## Rencana Tahap 3

Kunci τ, jumlah probe, dan K dari validasi lalu uji sekali pada 30 titik uji; perluas ke variabel dan horizon lain; kontrol acak multi-seed; periksa ukuran batch dan penggabungan probe dalam satu panggilan.

## Rujukan

- A. Das, W. Kong, R. Sen, Y. Zhou, "A decoder-only foundation model for time-series forecasting," ICML 2024.
- H. Zhou et al., "Informer: Beyond efficient transformer for long sequence time-series forecasting," AAAI 2021 (dataset ETT).
- R. J. Hyndman dan A. B. Koehler, "Another look at measures of forecast accuracy," IJF 22(4), 2006 (MASE).
- Google Research, TimesFM: https://github.com/google-research/timesfm
