# What Does Shorter Context Actually Save?
### Pemilihan Panjang Konteks pada TimesFM — Proyek Akhir Deep Learning, Paket P15

Deep Learning S1 TIF-A · Fakultas Ilmu Komputer, Universitas Brawijaya · **Kelompok 5**

| Anggota | Tahap |
|---|---|
| Adidharma Dewabrata Kusumaputra | Tahap 1: pendahuluan, hipotesis, aturan pemilihan, notebook awal |
| Fevoura Agnesia Tatontos | Tahap 2: metode, bukti padding, prototipe pemilih, percobaan lanjutan pada validasi |
| Auliya Rahman Ariyanto | Tahap 3: router tanpa probe, uji, biaya layanan, pembahasan, penggabungan laporan |

**Laporan akhir:** `paper/` · **Repositori:** https://github.com/Zeezoy/p15-timesfm-adaptive-context
**Commit hasil dan paper:** `247892f49e894de2ef0aed91bea936dff37fe250` · **Rilis:** tag `laporan-akhir` (versi README final) · **Commit acuan Tahap 2:** `bad9b5d88d6422c887ee2442f6853eadd503db31`

---

## Daftar Isi

1. [Ringkasan](#1-ringkasan)
2. [Pertanyaan penelitian dan hipotesis](#2-pertanyaan-penelitian-dan-hipotesis)
3. [Metode singkat](#3-metode-singkat)
4. [Hasil](#4-hasil)
5. [Peta penilaian: persyaratan → bukti](#5-peta-penilaian-persyaratan--bukti)
6. [Cara memeriksa cepat](#6-cara-memeriksa-cepat)
7. [Struktur repositori](#7-struktur-repositori)
8. [Reproduksi](#8-reproduksi)
9. [Lingkungan dan pengaturan](#9-lingkungan-dan-pengaturan)
10. [Keterbatasan](#10-keterbatasan)
11. [Rujukan](#11-rujukan)

---

## 1. Ringkasan

TimesFM v1 biasanya dijalankan dengan riwayat **512 titik**. Kami menguji apakah panjang riwayat (128/256/512) bisa dipilih per titik peramalan tanpa mengubah bobot model, dan berapa **biaya sebenarnya** pemilihan itu.

**Temuan utama (30 titik uji, ETTh1 kolom OT, horizon 96):**

- **Padding.** Model berkonteks 512 yang diberi 128 titik tetap memproses tensor `(32, 512)` dan **tidak lebih cepat** (3,97 s vs 3,99 s). Hanya model yang *dimuat* dengan konteks 128 yang cepat (1,14 s).
- **Konteks pendek menang.** Tetap **128** memberi MAE terendah: **1,627**, dibanding 256 (1,756) dan 512 (1,958). Selisih 512 terhadap 128 nyata secara statistik (+0,331; selang 95% 0,159 sampai 0,520).
- **Probe terlalu mahal.** Aturan adaptif 3 probe memberi MAE 1,641 (mengalahkan 512, tidak mengalahkan 128) dengan waktu total **489,7 s, sekitar 20,2× tetap 128**.
- **Router murah belum informatif.** Dua fitur tanpa probe (0,06 ms) tidak lolos validasi, jadi keputusan akhir tetap 128.
- **Penghematan bergantung pada batch.** Rasio latency 512 terhadap 128: **1,5×** pada batch 1 dan **3,2×** pada batch 32.
- **Rekomendasi untuk data dan pengaturan ini:** pakai konteks tetap **128**.

> Pembanding utama adalah tetap 128. Penghematan terhadap tetap 512 saja tidak menjawab pertanyaan penelitian.

---

## 2. Pertanyaan penelitian dan hipotesis

**Pertanyaan.** Kapan riwayat pendek cukup untuk peramalan, dan apakah panjang riwayat dapat dipilih dari informasi yang tersedia dengan biaya yang sepadan?

| # | Pertanyaan turunan |
|---|---|
| RQ1 | Apakah panjang riwayat dapat dipilih dari kinerja ramalan masa lalu (aturan probe)? |
| RQ2 | Apakah pemilih murah tanpa ramalan tambahan (router) dapat menggantikannya? |
| RQ3 | Berapa biaya nyata (waktu, latency per ukuran batch, waktu muat, memori)? |

| Hipotesis | Status | Bukti |
|---|---|---|
| **H1.** Pada sebagian titik, riwayat 256 berada dalam 1% dari galat terbaik. | ✅ Terdukung | 33,3% titik validasi, 40,0% titik uji |
| **H2.** Aturan lebih sering memilih riwayat < 512 tanpa menurunkan akurasi berarti. | ⚠️ Terdukung terbatas | Memilih < 512 pada 76,7% titik validasi dan 100% titik uji; MAE uji lebih baik dari 512 (1,641 vs 1,958) tetapi **tidak** lebih baik dari tetap 128 |
| **H3.** Penghematan bersih baru muncul jika pilihan dipakai ulang beberapa titik. | ✅ Terdukung untuk K = 1 | Total uji 489,7 s vs 85,9 s (tetap 512). Pada validasi, hemat pada K = 15 dan 30 hanya karena semua pilihan kembali ke 128 |

---

## 3. Metode singkat

```
Metode asli : TimesFM v1 (200M, PyTorch, CPU)  ── riwayat tetap 512
                                   │
        ┌──────────────────────────┴───────────────────────────┐
  Perbaikan 1: aturan probe                         Perbaikan 2: router tanpa probe
  probe di t−H, t−2H, t−3H                          mulai dari 128; 2 fitur murah dari riwayat:
  untuk L ∈ {128, 256, 512}                         autokorelasi lag-24 dan perubahan variasi
  pilih L terpendek dengan                          dicari di 84 titik latih, diperiksa di validasi,
  MAE ≤ 1,01 × MAE terbaik (kausal)                 DIKUNCI sebelum data uji dijalankan
        └──────────────────────────┬───────────────────────────┘
                                   │
   Pembanding: tetap 128 (utama) · tetap 256 · tetap 512 (asli) · acak · oracle (diagnostik)
   Biaya: t_skor + t_pilih + t_ramal · latency batch 1/32 · waktu muat · memori
```

- **Data:** ETTh1 kolom `OT`, 17.420 baris per jam; pembagian temporal 12/4/4 bulan (latih 0–8640, validasi 8640–11520, uji 11520–14400).
- **Titik peramalan:** setiap 96 langkah (target tidak tumpang tindih): **84 latih, 30 validasi, 30 uji**.
- **Metrik:** MAE, MASE (skala 2,5533 = naif musiman m = 24 pada data latih), gap terhadap oracle, selisih berpasangan dengan bootstrap 95%.
- **Aturan emas:** validasi untuk menetapkan pengaturan, uji dijalankan **sekali** setelah router dikunci (`results/router_terkunci.json` berstempel 15 Des 2026 11:20:42; router dikunci pada sel T3-3 sebelum data uji dijalankan pada sel T3-4).

---

## 4. Hasil

### 4.1 Bukti perilaku metode asli (padding)

Waktu per ramalan (10 ulangan, rata-rata ± simpangan baku) — `results/bukti_padding.csv`:

| Skenario | Detik |
|---|---:|
| Model 512, masukan 512 | 3,994 ± 0,545 |
| Model 512, masukan 128 (dipadding) | 3,968 ± 0,598 |
| Model 512, `forecast_context_len` = 128 | 4,272 ± 1,110 |
| **Model 128, masukan 128** | **1,135 ± 0,216** |

Bentuk tensor yang benar-benar diproses — `results/bentuk_tensor.csv`:

| Model | Masukan | Bentuk ts | Bentuk padding | Nol di depan | Potongan (32 titik) |
|---|---:|---|---|---:|---:|
| 512 | 128 | (32, 512) | (32, 608) | 384 | 16 |
| 512 | 256 | (32, 512) | (32, 608) | 256 | 16 |
| 512 | 512 | (32, 512) | (32, 608) | 0 | 16 |
| 256 | 256 | (32, 256) | (32, 352) | 0 | 8 |
| 128 | 128 | (32, 128) | (32, 224) | 0 | 4 |

Rujukan kode sumber (commit terkunci): [`timesfm_base.py#L257-L312`](https://github.com/google-research/timesfm/blob/918df02c9d366b2145bc5876135fa2131d3ed2a6/v1/src/timesfm/timesfm_base.py#L257-L312), SHA-256 berkas `ac8b8ce3…674ebf64`.

### 4.2 Hasil akhir pada data uji (30 titik)

`results/t3_hasil_uji.csv` · `results/t3_uji_per_titik.csv`

| Strategi | MAE | MASE | Gap oracle | Total (detik) | Pilihan 128/256/512 (%) |
|---|---:|---:|---:|---:|---|
| **Tetap 128** | **1,627** | 0,637 | 0,160 | **24,2** | 100/0/0 |
| Tetap 256 | 1,756 | 0,688 | 0,289 | 44,2 | 0/100/0 |
| Tetap 512 (asli) | 1,958 | 0,767 | 0,491 | 85,9 | 0/0/100 |
| Adaptif 3 probe | 1,641 | 0,643 | 0,174 | 489,7 | 63,3/36,7/0 |
| Router utama | 1,627 | 0,637 | 0,160 | 24,2 | 100/0/0 |
| Router kandidat | 1,657 | 0,649 | 0,190 | 26,6 | 86,7/13,3/0 |
| Oracle (diagnostik) | 1,467 | 0,575 | 0 | n/a | 50/36,7/13,3 |

Waktu total memakai `per_core_batch_size = 32` (satu deret dipadding menjadi 32 baris): hanya untuk membandingkan strategi satu sama lain, bukan waktu layanan.

Selisih berpasangan terhadap tetap 128 (bootstrap 95%; positif = lebih buruk) — `results/t3_selisih_berpasangan.csv`:

| Strategi | Selisih MAE | Selang 95% | Lebih baik / sama / lebih buruk |
|---|---:|---|---|
| Tetap 256 | +0,130 | −0,061 sampai 0,327 | 12 / 0 / 18 |
| **Tetap 512** | **+0,331** | **0,159 sampai 0,520** | 10 / 0 / 20 |
| Adaptif 3 probe | +0,014 | −0,114 sampai 0,137 | 5 / 19 / 6 |
| Router kandidat | +0,031 | −0,034 sampai 0,114 | 1 / 26 / 3 |

Seberapa sering konteks panjang berguna (menurunkan MAE ≥ 5% dibanding 128) — `results/t3_konteks_panjang_berguna.csv`:

| Data | 256 | 512 |
|---|---:|---:|
| Latih (84 titik) | 41,7% | 45,2% |
| Validasi (30 titik) | 46,7% | 40,0% |
| Uji (30 titik, diagnostik) | 36,7% | 23,3% |

**Router.** Kandidat terbaik memilih 256 jika fitur variasi > 0,180 (fitur siklus tidak terpilih). Syarat lolos: MAE validasi < tetap 128. Hasilnya 2,683 vs 2,507, sehingga **tidak lolos** dan router utama ditetapkan selalu 128. Kandidat tetap dilaporkan di uji sebagai diagnostik. Detail: `results/router_terkunci.json`.

**Contoh pada data uji** (`figures/t3_contoh_berhasil.png`, `figures/t3_contoh_gagal.png`):

- Berhasil — titik 12480 (3 Des 2017): router kandidat memilih 256, MAE 1,232 → 0,727.
- Gagal — titik 12384 (29 Nov 2017): pilihan 256 menaikkan MAE 2,606 → 3,611.

### 4.3 Latency, waktu muat, dan memori

`results/t3_latency.csv` · `results/t3_muat_memori.csv` · `results/t3_waktu_router.json` (30 ulangan, satu thread, tanpa baris isian)

| Konteks | Batch 1 p50 / p95 (s) | Batch 32 p50 / p95 (s) | Batch 32, ms per deret |
|---|---|---|---:|
| 128 | 0,154 / 0,184 | 0,834 / 1,007 | 26,1 |
| 256 | 0,178 / 0,206 | 1,413 / 1,770 | 44,2 |
| 512 | 0,238 / 0,300 | 2,645 / 3,046 | 82,7 |

| Besaran | Nilai |
|---|---|
| Rasio latency 512 : 128 | **1,5×** (batch 1), **3,2×** (batch 32) |
| Hemat jika 512 → 128 | ≈ 35% (batch 1), ≈ 68% (batch 32) |
| Satu instance | ≈ 840 MB tambahan, dimuat 1,6–3,8 s |
| Tiga instance sekaligus | ≈ 2.478 MB tambahan, dimuat 4,5–4,9 s |
| Waktu router | 0,06 ms (p50), 0,13 ms (p95) |
| Perkiraan biaya aturan probe per titik | ≈ 1,87 s vs 0,15 s (tetap 128), ≈ 12× (dihitung dari latency, bukan diukur langsung) |

### 4.4 Hasil pada data validasi (Tahap 2)

**Baseline per panjang tetap** — `results/hasil_validasi.csv`

| Panjang | Potongan | MAE | MASE | Detik/ramalan |
|---|---:|---:|---:|---:|
| **128** | 4 | **2,5069** | 0,9818 | 1,118 |
| 256 | 8 | 2,5481 | 0,9979 | 2,130 |
| 512 | 16 | 2,7630 | 1,0821 | 4,149 |

Tiap panjang berada dalam 1% dari galat terbaik pada 36,7% (128), 33,3% (256), dan 30,0% (512) titik; oracle MAE 1,98.

**Perbandingan strategi** — `results/hasil_tahap2_validasi.csv`, `results/pilihan_per_waktu.csv`

| Strategi | MAE | MASE | t_skor | t_ramal | Total (s) | Pilihan 128/256/512 (%) |
|---|---:|---:|---:|---:|---:|---|
| Tetap 512 | 2,7630 | 1,0821 | 0 | 124,5 | 124,5 | 0/0/100 |
| Tetap 128 (terbaik di validasi) | 2,5069 | 0,9818 | 0 | 33,5 | 33,5 | 100/0/0 |
| Acak, K = 1 (seed 0) | 2,8563 | 1,1187 | 0 | 66,4 | 66,4 | 40,0/36,7/23,3 |
| Adaptif, K = 1 | 2,7635 | 1,0823 | 666,3 | 62,8 | 729,0 | 43,3/33,3/23,3 |
| Adaptif, K = 1, simpan skor | 2,7635 | 1,0823 | 238,2 | 62,8 | 301,0 | 43,3/33,3/23,3 |
| Adaptif, K = 4 | 2,8149 | 1,1024 | 179,7 | 74,5 | 254,2 | 40,0/20,0/40,0 |
| Adaptif, K = 12 | 2,7662 | 1,0834 | 69,2 | 89,3 | 158,5 | 40,0/0/60,0 |

t_pilih < 0,01 s pada semua strategi adaptif. Waktu dihitung dari waktu ramalan yang benar-benar diukur untuk setiap pasangan (titik, panjang).

**Pemeriksaan statistik** — `results/perbandingan_berpasangan.csv`, `results/statistik_t2_7.txt`

- Selisih adaptif − tetap 512: +0,0005 (selang 95% −0,517 sampai 0,680); adaptif − tetap 128: +0,257 (−0,097 sampai 0,725). Tidak ada yang berbeda nyata pada 30 titik.
- Kontrol acak 200 seed: MAE 2,623 ± 0,176; **77% seed acak mengungguli aturan adaptif** (2,7635). Hasil acak satu seed (2,856) tidak representatif.
- Pilihan adaptif sama dengan panjang terbaik di titik itu pada **36,7%** titik (acak murni ≈ 33,3%).

<details>
<summary><b>Sensitivitas toleransi τ dan jumlah probe (MAE adaptif, K = 1)</b> — <code>results/sensitivitas_validasi.csv</code></summary>

| τ | 1 probe | 2 probe | 3 probe |
|---|---:|---:|---:|
| 0 | 2,8911 | 2,9080 | 2,7635 |
| 0,01 | 2,8911 | 2,9286 | 2,7635 |
| 0,02 | 2,6780 | 2,9148 | 2,8103 |
| 0,05 | 2,6410 | 2,9015 | 2,8212 |
| 0,10 | 2,6643 | 2,9066 | 2,7403 |

Tidak ada kombinasi yang mendekati tetap 128 (2,507); menambah probe tidak memperbaiki hasil.
</details>

<details>
<summary><b>Pemakaian ulang pilihan untuk K titik berturut-turut</b> — <code>results/titik_impas_K_validasi.csv</code></summary>

| K | MAE | Total (s) | Selisih vs tetap 512 |
|---:|---:|---:|---:|
| 1 | 2,763 | 729,0 | +485,7% |
| 2 | 2,563 | 404,3 | +224,8% |
| 4 | 2,815 | 254,2 | +104,2% |
| 8 | 2,715 | 172,7 | +38,7% |
| 12 | 2,766 | 158,5 | +27,3% |
| 15 | 2,507 | 79,7 | −36,0% |
| 30 | 2,507 | 57,8 | −53,5% |

Tidak ada penghematan bersih untuk K ≤ 12. Hemat pada K = 15 dan 30 bukan adaptasi: pilihan pertama dan kedua sama-sama 128, sehingga MAE identik dengan tetap 128.
</details>

### 4.5 Catatan percobaan

| Percobaan | Data dan pengaturan | Hasil dan biaya | Hal yang dipelajari |
|---|---|---|---|
| Metode asli | ETTh1 OT, validasi 30 titik, H = 96, CPU | MAE 2,7630 (512); 4,15 s/ramalan | 128 lebih akurat dan 3,7× lebih cepat dari 512 |
| Padding | Model 512 dengan masukan 128 dan 512; model 128 | 3,97 vs 3,99 vs 1,14 s | Masukan pendek tidak menghemat; konteks model yang menentukan |
| Adaptif K = 1 | τ = 1%, 3 probe, 9 ramalan probe per titik | MAE 2,7635; total 729,0 s | Akurasi setara 512, biaya 5,9× |
| Toleransi dan probe | τ 0–10%, 1–3 probe | MAE 2,641–2,929 | Probe lebih banyak tidak membantu |
| Pemakaian ulang | K = 1–30 | Hemat hanya pada K ≥ 15 | Hemat karena semua titik memakai 128 |
| Statistik | Selisih berpasangan, bootstrap, acak 200 seed | Adaptif sebanding acak (2,623 ± 0,176) | Pilihan tepat pada 36,7% titik |
| Router tanpa probe | Fitur siklus dan variasi; 84 titik latih; dikunci sebelum uji | MAE uji 1,627 (utama), 1,657 (kandidat); 0,06 ms | Belum informatif; keputusan akhir tetap 128 |
| Biaya layanan | Batch 1 dan 32, 30 ulangan, satu thread; muat dan memori | 512 : 128 = 1,5× (batch 1), 3,2× (batch 32) | Penghematan bergantung pada ukuran batch |

---

## 5. Peta penilaian: persyaratan → bukti

Disusun dari panduan eksperimen proyek akhir.

| Persyaratan panduan | Di mana buktinya |
|---|---|
| Pertanyaan yang bisa dijawab dengan data dan dugaan yang diuji | Bagian 2 di sini; Pendahuluan paper |
| Metode asli dijalankan sebagai pembanding, contoh keluaran disimpan | `figures/smoke_test.png`; Tabel 4 paper; `results/hasil_validasi.csv` |
| Periksa bentuk tensor aktual (padding) untuk 128/256/512 | Bagian 4.1; `results/bentuk_tensor.csv`; Tabel 3 paper |
| Catat checkpoint, backend, versi, perangkat, pengaturan | Bagian 9; `results/env_log.json`, `results/t3_log.json` |
| Perbandingan adil: titik peramalan dan pengaturan yang sama | Semua strategi memakai tabel skor (titik, panjang) yang sama |
| Pisahkan validasi dari uji; pembagian berurutan waktu | Bagian 3; `waktu_kunci` di `results/router_terkunci.json` (15 Des 2026 11:20:42); sel T3-3 mendahului T3-4 di notebook |
| Tetap 128/256/512 sebagai tiga pembanding, MAE, MASE, gap oracle | Bagian 4.2; `results/t3_hasil_uji.csv` |
| Panjang terpilih per waktu | `results/pilihan_per_waktu.csv`, `results/t3_uji_per_titik.csv` |
| Pemilih tanpa probe tambahan, terkunci sebelum uji; catat jika semua titik 128 | Bagian 4.2 (Router); `results/router_terkunci.json` |
| Biaya nyata: muat instance, p50/p95, batch 1 dan 32, memori | Bagian 4.3; `results/t3_latency.csv`, `t3_muat_memori.csv`, `t3_waktu_router.json` |
| Waktu memilih, meramal, total; dengan dan tanpa simpan skor | Bagian 4.4 (kolom t_skor, t_ramal, total; varian simpan skor) |
| Angka, jumlah contoh, satu contoh berhasil dan satu gagal | Bagian 4.2 dan 4.4; `figures/t3_contoh_*.png`; Gambar 3–4 dan 8–9 paper |
| Percobaan lanjutan dicatat | Bagian 4.4 dan 4.5; Tabel 8 paper |
| Tautan repositori, commit, perintah menjalankan, backend, checkpoint | Bagian 8 dan 9; kepala README ini; Lampiran B paper |
| Referensi dihubungkan dengan klaim | Paper: [1]–[13]; Tabel 1 paper (karya terkait) |

**Tabel dan gambar paper ↔ berkas hasil**

| Di paper | Berkas |
|---|---|
| Tabel 2 (waktu padding) | `results/bukti_padding.csv` |
| Tabel 3 (bentuk tensor) | `results/bentuk_tensor.csv` |
| Tabel 4 (baseline validasi) | `results/hasil_validasi.csv` |
| Tabel 5 (strategi validasi) | `results/hasil_tahap2_validasi.csv` |
| Tabel 6 (τ dan probe) | `results/sensitivitas_validasi.csv` |
| Tabel 7 (pemakaian ulang K) | `results/titik_impas_K_validasi.csv` |
| Tabel 9 (konteks panjang berguna) | `results/t3_konteks_panjang_berguna.csv` (+ `t3_skor_uji.csv` untuk baris uji) |
| Tabel 10 (hasil uji) | `results/t3_hasil_uji.csv` |
| Tabel 11 (selisih berpasangan) | `results/t3_selisih_berpasangan.csv` |
| Tabel 12 (latency) | `results/t3_latency.csv` |
| Gambar 1 | `figures/etth1_split.png` |
| Gambar 2 | `figures/smoke_test.png` |
| Gambar 3–4 | `figures/contoh_berhasil.png`, `figures/contoh_gagal.png` (validasi) |
| Gambar 8–9 | `figures/t3_contoh_berhasil.png`, `figures/t3_contoh_gagal.png` (uji) |

---

## 6. Cara memeriksa cepat

Tanpa menjalankan model (semua angka ada di berkas hasil):

1. Buka `results/t3_hasil_uji.csv` → cocokkan dengan tabel di Bagian 4.2.
2. Buka `results/router_terkunci.json` → lihat `waktu_kunci` (15 Des 2026 11:20:42); sel T3-3 (penguncian router) mendahului T3-4 (data uji) di notebook.
3. Buka `results/t3_latency.csv` dan `results/t3_muat_memori.csv` → cocokkan dengan Bagian 4.3.
4. Buka `notebooks/P15_TimesFM_Tahap3.ipynb` → keluaran sel tersimpan, bagian Tahap 3 diawali sel `T3-1`.

---

## 7. Struktur repositori

```text
├── README.md
├── notebooks/
│   ├── P15_TimesFM_Tahap1_final.ipynb     # riwayat Tahap 1–2
│   └── P15_TimesFM_Tahap3.ipynb           # notebook lengkap (Tahap 1–3)
├── src/
│   ├── sel_tahap2.py                      # bentuk tensor, pemilih, tujuh strategi
│   ├── sel_tahap2_lanjutan.py             # statistik berpasangan, kontrol acak, ZIP hasil
│   └── ukur_muat.py                       # pengukuran waktu muat dan memori (sel T3-7)
├── results/                               # semua CSV dan JSON (lihat Bagian 5)
├── figures/                               # gambar laporan
└── paper/                                 # PDF laporan akhir
```

<details>
<summary><b>Isi <code>results/</code></b></summary>

Tahap 2 (validasi): `hasil_validasi.csv`, `bukti_padding.csv`, `bentuk_tensor.csv`, `skor_validasi.csv`, `hasil_tahap2_validasi.csv`, `pilihan_per_waktu.csv`, `sensitivitas_validasi.csv`, `titik_impas_K_validasi.csv`, `perbandingan_berpasangan.csv`, `statistik_t2_7.txt`, `env_log.json`.

Tahap 3 (router, uji, biaya): `t3_skor_latih.csv`, `t3_skor_validasi.csv`, `t3_skor_uji.csv`, `router_terkunci.json`, `t3_konteks_panjang_berguna.csv`, `t3_hasil_uji.csv`, `t3_uji_per_titik.csv`, `t3_selisih_berpasangan.csv`, `t3_latency.csv`, `t3_muat_memori.csv`, `t3_waktu_router.json`, `t3_log.json`.
</details>

---

## 8. Reproduksi

Jalankan **dalam satu sesi Colab**; waktu antarsesi berbeda dan tidak boleh dicampur dalam satu tabel.

1. Buka `notebooks/P15_TimesFM_Tahap3.ipynb` di Google Colab → **Runtime → Change runtime type → CPU**.
2. Jalankan bagian 1–5 dari atas ke bawah: pemasangan pustaka, contoh resmi, data ETTh1, fungsi inti, bukti padding.
3. **Validasi (Tahap 2):** jalankan bagian 6–7, lalu sel `T2-1` sampai `T2-8` (isinya sama dengan `src/sel_tahap2.py` dan `src/sel_tahap2_lanjutan.py`).
4. **Uji dan biaya (Tahap 3):** jalankan sel `T3-1` sampai `T3-7` berurutan. Router dikunci pada `T3-3` sebelum data uji dijalankan pada `T3-4`; `T3-7` mengukur waktu muat dan memori lewat `ukur_muat.py`.
5. Unduh keluaran (sel ZIP di akhir tiap tahap).

**Pemasangan pustaka**

```bash
pip install "timesfm[torch]==1.3.0"

# Jika gagal (Python >= 3.12):
pip install --ignore-requires-python --no-deps timesfm==1.3.0

pip install einshape utilsforecast huggingface_hub safetensors \
            scikit-learn absl-py typer tqdm pandas matplotlib
```

Estimasi waktu Colab CPU: ±10–15 menit untuk komputasi validasi, ditambah unduhan bobot ±800 MB saat model pertama dimuat.

---

## 9. Lingkungan dan pengaturan

| Item | Nilai |
|---|---|
| Checkpoint | `google/timesfm-1.0-200m-pytorch` |
| Pustaka | `timesfm 1.3.0` (jalur PyTorch), backend CPU |
| Data | ETTh1 kolom `OT`, 17.420 baris per jam; SHA-256 data `6f2ab243…dfd303` |
| Horizon / frekuensi | H = 96, `freq = 0` |
| Pembagian | latih 0–8640, validasi 8640–11520, uji 11520–14400 |
| Perangkat (validasi) | Google Colab, Intel Xeon 2,20 GHz (2 vCPU), 1 thread torch |
| Lingkungan (validasi) | Python 3.13.18, torch 2.14.1+cpu, numpy 2.4.6, pandas 2.2.3, `per_core_batch_size = 32`, seed 0 |
| Perangkat (uji dan biaya) | Google Colab runtime CPU, Python 3.13.18; model CPU pada sesi ini tidak dicatat (sesi baru dengan runtime sama menunjukkan Intel Xeon 2,20 GHz, 2 vCPU) |
| Rujukan kode sumber | [`timesfm_base.py` @ `918df02c…`](https://github.com/google-research/timesfm/blob/918df02c9d366b2145bc5876135fa2131d3ed2a6/v1/src/timesfm/timesfm_base.py#L257-L312), SHA-256 `ac8b8ce3435b8e1a592cbc38a395b5a32787c8b75be3690eb76493d6674ebf64` |

> **Catatan.** `timesfm 1.3.0` resmi mendukung Python < 3.12. Di Colab (Python 3.13) paket dipasang dengan `--ignore-requires-python --no-deps`, cara yang **tidak didukung resmi** oleh pengembang pustaka.

---

## 10. Keterbatasan

- Satu variabel (`OT`), satu horizon (96), satu backbone, **30 titik uji**; selisih kecil antarstrategi tidak signifikan menurut bootstrap.
- Pemakaian ulang pilihan untuk beberapa titik (K > 1) hanya diuji pada validasi.
- Ruang pencarian router kecil dan hanya memakai dua fitur.
- Setiap pasangan (titik, panjang) diukur sekali; waktu untuk konfigurasi yang sama berbeda antarsesi (3,62 s pada 1 Des vs 3,99 s pada 8 Des).
- Waktu total pada tabel akurasi memadding satu deret menjadi 32 baris; latency layanan satu deret diukur terpisah (batch 1 dan 32).
- Pemasangan `timesfm` di Python 3.13 tidak didukung resmi.

**Arah lanjutan:** router terlatih pada banyak deret, horizon, musim, dan backbone lain; kontrol acak multi-seed pada data uji; penggabungan probe dalam satu panggilan.

---

## 11. Rujukan

1. A. Das, W. Kong, R. Sen, Y. Zhou, "A decoder-only foundation model for time-series forecasting," ICML 2024.
2. H. Zhou et al., "Informer: Beyond efficient transformer for long sequence time-series forecasting," AAAI 2021 (dataset ETT).
3. R. J. Hyndman dan A. B. Koehler, "Another look at measures of forecast accuracy," IJF 22(4), 2006 (MASE).
4. Y.-J. Park et al., "Probabilistic forecasting for building energy systems using time-series foundation models," Energy and Buildings 348, 116446, 2025.
5. Z. Xiao et al., "Instance-adaptive prompts as context for time-series foundation models," arXiv:2609.34786, 2026.
6. Google Research, TimesFM: https://github.com/google-research/timesfm

Daftar pustaka lengkap ada di paper (`paper/`).
