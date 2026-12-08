# P15 TimesFM — Pemilihan Panjang Riwayat Adaptif (Kelompok 5)

Checkpoint `google/timesfm-1.0-200m-pytorch`, backend CPU, data ETTh1 kolom OT, horizon 96.

## Menjalankan
1. Buka `P15_TimesFM_Tahap1_final.ipynb` di Colab (Runtime: CPU). Jalankan semua sel berurutan,
   lalu `sel_tahap2.py` (satu `# %%` = satu sel).
2. Python 3.10/3.11: `pip install "timesfm[torch]==1.3.0" pandas matplotlib`.
   Python >= 3.12: notebook memakai fallback `pip install --ignore-requires-python --no-deps timesfm==1.3.0`
   plus dependensi (einshape, utilsforecast, huggingface_hub, safetensors, scikit-learn, absl-py, typer, tqdm).
3. Keluaran: `env_log.json`, `bukti_padding.csv`, `bentuk_tensor.csv`, `hasil_validasi.csv`,
   `skor_validasi.csv`, `hasil_tahap2_validasi.csv`, `pilihan_per_waktu.csv`, `sensitivitas_validasi.csv`,
   `titik_impas_K_validasi.csv`, `contoh_berhasil.png`, `contoh_gagal.png`.

## Catatan
Data uji belum dipakai pada Tahap 2. Semua waktu berasal dari satu sesi/perangkat (lihat `env_log.json`).
Tautan kode sumber padding (permalink + commit): <isi>
