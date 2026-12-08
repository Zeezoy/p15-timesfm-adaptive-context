# Sel lanjutan Tahap 2 — jalankan SETELAH T2-1 s.d. T2-6 (sesi yang sama). Hanya data validasi.

# %% [T2-7] Uji statistik ringan: kontrol acak 200 seed, selisih berpasangan + CI bootstrap, akurasi pilihan
a    = runs["adaptif K=1"].set_index("origin").mae
f128 = runs[f"tetap {L_BEST_FIX} (terbaik val)"].set_index("origin").mae
f512 = runs["tetap 512"].set_index("origin").mae
_rng = np.random.RandomState(0)

def boot(d, B=5000):
    idx = _rng.randint(0, len(d), (B, len(d)))
    m = d.to_numpy()[idx].mean(axis=1)
    return round(float(d.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)

print("selisih MAE (adaptif - tetap512)  [rata2, CI95 bawah, atas]:", boot(a - f512))
print("selisih MAE (adaptif - tetap128)  [rata2, CI95 bawah, atas]:", boot(a - f128))

rand = [sim(VAL_ORIGINS, S_VAL, "acak", K=1, seed=s).mae.mean() for s in range(200)]
print(f"acak, 200 seed: {np.mean(rand):.4f} ± {np.std(rand):.4f} | adaptif: {a.mean():.4f} "
      f"| rata-rata tiga MAE tetap: {np.mean([2.5069, 2.5481, 2.7630]):.4f}")

pv   = val_df.pivot(index="origin", columns="context_len", values="mae")
best = pv.idxmin(axis=1)
pilih = runs["adaptif K=1"].set_index("origin").L
print(f"pilihan adaptif = panjang terbaik di titik itu: {(pilih == best).mean()*100:.1f}% (acak murni ~33,3%)")

pd.DataFrame({"origin": a.index, "mae_adaptif": a.values, "mae_128": f128.values, "mae_512": f512.values,
              "L_adaptif": pilih.values, "L_terbaik": best.values}).to_csv("perbandingan_berpasangan.csv", index=False)

# %% [T2-8] Kumpulkan semua keluaran jadi satu ZIP lalu unduh (lakukan SEGERA, sebelum sesi putus)
!zip -q -r hasil_tahap2.zip *.csv *.png env_log.json
from google.colab import files
files.download("hasil_tahap2.zip")

# %% [T2-9] OPSIONAL — sensitivitas per_core_batch_size dan probe digabung dalam satu panggilan
# Temuan T2-1: satu deret masuk sebagai tensor (32, L) karena batch dipadding ke 32 baris.
# Sel ini mengukur dampaknya pada waktu (eksploratif, dicatat sebagai percobaan lanjutan).
import gc
free_models()

def _mk(L, bs):
    return timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(backend="cpu", per_core_batch_size=bs, horizon_len=H, context_len=L),
        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch"))

def _t(model, inputs):
    model.forecast(inputs, freq=[0] * len(inputs))               # pemanasan
    ts = []
    for _ in range(R):
        t0 = time.perf_counter(); model.forecast(inputs, freq=[0] * len(inputs)); ts.append(time.perf_counter() - t0)
    return round(float(np.mean(ts)), 3), round(float(np.std(ts)), 3)

o = VAL_ORIGINS[10]
rows = []
for L in CONTEXTS:
    one = [series[o - L:o]]
    three = [series[p - L:p] for p in (o - H, o - 2 * H, o - 3 * H)]     # 3 probe sekaligus
    m = _mk(L, 32)
    rows.append({"L": L, "batch_model": 32, "deret_per_panggilan": 1, "detik": _t(m, one)})
    rows.append({"L": L, "batch_model": 32, "deret_per_panggilan": 3, "detik": _t(m, three)})
    del m; gc.collect()
    m = _mk(L, 1)
    rows.append({"L": L, "batch_model": 1, "deret_per_panggilan": 1, "detik": _t(m, one)})
    del m; gc.collect()
bt = pd.DataFrame(rows)
bt.to_csv("sensitivitas_batch.csv", index=False)
display(bt)
