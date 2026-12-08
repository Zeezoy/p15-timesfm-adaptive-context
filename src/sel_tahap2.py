# Sel tambahan Tahap 2 (jalankan SETELAH notebook Tahap 1 selesai di sesi yang sama).
# Satu "# %%" = satu sel Colab. Hanya memakai DATA VALIDASI (data uji disimpan untuk Tahap 3).

# %% [T2-1] Bentuk tensor yang benar-benar diproses (langkah 1 panduan)
rows = []
for Lm, n in [(512, 128), (512, 256), (512, 512), (256, 256), (128, 128)]:
    m = get_model(Lm)
    ctx = series[VAL[0] - n:VAL[0]]
    ts, pad, fr, _ = m._preprocess([ctx], [0])
    rows.append({"context_len_model": Lm, "panjang_input": n,
                 "bentuk_ts": str(ts.shape), "bentuk_padding": str(pad.shape),
                 "nol_di_depan": int(pad[0, :Lm].sum()), "potongan_32": ts.shape[1] // 32})
bentuk_df = pd.DataFrame(rows)
bentuk_df.to_csv("bentuk_tensor.csv", index=False)
display(bentuk_df)

# %% [T2-2] Tabel skor (origin, L) -> (MAE, detik). Memakai ulang val_df + 3 titik probe sebelum origin pertama
def build_scores(origs, known=None):
    S = {}
    if known is not None:
        for r in known.itertuples():
            S[(r.origin, r.context_len)] = (r.mae, r.detik)
    for o in origs:
        for L in CONTEXTS:
            if (o, L) not in S:
                yhat, y, dt = forecast_at(o, L)
                S[(o, L)] = (mae(y, yhat), dt)
    return S

PROBE_ORIGINS = list(range(VAL_ORIGINS[0] - 3 * H, VAL_ORIGINS[0], H))   # probe untuk origin pertama
S_VAL = build_scores(PROBE_ORIGINS + VAL_ORIGINS, known=val_df)
pd.DataFrame([{"origin": o, "context_len": L, "mae": v[0], "detik": v[1]}
              for (o, L), v in sorted(S_VAL.items())]).to_csv("skor_validasi.csv", index=False)
print("entri skor:", len(S_VAL))

# %% [T2-3] Modul pemilih (dengan saklar), simulasi dari tabel skor, dan ringkasan
USE_SELECTOR = True      # saklar: False -> selalu 512 (perilaku asli)

def sim(origs, S, mode, L_fix=None, K=1, tol=0.01, n_probe=3, cache=False, seed=0):
    """mode: 'tetap' | 'adaptif' | 'acak'. Pemilihan diulang tiap K titik.
    Waktu probe diambil dari waktu ramalan yang SUDAH diukur (S), bukan diperkirakan."""
    rng = np.random.RandomState(seed)
    rows, L = [], None
    for i, t in enumerate(origs):
        skor = pilih = 0.0
        if mode == "adaptif" and not USE_SELECTOR:
            L = 512
        elif mode == "tetap":
            L = L_fix
        elif i % K == 0:
            if mode == "adaptif":
                t0 = time.perf_counter()
                probes = [t - k * H for k in range(1, n_probe + 1)]      # hanya data < t (kausal)
                err = {l: np.mean([S[(p, l)][0] for p in probes]) for l in CONTEXTS}
                best = min(err.values())
                L = min(l for l in CONTEXTS if err[l] <= best * (1 + tol))
                pilih = time.perf_counter() - t0
                use = probes if (not cache or i == 0) else [probes[0]]   # cache: hanya probe baru
                skor = sum(S[(p, l)][1] for p in use for l in CONTEXTS)
            else:
                L = int(rng.choice(CONTEXTS))                            # kontrol acak, seed sama
        m, dt = S[(t, L)]
        rows.append({"origin": t, "L": L, "mae": m, "t_skor": skor, "t_pilih": pilih, "t_ramal": dt})
    return pd.DataFrame(rows)

def ringkas_sim(df, nama):
    tot = (df.t_skor + df.t_pilih + df.t_ramal).sum()
    return {"strategi": nama, "MAE": df.mae.mean(), "MASE": df.mae.mean() / MASE_SCALE,
            "t_skor_s": df.t_skor.sum(), "t_pilih_s": df.t_pilih.sum(), "t_ramal_s": df.t_ramal.sum(),
            "total_s": tot, "total_per_titik_s": tot / len(df),
            "%128": (df.L == 128).mean() * 100, "%256": (df.L == 256).mean() * 100, "%512": (df.L == 512).mean() * 100}

L_BEST_FIX = min(lolos)      # dari sel baseline: panjang terpendek dalam 1% terbaik
runs = {
    "tetap 512":                    sim(VAL_ORIGINS, S_VAL, "tetap", L_fix=512),
    f"tetap {L_BEST_FIX} (terbaik val)": sim(VAL_ORIGINS, S_VAL, "tetap", L_fix=L_BEST_FIX),
    "acak K=1":                     sim(VAL_ORIGINS, S_VAL, "acak", K=1),
    "adaptif K=1":                  sim(VAL_ORIGINS, S_VAL, "adaptif", K=1),
    "adaptif K=1 + cache skor":     sim(VAL_ORIGINS, S_VAL, "adaptif", K=1, cache=True),
    "adaptif K=4":                  sim(VAL_ORIGINS, S_VAL, "adaptif", K=4),
    "adaptif K=12":                 sim(VAL_ORIGINS, S_VAL, "adaptif", K=12),
}
hasil_t2 = pd.DataFrame([ringkas_sim(d, n) for n, d in runs.items()]).round(4)
hasil_t2.to_csv("hasil_tahap2_validasi.csv", index=False)
pd.concat([d.assign(strategi=n) for n, d in runs.items()]).to_csv("pilihan_per_waktu.csv", index=False)
display(hasil_t2)

# %% [T2-4] Percobaan lanjutan: toleransi, jumlah probe, dan titik impas K
sens = []
for tol in [0.0, 0.01, 0.02, 0.05, 0.10]:
    for npb in [1, 2, 3]:
        d = sim(VAL_ORIGINS, S_VAL, "adaptif", K=1, tol=tol, n_probe=npb)
        sens.append({"tol": tol, "n_probe": npb, "MAE": d.mae.mean(),
                     "%128": (d.L == 128).mean() * 100, "%512": (d.L == 512).mean() * 100})
sens_df = pd.DataFrame(sens).round(4)
sens_df.to_csv("sensitivitas_validasi.csv", index=False)
display(sens_df)

tot512 = runs["tetap 512"].pipe(lambda d: (d.t_skor + d.t_pilih + d.t_ramal).sum())
kb = []
for K in [1, 2, 4, 8, 12, 15, 30]:
    d = sim(VAL_ORIGINS, S_VAL, "adaptif", K=K)
    tot = (d.t_skor + d.t_pilih + d.t_ramal).sum()
    kb.append({"K": K, "MAE": d.mae.mean(), "total_s": tot, "hemat_vs_512_%": (1 - tot / tot512) * 100})
kb_df = pd.DataFrame(kb).round(3)
kb_df.to_csv("titik_impas_K_validasi.csv", index=False)
display(kb_df)

# %% [T2-5] Satu contoh berhasil dan satu contoh gagal (adaptif K=1 vs tetap 512)
a, b = runs["adaptif K=1"].set_index("origin"), runs["tetap 512"].set_index("origin")
selisih = (b.mae - a.mae)                       # positif = adaptif lebih baik
o_ok, o_bad = int(selisih.idxmax()), int(selisih.idxmin())

def gambar(o, nama):
    L = int(a.loc[o, "L"])
    y_a, y, _ = forecast_at(o, L)
    y_5, _, _ = forecast_at(o, 512)
    plt.figure(figsize=(11, 3))
    plt.plot(range(-512, 0), series[o - 512:o], color="gray", lw=0.8, label="riwayat")
    plt.plot(range(0, H), y, "k", label="aktual")
    plt.plot(range(0, H), y_5, label=f"tetap 512 (MAE {b.loc[o,'mae']:.2f})")
    plt.plot(range(0, H), y_a, label=f"adaptif L={L} (MAE {a.loc[o,'mae']:.2f})")
    plt.title(f"{nama}: origin {o} ({pd.Timestamp(dates[o]).date()})"); plt.legend(ncol=4, fontsize=8)
    plt.tight_layout(); plt.savefig(f"contoh_{nama}.png", dpi=150); plt.show()
    pr = [o - k * H for k in (1, 2, 3)]
    print({l: round(float(np.mean([S_VAL[(p, l)][0] for p in pr])), 3) for l in CONTEXTS}, "-> dipilih", L)

gambar(o_ok, "berhasil"); gambar(o_bad, "gagal")

# %% [T2-6] Catatan reproduksi tambahan (tempel ke sel env_log atau jalankan terpisah)
import hashlib, inspect
log["sha256_timesfm_base.py"] = hashlib.sha256(
    open(inspect.getsourcefile(timesfm.timesfm_base), "rb").read()).hexdigest()
log["tahap"] = "2 (hanya validasi)"
with open("env_log.json", "w") as f:
    json.dump(log, f, indent=2, default=str)
print(log["sha256_timesfm_base.py"])
