
import sys, time, json, gc, psutil, torch
torch.set_num_threads(1)
import timesfm
from timesfm.timesfm_torch import TimesFmTorch
p = psutil.Process(); awal = p.memory_info().rss
models, muat = [], []
for L in [int(a) for a in sys.argv[1:]]:
    t0 = time.perf_counter()
    m = TimesFmTorch(hparams=timesfm.TimesFmHparams(backend="cpu", per_core_batch_size=1, horizon_len=96, context_len=L),
                     checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch"))
    muat.append(time.perf_counter() - t0)
    m.forecast([[0.0, 1.0] * (L // 2)], freq=[0]); models.append(m)
gc.collect()
print("HASIL" + json.dumps({"muat_s": muat, "tambahan_rss_MB": (p.memory_info().rss - awal) / 1e6}))
