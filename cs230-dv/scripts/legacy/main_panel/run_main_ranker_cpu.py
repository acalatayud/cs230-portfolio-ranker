"""Run the main repo's ranker (src/ranker.py, ranker_v0) unchanged, on CPU instead of CUDA.
Same as `python src/ranker.py --seeds 0,1,2`, but results go to OUT (milestone files untouched)."""
import sys
import time

import common as C
import pandas as pd
import ranker as R

OUT = sys.argv[1]
dev = "cpu"
P = C.load_panel()
dfs = []
for seed in (0, 1, 2):
    t0 = time.time()
    model, mstats, hist = R.train(P, seed, dev)
    for g in C.GAMMAS:
        dfs.append(R.evaluate(P, model, mstats, g, dev, seed))
    print(f"seed {seed}: {len(hist)} epochs, best dev CE {max(hist):.4f}, {time.time()-t0:.0f}s", flush=True)
df = pd.concat(dfs, ignore_index=True)
df.to_parquet(f"{OUT}/ranker_v0_val.parquet", index=False)
summ = pd.DataFrame([dict(strategy=s, gamma=g, **C.summarize(d)) for (s, g), d in df.groupby(["strategy", "gamma"])])
summ.to_csv(f"{OUT}/ranker_v0_val_summary.csv", index=False)
print(summ.round(4).to_string(index=False))
