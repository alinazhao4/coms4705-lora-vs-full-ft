"""Robustness of the matched-accuracy checkpoint choice (no retraining).

For each main run (410m_{full,lora64,lora8}_s{1,2,3}) this reads metrics.csv,
finds the matched checkpoint (earliest checkpoint with dev_acc >= T-1, as in
lora_project.py), and prints Delta L at the checkpoints just before and after it,
and the min-max of Delta L over every checkpoint with dev_acc >= T-1.

Usage:  python3 matched_neighbors.py <folder containing the run folders> [T]
        (the script searches the folder recursively for */metrics.csv)
"""
import glob, math, os, sys
import pandas as pd

root = sys.argv[1]
T = float(sys.argv[2]) if len(sys.argv) > 2 else 95.40
thr = T - 1.0
runs = [f"410m_{m}_s{s}" for m in ("full", "lora64", "lora8") for s in (1, 2, 3)]
label = {"full": "Full FT", "lora64": "LoRA r=64", "lora8": "LoRA r=8"}

paths = {}
for p in glob.glob(os.path.join(root, "**", "metrics.csv"), recursive=True):
    rid = os.path.basename(os.path.dirname(p))
    if rid in runs:
        paths[rid] = p

rows = []
for rid in runs:
    if rid not in paths:
        print(f"MISSING {rid}"); continue
    d = pd.read_csv(paths[rid])
    d = d[pd.to_numeric(d["ppl_full"], errors="coerce").notna()].copy()
    d["ppl_full"] = d["ppl_full"].astype(float)
    base = d.loc[d["step"] == 0, "ppl_full"].iloc[0]
    ck = d[d["step"] > 0].sort_values("step").reset_index(drop=True)
    ck["dL"] = ck["ppl_full"].map(math.log) - math.log(base)
    ok = ck.index[ck["dev_acc"] >= thr]
    if len(ok) == 0:
        print(f"UNMATCHED {rid}"); continue
    i = ok[0]
    prev = ck.loc[i - 1] if i > 0 else None
    nxt = ck.loc[i + 1] if i + 1 < len(ck) else None
    band = ck.loc[ok, "dL"]
    rows.append(dict(
        method=label[rid.split("_")[1]], run=rid, step=int(ck.loc[i, "step"]),
        dev=ck.loc[i, "dev_acc"], dL=ck.loc[i, "dL"],
        prev=f"{int(prev['step'])}: {prev['dL']:.2f} (dev {prev['dev_acc']:.2f})" if prev is not None else "-",
        next=f"{int(nxt['step'])}: {nxt['dL']:.2f} (dev {nxt['dev_acc']:.2f})" if nxt is not None else "-",
        band_min=band.min(), band_max=band.max(), n_band=len(band)))

r = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(r.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print()
for m, g in r.groupby("method", sort=False):
    print(f"{m}: matched dL {g.dL.min():.2f}-{g.dL.max():.2f}; "
          f"over all checkpoints with dev >= {thr:.2f}: {g.band_min.min():.2f}-{g.band_max.max():.2f}")
out = os.path.join(root, "matched_neighbors.csv")
r.to_csv(out, index=False)
print("wrote", out)
