"""Compare linear CKA with and without the first token of each passage (rq2.py --cka-skip-first).

Reads <out>/rq2/cka.csv (all positions, the report's numbers) and <out>/rq2/cka_nofirst.csv (position 0
left out, plus the base model's hidden-state norms at the first vs. the other positions), and writes
<out>/rq2/cka_compare/:

  cka_compare_per_layer.csv  per method and layer: mean and std over seeds of both CKAs and their difference
  cka_compare_summary.csv    per method: lowest CKA over layers 1..L-1, CKA at the last index, both versions
  base_norms.csv             per layer: the base model's mean L2 norm and largest |coordinate|,
                             first position vs. the others, and their ratio
  cka_compare.png            CKA per layer, all positions (solid) vs. without the first token (dashed)

  python compare_cka.py --bucket gs://coms4705-lora-vs-full-ft
  python compare_cka.py --out ./t                       # local files only
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def label(row):
    return "Full fine-tuning" if row["method"] == "full" else f"LoRA r={int(row['rank'])}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket", default=None)
    ap.add_argument("--out", default=os.path.expanduser("~/lora_work/outputs"))
    args = ap.parse_args()

    res = os.path.join(args.out, "rq2")
    os.makedirs(res, exist_ok=True)
    if args.bucket:
        import lora_project as lp                     # only needed to download from the bucket
        remote = args.bucket.rstrip("/") + "/outputs/rq2"
        for f in ("cka.csv", "cka_nofirst.csv"):
            lp.fetch_file_from_bucket(f"{remote}/{f}", os.path.join(res, f))
    a = pd.read_csv(os.path.join(res, "cka.csv"))
    b = pd.read_csv(os.path.join(res, "cka_nofirst.csv"))
    for d in (a, b):
        d["label"] = d.apply(label, axis=1)
    m = a[["run_id", "label", "seed", "layer", "cka"]].merge(
        b[["run_id", "layer", "cka"]], on=["run_id", "layer"], suffixes=("_all", "_nofirst"))
    missing = sorted(set(a["run_id"]) - set(b["run_id"]))
    if missing:
        print("not yet in cka_nofirst.csv (rerun rq2.py --steps cka --cka-skip-first):", missing)
    m["diff"] = m["cka_nofirst"] - m["cka_all"]

    out = os.path.join(res, "cka_compare")
    os.makedirs(out, exist_ok=True)
    g = m.groupby(["label", "layer"])[["cka_all", "cka_nofirst", "diff"]]
    per_layer = g.mean().join(g.std().add_suffix("_std")).join(m.groupby(["label", "layer"]).size().rename("n_seeds"))
    per_layer = per_layer.reset_index()
    per_layer.to_csv(os.path.join(out, "cka_compare_per_layer.csv"), index=False)

    last = int(m["layer"].max())
    rows = []
    for lab, d in per_layer.groupby("label"):
        mid = d[(d["layer"] >= 1) & (d["layer"] < last)]
        rows.append({"method": lab,
                     "min_cka_layers_1_to_%d_all" % (last - 1): mid["cka_all"].min(),
                     "min_cka_layers_1_to_%d_nofirst" % (last - 1): mid["cka_nofirst"].min(),
                     "layer_of_min_nofirst": int(mid.loc[mid["cka_nofirst"].idxmin(), "layer"]),
                     "largest_drop_any_layer": (-mid["diff"]).max(),
                     f"cka_layer{last}_all": d.loc[d["layer"] == last, "cka_all"].iloc[0],
                     f"cka_layer{last}_nofirst": d.loc[d["layer"] == last, "cka_nofirst"].iloc[0]})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out, "cka_compare_summary.csv"), index=False)

    norm_cols = ["base_norm_first", "base_norm_rest", "base_maxabs_first", "base_maxabs_rest"]
    norms = None
    if all(c in b.columns for c in norm_cols):
        norms = b.groupby("layer")[norm_cols].mean().reset_index()   # same base model for every run
        norms["norm_ratio_first_vs_rest"] = norms["base_norm_first"] / norms["base_norm_rest"]
        norms.to_csv(os.path.join(out, "base_norms.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (lab, d) in enumerate(per_layer.groupby("label")):
        c = f"C{i}"
        ax.plot(d["layer"], d["cka_all"], color=c, label=f"{lab}, all positions")
        ax.plot(d["layer"], d["cka_nofirst"], color=c, ls="--", label=f"{lab}, without first token")
    ax.set_xlabel(f"hidden-state index (0 = embeddings, {last} = after final layer norm)")
    ax.set_ylabel("linear CKA with the base model")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cka_compare.png"), dpi=200)

    pd.set_option("display.width", 200)
    print("\n== CKA with vs. without the first token (mean over seeds) ==")
    print(summary.round(4).to_string(index=False))
    if norms is not None:
        print("\n== base model hidden states: first position vs. the others ==")
        print(norms.round(1).to_string(index=False))
    if args.bucket:
        lp.push_outputs(args.out, args.bucket.rstrip("/") + "/outputs", ["rq2/cka_compare"])
    print("\nsaved to", out)


if __name__ == "__main__":
    main()
