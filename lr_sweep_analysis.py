"""Learning-rate sweep: forgetting at matched accuracy for each method and learning rate.

Reads only metrics (no checkpoints, no GPU): the seed-1 main runs in outputs/runs/ and the sweep
runs in outputs/lr_sweep/ (made with `train_cli.py --sweep`). Writes to outputs/lr_sweep_analysis/:

  matched_at_main_T.csv     every (method, lr) at the main experiment's target T (the T of notebook 3)
  matched_at_sweep_T.csv    every (method, lr) at a common T over all sweep configurations
  final_checkpoints.csv     the end of training, unmatched
  matched_at_*_seed_mean.csv  the two matched tables averaged over seeds per (method, lr)
  lr_learning_vs_forgetting.png   dev accuracy vs WikiText-103 perplexity, one panel per method
  lr_forgetting_at_matched.png    forgetting (delta nats/token) at matched accuracy against lr

A configuration that never gets within `tolerance` of T is listed with matched=False (and its best
dev accuracy), never silently dropped.

  python lr_sweep_analysis.py --bucket gs://coms4705-lora-vs-full-ft
  python lr_sweep_analysis.py --out ./test_out          # local outputs only (tests)
"""
import argparse
import math
import os

import numpy as np
import pandas as pd

import lora_project as lp


def load_all(out_dir, bucket, seed):
    out_bucket = bucket.rstrip("/") + "/outputs" if bucket else None
    for sub in ("runs", "lr_sweep"):
        lp.pull_from_bucket(out_bucket and out_bucket + "/" + sub, os.path.join(out_dir, sub))
    main = lp.load_metrics(os.path.join(out_dir, "runs"))
    sweep = lp.load_metrics(os.path.join(out_dir, "lr_sweep"))
    both = pd.concat([main[main["seed"] == seed], sweep], ignore_index=True)
    return main, both


def _r3(t):
    """round(3) for every column but lr (round(3) turns 1e-4 into 0.0, printed as 0e+00)."""
    return {c: 3 for c in t.columns if c != "lr"}


def matched_table(df, T, tolerance):
    """One row per run: the earliest checkpoint within `tolerance` of T, or a row marked unmatched."""
    ck = lp.checkpoint_rows(df)
    base = df[df["step"] == 0].groupby("run_id")["ppl_full"].first()
    rows = []
    for run_id, g in ck.sort_values("step").groupby("run_id"):
        ok = g[g["dev_acc"] >= T - tolerance]
        r = ok.iloc[0] if len(ok) else g.loc[g["dev_acc"].idxmax()]
        rows.append({"method": r["label"], "lr": r["lr"], "seed": int(r["seed"]), "run_id": run_id,
                     "matched": bool(len(ok)),
                     "T": round(T, 2), "best_dev_acc": g["dev_acc"].max(), "step": int(r["step"]),
                     "dev_acc": r["dev_acc"], "test_acc": r["test_acc"], "ppl_full": r["ppl_full"],
                     "delta_nll": math.log(r["ppl_full"]) - math.log(base[run_id]),
                     "ppl_ratio": r["ppl_full"] / base[run_id]})
    return pd.DataFrame(rows).sort_values(["method", "lr", "seed"]).reset_index(drop=True)


def seed_summary(t):
    """Mean and std over seeds for each (method, lr); n_seeds says how many runs went in."""
    g = t.groupby(["method", "lr"])
    cols = ["delta_nll", "dev_acc", "test_acc", "step"]
    return (g[cols].mean().join(g[cols].std().add_suffix("_std"))
            .join(g["matched"].all().rename("all_matched")).join(g.size().rename("n_seeds")).reset_index())


def plot_curves(df, path):
    import matplotlib.pyplot as plt
    methods = sorted(df["label"].unique(), key=lambda l: (l != "Full fine-tuning", len(l), l))
    fig, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 3.6), sharey=True, squeeze=False)
    cmap = plt.get_cmap("viridis")
    base = df[df["step"] == 0]["ppl_full"].mean()
    for ax, m in zip(axes[0], methods):
        d = df[df["label"] == m]
        lrs = sorted(d["lr"].unique())
        for i, lr in enumerate(lrs):
            for j, (_, r) in enumerate(d[(d["lr"] == lr) & d["ppl_full"].notna()].groupby("run_id")):
                r = r.sort_values("step")                     # one line per seed, same colour
                ax.plot(r["dev_acc"], r["ppl_full"], marker="o", ms=3,
                        color=cmap(i / max(1, len(lrs) - 1)), label=f"lr={lr:.0e}" if j == 0 else None)
        ax.axhline(base, color="grey", lw=0.8, ls="--", label="base model")
        ax.set_yscale("log"); ax.set_title(m); ax.set_xlabel("SST-2 dev accuracy (%)")
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("WikiText-103 perplexity (log scale)")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_matched(tables, path):
    """Forgetting at matched accuracy against lr; hollow markers = the config never reached T."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(tables), figsize=(5 * len(tables), 3.6), squeeze=False)
    colors = {}
    for ax, (title, t) in zip(axes[0], tables):
        for m, g in t.groupby("method"):
            g = g.sort_values("lr")
            c = colors.setdefault(m, f"C{len(colors)}")
            mean = g.groupby("lr")["delta_nll"].mean()
            ax.plot(mean.index, mean.values, color=c, label=m)
            for _, r in g.iterrows():
                ax.scatter(r["lr"], r["delta_nll"], color=c if r["matched"] else "white",
                           edgecolor=c, zorder=3)
        ax.set_xscale("log"); ax.set_xlabel("learning rate")
        ax.set_ylabel("forgetting: delta loss (nats/token)"); ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket", default=None)
    ap.add_argument("--out", default=os.path.expanduser("~/lora_work/outputs"))
    ap.add_argument("--seed", type=int, default=1, help="the sweep's seed (main runs of this seed are included)")
    ap.add_argument("--tolerance", type=float, default=1.0)
    ap.add_argument("--min-acc", type=float, default=90.0,
                    help="configs whose best dev accuracy is below this do not set the sweep's common T")
    args = ap.parse_args()

    main_df, df = load_all(args.out, args.bucket, args.seed)
    res = os.path.join(args.out, "lr_sweep_analysis"); os.makedirs(res, exist_ok=True)

    T_main, _ = lp.select_matched_checkpoints(main_df, args.tolerance)   # same T as notebook 3
    best = lp.checkpoint_rows(df).groupby("label_lr")["dev_acc"].max()
    learnable = best[best >= args.min_acc]
    T_sweep = float(learnable.min()) if len(learnable) else float(best.max())
    print("best dev accuracy per (method, lr):\n" + best.round(2).to_string())

    at_main = matched_table(df, T_main, args.tolerance)
    at_sweep = matched_table(df, T_sweep, args.tolerance)
    # final = the last checkpoint of each run, unmatched
    ck = lp.checkpoint_rows(df)
    base = df[df["step"] == 0].groupby("run_id")["ppl_full"].first()
    last = ck.sort_values("step").groupby("run_id").tail(1)
    final = pd.DataFrame({"method": last["label"], "lr": last["lr"], "run_id": last["run_id"],
                          "step": last["step"].astype(int), "dev_acc": last["dev_acc"],
                          "test_acc": last["test_acc"], "ppl_full": last["ppl_full"],
                          "delta_nll": np.log(last["ppl_full"].values) - np.log(base[last["run_id"]].values)}
                         ).sort_values(["method", "lr"])

    at_main.to_csv(os.path.join(res, "matched_at_main_T.csv"), index=False)
    at_sweep.to_csv(os.path.join(res, "matched_at_sweep_T.csv"), index=False)
    final.to_csv(os.path.join(res, "final_checkpoints.csv"), index=False)
    seed_summary(at_main).to_csv(os.path.join(res, "matched_at_main_T_seed_mean.csv"), index=False)
    seed_summary(at_sweep).to_csv(os.path.join(res, "matched_at_sweep_T_seed_mean.csv"), index=False)
    plot_curves(df, os.path.join(res, "lr_learning_vs_forgetting.png"))
    plot_matched([(f"matched at main T = {T_main:.2f}%", at_main),
                  (f"matched at sweep T = {T_sweep:.2f}%", at_sweep)],
                 os.path.join(res, "lr_forgetting_at_matched.png"))

    pd.set_option("display.width", 200)
    for name, t in (("main T", at_main), ("sweep T", at_sweep)):
        print(f"\n== forgetting at matched accuracy ({name}) ==")
        print(t.round(_r3(t)).to_string(index=False, formatters={"lr": "{:.0e}".format}))
        sm = seed_summary(t)
        print(f"-- mean over seeds ({name}) --\n"
              + sm.round(_r3(sm)).to_string(index=False, formatters={"lr": "{:.0e}".format}))
    print("\n== final checkpoints (unmatched) ==\n"
          + final.round(_r3(final)).to_string(index=False, formatters={"lr": "{:.0e}".format}))
    if args.bucket:
        lp.push_outputs(args.out, args.bucket.rstrip("/") + "/outputs", ["lr_sweep_analysis"])
    print("\nsaved to", res)


if __name__ == "__main__":
    main()
