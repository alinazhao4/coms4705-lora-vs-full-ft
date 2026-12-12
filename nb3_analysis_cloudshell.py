"""Notebook 3 (3_analysis.ipynb) without torch, for Google Cloud Shell.

Reads <runs>/*/metrics.csv (+ summary.json, config.json) and <baselines.json>, and writes into <out>:
  results_table.csv        baselines + each method at matched accuracy, mean +/- std over seeds
  method_summary.csv       per method: mean and std of dev/test acc, delta_nll, ... and n_seeds
  matched_checkpoints.csv  one row per run at its matched checkpoint
  final_checkpoints.csv    one row per run at its last checkpoint (unmatched)
  figures/training_curves.png, figures/learning_vs_forgetting.png
The functions are copied from lora_project.py (same matching rule, same plots); nothing is uploaded.

  python3 nb3_analysis_cloudshell.py --runs ~/nb3/runs --baselines ~/nb3/baselines.json --out ~/nb3/out
"""
import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_STYLES = ["-", "--", ":", "-."]


def load_metrics(runs_root):
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(runs_root, "*", "metrics.csv")))]
    if not frames:
        raise FileNotFoundError(f"no metrics.csv under {runs_root}")
    df = pd.concat(frames, ignore_index=True)
    df["label"] = np.where(df["method"] == "full", "Full fine-tuning", "LoRA r=" + df["rank"].astype(str))
    return df


def checkpoint_rows(df):
    return df[df["test_acc"].notna() & (df["step"] > 0)]


def select_matched_checkpoints(df, tolerance=1.0, group="label"):
    """T = lowest of the methods' best dev accuracies (averaged over seeds); each run's EARLIEST
    checkpoint with dev >= T - tolerance."""
    ck = checkpoint_rows(df)
    T = ck.groupby([group, "run_id"])["dev_acc"].max().groupby(group).mean().min()
    picks = []
    for run_id, g in ck.sort_values("step").groupby("run_id"):
        ok = g[g["dev_acc"] >= T - tolerance]
        if len(ok):
            picks.append(ok.iloc[0])
        else:
            print(f"warning: {run_id} never reaches T - {tolerance}; report it as unmatched")
    return T, pd.DataFrame(picks)


def final_checkpoints(df):
    ck = checkpoint_rows(df)
    return pd.DataFrame([g.sort_values("step").iloc[-1] for _, g in ck.groupby("run_id")])


def results_table(df, picks, runs_root):
    base = df[df["step"] == 0].groupby("run_id")["ppl_full"].first()
    out = []
    for _, r in picks.iterrows():
        summ, conf = {}, {}
        for name, d in (("summary.json", summ), ("config.json", conf)):
            p = os.path.join(runs_root, r["run_id"], name)
            if os.path.exists(p):
                d.update(json.load(open(p)))
        b = base[r["run_id"]]
        out.append({"method": r["label"], "run_id": r["run_id"], "seed": int(r["seed"]), "step": int(r["step"]),
                    "dev_acc": r["dev_acc"], "test_acc": r["test_acc"], "ppl_full": r["ppl_full"],
                    "nll_full": math.log(r["ppl_full"]), "delta_nll": math.log(r["ppl_full"]) - math.log(b),
                    "ppl_ratio": r["ppl_full"] / b,
                    "train_time_min": round(summ.get("wall_time_s", float("nan")) / 60, 1),
                    "peak_mem_gb": summ.get("peak_mem_gb", float("nan")),
                    "trainable_params": conf.get("trainable_params", float("nan")),
                    "gpu": conf.get("gpu", "?"), "precision": conf.get("amp_dtype", "?")})
    return pd.DataFrame(out)


def summarize_over_seeds(table):
    """Mean and std per method. ppl is summarised as the geometric mean exp(mean nll), because the
    arithmetic mean of perplexities in the millions is dominated by one seed."""
    cols = ["dev_acc", "test_acc", "nll_full", "delta_nll", "train_time_min", "peak_mem_gb"]
    g = table.groupby("method")[cols]
    s = g.mean().join(g.std(), rsuffix="_std").join(table.groupby("method").size().rename("n_seeds"))
    s["ppl_geomean"] = np.exp(s["nll_full"])
    return s


def _seed_of(run_id):
    return run_id.rsplit("_s", 1)[-1] if "_s" in run_id else "1"


def _seed_style(run_id):
    return _STYLES[(int(_seed_of(run_id)) - 1) % len(_STYLES)]


def _method_colors(df):
    order = sorted(df["label"].unique(), key=lambda l: (l != "Full fine-tuning", len(l), l))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    return {l: palette[i % len(palette)] for i, l in enumerate(order)}


def plot_training_curves(df, path):
    colors = _method_colors(df)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for run_id, r in df.sort_values("step").groupby("run_id"):
        label = r["label"].iloc[0]
        kw = dict(color=colors[label], linestyle=_seed_style(run_id), marker=".",
                  label=f"{label} (seed {_seed_of(run_id)})")
        axes[0].plot(r["step"], r["dev_acc"], **kw)
        p = r[r["ppl_subset"].notna()]
        axes[1].plot(p["step"], p["ppl_subset"], **kw)
    axes[0].set_xlabel("training step"); axes[0].set_ylabel("SST-2 dev accuracy (%)")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("training step"); axes[1].set_ylabel("WikiText-103 perplexity (log scale)")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_learning_vs_forgetting(df, path):
    colors = _method_colors(df)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    base_vals = []
    for run_id, r in df[df["ppl_subset"].notna()].sort_values("step").groupby("run_id"):
        base_vals.append(r[r["step"] == 0]["ppl_subset"].iloc[0])
        label = r["label"].iloc[0]
        ax.plot(r["dev_acc"], r["ppl_subset"], color=colors[label], linestyle=_seed_style(run_id),
                marker="o", ms=3, label=f"{label} (seed {_seed_of(run_id)})")
    if base_vals:
        ax.axhline(float(np.mean(base_vals)), color="grey", lw=0.8, ls="--", label="base model")
    ax.set_yscale("log")
    ax.set_xlabel("SST-2 dev accuracy (%)"); ax.set_ylabel("WikiText-103 perplexity (log scale)")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--baselines", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="EleutherAI/pythia-410m", help="key in baselines.json")
    ap.add_argument("--tolerance", type=float, default=1.0)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)

    df = load_metrics(args.runs)
    print("runs found:", sorted(df["run_id"].unique()))
    plot_training_curves(df, os.path.join(args.out, "figures", "training_curves.png"))
    plot_learning_vs_forgetting(df, os.path.join(args.out, "figures", "learning_vs_forgetting.png"))

    T, picks = select_matched_checkpoints(df, args.tolerance)
    print(f"common target T = {T:.2f}% dev accuracy (matched at >= {T - args.tolerance:.2f})")
    matched = results_table(df, picks, args.runs)
    final = results_table(df, final_checkpoints(df), args.runs)
    s = summarize_over_seeds(matched)

    pm = lambda m, c, d=2: f"{s.loc[m, c]:.{d}f} ± {s.loc[m, c + '_std']:.{d}f}"
    rows = []
    if args.baselines and os.path.exists(args.baselines):
        base = json.load(open(args.baselines))
        b = base[args.model]
        for name, acc in (("Majority class", base["majority"]), ("Zero-shot prompting", b["zero_shot"]),
                          ("4-shot prompting", b["four_shot"]), ("Frozen-feature probe", b["frozen_probe"])):
            rows.append({"Method": name, "n_seeds": "", "SST-2 dev acc (%)": "",
                         "SST-2 test acc (%)": f"{acc:.2f}", "WikiText-103 ppl": f"{b['wikitext_ppl']:.2f}",
                         "Delta loss (nats/token)": "0.00"})
    for m in sorted(s.index, key=lambda l: (l != "Full fine-tuning", len(l), l)):
        g = s.loc[m, "ppl_geomean"]
        rows.append({"Method": m, "n_seeds": int(s.loc[m, "n_seeds"]), "SST-2 dev acc (%)": pm(m, "dev_acc"),
                     "SST-2 test acc (%)": pm(m, "test_acc"),
                     "WikiText-103 ppl": f"{g:.3g}" if g >= 1000 else f"{g:.1f}",
                     "Delta loss (nats/token)": pm(m, "delta_nll")})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.out, "results_table.csv"), index=False)
    s.round(4).to_csv(os.path.join(args.out, "method_summary.csv"))
    matched.to_csv(os.path.join(args.out, "matched_checkpoints.csv"), index=False)
    final.to_csv(os.path.join(args.out, "final_checkpoints.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n== results table (WikiText-103 ppl = geometric mean over seeds) ==\n" + table.to_string(index=False))
    print("\n== matched checkpoints ==\n" + matched[["run_id", "step", "dev_acc", "test_acc", "delta_nll"]]
          .round(3).to_string(index=False))
    print("\nsaved to", args.out)


if __name__ == "__main__":
    main()
