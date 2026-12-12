"""Ablation: forgetting at matched accuracy for the label-only loss (`train_cli.py --loss label2`).

Reads the metrics of the main runs (outputs/runs/) and the ablation runs (outputs/ablations/). Every run is matched at the SAME target T as
the main experiment (T = lowest of the main methods' best dev accuracies, averaged over seeds): its
earliest checkpoint with dev accuracy >= T - tolerance. Runs that never get there are kept and marked
matched=False. Writes to outputs/ablation_analysis/:

  matched_per_run.csv     one row per run (main runs included, for comparison)
  matched_summary.csv     mean and std over seeds per configuration
  decomposition.csv       (with --decomp, needs a GPU) the label-token decomposition of rq2.py at each
                          ablation run's matched checkpoint: mean p(label), ppl with the label tokens
                          removed and renormalised. LoRA is evaluated unmerged, like during training.

  python ablation_analysis.py --bucket gs://coms4705-lora-vs-full-ft
  python ablation_analysis.py --bucket gs://coms4705-lora-vs-full-ft --decomp
  python ablation_analysis.py --out ./t --tiny --decomp          # offline test
"""
import argparse
import json
import math
import os

import pandas as pd
import torch

import lora_project as lp
import rq2


def load_with_config(runs_root):
    """metrics.csv of every run plus 'loss' from its config.json, and a config label."""
    df = lp.load_metrics(runs_root)
    extra = {}
    for run_id in df["run_id"].unique():
        p = os.path.join(runs_root, run_id, "config.json")
        c = json.load(open(p)) if os.path.exists(p) else {}
        extra[run_id] = c.get("loss", "lm")
    df["loss"] = df["run_id"].map(extra)
    tag = df["loss"].map(lambda l: "" if l == "lm" else f", loss={l}")
    df["config"] = df["label"] + tag + df["lr"].map(lambda x: f", lr={x:.0e}")
    return df


def matched_rows(df, T, tolerance):
    ck = lp.checkpoint_rows(df)
    base = df[df["step"] == 0].groupby("run_id")["ppl_full"].first()
    rows = []
    for run_id, g in ck.sort_values("step").groupby("run_id"):
        ok = g[g["dev_acc"] >= T - tolerance]
        r = ok.iloc[0] if len(ok) else g.loc[g["dev_acc"].idxmax()]
        rows.append({"config": r["config"], "method": r["method"], "rank": int(r["rank"]), "loss": r["loss"],
                     "lr": r["lr"], "seed": int(r["seed"]),
                     "run_id": run_id, "matched": bool(len(ok)), "T": round(T, 2),
                     "best_dev_acc": g["dev_acc"].max(), "step": int(r["step"]), "dev_acc": r["dev_acc"],
                     "test_acc": r["test_acc"], "ppl_full": r["ppl_full"],
                     "delta_nll": math.log(r["ppl_full"]) - math.log(base[run_id])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket", default=None)
    ap.add_argument("--out", default=os.path.expanduser("~/lora_work/outputs"))
    ap.add_argument("--tolerance", type=float, default=1.0)
    ap.add_argument("--decomp", action="store_true", help="also run the label-token decomposition (GPU)")
    ap.add_argument("--ppl-max-tokens", type=int, default=None, help="cut WikiText test (tests only)")
    ap.add_argument("--tiny", action="store_true", help="offline test with the tiny model and fake data")
    args = ap.parse_args()

    bucket = args.bucket.rstrip("/") + "/outputs" if args.bucket else None
    for sub in ("runs", "ablations"):
        lp.pull_from_bucket(bucket and f"{bucket}/{sub}", os.path.join(args.out, sub))
    main_df = load_with_config(os.path.join(args.out, "runs"))
    abl_df = load_with_config(os.path.join(args.out, "ablations"))
    res = os.path.join(args.out, "ablation_analysis")
    os.makedirs(res, exist_ok=True)

    T, _ = lp.select_matched_checkpoints(main_df, args.tolerance)        # the main experiment's T
    print(f"target T = {T:.2f}% dev accuracy (main runs), tolerance {args.tolerance}")
    per_run = pd.concat([matched_rows(main_df, T, args.tolerance).assign(kind="main"),
                         matched_rows(abl_df, T, args.tolerance).assign(kind="ablation")], ignore_index=True)
    per_run.to_csv(os.path.join(res, "matched_per_run.csv"), index=False)
    cols = ["delta_nll", "dev_acc", "test_acc", "step"]
    g = per_run.groupby(["kind", "config"], sort=False)
    summary = g[cols].mean().join(g[cols].std().add_suffix("_std")) \
        .join(g["matched"].all().rename("all_matched")).join(g.size().rename("n_seeds")).reset_index()
    summary.to_csv(os.path.join(res, "matched_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\n== forgetting at matched accuracy (mean, std over seeds) ==\n" + summary.round(3).to_string(index=False))

    if args.decomp:
        device = lp.get_device()
        path = os.path.join(res, "decomposition.csv")
        done = set(pd.read_csv(path)["run_id"]) if os.path.exists(path) else set()
        model_name = main_df["model"].iloc[0]
        base, tok = lp.load_model_and_tokenizer(model_name)
        wiki = lp.tokenize_text(tok, lp.load_wikitext_text("test", fake=args.tiny))
        if args.ppl_max_tokens:
            wiki = wiki[: args.ppl_max_tokens]
        label_ids = lp.label_token_ids(tok)
        def append(row):
            pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)

        if "base" not in done:
            append({"run_id": "base", "config": "base", "seed": 0, "step": 0,
                    **rq2.forgetting_decomposition(base.to(device).eval(), wiki, label_ids, device=device)})
        del base
        for _, r in per_run[(per_run["kind"] == "ablation")].iterrows():
            if r["run_id"] in done:
                continue
            cfg = lp.run_config_from_dir(os.path.join(args.out, "ablations", r["run_id"]))
            rel = os.path.join("ablations", r["run_id"], "checkpoints", f"step_{r['step']:05d}.pt")
            local = os.path.join(args.out, rel)
            if not os.path.exists(local) and not (bucket and lp.fetch_file_from_bucket(f"{bucket}/{rel}", local)):
                print(f"  {r['run_id']}: checkpoint {rel} not found, skipped")
                continue
            model, _ = lp.load_checkpoint(cfg, local, device)        # LoRA stays unmerged
            d = rq2.forgetting_decomposition(model.eval(), wiki, label_ids, device=device)
            append({"run_id": r["run_id"], "config": r["config"], "seed": r["seed"], "step": r["step"], **d})
            print(f"  {r['run_id']}@{r['step']}: ppl {d['ppl']:.2f}  p(label) {d['mean_p_label']:.3f}  "
                  f"ppl_renorm {d['ppl_renorm']:.2f}")
            del model
            if cfg.method == "full" and bucket:
                os.remove(local)                                     # 0.8 GB; it stays in the bucket
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        d = pd.read_csv(path)
        d = d.drop(columns=[c for c in ("delta_nll", "delta_nll_renorm") if c in d])
        b = d[d["run_id"] == "base"].iloc[0]
        d["delta_nll"] = d["nll"] - b["nll"]
        d["delta_nll_renorm"] = d["nll_renorm"] - b["nll_renorm"]
        d.to_csv(path, index=False)          # rewritten each time, so the deltas never go stale
        print("\n== decomposition at the matched checkpoints ==\n"
              + d[["run_id", "step", "delta_nll", "mean_p_label", "delta_nll_renorm"]].round(3).to_string(index=False))

    if bucket:
        lp.push_outputs(args.out, bucket, ["ablation_analysis"])
    print("saved to", res)


if __name__ == "__main__":
    main()
