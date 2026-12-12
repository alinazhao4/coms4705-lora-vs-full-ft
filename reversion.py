"""Layer reversion: a causal test of WHERE the forgetting lives (no retraining).

RQ2 found that the representations change only at the very end of the network (CKA drops only at the
final layer), and the forgetting decomposition found that 58-68% of the WikiText-103 loss increase
(full fine-tuning and LoRA r=64; less for r=8) comes from probability mass moved onto the two label tokens. Both are correlations. Here we test them
directly: take each fine-tuned model at its MATCHED checkpoint, copy the PRETRAINED weights back into one
part of it, and measure again

  - WikiText-103 test perplexity (same sliding windows as everywhere else), with the decomposition
    from rq2.py (mean p(label), ppl with the label tokens removed and renormalised),
  - SST-2 dev (2,000 held-out train sentences) and test (official validation set) accuracy.

If reverting a small part (for example the last block) brings back most of the base perplexity while
keeping most of the accuracy, the forgetting is located there. The "keep_*" variants ask the opposite
question: if ONLY that part keeps its fine-tuned weights, how much of the forgetting is still there?

Variants (parameter names are those of GPTNeoXForCausalLM; LoRA models are merged first):

  ft               the fine-tuned model as it is (reference)
  final_ln         revert gpt_neox.final_layer_norm
  last_block       revert gpt_neox.layers.<L-1>
  last_block_ln    revert the last block and the final layer norm
  last2_ln         revert the last two blocks and the final layer norm
  last4_ln         revert the last four blocks and the final layer norm
  last8_ln, last12_ln   the same for the last 8 / 12 blocks (any last<k>_ln works)
  embed_out        revert the output (unembedding) matrix; only full FT changes it
  keep_last_ln     revert everything EXCEPT the last block and the final layer norm
  block_<i>        revert block i only (with --per-block, i = 0..L-1)

With --no-merge, LoRA models are kept unmerged (as during training, see rq2.load_spec): reverting a
module then means setting its lora_B to zero (its frozen W0 already is the pretrained weight).
Those results go to <out>/reversion_nomerge/ so they never mix with the merged ones in <out>/reversion/.

If <out>/rq2/weights.csv exists (rq2.py --steps weights), the summary step also writes
dW_vs_recovery_per_run.csv / _summary.csv: Spearman correlation across the blocks between each block's
relative weight change ||dW||_F / ||W0||_F and the share of forgetting that reverting that block alone
removes (needs --per-block). A negative value means the blocks that changed most are NOT the ones that
carry the forgetting.

A variant whose reverted parameters are identical to the base model (for example embed_out for LoRA,
which never touches it) is not evaluated again: its row copies the ft row and has identical=True.

Every (run, variant) pair is appended to reversion.csv and skipped when the script runs again, so after
a Spot shutdown just rerun the same command. Results go to <out>/reversion/ and <bucket>/outputs/reversion/.

  python reversion.py --bucket gs://coms4705-lora-vs-full-ft                       # seed 1, all methods
  python reversion.py --bucket gs://coms4705-lora-vs-full-ft --seeds 1,2,3         # all seeds
  python reversion.py --bucket gs://coms4705-lora-vs-full-ft --per-block           # + every single block
  # what the report uses: all seeds, every single block, LoRA merged
  python reversion.py --bucket gs://coms4705-lora-vs-full-ft --seeds 1,2,3 --per-block
  # the same with LoRA unmerged (results go to reversion_nomerge/)
  python reversion.py --bucket gs://coms4705-lora-vs-full-ft --seeds 1,2,3 --per-block --no-merge
  python reversion.py --tiny --out ./test_out                                      # offline test
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from typing import Dict, List

import pandas as pd
import torch

import lora_project as lp
import rq2

MAIN_VARIANTS = ["ft", "final_ln", "last_block", "last_block_ln", "last2_ln", "last4_ln", "last8_ln",
                 "last12_ln", "embed_out", "keep_last_ln"]


def variant_params(variant: str, names: List[str], n_layers: int) -> List[str]:
    """Names of the parameters that get their pretrained values back in this variant."""
    def block(i):
        return f"gpt_neox.layers.{i}."

    ln = "gpt_neox.final_layer_norm."
    last = n_layers - 1
    if variant == "ft":
        prefixes = []
    elif variant == "final_ln":
        prefixes = [ln]
    elif variant == "last_block":
        prefixes = [block(last)]
    elif variant == "last_block_ln":
        prefixes = [block(last), ln]
    elif variant.startswith("last") and variant.endswith("_ln"):          # last2_ln, last4_ln, ...
        k = min(int(variant[4:-3]), n_layers)
        prefixes = [block(i) for i in range(n_layers - k, n_layers)] + [ln]
    elif variant == "embed_out":
        prefixes = ["embed_out.", "lm_head."]          # name differs across transformers versions
    elif variant == "keep_last_ln":
        kept = (block(last), ln)
        return [n for n in names if not n.startswith(kept)]
    elif variant.startswith("block_"):
        prefixes = [block(int(variant[6:]))]
    else:
        raise ValueError(f"unknown variant {variant}")
    return [n for n in names if n.startswith(tuple(prefixes))]


def revert_value(name: str, ft_value: torch.Tensor, base_state: Dict[str, torch.Tensor]) -> torch.Tensor:
    """The pretrained value of a parameter. For an unmerged LoRA model: lora_B -> 0 (the adapter adds
    nothing), lora_A unchanged (irrelevant once B = 0), '<module>.base.weight' -> the base weight."""
    if name.endswith("lora_B"):
        return torch.zeros_like(ft_value)
    if name.endswith("lora_A"):
        return ft_value
    return base_state[name.replace(".base.", ".")].to(ft_value.dtype)


def dw_vs_recovery(per_run: pd.DataFrame, weights_csv: str):
    """Spearman correlation across blocks: relative weight change vs. single-block recovered share."""
    w = pd.read_csv(weights_csv)
    w = w.assign(d2=w["dW_fro"] ** 2, w2=w["W0_fro"] ** 2).groupby(["run_id", "layer_block"])[["d2", "w2"]].sum()
    w["dW_rel"] = (w["d2"] / w["w2"]) ** 0.5
    r = per_run[per_run["variant"].str.fullmatch(r"block_\d+")].copy()
    if r.empty:
        return None, None
    r["layer_block"] = r["variant"].str[6:].astype(int)
    m = r.merge(w[["dW_rel"]].reset_index(), on=["run_id", "layer_block"])
    rows = []
    for run_id, g in m.groupby("run_id"):
        rk = lambda x: g[x].rank()
        rows.append({"run_id": run_id, "label": g["label"].iloc[0], "seed": g["seed"].iloc[0],
                     "n_blocks": len(g),
                     "spearman_dW_vs_recovery": rk("dW_rel").corr(rk("recovered_share")),
                     "spearman_depth_vs_recovery": rk("layer_block").corr(rk("recovered_share")),
                     "spearman_depth_vs_dW": rk("layer_block").corr(rk("dW_rel"))})
    pr = pd.DataFrame(rows)
    cols = ["spearman_dW_vs_recovery", "spearman_depth_vs_recovery", "spearman_depth_vs_dW"]
    g = pr.groupby("label")[cols]
    return pr, g.mean().join(g.std().add_suffix("_std")).join(g.size().rename("n_seeds")).reset_index()


@torch.no_grad()
def evaluate(model, wiki, label_ids, batcher, data, device) -> Dict[str, float]:
    d = rq2.forgetting_decomposition(model, wiki, label_ids, device=device)
    return {"ppl": d["ppl"], "nll": d["nll"], "ppl_renorm": d["ppl_renorm"], "nll_renorm": d["nll_renorm"],
            "mean_p_label": d["mean_p_label"], "frac_top1_label": d["frac_top1_label"],
            "dev_acc": lp.sst2_accuracy(model, batcher, data["dev"], device=device),
            "test_acc": lp.sst2_accuracy(model, batcher, data["test"], device=device)}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Add deltas against the base model and against each run's ft row, then average over seeds."""
    base = df[df["variant"] == "base"].iloc[0]
    d = df[df["variant"] != "base"].copy()
    d["delta_nll"] = d["nll"] - base["nll"]
    d["delta_nll_renorm"] = d["nll_renorm"] - base["nll_renorm"]
    ft = d[d["variant"] == "ft"].set_index("run_id")
    d["ft_delta_nll"] = d["run_id"].map(ft["delta_nll"])
    # share of the run's forgetting that this reversion removes (1 = back to base ppl, 0 = no change)
    d["recovered_share"] = 1 - d["delta_nll"] / d["ft_delta_nll"].where(d["ft_delta_nll"] != 0)
    d["dev_acc_drop"] = d["run_id"].map(ft["dev_acc"]) - d["dev_acc"]
    d["test_acc_drop"] = d["run_id"].map(ft["test_acc"]) - d["test_acc"]
    cols = ["delta_nll", "delta_nll_renorm", "recovered_share", "mean_p_label", "dev_acc", "test_acc",
            "dev_acc_drop", "test_acc_drop"]
    g = d.groupby(["label", "variant"], sort=False)[cols]
    out = g.mean().join(g.std().add_suffix("_std")).join(g.size().rename("n_seeds")).reset_index()
    return d, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket", default=None, help="gs://<bucket> (reads outputs/runs, writes outputs/reversion)")
    ap.add_argument("--out", default=os.path.expanduser("~/lora_work/outputs"))
    ap.add_argument("--seeds", default="1", help="comma list of seeds to use (default: 1)")
    ap.add_argument("--runs", default=None, help="comma list of run_ids (overrides --seeds)")
    ap.add_argument("--variants", default=",".join(MAIN_VARIANTS))
    ap.add_argument("--per-block", action="store_true", help="also revert every single block on its own")
    ap.add_argument("--tolerance", type=float, default=1.0)
    ap.add_argument("--ppl-max-tokens", type=int, default=None, help="cut WikiText test (quick look / tests)")
    ap.add_argument("--no-merge", action="store_true",
                    help="keep LoRA unmerged (as during training): ft rows then match metrics.csv")
    ap.add_argument("--tiny", action="store_true", help="offline test with the tiny model and fake data")
    args = ap.parse_args()

    bucket = args.bucket.rstrip("/") + "/outputs" if args.bucket else None
    device = lp.get_device()
    # merged and unmerged results never share a file: the resume check below is keyed on (run_id, variant)
    # only, so a --no-merge rerun into reversion/ would silently reuse the merged rows (and vice versa)
    res_name = "reversion_nomerge" if args.no_merge else "reversion"
    res = os.path.join(args.out, res_name)
    os.makedirs(res, exist_ok=True)
    lp.pull_from_bucket(bucket and f"{bucket}/{res_name}", res)           # earlier partial results
    csv_path = os.path.join(res, "reversion.csv")

    specs, model_name = rq2.model_specs(args.out, bucket, "matched", args.tolerance,
                                        args.runs.split(",") if args.runs else None)
    seeds = {int(s) for s in args.seeds.split(",")}
    runs = [s for s in specs if s["kind"] == "run" and (args.runs or s["seed"] in seeds)]
    print("runs:", [f"{s['run_id']}@{s['step']}" for s in runs])

    done = set()
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        done = set(zip(old["run_id"].astype(str), old["variant"].astype(str)))

    base, tok, _, _ = rq2.load_spec(specs[0], model_name, args.out, bucket, device)
    n_layers = base.config.num_hidden_layers
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if "ft" not in variants:
        variants.insert(0, "ft")
    if args.per_block:
        variants += [f"block_{i}" for i in range(n_layers)]
    base_state = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}

    label_ids = lp.label_token_ids(tok)
    batcher = lp.SST2Batcher(tok, label_ids)
    data = lp.load_sst2_splits(fake=args.tiny, split_dir=os.path.join(args.out, "data"))
    wiki = lp.tokenize_text(tok, lp.load_wikitext_text("test", fake=args.tiny))
    if args.ppl_max_tokens:
        wiki = wiki[: args.ppl_max_tokens]
    with open(os.path.join(res, "settings.json"), "w") as f:
        json.dump({**vars(args), "runs": runs, "variants": variants, "device": str(device),
                   "wiki_tokens": int(wiki.numel())}, f, indent=2, default=str)

    def append(row):
        pd.DataFrame([row]).to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)
        done.add((row["run_id"], row["variant"]))
        print(f"  {row['variant']:>14}: ppl {row['ppl']:9.2f}  ppl_renorm {row['ppl_renorm']:8.2f}  "
              f"p(label) {row['mean_p_label']:.3f}  dev {row['dev_acc']:.2f}  test {row['test_acc']:.2f}"
              + ("  (identical to ft)" if row.get("identical") else ""), flush=True)

    if ("base", "base") not in done:
        print("== base")
        append({"run_id": "base", "label": "base", "method": "base", "rank": 0, "seed": 0, "step": 0,
                "variant": "base", "n_reverted": 0, "identical": False,
                **evaluate(base, wiki, label_ids, batcher, data, device)})
    del base
    gc.collect()

    for spec in runs:
        todo = [v for v in variants if (spec["run_id"], v) not in done]
        if not todo:
            continue
        print(f"== {spec['run_id']} (step {spec['step']}): {todo}")
        model, _, cfg, ckpt = rq2.load_spec(spec, model_name, args.out, bucket, device,
                                            merge=not args.no_merge)
        params = dict(model.named_parameters())
        names = list(params)
        ft_state = {k: v.detach().cpu().clone() for k, v in params.items()}
        meta = {"run_id": spec["run_id"], "label": spec["name"], "method": spec["method"],
                "rank": spec["rank"], "seed": spec["seed"], "step": spec["step"]}
        if (spec["run_id"], "ft") in done:
            old = pd.read_csv(csv_path)
            ft_row = old[(old["run_id"] == spec["run_id"]) & (old["variant"] == "ft")].iloc[0].to_dict()
        else:
            ft_row = {**meta, "variant": "ft", "n_reverted": 0, "identical": False,
                      **evaluate(model, wiki, label_ids, batcher, data, device)}
            append(ft_row)
        for v in [v for v in todo if v != "ft"]:
            rev = variant_params(v, names, n_layers)
            if not rev:
                print(f"  {v}: no such parameters, skipped")
                done.add((spec["run_id"], v))
                continue
            target = {n: revert_value(n, ft_state[n], base_state) for n in rev}
            if all(torch.equal(ft_state[n], target[n]) for n in rev):
                append({**ft_row, **meta, "variant": v, "n_reverted": len(rev), "identical": True})
                continue
            with torch.no_grad():
                for n in rev:
                    params[n].copy_(target[n])
            append({**meta, "variant": v, "n_reverted": len(rev), "identical": False,
                    **evaluate(model, wiki, label_ids, batcher, data, device)})
            with torch.no_grad():                                        # back to the fine-tuned weights
                for n in rev:
                    params[n].copy_(ft_state[n])
            if bucket:
                lp.push_outputs(os.path.dirname(res), bucket, [res_name])
        del model, params, ft_state
        if ckpt and spec["method"] == "full" and bucket:
            os.remove(ckpt)                 # 0.8 GB each; it stays in the bucket
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.read_csv(csv_path)
    if (df["variant"] == "base").any() and (df["variant"] == "ft").any():
        per_run, summary = summarize(df)
        per_run.to_csv(os.path.join(res, "reversion_per_run.csv"), index=False)
        summary.to_csv(os.path.join(res, "reversion_summary.csv"), index=False)
        show = ["label", "variant", "n_seeds", "delta_nll", "recovered_share", "delta_nll_renorm",
                "mean_p_label", "dev_acc", "test_acc", "dev_acc_drop"]
        print("\n== layer reversion (mean over seeds; delta_nll in nats vs. base) ==\n"
              + summary[show].round(3).to_string(index=False))
        wcsv = os.path.join(args.out, "rq2", "weights.csv")
        if not os.path.exists(wcsv) and bucket:
            lp.fetch_file_from_bucket(f"{bucket}/rq2/weights.csv", wcsv)
        if os.path.exists(wcsv):
            pr, sm = dw_vs_recovery(per_run, wcsv)
            if pr is not None:
                pr.to_csv(os.path.join(res, "dW_vs_recovery_per_run.csv"), index=False)
                sm.to_csv(os.path.join(res, "dW_vs_recovery_summary.csv"), index=False)
                print("\n== Spearman across blocks: weight change vs. single-block recovery ==\n"
                      + sm.round(3).to_string(index=False))
    if bucket:
        lp.push_outputs(os.path.dirname(res), bucket, [res_name])
    print("saved to", res)


if __name__ == "__main__":
    main()
