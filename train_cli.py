"""Run one fine-tuning run from the command line (for a GCP VM, especially a Spot VM).

Examples
--------
  # on the VM, inside tmux so the run survives a dropped SSH connection
  python train_cli.py --run lora8 --seed 1 --bucket gs://<bucket>

  # learning-rate sweep (seed 1): the lr goes into the run name, outputs go to outputs/lr_sweep/
  python train_cli.py --run lora64 --lr 2e-5 --sweep --bucket gs://<bucket>

  # ablation (outputs/ablations/): loss on the two label logits only
  python train_cli.py --run full --loss label2 --seed 1 --bucket gs://<bucket>

  # quick debugging on a laptop (Mac MPS) or a free Colab GPU: small slices of the data
  python train_cli.py --run lora8 --model EleutherAI/pythia-160m --debug-subset 512 --max-steps 50

If a Spot VM is shut down mid-run, start the VM again and rerun the SAME command: the run
continues from its last checkpoint (every 200 steps), using the copy in the bucket.
"""
import argparse
import os
import subprocess

import lora_project as lp

SETTINGS = {"full": dict(method="full", lr=2e-5),
            "lora8": dict(method="lora", rank=8, lr=2e-4),
            "lora64": dict(method="lora", rank=64, lr=2e-4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", choices=SETTINGS, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--bucket", default=None, help="gs://<bucket>; outputs go to <bucket>/outputs/runs/")
    ap.add_argument("--out", default=os.path.expanduser("~/lora_work/outputs"))
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--debug-subset", type=int, default=None, help="use only N training sentences")
    ap.add_argument("--lr", type=float, default=None, help="override the default learning rate")
    ap.add_argument("--sweep", action="store_true",
                    help="learning-rate sweep run: needs --lr; named e.g. 410m_lora64_lr2e-05_s1 and "
                         "saved under outputs/lr_sweep/ so it never mixes with the main runs")
    ap.add_argument("--save-checkpoints", choices=["auto", "yes", "no"], default="auto",
                    help="auto: always for main runs; for sweep runs only LoRA (full checkpoints are "
                         "0.8 GB each and the sweep only needs the logged metrics)")
    ap.add_argument("--loss", choices=["lm", "label2"], default="lm",
                    help="label2: 2-way softmax over the two label logits instead of full-vocabulary "
                         "cross-entropy (ablation; saved under outputs/ablations/, name gets _label2)")
    ap.add_argument("--tiny", action="store_true", help="tiny random model + synthetic data (tests)")
    ap.add_argument("--overwrite", action="store_true", help="redo a run that already finished")
    args = ap.parse_args()
    if args.sweep and args.lr is None:
        ap.error("--sweep needs --lr (e.g. --lr 2e-5)")

    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    lp.CODE_VERSION = commit or "unknown"

    out_bucket = args.bucket.rstrip("/") + "/outputs" if args.bucket else None
    lp.pull_from_bucket(out_bucket, args.out)   # shared dev split etc. (no checkpoints)

    settings = dict(SETTINGS[args.run])
    extra = {}
    if args.tiny:
        extra = dict(eval_every=20, ppl_every=20, ckpt_every=20, warmup_steps=10, batch_size=16)
        settings["lr"] = 1e-3 if settings["method"] == "full" else 5e-3
    if args.lr is not None:
        settings["lr"] = args.lr
    ablation = args.loss != "lm"
    sub = "debug" if args.debug_subset else ("lr_sweep" if args.sweep else
                                              ("ablations" if ablation else "runs"))   # never mix
    if args.save_checkpoints == "auto":
        save_ckpt = not (args.sweep and settings["method"] == "full")
    else:
        save_ckpt = args.save_checkpoints == "yes"
    cfg = lp.RunConfig(model_name="tiny" if args.tiny else args.model, seed=args.seed,
                       out_root=os.path.join(args.out, sub), split_dir=args.out,
                       bucket=out_bucket and out_bucket + "/" + sub, fake_data=args.tiny,
                       max_steps=args.max_steps, debug_subset=args.debug_subset,
                       overwrite=args.overwrite, lr_in_name=args.sweep, save_checkpoints=save_ckpt,
                       loss=args.loss,
                       **settings, **extra)
    print(cfg)
    lp.train_run(cfg)


if __name__ == "__main__":
    main()
