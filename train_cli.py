"""Run one fine-tuning run from the command line (for a GCP VM, especially a Spot VM).

Examples
--------
  # on the VM, inside tmux so the run survives a dropped SSH connection
  python train_cli.py --run lora8 --seed 1 --bucket gs://<bucket>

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
    ap.add_argument("--tiny", action="store_true", help="tiny random model + synthetic data (tests)")
    ap.add_argument("--overwrite", action="store_true", help="redo a run that already finished")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    lp.CODE_VERSION = commit or "unknown"

    out_bucket = args.bucket.rstrip("/") + "/outputs" if args.bucket else None
    lp.pull_from_bucket(out_bucket, args.out)   # shared dev split etc. (no checkpoints)

    settings = dict(SETTINGS[args.run])
    if args.lr is not None:
        settings["lr"] = args.lr
    extra = {}
    if args.tiny:
        extra = dict(eval_every=20, ppl_every=20, ckpt_every=20, warmup_steps=10, batch_size=16)
        settings["lr"] = 1e-3 if settings["method"] == "full" else 5e-3
    sub = "debug" if args.debug_subset else "runs"   # debug runs never mix with real ones
    cfg = lp.RunConfig(model_name="tiny" if args.tiny else args.model, seed=args.seed,
                       out_root=os.path.join(args.out, sub), split_dir=args.out,
                       bucket=out_bucket and out_bucket + "/" + sub, fake_data=args.tiny,
                       max_steps=args.max_steps, debug_subset=args.debug_subset,
                       overwrite=args.overwrite, **settings, **extra)
    print(cfg)
    lp.train_run(cfg)


if __name__ == "__main__":
    main()
