"""Figure 2 of the report: rq2.plot_layers with the CKA panel read from cka_nofirst.csv."""
import os, sys
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9})
res_dir, fig_path, eps = sys.argv[1], sys.argv[2], "0.6"

def lab(m, r): return "Full fine-tuning" if m == "full" else f"LoRA r={r}"
fixed = {"base model": "grey", "random init": "black", "Full fine-tuning": "C0"}
def color_of(n): return fixed.get(n) or f"C{1 + int(n.split('=')[-1]).bit_length() % 8}"

fig, axes = plt.subplots(2, 3, figsize=(14, 7.5)); ax = axes.ravel()
pr = pd.read_csv(os.path.join(res_dir, "pos_probe.csv"))
for task, a, title in (("pos", ax[0], "POS probe test accuracy (%)"), (None, ax[1], "selectivity (POS - control)")):
    for (kind, m, r), g in pr.groupby(["kind", "method", "rank"]):
        name = {"base": "base model", "random": "random init"}.get(kind, lab(m, r))
        if task:
            s = g[g["task"] == task].groupby("layer")["test_acc"].agg(["mean", "std"])
        else:
            pv = g.pivot_table(index=["run_id", "layer"], columns="task", values="test_acc")
            s = (pv["pos"] - pv["control"]).groupby("layer").agg(["mean", "std"])
        a.errorbar(s.index, s["mean"], yerr=s["std"].fillna(0), marker="o", ms=3, capsize=2, label=name,
                   ls="--" if kind != "run" else "-", color=color_of(name))
    a.set_title(title, fontsize=11); a.set_xlabel("layer")
ax[0].legend(fontsize=8)
cka = pd.read_csv(os.path.join(res_dir, "cka_nofirst.csv"))
cka = cka[cka["kind"] == "run"]
for (m, r), g in cka.groupby(["method", "rank"]):
    s = g.groupby("layer")["cka"].agg(["mean", "std"])
    ax[2].errorbar(s.index, s["mean"], yerr=s["std"].fillna(0), marker="o", ms=3, capsize=2, label=lab(m, r),
                   color=color_of(lab(m, r)))
ax[2].set_title("linear CKA with the base model (first position excluded)", fontsize=11)
ax[2].set_xlabel("hidden-state index (24 = after final layer norm)"); ax[2].legend(fontsize=8)
w = pd.read_csv(os.path.join(res_dir, "weights.csv"))
for col, a, title in ((f"intruders_left_eps{eps}", ax[3], f"intruder dimensions per block (left, eps={eps})"),
                      (f"intruders_right_eps{eps}", ax[4], f"intruder dimensions per block (right, eps={eps})"),
                      ("dW_rel", ax[5], "relative update ||W - W0||_F / ||W0||_F")):
    for (m, r), g in w.groupby(["method", "rank"]):
        per = g.groupby(["run_id", "layer_block"])[col].agg("sum" if "intruders" in col else "mean")
        s = per.groupby("layer_block").agg(["mean", "std"])
        a.errorbar(s.index + 1, s["mean"], yerr=s["std"].fillna(0), marker="o", ms=3, capsize=2, label=lab(m, r),
                   color=color_of(lab(m, r)))
    a.set_title(title, fontsize=11); a.set_xlabel("layer")
ax[5].set_yscale("log"); ax[3].legend(fontsize=8)
fig.tight_layout(); fig.savefig(fig_path, dpi=200); plt.close(fig)
# numbers for checking against the report
for (m, r), g in cka.groupby(["method", "rank"]):
    s = g.groupby("layer")["cka"].mean()
    print(lab(m, r), "min1-4 %.3f  min5-22 %.3f  L23 %.3f  L24 %.3f" % (s.loc[1:4].min(), s.loc[5:22].min(), s.loc[23], s.loc[24]),
          "std L23 %.3f L24 %.3f" % tuple(g.groupby("layer")["cka"].std().loc[[23, 24]]))
