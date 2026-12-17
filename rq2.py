"""Forgetting decomposition and RQ2 analysis on the saved checkpoints (no retraining).

For the base model, a randomly initialised Pythia-410M (probing baseline only) and every main run
(outputs/runs/, all seeds) at its MATCHED checkpoint (same rule as notebook 3) or its final one:

  decomp   where does the WikiText-103 forgetting come from? Probability mass on the two label
           tokens, how often a label token is the top prediction, and perplexity with the label
           tokens removed from the output distribution and renormalised (decomposition.csv)
  probe    linear POS probes (UD English EWT, 17 UPOS tags) on chosen layers, with a control task
           (Hewitt & Liang 2019: each word type gets a fixed random tag) -> selectivity
           (pos_probe.csv, pos_probe_per_tag.csv)
  cka      linear CKA between the base model and each fine-tuned model, every layer, on 512
           WikiText-103 validation passages of 128 tokens (cka.csv)
  weights  for the 96 LoRA-target matrices: ||W - W0||_F, relative norm, stable rank of the
           update, and intruder dimensions (Shuttleworth et al. 2025): top-k singular vectors of W
           whose max |cosine| with every singular vector of W0 is below epsilon (weights.csv)
  correlate  Spearman correlations across layers between intruders, weight change, 1 - CKA and
           the drop in probe accuracy, per run, then mean over seeds (correlations*.csv)
  plots    per-layer figures (figures/rq2_layers.png)

Every step appends one row block per model and skips models it has already done, so after a Spot
shutdown just rerun the same command. Results go to <out>/rq2/ and to <bucket>/outputs/rq2/.

  python rq2.py --bucket gs://coms4705-lora-vs-full-ft                      # everything
  python rq2.py --bucket gs://coms4705-lora-vs-full-ft --steps decomp         # one step
  python rq2.py --bucket gs://coms4705-lora-vs-full-ft --layers all           # probe all 24 layers
  python rq2.py --tiny --out ./test_out                                       # offline test
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import urllib.request
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import lora_project as lp

UD_URL = "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/r2.14/en_ewt-ud-{split}.conllu"
UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN",
        "PUNCT", "SCONJ", "SYM", "VERB", "X"]
ALL_STEPS = ["decomp", "probe", "cka", "weights", "correlate", "plots"]


# ---------------------------------------------------------------------------
# Which models
# ---------------------------------------------------------------------------

def model_specs(out_dir: str, bucket: Optional[str], which: str, tolerance: float,
                only: Optional[List[str]] = None):
    """[{'name', 'run_id', 'method', 'rank', 'seed', 'step', 'kind'}]: base, random, then each run."""
    runs_dir = os.path.join(out_dir, "runs")
    lp.pull_from_bucket(bucket and bucket + "/runs", runs_dir)      # metrics + configs, no .pt
    df = lp.load_metrics(runs_dir)
    if which == "matched":
        T, picks = lp.select_matched_checkpoints(df, tolerance)
        print(f"matched checkpoints: T = {T:.2f}% dev accuracy (tolerance {tolerance})")
    else:
        picks = lp.final_checkpoints(df)
    picks = picks.sort_values(["method", "rank", "seed"])
    model_name = df["model"].iloc[0]
    specs = [dict(name="base", run_id="base", method="base", rank=0, seed=0, step=0, kind="base"),
             dict(name="random_init", run_id="random_init", method="random_init", rank=0, seed=0,
                  step=0, kind="random")]
    for _, r in picks.iterrows():
        if only and r["run_id"] not in only:
            continue
        specs.append(dict(name=r["label"], run_id=r["run_id"], method=r["method"], rank=int(r["rank"]),
                          seed=int(r["seed"]), step=int(r["step"]), kind="run"))
    print("models:", [s["run_id"] + (f"@{s['step']}" if s["kind"] == "run" else "") for s in specs])
    return specs, model_name


def checkpoint_path(out_dir: str, bucket: Optional[str], run_id: str, step: int) -> str:
    rel = os.path.join("runs", run_id, "checkpoints", f"step_{step:05d}.pt")
    local = os.path.join(out_dir, rel)
    if not os.path.exists(local):
        if not bucket or not lp.fetch_file_from_bucket(f"{bucket}/{rel}", local):
            raise FileNotFoundError(f"checkpoint {rel} is neither local nor in the bucket")
    return local


def load_spec(spec, model_name, out_dir, bucket, device, merge: bool = True):
    """Returns (model in eval mode with LoRA merged, tokenizer, cfg or None, checkpoint path or None).

    merge=False keeps LoRA as separate A, B (y = W0 x + scale * B A x). Under bf16 autocast that is
    exactly how the model was evaluated during training; merging first rounds W0 + scale*BA to bf16,
    which loses part of the small update and shifts delta_nll by up to ~0.04 nats for LoRA."""
    if spec["kind"] == "base":
        m, tok = lp.load_model_and_tokenizer(model_name)
        return m.to(device).eval(), tok, None, None
    if spec["kind"] == "random":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            m, tok = lp.load_model_and_tokenizer(model_name, random_init=True)
            if model_name == "tiny":      # the tiny test model is random anyway: re-initialise it
                m.apply(m._init_weights)
        return m.to(device).eval(), tok, None, None
    cfg = lp.run_config_from_dir(os.path.join(out_dir, "runs", spec["run_id"]))
    path = checkpoint_path(out_dir, bucket, spec["run_id"], spec["step"])
    m, tok = lp.load_checkpoint(cfg, path, device)
    if cfg.method == "lora" and merge:
        lp.merge_lora(m)
    return m.to(device).eval(), tok, cfg, path


# ---------------------------------------------------------------------------
# 1. Forgetting decomposition
# ---------------------------------------------------------------------------

@torch.no_grad()
def forgetting_decomposition(model, token_ids: torch.Tensor, label_ids: Dict[int, int],
                             window: int = lp.PPL_WINDOW, stride: int = lp.PPL_STRIDE,
                             batch_size: int = 4, device=None) -> dict:
    """Same sliding windows as lp.perplexity (every token scored once, same autocast), plus:

    mean_p_label      mean probability the model puts on ' positive' + ' negative'
    frac_top1_label   share of positions whose top prediction is one of the two label tokens
    ppl_excl_label_targets  perplexity over positions whose TARGET is not a label token
    ppl_renorm        same positions, but the two label tokens are removed from the predicted
                      distribution and it is renormalised. If forgetting were only 'the model
                      predicts the label words everywhere', ppl_renorm would stay near the base
                      model's value.
    """
    device = device or lp.get_device()
    model.eval()
    lab = torch.tensor(sorted(label_ids.values()), device=device)
    n = token_ids.numel()
    spans, prev_end = [], 0
    for begin in range(0, n, stride):
        end = min(begin + window, n)
        if end - prev_end <= 0:
            break
        spans.append((begin, end, end - prev_end))
        prev_end = end
        if end == n:
            break
    s = dict(nll=0.0, cnt=0, p_label=0.0, top1_label=0, nll_excl=0.0, nll_renorm=0.0, cnt_excl=0)
    for i in range(0, len(spans), batch_size):
        group = spans[i: i + batch_size]
        width = max(e - b for b, e, _ in group)
        ids = torch.zeros((len(group), width), dtype=torch.long)
        tgt = torch.full((len(group), width), -100, dtype=torch.long)
        mask = torch.zeros((len(group), width), dtype=torch.long)
        for j, (b, e, k) in enumerate(group):
            seg = token_ids[b:e]
            ids[j, : e - b] = seg
            mask[j, : e - b] = 1
            tgt[j, e - b - k: e - b] = seg[-k:]
        ids, tgt, mask = ids.to(device), tgt.to(device), mask.to(device)
        with lp.autocast(device):
            logits = model(input_ids=ids, attention_mask=mask).logits
        logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
        del logits
        target = tgt[:, 1:]
        valid = target != -100
        lp_t = logp.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        p_lab = logp[..., lab].exp().sum(-1)
        top1_lab = torch.isin(logp.argmax(-1), lab)
        logp[..., lab] = float("-inf")
        log_rest = torch.logsumexp(logp, dim=-1)          # log(1 - p_label), stable even when p_label ~ 1
        del logp
        excl = valid & ~torch.isin(target, lab)
        s["nll"] += (-lp_t[valid]).sum().item()
        s["cnt"] += valid.sum().item()
        s["p_label"] += p_lab[valid].sum().item()
        s["top1_label"] += top1_lab[valid].sum().item()
        s["nll_excl"] += (-lp_t[excl]).sum().item()
        s["nll_renorm"] += (-(lp_t - log_rest)[excl]).sum().item()
        s["cnt_excl"] += excl.sum().item()
    return {"ppl": math.exp(s["nll"] / s["cnt"]), "nll": s["nll"] / s["cnt"],
            "mean_p_label": s["p_label"] / s["cnt"], "frac_top1_label": s["top1_label"] / s["cnt"],
            "ppl_excl_label_targets": math.exp(s["nll_excl"] / s["cnt_excl"]),
            "nll_renorm": s["nll_renorm"] / s["cnt_excl"], "ppl_renorm": math.exp(s["nll_renorm"] / s["cnt_excl"]),
            "n_tokens": s["cnt"], "n_label_targets": s["cnt"] - s["cnt_excl"]}


# ---------------------------------------------------------------------------
# 2. POS probes with a control task
# ---------------------------------------------------------------------------

def _parse_conllu(text: str):
    sents, words, tags = [], [], []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            if words:
                sents.append((words, tags))
            words, tags = [], []
            continue
        if line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 4 or "-" in cols[0] or "." in cols[0]:   # multi-word token lines, empty nodes
            continue
        words.append(cols[1]); tags.append(cols[3])
    if words:
        sents.append((words, tags))
    return sents


def _fake_ud(split: str):
    """Synthetic tagged sentences for offline tests: each word has a fixed tag."""
    vocab = "the of and in to a was is for on as with by at from his that it an were are which".split()
    tag_of = {w: UPOS[i % 6] for i, w in enumerate(vocab)}
    rng = random.Random({"train": 0, "dev": 1, "test": 2}[split])
    sents = []
    for _ in range(300 if split == "train" else 80):
        ws = [rng.choice(vocab) for _ in range(rng.randint(5, 15))]
        sents.append((ws, [tag_of[w] for w in ws]))
    return sents


def load_ud(split: str, cache_dir: str, fake: bool = False):
    if fake:
        return _fake_ud(split)
    path = os.path.join(cache_dir, f"en_ewt-ud-{split}.conllu")
    if not os.path.exists(path):
        os.makedirs(cache_dir, exist_ok=True)
        urllib.request.urlretrieve(UD_URL.format(split=split), path)
    with open(path, encoding="utf-8") as f:
        return _parse_conllu(f.read())


def subsample_tokens(sents, max_tokens: int, seed: int = 0):
    """Random sentences (fixed seed) until about max_tokens words."""
    if not max_tokens:
        return sents
    order = list(range(len(sents)))
    random.Random(seed).shuffle(order)
    out, n = [], 0
    for i in order:
        if n >= max_tokens:
            break
        out.append(sents[i]); n += len(sents[i][0])
    return out


def encode_words(tok, sents, max_len: int = 128):
    """Tokenise word by word (' ' + word after the first) so every word's LAST sub-token is known.
    Returns [(ids, last_positions, tags, words)], dropping words cut off by max_len."""
    enc = []
    for words, tags in sents:
        ids, last, kept_t, kept_w = [], [], [], []
        for i, (w, t) in enumerate(zip(words, tags)):
            piece = tok.encode(w if i == 0 else " " + w, add_special_tokens=False)
            if len(ids) + len(piece) > max_len:
                break
            ids += piece; last.append(len(ids) - 1); kept_t.append(t); kept_w.append(w)
        if last:
            enc.append((ids, last, kept_t, kept_w))
    return enc


@torch.no_grad()
def word_features(model, enc, layers: List[int], device, batch_size: int = 32) -> Dict[int, np.ndarray]:
    """hidden_states[l] at each word's last sub-token (l = 0 embeddings, l = 1..L block outputs)."""
    feats = {l: [] for l in layers}
    for i in range(0, len(enc), batch_size):
        chunk = enc[i: i + batch_size]
        width = max(len(e[0]) for e in chunk)
        ids = torch.zeros((len(chunk), width), dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        rows, cols = [], []
        for j, (x, last, _, _) in enumerate(chunk):
            ids[j, :len(x)] = torch.tensor(x); mask[j, :len(x)] = 1
            rows += [j] * len(last); cols += last
        hs = model(input_ids=ids.to(device), attention_mask=mask.to(device), output_hidden_states=True).hidden_states
        r, c = torch.tensor(rows, device=device), torch.tensor(cols, device=device)
        for l in layers:
            feats[l].append(hs[l][r, c].float().cpu().numpy().astype(np.float32))
    return {l: np.concatenate(v) for l, v in feats.items()}


def control_tags(train_sents, all_sents, seed: int = 0):
    """Hewitt & Liang control task: each word type (lower-cased) gets a fixed tag, drawn from the
    empirical tag distribution of the training data."""
    counts = pd.Series([t for _, ts in train_sents for t in ts]).value_counts()
    tags, p = list(counts.index), (counts / counts.sum()).values
    rng = np.random.default_rng(seed)
    types = sorted({w.lower() for ws, _ in all_sents for w in ws})
    draw = rng.choice(len(tags), size=len(types), p=p)
    return {w: tags[k] for w, k in zip(types, draw)}


def train_probe(Xtr, ytr, Xdv, ydv, Xte, yte, n_classes: int, reg: str = "l2",
                lams=(1e-5, 1e-4, 1e-3, 1e-2), device=None):
    """Linear softmax probe, regularisation strength chosen on dev. Standardised features.
    l2: full-batch L-BFGS on CE + lam * ||W||^2.  l1: Adam on CE + lam * |W|_1.
    Returns dict(dev_acc, test_acc, lam, test_pred)."""
    device = device or lp.get_device()
    Xtr = torch.tensor(Xtr, device=device); Xdv = torch.tensor(Xdv, device=device)
    Xte = torch.tensor(Xte, device=device)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xdv, Xte = (Xtr - mu) / sd, (Xdv - mu) / sd, (Xte - mu) / sd
    ytr_t, ydv_t = torch.tensor(ytr, device=device), torch.tensor(ydv, device=device)
    best = None
    for lam in lams:
        torch.manual_seed(0)
        W = torch.zeros(Xtr.size(1), n_classes, device=device, requires_grad=True)
        b = torch.zeros(n_classes, device=device, requires_grad=True)
        if reg == "l2":
            opt = torch.optim.LBFGS([W, b], lr=1, max_iter=200, history_size=20,
                                    line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = F.cross_entropy(Xtr @ W + b, ytr_t) + lam * (W ** 2).sum()
                loss.backward()
                return loss
            opt.step(closure)
        else:
            opt = torch.optim.Adam([W, b], lr=1e-2)
            for _ in range(500):
                opt.zero_grad()
                loss = F.cross_entropy(Xtr @ W + b, ytr_t) + lam * W.abs().sum()
                loss.backward(); opt.step()
        with torch.no_grad():
            dev_acc = 100.0 * ((Xdv @ W + b).argmax(1) == ydv_t).float().mean().item()
            if best is None or dev_acc > best["dev_acc"]:
                pred = (Xte @ W + b).argmax(1).cpu().numpy()
                best = {"dev_acc": dev_acc, "lam": lam, "test_pred": pred,
                        "test_acc": 100.0 * float((pred == np.asarray(yte)).mean())}
    return best


class ProbeData:
    """UD EWT splits, tokenised once, with POS and control labels."""

    def __init__(self, tok, cache_dir, train_tokens: int, fake: bool):
        raw = {s: load_ud(s, cache_dir, fake) for s in ("train", "dev", "test")}
        raw["train"] = subsample_tokens(raw["train"], train_tokens)
        ctrl = control_tags(raw["train"], raw["train"] + raw["dev"] + raw["test"])
        self.enc, self.y, self.y_ctrl = {}, {}, {}
        for s, sents in raw.items():
            enc = encode_words(tok, sents)
            self.enc[s] = enc
            tags = [t for e in enc for t in e[2]]
            words = [w for e in enc for w in e[3]]
            self.y[s] = np.array([UPOS.index(t) if t in UPOS else UPOS.index("X") for t in tags])
            self.y_ctrl[s] = np.array([UPOS.index(ctrl[w.lower()]) for w in words])
        print("POS probe data (words):", {s: len(v) for s, v in self.y.items()})


def probe_model(model, data: ProbeData, layers, device, reg, layer_chunk: int = 6):
    rows, tag_rows = [], []
    for k in range(0, len(layers), layer_chunk):
        ls = layers[k: k + layer_chunk]
        f = {s: word_features(model, data.enc[s], ls, device) for s in ("train", "dev", "test")}
        for l in ls:
            for task, y in (("pos", data.y), ("control", data.y_ctrl)):
                res = train_probe(f["train"][l], y["train"], f["dev"][l], y["dev"], f["test"][l], y["test"],
                                  len(UPOS), reg=reg, device=device)
                rows.append({"layer": l, "task": task, "dev_acc": res["dev_acc"],
                             "test_acc": res["test_acc"], "lam": res["lam"]})
                if task == "pos":
                    yt = y["test"]
                    for c, name in enumerate(UPOS):
                        sel = yt == c
                        if sel.any():
                            tag_rows.append({"layer": l, "tag": name, "n": int(sel.sum()),
                                             "acc": 100.0 * float((res["test_pred"][sel] == c).mean())})
        del f; gc.collect()
    return rows, tag_rows


# ---------------------------------------------------------------------------
# 3. CKA
# ---------------------------------------------------------------------------

def cka_passages(tok, n: int, length: int, fake: bool, seed: int = 0) -> torch.Tensor:
    ids = lp.tokenize_text(tok, lp.load_wikitext_text("validation", fake=fake))
    chunks = ids[: (ids.numel() // length) * length].view(-1, length)
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(chunks.size(0), generator=g)[:n]
    return chunks[pick.sort().values]


@torch.no_grad()
def cka_per_layer(base, model, passages: torch.Tensor, device, batch_size: int = 16,
                  skip_first: bool = False, norms: Optional[List[Dict[str, float]]] = None) -> List[float]:
    """Linear CKA (Kornblith et al. 2019) between base and model at every hidden_states index,
    over all token positions; streaming sums in float64, so no activations are stored.

    skip_first=True leaves out position 0 of every passage. In Pythia the first position carries
    massive activations (an attention sink) that can dominate linear CKA. If `norms` is a list, it is
    filled with one dict per hidden_states index describing the BASE model's hidden states: mean L2 norm
    and largest |coordinate| at position 0 and at the other positions (all positions are measured,
    whatever skip_first says)."""
    st = None
    nst = None
    for i in range(0, passages.size(0), batch_size):
        x = passages[i: i + batch_size].to(device)
        hb = base(input_ids=x, output_hidden_states=True).hidden_states
        hm = model(input_ids=x, output_hidden_states=True).hidden_states
        if st is None:
            st = [dict(n=0, sx=0, sy=0, xx=0, yy=0, xy=0) for _ in hb]
            nst = [dict(n0=0, nr=0, s0=0.0, sr=0.0, m0=0.0, mr=0.0) for _ in hb]
        for l, (a, b) in enumerate(zip(hb, hm)):
            if norms is not None:
                q = nst[l]
                a0, ar = a[:, 0].float(), a[:, 1:].float()
                q["s0"] += a0.norm(dim=-1).sum().item(); q["n0"] += a0.size(0)
                q["sr"] += ar.norm(dim=-1).sum().item(); q["nr"] += ar.size(0) * ar.size(1)
                q["m0"] = max(q["m0"], a0.abs().max().item()); q["mr"] = max(q["mr"], ar.abs().max().item())
            if skip_first:
                a, b = a[:, 1:], b[:, 1:]          # drop the first token of every passage
            X = a.reshape(-1, a.size(-1)).double(); Y = b.reshape(-1, b.size(-1)).double()
            s = st[l]
            s["n"] += X.size(0); s["sx"] = s["sx"] + X.sum(0); s["sy"] = s["sy"] + Y.sum(0)
            s["xx"] = s["xx"] + X.T @ X; s["yy"] = s["yy"] + Y.T @ Y; s["xy"] = s["xy"] + X.T @ Y
    out = []
    for s in st:
        n, mx, my = s["n"], s["sx"] / s["n"], s["sy"] / s["n"]
        cxy = s["xy"] - n * torch.outer(mx, my)
        cxx = s["xx"] - n * torch.outer(mx, mx)
        cyy = s["yy"] - n * torch.outer(my, my)
        out.append(((cxy ** 2).sum() / (torch.linalg.matrix_norm(cxx) * torch.linalg.matrix_norm(cyy))).item())
    if norms is not None:
        norms.clear()
        norms.extend({"base_norm_first": q["s0"] / q["n0"], "base_norm_rest": q["sr"] / q["nr"],
                      "base_maxabs_first": q["m0"], "base_maxabs_rest": q["mr"]} for q in nst)
    return out


# ---------------------------------------------------------------------------
# 4. Weights: update norms and intruder dimensions
# ---------------------------------------------------------------------------

def target_weights(model) -> Dict[str, torch.Tensor]:
    return {n: m.weight.detach().float().cpu() for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and any(n.endswith(t) for t in lp.LORA_TARGETS)}


def _layer_and_matrix(name: str):
    m = re.search(r"layers\.(\d+)\.(.+)$", name)
    return (int(m.group(1)), m.group(2)) if m else (-1, name)


class BaseSVD:
    """Singular vectors of every pretrained target matrix, computed once."""

    def __init__(self, W0: Dict[str, torch.Tensor], device):
        self.W0, self.svd = W0, {}
        for n, w in W0.items():
            U, S, Vh = torch.linalg.svd(w.to(device), full_matrices=False)
            self.svd[n] = (U.cpu(), Vh.cpu())


def weight_analysis(base_svd: BaseSVD, W: Dict[str, torch.Tensor], full_bf16: bool, device,
                    eps_list, topk: int = 10) -> List[dict]:
    """full_bf16: full fine-tuning checkpoints are stored in bf16, so the update is measured
    against bf16(W0) and the rounding noise ||W0 - bf16(W0)||_F is reported as a floor."""
    rows = []
    for n, w in W.items():
        w0 = base_svd.W0[n]
        ref = w0.bfloat16().float() if full_bf16 else w0
        d = (w - ref).to(device)
        fro = torch.linalg.matrix_norm(d).item()
        top = torch.linalg.matrix_norm(d, ord=2).item() if fro > 0 else 0.0
        U, S, Vh = torch.linalg.svd(w.to(device), full_matrices=False)
        U0, Vh0 = (x.to(device) for x in base_svd.svd[n])
        cos_u = (U[:, :topk].T @ U0).abs().max(dim=1).values
        cos_v = (Vh[:topk] @ Vh0.T).abs().max(dim=1).values
        layer, mat = _layer_and_matrix(n)
        row = {"layer_block": layer, "matrix": mat, "dW_fro": fro, "W0_fro": torch.linalg.matrix_norm(w0).item(),
               "dW_rel": fro / torch.linalg.matrix_norm(w0).item(),
               "dW_stable_rank": (fro / top) ** 2 if top > 0 else 0.0,
               "bf16_noise_fro": torch.linalg.matrix_norm(w0 - w0.bfloat16().float()).item() if full_bf16 else 0.0}
        for eps in eps_list:
            row[f"intruders_left_eps{eps}"] = int((cos_u < eps).sum().item())
            row[f"intruders_right_eps{eps}"] = int((cos_v < eps).sum().item())
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 5. Correlations and plots
# ---------------------------------------------------------------------------

def per_layer_table(res_dir, eps_list):
    """One row per (run, layer l = 1..L): probe drop, 1 - CKA, intruders, relative weight change."""
    cka = pd.read_csv(os.path.join(res_dir, "cka.csv"))
    wts = pd.read_csv(os.path.join(res_dir, "weights.csv"))
    probe_path = os.path.join(res_dir, "pos_probe.csv")
    probe = pd.read_csv(probe_path) if os.path.exists(probe_path) else None
    wts["layer"] = wts["layer_block"] + 1           # block i's output is hidden_states[i + 1]
    agg = {f"intruders_left_eps{e}": "sum" for e in eps_list}
    agg.update({f"intruders_right_eps{e}": "sum" for e in eps_list})
    w_l = wts.groupby(["run_id", "layer"]).agg(agg)
    sq = wts.assign(d2=wts["dW_fro"] ** 2, w2=wts["W0_fro"] ** 2).groupby(["run_id", "layer"])[["d2", "w2"]].sum()
    w_l["dW_rel"] = np.sqrt(sq["d2"] / sq["w2"])
    t = cka[cka["layer"] > 0].set_index(["run_id", "layer"])[["method", "rank", "seed", "cka"]]
    t["one_minus_cka"] = 1 - t["cka"]
    t = t.join(w_l, how="left")
    if probe is not None:
        pos = probe[probe["task"] == "pos"]
        base = pos[pos["kind"] == "base"].set_index("layer")["test_acc"]
        p = pos[pos["kind"] == "run"].set_index(["run_id", "layer"])["test_acc"]
        drop = pd.Series(base.reindex(p.index.get_level_values("layer")).values - p.values, index=p.index)
        t["probe_drop"] = drop.reindex(t.index)
    return t.reset_index()


def correlations(table, eps_list):
    from scipy.stats import spearmanr
    xs = [f"intruders_left_eps{e}" for e in eps_list] + [f"intruders_right_eps{e}" for e in eps_list] + ["dW_rel"]
    ys = ["one_minus_cka", "probe_drop"]
    pairs = [(x, y) for x in xs for y in ys] + [("one_minus_cka", "probe_drop")]
    rows = []
    for run_id, g in table.groupby("run_id"):
        for x, y in pairs:
            if y not in g or x not in g:
                continue
            d = g[[x, y]].dropna()
            if len(d) < 3 or d[x].nunique() < 2 or d[y].nunique() < 2:
                rho, p = float("nan"), float("nan")
            else:
                rho, p = spearmanr(d[x], d[y])
            rows.append({"run_id": run_id, "method": g["method"].iloc[0], "rank": g["rank"].iloc[0],
                         "seed": g["seed"].iloc[0], "x": x, "y": y, "n_layers": len(d), "spearman": rho, "p": p})
    per_run = pd.DataFrame(rows)
    label = np.where(per_run["method"] == "full", "Full fine-tuning", "LoRA r=" + per_run["rank"].astype(str))
    summary = per_run.assign(label=label).groupby(["label", "x", "y"])["spearman"].agg(["mean", "std", "count"])
    return per_run, summary.reset_index()


def plot_layers(res_dir, fig_path, eps_plot):
    import matplotlib.pyplot as plt

    def lab(m, r):
        return "Full fine-tuning" if m == "full" else f"LoRA r={r}"
    fixed = {"base model": "grey", "random init": "black", "Full fine-tuning": "C0"}

    def color_of(name):     # the same colour for a method in every panel
        return fixed.get(name) or f"C{1 + int(name.split('=')[-1]).bit_length() % 8}"
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    ax = axes.ravel()
    probe_path = os.path.join(res_dir, "pos_probe.csv")
    if os.path.exists(probe_path):
        pr = pd.read_csv(probe_path)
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
            a.set_title(title, fontsize=9); a.set_xlabel("layer")
        ax[0].legend(fontsize=7)
    cka = pd.read_csv(os.path.join(res_dir, "cka.csv")) if os.path.exists(os.path.join(res_dir, "cka.csv")) else None
    if cka is not None:
        for (m, r), g in cka.groupby(["method", "rank"]):
            s = g.groupby("layer")["cka"].agg(["mean", "std"])
            ax[2].errorbar(s.index, s["mean"], yerr=s["std"].fillna(0), marker="o", ms=3, capsize=2, label=lab(m, r),
                           color=color_of(lab(m, r)))
        ax[2].set_title("linear CKA with the base model", fontsize=9); ax[2].set_xlabel("layer"); ax[2].legend(fontsize=7)
    wp = os.path.join(res_dir, "weights.csv")
    if os.path.exists(wp):
        w = pd.read_csv(wp)
        for col, a, title in ((f"intruders_left_eps{eps_plot}", ax[3], f"intruder dimensions per block (left, eps={eps_plot})"),
                              (f"intruders_right_eps{eps_plot}", ax[4], f"intruder dimensions per block (right, eps={eps_plot})"),
                              ("dW_rel", ax[5], "relative update ||W - W0||_F / ||W0||_F (mean over 4 matrices)")):
            for (m, r), g in w.groupby(["method", "rank"]):
                per = g.groupby(["run_id", "layer_block"])[col].agg("sum" if "intruders" in col else "mean")
                s = per.groupby("layer_block").agg(["mean", "std"])
                a.errorbar(s.index + 1, s["mean"], yerr=s["std"].fillna(0), marker="o", ms=3, capsize=2, label=lab(m, r),
                           color=color_of(lab(m, r)))
            a.set_title(title, fontsize=9); a.set_xlabel("layer")
        ax[5].set_yscale("log"); ax[3].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_path, dpi=200); plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _done(path, run_id):
    return os.path.exists(path) and run_id in set(pd.read_csv(path)["run_id"].astype(str))


def _append(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket", default=None, help="gs://<bucket> (reads outputs/runs, writes outputs/rq2)")
    ap.add_argument("--out", default=os.path.expanduser("~/lora_work/outputs"))
    ap.add_argument("--steps", default=",".join(ALL_STEPS), help="comma list of " + ",".join(ALL_STEPS))
    ap.add_argument("--which", choices=["matched", "final"], default="matched")
    ap.add_argument("--tolerance", type=float, default=1.0)
    ap.add_argument("--runs", default=None, help="comma list of run_ids (default: all main runs)")
    ap.add_argument("--layers", default="1,6,12,18,24", help="probe layers (hidden_states index), or 'all'")
    ap.add_argument("--reg", choices=["l2", "l1"], default="l2")
    ap.add_argument("--probe-train-tokens", type=int, default=50_000)
    ap.add_argument("--cka-passages", type=int, default=512)
    ap.add_argument("--cka-len", type=int, default=128)
    ap.add_argument("--eps", default="0.5,0.6,0.7,0.8,0.9", help="intruder thresholds")
    ap.add_argument("--topk", type=int, default=10, help="top singular vectors checked for intruders")
    ap.add_argument("--ppl-max-tokens", type=int, default=None, help="cut WikiText test (tests only)")
    ap.add_argument("--no-merge", action="store_true",
                    help="decomp step: evaluate LoRA models unmerged, as during training, so delta_nll "
                         "matches metrics.csv (probe / CKA / weights always use the merged model, in fp32)")
    ap.add_argument("--cka-skip-first", action="store_true",
                    help="CKA without the first token of each passage (Pythia's massive first-token "
                         "activations can dominate linear CKA); saved to cka_nofirst.csv with the base "
                         "model's hidden-state norms at the first vs. other positions. Use with --steps cka")
    ap.add_argument("--tiny", action="store_true", help="offline test with the tiny model and fake data")
    args = ap.parse_args()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if args.cka_skip_first and steps != ["cka"]:
        print("--cka-skip-first: running the cka step only (the other steps and their files are untouched)")
        steps = ["cka"]
    eps_list = [float(e) for e in args.eps.split(",")]
    bucket = args.bucket.rstrip("/") + "/outputs" if args.bucket else None
    device = lp.get_device()
    res = os.path.join(args.out, "rq2" if args.which == "matched" else "rq2_final")
    os.makedirs(res, exist_ok=True)
    out_rel = os.path.basename(res)
    lp.pull_from_bucket(bucket and f"{bucket}/{out_rel}", res)          # earlier partial results
    specs, model_name = model_specs(args.out, bucket, args.which, args.tolerance,
                                    args.runs.split(",") if args.runs else None)
    paths = {k: os.path.join(res, f) for k, f in (("decomp", "decomposition.csv"), ("probe", "pos_probe.csv"),
                                                    ("tags", "pos_probe_per_tag.csv"),
                                                    ("cka", "cka_nofirst.csv" if args.cka_skip_first else "cka.csv"),
                                                    ("weights", "weights.csv"))}
    # a CKA-without-first-token run keeps its own settings file, so the main run's record is not overwritten
    with open(os.path.join(res, "settings_cka_nofirst.json" if args.cka_skip_first else "settings.json"), "w") as f:
        json.dump({**vars(args), "models": specs, "device": str(device)}, f, indent=2, default=str)

    model_steps = [s for s in ("decomp", "probe", "cka", "weights") if s in steps]
    needs = {"decomp": lambda s: s["kind"] != "random", "probe": lambda s: True,
             "cka": lambda s: s["kind"] == "run", "weights": lambda s: s["kind"] == "run"}
    base = base_tok = base_svd = probe_data = passages = wiki = None
    for spec in specs:
        todo = [s for s in model_steps if needs[s](spec) and not _done(paths[s], spec["run_id"])]
        if not todo:
            continue
        print(f"== {spec['run_id']} (step {spec['step']}): {todo}")
        if base is None:
            base, base_tok, _, _ = load_spec(specs[0], model_name, args.out, bucket, device)
        if spec["kind"] == "base":
            model, tok, cfg, ckpt = base, base_tok, None, None
        else:
            model, tok, cfg, ckpt = load_spec(spec, model_name, args.out, bucket, device)
        meta = {k: spec[k] for k in ("run_id", "kind", "method", "rank", "seed", "step")}
        n_layers = model.config.num_hidden_layers

        if "decomp" in todo:
            if wiki is None:
                wiki = lp.tokenize_text(tok, lp.load_wikitext_text("test", fake=args.tiny))
                if args.ppl_max_tokens:
                    wiki = wiki[: args.ppl_max_tokens]
            if args.no_merge and spec["method"] == "lora":
                um, _, _, _ = load_spec(spec, model_name, args.out, bucket, device, merge=False)
                d = forgetting_decomposition(um, wiki, lp.label_token_ids(tok), device=device)
                del um
            else:
                d = forgetting_decomposition(model, wiki, lp.label_token_ids(tok), device=device)
            _append(paths["decomp"], [{**meta, **d}])
            print("  decomp:", {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()})
        if "probe" in todo:
            if probe_data is None:
                probe_data = ProbeData(tok, os.path.join(args.out, "data_ud"), args.probe_train_tokens, args.tiny)
            layers = list(range(1, n_layers + 1)) if args.layers == "all" else \
                [l for l in map(int, args.layers.split(",")) if l <= n_layers] or [n_layers]
            rows, tag_rows = probe_model(model, probe_data, layers, device, args.reg)
            _append(paths["tags"], [{**meta, **r} for r in tag_rows])
            _append(paths["probe"], [{**meta, **r} for r in rows])
            print("  probe:", [(r["layer"], r["task"], round(r["test_acc"], 1)) for r in rows])
        if "cka" in todo:
            if passages is None:
                passages = cka_passages(tok, args.cka_passages, args.cka_len, args.tiny)
            if args.cka_skip_first:
                nrm: List[Dict[str, float]] = []
                vals = cka_per_layer(base, model, passages, device, skip_first=True, norms=nrm)
                _append(paths["cka"], [{**meta, "layer": l, "cka": v, **nrm[l]} for l, v in enumerate(vals)])
            else:
                vals = cka_per_layer(base, model, passages, device)
                _append(paths["cka"], [{**meta, "layer": l, "cka": v} for l, v in enumerate(vals)])
            print("  cka:", [round(v, 3) for v in vals])
        if "weights" in todo:
            if base_svd is None:
                base_svd = BaseSVD(target_weights(base), device)
            rows = weight_analysis(base_svd, target_weights(model), cfg.method == "full", device, eps_list, args.topk)
            _append(paths["weights"], [{**meta, **r} for r in rows])
            w = pd.DataFrame(rows)
            print(f"  weights: mean rel update {w['dW_rel'].mean():.4f}, intruders (left, eps={eps_list[1]}): "
                  f"{w[f'intruders_left_eps{eps_list[1]}'].sum()}")
        if model is not base:
            del model
        if ckpt and spec["method"] == "full" and bucket:
            os.remove(ckpt)                 # 0.8 GB each; it stays in the bucket
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if bucket:
            lp.push_outputs(os.path.dirname(res), bucket, [out_rel])

    if "decomp" in steps and os.path.exists(paths["decomp"]):
        d = pd.read_csv(paths["decomp"])
        b = d[d["kind"] == "base"].iloc[0]
        d["delta_nll"] = d["nll"] - b["nll"]
        d["delta_nll_renorm"] = d["nll_renorm"] - b["nll_renorm"]
        d["share_from_label_tokens"] = 1 - d["delta_nll_renorm"] / d["delta_nll"].where(d["delta_nll"] != 0)
        d.to_csv(os.path.join(res, "decomposition_summary.csv"), index=False)
        cols = ["run_id", "step", "ppl", "ppl_renorm", "mean_p_label", "frac_top1_label", "delta_nll",
                "delta_nll_renorm", "share_from_label_tokens"]
        print("\n== forgetting decomposition ==\n" + d[cols].round(4).to_string(index=False))
    if "correlate" in steps and os.path.exists(paths["cka"]) and os.path.exists(paths["weights"]):
        t = per_layer_table(res, eps_list)
        t.to_csv(os.path.join(res, "per_layer.csv"), index=False)
        per_run, summary = correlations(t, eps_list)
        per_run.to_csv(os.path.join(res, "correlations_per_run.csv"), index=False)
        summary.to_csv(os.path.join(res, "correlations_summary.csv"), index=False)
        print("\n== Spearman across layers (mean over seeds) ==\n" + summary.round(3).to_string(index=False))
    if "plots" in steps:
        os.makedirs(os.path.join(res, "figures"), exist_ok=True)
        plot_layers(res, os.path.join(res, "figures", "rq2_layers.png"), eps_list[min(1, len(eps_list) - 1)])
    if bucket:
        lp.push_outputs(os.path.dirname(res), bucket, [out_rel])
    print("saved to", res)


if __name__ == "__main__":
    main()
