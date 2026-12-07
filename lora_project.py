"""Shared code for the COMS 4705 project: LoRA vs. full fine-tuning on Pythia.

Every notebook imports this file. It contains:
  * model / tokenizer loading (Pythia, or a tiny random model for testing)
  * SST-2 and WikiText-103 data
  * our own LoRA implementation (no peft)
  * evaluation: SST-2 accuracy and WikiText perplexity
  * the training loop used for every run (full fine-tuning and LoRA)
  * baselines (majority, zero-/few-shot, frozen-feature probe)
  * analysis for E4 (matched checkpoints, plots)
"""

from __future__ import annotations

import contextlib
import csv
import glob
import json
import math
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PYTHIA_REVISION = "step143000"          # final Pythia checkpoint
LORA_TARGETS = (                        # the four linear layers in every GPT-NeoX block
    "attention.query_key_value",
    "attention.dense",
    "mlp.dense_h_to_4h",
    "mlp.dense_4h_to_h",
)
LABEL_WORDS = {0: " negative", 1: " positive"}   # SST-2: 0 = negative, 1 = positive
PROMPT_TEMPLATE = "Review: {sentence}\nSentiment:"
DEV_SIZE = 2000
SPLIT_SEED = 0
PPL_WINDOW = 1024
PPL_STRIDE = 512
PPL_SUBSET_TOKENS = 50_000
CODE_VERSION = "unknown"                # git commit; set by the notebook's setup cell


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """NVIDIA GPU if present, else Apple-silicon GPU (MPS), else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device):
    """bf16 autocast on NVIDIA GPUs that support it (L4, A100); fp32 otherwise (T4, Mac, CPU)."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def precision_info(device: torch.device) -> dict:
    """GPU name and the autocast dtype actually used, recorded in config.json for the report."""
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return {"gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
            "amp_dtype": "bf16 autocast" if bf16 else "fp32"}


def peak_memory_gb() -> float:
    """Peak GPU memory allocated by PyTorch in this session (0 on CPU)."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    return 0.0


def _storage_cli() -> Optional[List[str]]:
    """'gcloud storage' (fast checksums) if available, else the older 'gsutil'; None if neither."""
    import shutil
    if shutil.which("gcloud"):
        return ["gcloud", "storage"]
    if shutil.which("gsutil"):
        return ["gsutil", "-q"]
    return None


def _run_storage(args: List[str]):
    """Run a storage command ('rsync', 'cp', 'ls', 'rm' + arguments). Returns CompletedProcess or None."""
    cli = _storage_cli()
    if cli is None:
        print("warning: neither gcloud nor gsutil found; nothing is copied to or from the bucket")
        return None
    if cli[0] == "gsutil" and args[0] == "rsync":
        args = ["-m", "rsync", "-r"] + [a for a in args[1:] if a != "--recursive"]
        args = [("-x" if a == "--exclude" else a) for a in args]
    return subprocess.run(cli + args, check=False, capture_output=True, text=True)


def _bucket_path_exists(uri: str) -> bool:
    res = _run_storage(["ls", uri])
    return res is not None and res.returncode == 0


def check_bucket_access(bucket_uri: Optional[str]) -> bool:
    """Write, read back and delete a tiny test file, so access problems show up in the first minute."""
    if not bucket_uri:
        return True
    import socket, tempfile
    name = f"_access_check_{socket.gethostname()}_{int(time.time())}.txt"
    uri = bucket_uri.rstrip("/") + "/" + name
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("ok")
        local = f.name
    up = _run_storage(["cp", local, uri])
    ok = up is not None and up.returncode == 0
    if ok:
        _run_storage(["rm", uri])
        print(f"bucket access OK: can write to {bucket_uri}")
    else:
        err = up.stderr[-600:] if up is not None else "no gcloud/gsutil found"
        print(f"WARNING: CANNOT WRITE TO {bucket_uri}. Outputs would stay only on this runtime.\n"
              f"Fix this before running anything long (permission, sign-in or bucket name):\n{err}")
    os.remove(local)
    return ok


def pull_from_bucket(bucket_uri: Optional[str], local_dir: str, include_checkpoints: bool = False) -> None:
    """Copy bucket_uri (gs://...) into local_dir. Skips .pt checkpoint files unless asked."""
    if not bucket_uri:
        return
    os.makedirs(local_dir, exist_ok=True)
    if not _bucket_path_exists(bucket_uri):
        print(f"note: nothing in {bucket_uri} yet (normal on a first run)")
        return
    args = ["rsync", bucket_uri, local_dir, "--recursive"]
    if not include_checkpoints:
        args += ["--exclude", r".*\.pt$"]
    res = _run_storage(args)
    if res is not None and res.returncode != 0:
        print(f"WARNING: copying from {bucket_uri} FAILED (check bucket name and access):\n" + res.stderr[-500:])


def fetch_file_from_bucket(uri: str, local_path: str) -> bool:
    """Copy one file from the bucket if it exists. Returns True if copied."""
    if not _bucket_path_exists(uri):
        return False
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    res = _run_storage(["cp", uri, local_path])
    return res is not None and res.returncode == 0


def remove_from_bucket(uri: Optional[str]) -> None:
    if uri and _bucket_path_exists(uri):
        _run_storage(["rm", uri])


def push_outputs(out_dir: str, bucket_uri: Optional[str], rel_paths: List[str]) -> None:
    """Upload ONLY the listed files/folders of out_dir to bucket_uri (same relative paths).

    Never copies the whole outputs folder: that would also push this session's (possibly stale)
    copies of other people's runs over newer versions in the bucket.
    """
    if not bucket_uri:
        return
    for rel in rel_paths:
        src = os.path.join(out_dir, rel)
        dest = bucket_uri.rstrip("/") + "/" + rel
        if not os.path.exists(src):
            print(f"note: {src} does not exist, not uploaded")
            continue
        args = ["rsync", src, dest, "--recursive"] if os.path.isdir(src) else ["cp", src, dest]
        res = _run_storage(args)
        if res is not None and res.returncode != 0:
            print(f"WARNING: uploading {rel} to {dest} FAILED:\n" + res.stderr[-500:])


def sync_to_bucket(local_dir: str, bucket_uri: Optional[str]) -> None:
    """Copy local_dir to <bucket_uri>/<name of local_dir>. No-op if bucket_uri is None."""
    if not bucket_uri:
        return
    dest = bucket_uri.rstrip("/") + "/" + os.path.basename(os.path.normpath(local_dir))
    res = _run_storage(["rsync", local_dir, dest, "--recursive"])
    if res is not None and res.returncode != 0:
        print(f"WARNING: copying outputs to {dest} FAILED; they exist only on this runtime "
              f"(check bucket name and access):\n" + res.stderr[-500:])


# ---------------------------------------------------------------------------
# Model and tokenizer
# ---------------------------------------------------------------------------

def _tiny_tokenizer():
    """A small byte-level BPE tokenizer trained on synthetic text (for offline tests only)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import PreTrainedTokenizerFast

    corpus = [s for s, _ in _fake_sst2_rows(400, seed=1)] + _fake_wikitext(50).split("\n")
    corpus += ["Review: Sentiment: positive negative"] * 50
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>")
    return fast


def load_model_and_tokenizer(model_name: str, revision: str = PYTHIA_REVISION,
                             random_init: bool = False):
    """Load Pythia (e.g. 'EleutherAI/pythia-410m') in fp32.

    model_name='tiny' builds a 2-layer random GPT-NeoX for offline testing.
    random_init=True keeps Pythia's architecture but not its weights (probing baseline).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, GPTNeoXConfig, GPTNeoXForCausalLM

    if model_name == "tiny":
        tokenizer = _tiny_tokenizer()
        config = GPTNeoXConfig(vocab_size=len(tokenizer), hidden_size=64, num_hidden_layers=2,
                               num_attention_heads=4, intermediate_size=256,
                               max_position_embeddings=2048)
        with torch.random.fork_rng(devices=[]):   # same tiny weights on every load
            torch.manual_seed(1234)
            model = GPTNeoXForCausalLM(config)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        if random_init:
            config = AutoConfig.from_pretrained(model_name, revision=revision)
            model = AutoModelForCausalLM.from_config(config)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision,
                                                         torch_dtype=torch.float32)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return model, tokenizer


def label_token_ids(tokenizer) -> Dict[int, int]:
    """Token id for ' negative' and ' positive'. Raises if either is not a single token."""
    ids = {}
    for label, word in LABEL_WORDS.items():
        toks = tokenizer.encode(word, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"Label word {word!r} is {len(toks)} tokens: {toks}. "
                             "Change LABEL_WORDS so each label is a single token.")
        ids[label] = toks[0]
    return ids


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

_POS = ["a gripping , beautifully acted film", "wonderful and moving", "great fun from start to finish",
        "smart , funny and warm", "one of the best films this year", "a delight", "charming and clever"]
_NEG = ["a dull , lifeless mess", "boring and far too long", "the worst film this year",
        "painfully unfunny", "a tedious waste of time", "flat and forgettable", "clumsy and dull"]


def _fake_sst2_rows(n: int, seed: int):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        label = rng.randint(0, 1)
        words = _POS if label else _NEG
        rows.append((" ".join(rng.sample(words, 2)), label))
    return rows


def _fake_wikitext(n_paragraphs: int) -> str:
    rng = random.Random(7)
    vocab = "the of and in to a was is for on as with by at from his that it an were are which".split()
    paras = [" ".join(rng.choice(vocab) for _ in range(80)) for _ in range(n_paragraphs)]
    return "\n\n".join(paras)


def load_sst2_splits(fake: bool = False, split_dir: Optional[str] = None):
    """Returns dict with 'train', 'dev', 'test' lists of (sentence, label).

    dev = 2,000 sentences held out from the official training set (shuffled with seed 0);
    test = the official 872-sentence validation set (official test labels are hidden).
    If split_dir is given, the dev indices are saved there (or reused if already saved).
    """
    if fake:
        all_train = _fake_sst2_rows(3000, seed=0)
        test = _fake_sst2_rows(200, seed=2)
        dev_size = 200
    else:
        ds = _load_dataset_any([("nyu-mll/glue", "sst2"), ("glue", "sst2")])
        all_train = list(zip(ds["train"]["sentence"], ds["train"]["label"]))
        test = list(zip(ds["validation"]["sentence"], ds["validation"]["label"]))
        dev_size = DEV_SIZE

    idx_path = os.path.join(split_dir, "sst2_dev_indices.json") if split_dir else None
    if idx_path and os.path.exists(idx_path):
        with open(idx_path) as f:
            dev_idx = json.load(f)
    else:
        perm = list(range(len(all_train)))
        random.Random(SPLIT_SEED).shuffle(perm)
        dev_idx = sorted(perm[:dev_size])
        if idx_path:
            os.makedirs(split_dir, exist_ok=True)
            with open(idx_path, "w") as f:
                json.dump(dev_idx, f)
    dev_set = set(dev_idx)
    train = [row for i, row in enumerate(all_train) if i not in dev_set]
    dev = [all_train[i] for i in dev_idx]
    return {"train": train, "dev": dev, "test": test}


def load_wikitext_text(split: str = "test", fake: bool = False) -> str:
    if fake:
        return _fake_wikitext(60)
    ds = _load_dataset_any([("Salesforce/wikitext", "wikitext-103-raw-v1"),
                            ("wikitext", "wikitext-103-raw-v1")])[split]
    return "\n\n".join(ds["text"])


def _load_dataset_any(candidates):
    """Try Hugging Face dataset names in order (names occasionally move between hub accounts)."""
    from datasets import load_dataset
    last = None
    for name, config in candidates:
        try:
            return load_dataset(name, config)
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"could not load {name}/{config}: {e!r}; trying next name")
    raise last


def make_prompt(sentence: str) -> str:
    return PROMPT_TEMPLATE.format(sentence=sentence.strip())


def encode_prompt(tokenizer, sentence: str, max_len: int, prefix: str = "") -> List[int]:
    """Token ids of (prefix + prompt). If too long, the sentence is cut, never the 'Sentiment:' cue."""
    ids = tokenizer.encode(prefix + make_prompt(sentence), add_special_tokens=False)
    if len(ids) <= max_len:
        return ids
    cue = tokenizer.encode("\nSentiment:", add_special_tokens=False)
    return ids[: max_len - len(cue)] + cue


class SST2Batcher:
    """Turns (sentence, label) rows into padded tensors.

    Training batches contain prompt + label token; the loss covers only the label token.
    Eval batches contain only the prompt; we read the logits at the last prompt position.
    """

    def __init__(self, tokenizer, label_ids: Dict[int, int], max_len: int = 128, prefix: str = ""):
        self.tok = tokenizer
        self.label_ids = label_ids
        self.max_len = max_len
        self.prefix = prefix

    def train_batch(self, rows):
        seqs, labels = [], []
        for sentence, y in rows:
            ids = encode_prompt(self.tok, sentence, self.max_len - 1, self.prefix) + [self.label_ids[y]]
            lab = [-100] * (len(ids) - 1) + [ids[-1]]
            seqs.append(ids)
            labels.append(lab)
        return self._pad(seqs, labels)

    def eval_batch(self, rows):
        seqs = [encode_prompt(self.tok, s, self.max_len, self.prefix) for s, _ in rows]
        batch = self._pad(seqs, None)
        batch["y"] = torch.tensor([y for _, y in rows])
        batch["last"] = batch["attention_mask"].sum(1) - 1
        return batch

    def _pad(self, seqs, labels):
        n = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id
        input_ids = torch.full((len(seqs), n), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        lab = torch.full((len(seqs), n), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
            if labels is not None:
                lab[i, : len(s)] = torch.tensor(labels[i])
        out = {"input_ids": input_ids, "attention_mask": mask}
        if labels is not None:
            out["labels"] = lab
        return out


# ---------------------------------------------------------------------------
# LoRA (our own implementation)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """y = W0 x + b + (alpha / r) * B A x, with W0 and b frozen.

    A is initialised like a standard linear layer (Kaiming uniform), B with zeros,
    so the wrapped layer starts out identical to the original one.
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.alpha = alpha
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)

    def merged_weight(self) -> torch.Tensor:
        return self.base.weight + self.scale * (self.lora_B @ self.lora_A)


def _get_parent(model: nn.Module, name: str):
    parts = name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def attach_lora(model: nn.Module, r: int, alpha: float, targets=LORA_TARGETS) -> List[str]:
    """Freeze the whole model, then wrap every target linear layer with LoRALinear.

    Returns the names of the wrapped modules.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    names = [n for n, m in model.named_modules()
             if isinstance(m, nn.Linear) and any(n.endswith(t) for t in targets)]
    if not names:
        raise ValueError("No target layers found; check LORA_TARGETS against model.named_modules().")
    for n in names:
        parent, child = _get_parent(model, n)
        setattr(parent, child, LoRALinear(getattr(parent, child), r, alpha))
    return names


def merge_lora(model: nn.Module) -> nn.Module:
    """Replace every LoRALinear with a plain nn.Linear holding W0 + (alpha/r) B A."""
    names = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    for n in names:
        parent, child = _get_parent(model, n)
        lora = getattr(parent, child)
        lin = nn.Linear(lora.base.in_features, lora.base.out_features,
                        bias=lora.base.bias is not None, device=lora.base.weight.device,
                        dtype=lora.base.weight.dtype)
        with torch.no_grad():
            lin.weight.copy_(lora.merged_weight())
            if lora.base.bias is not None:
                lin.bias.copy_(lora.base.bias)
        setattr(parent, child, lin)
    return model


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if "lora_A" in k or "lora_B" in k}


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def expected_lora_params(model: nn.Module, r: int, targets=LORA_TARGETS) -> int:
    """r * (in + out) summed over the layers that will be wrapped (call before attach_lora)."""
    return sum(r * (m.in_features + m.out_features) for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and any(n.endswith(t) for t in targets))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def sst2_accuracy(model, batcher: SST2Batcher, rows, batch_size: int = 64,
                  device: Optional[torch.device] = None) -> float:
    """Accuracy = which of the two label tokens gets the higher logit at the last prompt position."""
    device = device or get_device()
    was_training = model.training
    model.eval()
    neg_id, pos_id = batcher.label_ids[0], batcher.label_ids[1]
    correct = 0
    for i in range(0, len(rows), batch_size):
        b = batcher.eval_batch(rows[i: i + batch_size])
        with autocast(device):
            logits = model(input_ids=b["input_ids"].to(device),
                           attention_mask=b["attention_mask"].to(device)).logits
        last = logits[torch.arange(logits.size(0), device=device), b["last"].to(device)]
        pred = (last[:, pos_id] > last[:, neg_id]).long().cpu()
        correct += (pred == b["y"]).sum().item()
    model.train(was_training)
    return 100.0 * correct / len(rows)


def tokenize_text(tokenizer, text: str) -> torch.Tensor:
    return torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)


@torch.no_grad()
def perplexity(model, token_ids: torch.Tensor, window: int = PPL_WINDOW, stride: int = PPL_STRIDE,
               batch_size: int = 8, device: Optional[torch.device] = None) -> float:
    """Sliding-window perplexity: windows of `window` tokens, moved by `stride`.

    The first window scores all its tokens; every later window scores only the tokens
    not scored before (its last `stride` tokens). Every token is scored exactly once.
    """
    device = device or get_device()
    was_training = model.training
    model.eval()
    n = token_ids.numel()
    # (start, end, number of tokens to score at the end of the window)
    spans, prev_end = [], 0
    for begin in range(0, n, stride):
        end = min(begin + window, n)
        if end - prev_end <= 0:
            break
        spans.append((begin, end, end - prev_end))
        prev_end = end
        if end == n:
            break
    nll_sum, count = 0.0, 0
    for i in range(0, len(spans), batch_size):
        group = spans[i: i + batch_size]
        width = max(e - b for b, e, _ in group)
        ids = torch.full((len(group), width), 0, dtype=torch.long)
        tgt = torch.full((len(group), width), -100, dtype=torch.long)
        mask = torch.zeros((len(group), width), dtype=torch.long)
        for j, (b, e, k) in enumerate(group):
            seg = token_ids[b:e]
            ids[j, : e - b] = seg
            mask[j, : e - b] = 1
            tgt[j, e - b - k: e - b] = seg[-k:]
        ids, tgt, mask = ids.to(device), tgt.to(device), mask.to(device)
        with autocast(device):
            logits = model(input_ids=ids, attention_mask=mask).logits
        # position t predicts token t+1; the very first token of the text has no context and is skipped
        logits = logits[:, :-1].float()
        target = tgt[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                               ignore_index=-100, reduction="sum")
        nll_sum += loss.item()
        count += (target != -100).sum().item()
    model.train(was_training)
    return math.exp(nll_sum / count)


# ---------------------------------------------------------------------------
# Training (E2, E3)
# ---------------------------------------------------------------------------

@dataclass
class RunConfig:
    model_name: str = "EleutherAI/pythia-410m"
    method: str = "lora"              # "full" or "lora"
    rank: int = 8                     # ignored for full fine-tuning
    alpha: Optional[float] = None     # default 2 * rank
    lr: float = 2e-4
    seed: int = 1
    batch_size: int = 32
    max_len: int = 128
    epochs: int = 1
    max_steps: Optional[int] = None   # stop early (pilot runs)
    warmup_steps: int = 100
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_every: int = 100
    ppl_every: int = 200
    ckpt_every: int = 200
    out_root: str = "outputs/runs"
    split_dir: str = "outputs"
    bucket: Optional[str] = None      # e.g. "gs://my-team-lora"; None = no upload
    save_checkpoints: bool = True     # full fine-tuning checkpoints are ~0.8 GB each (bf16)
    resume: bool = True               # continue an interrupted run from its last checkpoint step
    overwrite: bool = False           # rerun a run that already finished
    debug_subset: Optional[int] = None  # e.g. 512: tiny slices of the data for quick debugging
    fake_data: bool = False           # synthetic data for offline tests
    lr_in_name: bool = False          # learning-rate sweep: put the lr in run_id (410m_lora64_lr2e-05_s1)
    loss: str = "lm"                  # "lm": cross-entropy over the whole vocabulary at the label position
                                      # "label2": 2-way softmax over the ' negative' / ' positive' logits only
    run_id: str = field(default="")

    def __post_init__(self):
        if self.alpha is None:
            self.alpha = 2 * self.rank
        if not self.run_id:
            size = self.model_name.split("-")[-1]
            tag = "full" if self.method == "full" else f"lora{self.rank}"
            if self.lr_in_name:   # sweep runs never share a name with the main runs
                tag += f"_lr{self.lr:.0e}"
            if self.loss != "lm":     # ablations never share a name with the main runs either
                tag += f"_{self.loss}"
            self.run_id = f"{size}_{tag}_s{self.seed}"
            if self.debug_subset:   # never share a name (or "finished" marker) with the real run
                self.run_id += f"_debug{self.debug_subset}"


METRIC_COLUMNS = ["run_id", "model", "method", "rank", "seed", "lr", "step", "train_loss",
                  "dev_acc", "ppl_subset", "test_acc", "ppl_full", "wall_time_s", "peak_mem_gb",
                  "checkpoint"]


def build_model_for_run(cfg: RunConfig, device=None):
    """Load the base model and attach LoRA if needed."""
    device = device or get_device()
    model, tok = load_model_and_tokenizer(cfg.model_name)
    if cfg.method == "lora":
        attach_lora(model, cfg.rank, cfg.alpha)
    elif cfg.method == "full":
        for p in model.parameters():
            p.requires_grad_(True)
    else:
        raise ValueError(f"unknown method {cfg.method}")
    return model.to(device), tok


def training_loss(model, b, cfg: RunConfig, label_ids: Dict[int, int]) -> torch.Tensor:
    """cfg.loss == 'lm': the usual next-token cross-entropy over the whole vocabulary, on the label
    token only (labels are -100 elsewhere). cfg.loss == 'label2': the same position, but a 2-way
    softmax over the two label logits, so no gradient pushes probability onto ' positive' /
    ' negative' at the expense of the rest of the vocabulary. Accuracy is measured the same way."""
    if cfg.loss == "lm":
        return model(**b).loss
    if cfg.loss != "label2":
        raise ValueError(f"unknown loss {cfg.loss}")
    logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
    lab = b["labels"]
    pos = (lab != -100).int().argmax(1)                 # position of the label token in each row
    rows = torch.arange(lab.size(0), device=lab.device)
    neg_id, pos_id = label_ids[0], label_ids[1]
    two = logits[rows, pos - 1][:, [neg_id, pos_id]].float()   # position t-1 predicts token t
    y = (lab[rows, pos] == pos_id).long()
    return F.cross_entropy(two, y)


def save_checkpoint(model, cfg: RunConfig, path: str) -> None:
    if cfg.method == "lora":
        torch.save(lora_state_dict(model), path)
    else:
        torch.save({k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}, path)


def load_checkpoint(cfg: RunConfig, path: str, device=None):
    """Rebuild a model from a saved checkpoint (LoRA weights stay as separate A, B)."""
    device = device or get_device()
    model, tok = build_model_for_run(cfg, device)
    state = torch.load(path, map_location="cpu")
    if cfg.method == "lora":
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected, unexpected
        assert all(("lora_" not in k) for k in missing), "LoRA weights missing from checkpoint"
    else:
        model.load_state_dict({k: v.float() for k, v in state.items()})
    return model.to(device), tok


def _resume_path(run_dir: str) -> str:
    return os.path.join(run_dir, "resume", "state.pt")


def _trainable_state(model, cfg: RunConfig):
    """Weights needed to resume: only A and B for LoRA, everything (fp32) for full fine-tuning."""
    if cfg.method == "lora":
        return lora_state_dict(model)
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def save_resume_state(path, model, cfg, opt, sched, step, elapsed):
    """Everything needed to continue exactly where we stopped. Written atomically (tmp file + rename)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {"step": step, "elapsed": elapsed, "model": _trainable_state(model, cfg),
             "opt": opt.state_dict(), "sched": sched.state_dict(),
             "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def train_run(cfg: RunConfig) -> str:
    """One fine-tuning run. Writes metrics.csv, config.json, summary.json and checkpoints.

    Resumable: at every checkpoint step it also saves resume/state.pt (weights, optimizer,
    scheduler, step) and copies the run to the bucket. If the machine is shut down (e.g. a Spot
    VM), calling train_run again with the same config continues from the last saved step.
    Returns the run directory.
    """
    device = get_device()
    set_seed(cfg.seed)
    run_dir = os.path.join(cfg.out_root, cfg.run_id)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    resume_file = _resume_path(run_dir)
    run_bucket = cfg.bucket.rstrip("/") + "/" + cfg.run_id if cfg.bucket else None

    # bring back an interrupted run from the bucket (metrics + resume state; not the checkpoints)
    if cfg.resume and run_bucket:
        pull_from_bucket(run_bucket, run_dir)
        if not os.path.exists(resume_file):
            fetch_file_from_bucket(run_bucket + "/resume/state.pt", resume_file)
    if os.path.exists(os.path.join(run_dir, "summary.json")) and not cfg.overwrite:
        print(f"[{cfg.run_id}] already finished (summary.json exists); set overwrite=True to redo it.")
        return run_dir
    os.makedirs(ckpt_dir, exist_ok=True)

    model, tok = build_model_for_run(cfg, device)
    label_ids = label_token_ids(tok)
    batcher = SST2Batcher(tok, label_ids, cfg.max_len)
    data = load_sst2_splits(fake=cfg.fake_data, split_dir=cfg.split_dir)
    train_rows, dev_rows, test_rows = data["train"], data["dev"], data["test"]
    wiki_full = tokenize_text(tok, load_wikitext_text("test", fake=cfg.fake_data))
    if cfg.debug_subset:   # quick debugging on a free GPU or a laptop: small slices of everything
        n = cfg.debug_subset
        train_rows, dev_rows, test_rows = train_rows[:n], dev_rows[:min(n, 200)], test_rows[:min(n, 200)]
        wiki_full = wiki_full[:20_000]
    wiki_ids = wiki_full[:PPL_SUBSET_TOKENS]

    trainable, total = count_params(model)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**asdict(cfg), "trainable_params": trainable, "total_params": total,
                   "code_version": CODE_VERSION, "device": str(device), **precision_info(device)}, f, indent=2)
    print(f"[{cfg.run_id}] trainable params: {trainable:,} of {total:,} | device {device}")

    steps_per_epoch = len(train_rows) // cfg.batch_size
    total_steps = steps_per_epoch * cfg.epochs
    if cfg.max_steps:
        total_steps = min(total_steps, cfg.max_steps)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=cfg.weight_decay)

    def lr_lambda(step):
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - cfg.warmup_steps))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    metrics_path = os.path.join(run_dir, "metrics.csv")

    # ---- resume or start fresh ------------------------------------------------
    start_step, elapsed0 = 0, 0.0
    if cfg.resume and os.path.exists(resume_file):
        state = torch.load(resume_file, map_location="cpu", weights_only=False)
        if cfg.method == "lora":
            model.load_state_dict(state["model"], strict=False)
        else:
            model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start_step, elapsed0 = state["step"], state["elapsed"]
        del state
        # drop metric rows logged after the saved step (they will be logged again)
        import pandas as pd
        if os.path.exists(metrics_path):
            m = pd.read_csv(metrics_path, keep_default_na=False)
            m[m["step"].astype(int) <= start_step].to_csv(metrics_path, index=False)
        else:
            print(f"WARNING: resuming without metrics.csv; rows for steps 0-{start_step} are missing")
            with open(metrics_path, "w", newline="") as f:
                csv.writer(f).writerow(METRIC_COLUMNS)
        print(f"[{cfg.run_id}] RESUMING from step {start_step} of {total_steps}")
    else:
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(METRIC_COLUMNS)

    def fmt(x, spec):
        return "" if x is None else format(x, spec)

    def log_row(step, train_loss, dev_acc, ppl, ckpt, test_acc=None, ppl_full=None):
        row = [cfg.run_id, cfg.model_name, cfg.method, cfg.rank if cfg.method == "lora" else 0,
               cfg.seed, cfg.lr, step, fmt(train_loss, ".5f"), f"{dev_acc:.3f}", fmt(ppl, ".4f"),
               fmt(test_acc, ".3f"), fmt(ppl_full, ".4f"),
               f"{time.time() - t0:.1f}", f"{peak_memory_gb():.2f}", ckpt]
        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"[{cfg.run_id}] step {step:5d}  loss {row[7] or '-':>8}  dev {dev_acc:6.2f}  "
              f"ppl_subset {row[9] or '-':>9}  test {row[10] or '-':>6}  ppl_full {row[11] or '-':>9}  "
              f"{row[12]}s")

    def full_eval():
        """Test accuracy and full WikiText-103 perplexity, logged at every checkpoint step."""
        return sst2_accuracy(model, batcher, test_rows, device=device), perplexity(model, wiki_full, device=device)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time() - elapsed0     # wall time keeps counting across interruptions

    if start_step == 0:
        # step 0 = the untouched model, so every curve starts at the base model
        t_acc, p_full = full_eval()
        log_row(0, None, sst2_accuracy(model, batcher, dev_rows, device=device),
                perplexity(model, wiki_ids, device=device), "", t_acc, p_full)

    # same seed -> same data order for every method; on resume, replay the order and skip ahead
    g = torch.Generator().manual_seed(cfg.seed)
    step, running, n_running = start_step, 0.0, 0
    model.train()
    done = step >= total_steps
    for epoch in range(cfg.epochs):
        if done:
            break
        order = torch.randperm(len(train_rows), generator=g).tolist()
        if (epoch + 1) * steps_per_epoch <= step:
            continue                                   # this epoch was finished before the interruption
        for i in range(step - epoch * steps_per_epoch, steps_per_epoch):
            rows = [train_rows[j] for j in order[i * cfg.batch_size: (i + 1) * cfg.batch_size]]
            b = {k: v.to(device) for k, v in batcher.train_batch(rows).items()}
            with autocast(device):
                loss = training_loss(model, b, cfg, label_ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            running += loss.item()
            n_running += 1

            if step % cfg.eval_every == 0 or step == total_steps:
                dev_acc = sst2_accuracy(model, batcher, dev_rows, device=device)
                ppl = perplexity(model, wiki_ids, device=device) \
                    if (step % cfg.ppl_every == 0 or step == total_steps) else None
                ckpt, t_acc, p_full = "", None, None
                is_ckpt = step % cfg.ckpt_every == 0 or step == total_steps
                if is_ckpt:
                    t_acc, p_full = full_eval()
                    ckpt = os.path.join(ckpt_dir, f"step_{step:05d}.pt")
                    if cfg.save_checkpoints:
                        save_checkpoint(model, cfg, ckpt)
                    else:
                        ckpt = f"(not saved) step_{step:05d}"
                log_row(step, running / n_running, dev_acc, ppl, ckpt, t_acc, p_full)
                running, n_running = 0.0, 0
                model.train()
                if is_ckpt:
                    if cfg.resume and step < total_steps:
                        save_resume_state(resume_file, model, cfg, opt, sched, step, time.time() - t0)
                    sync_to_bucket(run_dir, cfg.bucket)
            if step >= total_steps:
                done = True
                break

    summary = {"run_id": cfg.run_id, "steps": step, "wall_time_s": round(time.time() - t0, 1),
               "peak_mem_gb": round(peak_memory_gb(), 2), "trainable_params": trainable,
               "resumed_from_step": start_step or None}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    # the run is complete: the resume state (about 5 GB for full fine-tuning) is no longer needed
    if os.path.exists(resume_file):
        os.remove(resume_file)
    remove_from_bucket((run_bucket + "/resume/state.pt") if run_bucket else None)
    sync_to_bucket(run_dir, cfg.bucket)
    print(f"[{cfg.run_id}] done: {summary}")
    return run_dir


# ---------------------------------------------------------------------------
# Sanity checks (E0)
# ---------------------------------------------------------------------------

def check_lora_init_and_merge(model_name: str, r: int = 8, device=None) -> dict:
    """LoRA at init = base model; base weights stay frozen after a step; merging is exact."""
    device = device or get_device()
    set_seed(0)
    model, tok = load_model_and_tokenizer(model_name)
    model = model.to(device).eval()
    x = torch.tensor([tok.encode(make_prompt("a gripping , beautifully acted film"))], device=device)
    with torch.no_grad():
        base_logits = model(input_ids=x).logits.float()
    expected = expected_lora_params(model, r)
    attach_lora(model, r, 2 * r)
    model.to(device)
    trainable, _ = count_params(model)
    with torch.no_grad():
        init_diff = (model(input_ids=x).logits.float() - base_logits).abs().max().item()

    # one optimizer step: only LoRA parameters may change
    frozen_before = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    model.train()
    loss = model(input_ids=x, labels=x).loss
    loss.backward(); opt.step()
    frozen_changed = sum(int(not torch.equal(frozen_before[n], p)) for n, p in model.named_parameters()
                         if n in frozen_before)
    b_moved = any(p.abs().sum().item() > 0 for n, p in model.named_parameters() if "lora_B" in n)

    # Merge check in float64 on the CPU: in float32, rounding alone moves Pythia's logits by ~0.01
    # (its activations are large), which would hide whether the merge itself is right.
    model.eval()
    model = model.to("cpu", dtype=torch.float64)
    xc = x.cpu()
    with torch.no_grad():
        lora_logits = model(input_ids=xc).logits
        merge_lora(model)
        merge_diff = (model(input_ids=xc).logits - lora_logits).abs().max().item()
    merge_rel = merge_diff / lora_logits.abs().max().item()
    res = {"trainable": trainable, "expected": expected, "init_max_logit_diff": init_diff,
           "frozen_params_changed": frozen_changed, "lora_B_moved": b_moved,
           "merge_max_logit_diff_fp64": merge_diff, "merge_relative_diff_fp64": merge_rel}
    res["pass"] = (trainable == expected and init_diff < 1e-4 and frozen_changed == 0
                   and b_moved and merge_rel < 1e-8)
    return res


def overfit_test(model_name: str, method: str, lr: float, rank: int = 8, n: int = 64, steps: int = 100,
                 batch_size: int = 16, fake: bool = False, device=None) -> float:
    """Train on n SST-2 examples for `steps` steps; returns accuracy on those same n (should be ~100)."""
    device = device or get_device()
    set_seed(0)
    model, tok = load_model_and_tokenizer(model_name)
    if method == "lora":
        attach_lora(model, rank, 2 * rank)
    model.to(device).train()
    batcher = SST2Batcher(tok, label_token_ids(tok), 128)
    rows = load_sst2_splits(fake=fake)["train"][:n]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    for step in range(steps):
        i = (step * batch_size) % n
        b = {k: v.to(device) for k, v in batcher.train_batch(rows[i: i + batch_size]).items()}
        with autocast(device):
            loss = model(**b).loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    return sst2_accuracy(model, batcher, rows, device=device)


def backup_rule_check(df, threshold_pct: float = 1.0, tolerance: float = 1.0) -> dict:
    """The proposal's rule for switching to MNLI.

    (a) every method can reach the common target T within `tolerance` points;
    (b) full fine-tuning raises full WikiText perplexity by at least `threshold_pct` percent.
    """
    T, picks = select_matched_checkpoints(df, tolerance)
    labels = set(df["label"])
    a_ok = set(picks["label"]) == labels if len(picks) else False
    full = df[(df["method"] == "full")]
    b_vals = []
    for run_id, g in full.groupby("run_id"):
        g = g[g["ppl_full"].notna()].sort_values("step")
        base, last = g.iloc[0]["ppl_full"], g.iloc[-1]["ppl_full"]
        b_vals.append(100 * (last - base) / base)
    b_change = float(np.mean(b_vals)) if b_vals else float("nan")
    b_ok = b_change >= threshold_pct if b_vals else None
    return {"target_T": T, "a_all_methods_matched": a_ok, "b_full_ft_ppl_change_pct": b_change,
            "b_enough_forgetting": b_ok,
            "decision": "keep SST-2" if (a_ok and b_ok) else "rule triggered: see Future Work (MNLI)"}


# ---------------------------------------------------------------------------
# Baselines (E1)
# ---------------------------------------------------------------------------

def majority_accuracy(train_rows, test_rows) -> float:
    """Predict the most common training label for every test sentence."""
    ys = [y for _, y in train_rows]
    majority = max(set(ys), key=ys.count)
    return 100.0 * sum(1 for _, y in test_rows if y == majority) / len(test_rows)


def few_shot_prefix(train_rows, k: int = 4, seed: int = 0) -> str:
    """k fixed training examples (half positive, half negative), formatted like the prompt."""
    rng = random.Random(seed)
    pos = [r for r in train_rows if r[1] == 1]
    neg = [r for r in train_rows if r[1] == 0]
    shots = rng.sample(pos, k // 2) + rng.sample(neg, k - k // 2)
    rng.shuffle(shots)
    return "".join(make_prompt(s) + LABEL_WORDS[y] + "\n\n" for s, y in shots)


@torch.no_grad()
def last_token_features(model, batcher: SST2Batcher, rows, batch_size: int = 64, device=None) -> np.ndarray:
    """Final-layer hidden state at the last prompt token, for every row."""
    device = device or get_device()
    model.eval()
    feats = []
    for i in range(0, len(rows), batch_size):
        b = batcher.eval_batch(rows[i: i + batch_size])
        with autocast(device):
            out = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device),
                        output_hidden_states=True)
        h = out.hidden_states[-1]
        feats.append(h[torch.arange(h.size(0), device=device), b["last"].to(device)].float().cpu().numpy())
    return np.concatenate(feats)


def frozen_probe_accuracy(model, batcher, data, device=None, max_train: Optional[int] = None,
                          Cs=(0.01, 0.1, 1.0, 10.0)):
    """Logistic regression on frozen features; C chosen on dev. Returns (test_acc, best_C, dev_acc)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    train = data["train"][:max_train] if max_train else data["train"]
    Xtr = last_token_features(model, batcher, train, device=device)
    Xdv = last_token_features(model, batcher, data["dev"], device=device)
    Xte = last_token_features(model, batcher, data["test"], device=device)
    ytr = np.array([y for _, y in train]); ydv = np.array([y for _, y in data["dev"]])
    yte = np.array([y for _, y in data["test"]])
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xdv, Xte = scaler.transform(Xtr), scaler.transform(Xdv), scaler.transform(Xte)
    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
        acc = 100.0 * clf.score(Xdv, ydv)
        if best is None or acc > best[1]:
            best = (C, acc, clf)
    C, dev_acc, clf = best
    return 100.0 * clf.score(Xte, yte), C, dev_acc


# ---------------------------------------------------------------------------
# Analysis (E4)
# ---------------------------------------------------------------------------

def load_metrics(runs_root: str):
    """All runs' metrics.csv files as one pandas DataFrame (adds a 'label' column per method)."""
    import pandas as pd
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(runs_root, "*", "metrics.csv")))]
    if not frames:
        raise FileNotFoundError(f"no metrics.csv under {runs_root}")
    df = pd.concat(frames, ignore_index=True)
    df["label"] = np.where(df["method"] == "full", "Full fine-tuning", "LoRA r=" + df["rank"].astype(str))
    df["label_lr"] = df["label"] + ", lr=" + df["lr"].map(lambda x: f"{x:.0e}")   # for the lr sweep
    return df


def checkpoint_rows(df):
    """Rows logged at checkpoint steps (they carry test_acc and ppl_full), excluding step 0."""
    return df[df["test_acc"].notna() & (df["step"] > 0)]


def select_matched_checkpoints(df, tolerance: float = 1.0, group: str = "label",
                               T: Optional[float] = None):
    """Common target T = lowest of the groups' best dev accuracies (each averaged over seeds).
    A group is a method (group="label") or, for the lr sweep, a method + learning rate
    (group="label_lr"). Pass T to use a fixed target instead.

    For each run, pick the EARLIEST saved checkpoint whose dev accuracy is within `tolerance`
    points of T (i.e. >= T - tolerance). Returns (T, DataFrame with one row per run).
    """
    import pandas as pd
    ck = checkpoint_rows(df)
    if T is None:
        best_per_run = ck.groupby([group, "run_id"])["dev_acc"].max()
        T = best_per_run.groupby(group).mean().min()
    picks = []
    for run_id, g in ck.sort_values("step").groupby("run_id"):
        ok = g[g["dev_acc"] >= T - tolerance]
        if len(ok):
            picks.append(ok.iloc[0])
        else:
            print(f"warning: {run_id} never reaches T - {tolerance}; report it as unmatched")
    return T, pd.DataFrame(picks)


def final_checkpoints(df):
    import pandas as pd
    ck = checkpoint_rows(df)
    return pd.DataFrame([g.sort_values("step").iloc[-1] for _, g in ck.groupby("run_id")])


_STYLES = ["-", "--", ":", "-."]


def _method_colors(df):
    order = sorted(df["label"].unique(), key=lambda l: (l != "Full fine-tuning", len(l), l))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    return {l: palette[i % len(palette)] for i, l in enumerate(order)}


def _seed_of(run_id: str) -> str:
    return run_id.rsplit("_s", 1)[-1] if "_s" in run_id else "1"


def _seed_style(run_id: str) -> str:
    return _STYLES[(int(_seed_of(run_id)) - 1) % len(_STYLES)]


def plot_training_curves(df, path: str):
    """Dev accuracy and subset perplexity against step; one colour per method, line style per seed."""
    import matplotlib.pyplot as plt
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
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_learning_vs_forgetting(df, path: str):
    """Dev accuracy (x) against subset perplexity on a log scale (y), one line per run.
    The dashed line is the base model's perplexity."""
    import matplotlib.pyplot as plt
    colors = _method_colors(df)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    base_vals = []
    for run_id, r in df[df["ppl_subset"].notna()].sort_values("step").groupby("run_id"):
        base_vals.append(r[r["step"] == 0]["ppl_subset"].iloc[0])
        label = r["label"].iloc[0]
        ax.plot(r["dev_acc"], r["ppl_subset"], color=colors[label],
                linestyle=_seed_style(run_id), marker="o", ms=3, label=f"{label} (seed {_seed_of(run_id)})")
    if base_vals:
        ax.axhline(float(np.mean(base_vals)), color="grey", lw=0.8, ls="--", label="base model")
    ax.set_yscale("log")
    ax.set_xlabel("SST-2 dev accuracy (%)")
    ax.set_ylabel("WikiText-103 perplexity (log scale)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def results_table(df, picks, runs_root: Optional[str] = None, group: str = "label"):
    """One row per run: step, dev/test accuracy, full perplexity, and forgetting as the increase in
    mean loss per token (nats) over the base model, delta_nll = ln(ppl) - ln(ppl_base); the
    perplexity ratio is exp(delta_nll). Also training time and peak memory (summary.json) and the
    GPU and precision used (config.json; runs started before this was recorded show '?')."""
    import pandas as pd
    base = df[df["step"] == 0].groupby("run_id")["ppl_full"].first()
    out = []
    for _, r in picks.iterrows():
        summ, conf = {}, {}
        if runs_root:
            for name, d in (("summary.json", summ), ("config.json", conf)):
                path = os.path.join(runs_root, r["run_id"], name)
                if os.path.exists(path):
                    with open(path) as f:
                        d.update(json.load(f))
        b = base[r["run_id"]]
        out.append({"method": r[group], "run_id": r["run_id"], "step": int(r["step"]),
                    "dev_acc": r["dev_acc"], "test_acc": r["test_acc"], "ppl_full": r["ppl_full"],
                    "nll_full": math.log(r["ppl_full"]),
                    "delta_nll": math.log(r["ppl_full"]) - math.log(b),
                    "ppl_ratio": r["ppl_full"] / b,
                    "train_time_min": round(summ.get("wall_time_s", float("nan")) / 60, 1),
                    "peak_mem_gb": summ.get("peak_mem_gb", float("nan")),
                    "gpu": conf.get("gpu", "?"), "precision": conf.get("amp_dtype", "?")})
    return pd.DataFrame(out)


def summarize_over_seeds(table):
    """Mean and standard deviation per method (std is NaN with one seed)."""
    cols = ["dev_acc", "test_acc", "ppl_full", "nll_full", "delta_nll", "train_time_min", "peak_mem_gb"]
    g = table.groupby("method")[cols]
    return g.mean().round(2).join(g.std().round(2), rsuffix="_std").join(table.groupby("method").size().rename("n_seeds"))


def run_config_from_dir(run_dir: str) -> RunConfig:
    with open(os.path.join(run_dir, "config.json")) as f:
        c = json.load(f)
    keep = {k: c[k] for k in RunConfig.__dataclass_fields__ if k in c}
    return RunConfig(**keep)
