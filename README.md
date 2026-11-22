# LoRA vs. full fine-tuning on Pythia: milestone code (E0 to E4)

| File | What it does | Who runs it | GPU time on an L4 |
|---|---|---|---|
| `lora_project.py` | All shared code: our LoRA module, training loop, evaluation, baselines, analysis | imported by every notebook | – |
| `1_sanity_baselines_pilot.ipynb` | E0 sanity checks, E1 baselines, E2 pilot on Pythia-160M | one person, once | about 30–45 min |
| `2_train_run.ipynb` | E3: one Pythia-410M run (set `RUN` to `full`, `lora8` or `lora64`) | each teammate, one run each, in parallel | about 30–60 min per run |
| `3_analysis.ipynb` | E4: matched checkpoints, results table, figures, backup-rule decision | anyone, after all runs finish | none (CPU is fine) |

GPU times are estimates; notebook 1 prints the real time per step.

**Where things live:** code and notebooks in **GitHub**; outputs and checkpoints in a **Cloud Storage bucket**
(checkpoints are about 0.8 GB each for full fine-tuning, far too big for GitHub). Each notebook's first
cell clones the repo to get `lora_project.py`, and copies outputs to and from the bucket.

---

## Part A. Create the bucket (one person, once)

1. Open the [Google Cloud console](https://console.cloud.google.com) and select the project that has your
   course credits (project picker at the top).
2. Go to **Cloud Storage > Buckets > Create**.
   * **Name:** globally unique, lowercase, e.g. `coms4705-lora-<your-uni>`.
   * **Location type:** Region. Pick the same region your Colab runtimes will use (e.g. `us-central1`);
     same-region copies are faster and avoid transfer charges.
   * **Storage class:** Standard. **Access control:** Uniform. Keep **public access prevention** on.
   * Click **Create**.

   Or, from Cloud Shell (the `>_` icon in the console):
   ```bash
   gcloud storage buckets create gs://coms4705-lora-<your-uni> --location=us-central1 --uniform-bucket-level-access
   ```
3. **Give teammates access** (skip if they are already Owners or Editors of the project): open the bucket >
   **Permissions > Grant access**, add each teammate's Google account email, role **Storage Object Admin**.
4. **Set a budget alert:** **Billing > Budgets & alerts > Create budget** for the credit amount, so nobody
   is surprised. Stop or delete Colab runtimes when they are not training.

The notebooks create this layout inside the bucket automatically:
```
gs://<bucket>/outputs/
    sst2_dev_indices.json   baselines.json   four_shot_prefix.txt   pilot_curves.png
    pilot/<run_id>/...                         (notebook 1)
    runs/<run_id>/metrics.csv, config.json, summary.json, checkpoints/step_XXXXX.pt   (notebook 2)
    figures/, results_table.csv, matched_checkpoints.csv, final_checkpoints.csv       (notebook 3)
```

## Part B. Create the GitHub repo and upload the code (one person, once)

1. On GitHub: **+ (top right) > New repository**. Name it, e.g. `coms4705-lora-vs-full-ft`, choose
   **Private**, and do **not** add a README, .gitignore or license (we have our own). Click **Create repository**.
2. **Upload the files.** Either:
   * **In the browser:** on the new repo's page click **uploading an existing file**, drag in
     `lora_project.py`, the three notebooks and `README.md`, then **Commit changes**. Then add the
     `.gitignore`: **Add file > Create new file**, name it `.gitignore`, paste its contents (below), commit.
     (Files starting with a dot are hidden on Mac and are easy to miss when dragging.)
   * **Or with Git**, from the unzipped folder:
     ```bash
     cd lora_colab
     git init
     git add .
     git commit -m "Milestone code: LoRA module, training loop, notebooks"
     git branch -M main
     git remote add origin https://github.com/<user>/coms4705-lora-vs-full-ft.git
     git push -u origin main
     ```
   `.gitignore` contents:
   ```
   outputs/
   *.pt
   __pycache__/
   .ipynb_checkpoints/
   ```
3. **Add teammates:** repo **Settings > Collaborators > Add people**; each teammate accepts the email invite.

## Part C. Each teammate: a GitHub token (private repo only)

A Colab runtime needs a token to clone a private repo.

1. GitHub > your profile picture > **Settings > Developer settings > Personal access tokens >
   Fine-grained tokens > Generate new token**.
2. **Repository access:** Only select repositories > your project repo. **Permissions:** Contents: **Read-only**.
   **Expiration:** after the final report (e.g. Dec 31). Generate and copy the token.
3. Store it where the notebook can read it:
   * **Regular Colab:** the **key icon (Secrets)** in the left sidebar > Add new secret > name `GITHUB_TOKEN`,
     paste the token, and switch on **Notebook access**.
   * **Colab Enterprise** (or if there is no Secrets panel): do nothing now; the setup cell asks for the
     token in a hidden prompt.

Never paste the token into a notebook cell: notebooks get committed to GitHub. The setup cell also removes
the token from the cloned repo's settings after cloning.

## Part D. Open and run a notebook (everyone)

**Regular Colab**
1. **File > Open notebook > GitHub** tab. Tick **Include private repos** (authorize Colab the first time),
   pick the repo and the notebook.
2. **Runtime > Change runtime type > GPU** (L4 if offered; a T4 works but is slower).
3. In the first cell set `REPO_URL`, `BUCKET` and `PRIVATE_REPO`, then **Runtime > Run all**.
   Approve the Google sign-in pop-up (it gives the notebook access to the bucket).

**Colab Enterprise (Vertex AI)**
1. In the console: **Vertex AI > Colab Enterprise**. Under **Runtime templates**, create one with machine
   type `g2-standard-4` (1 x NVIDIA L4) in the same region as the bucket.
2. **Import** the notebook. Uploading the `.ipynb` file from your computer always works.
3. Connect to a runtime from your template, set `REPO_URL`, `BUCKET` and `PRIVATE_REPO` in the first cell,
   and run all. Enter the GitHub token when asked. No bucket sign-in is needed.
4. If a cell fails with `403` or `AccessDenied` on the bucket, the runtime's account lacks access: grant it
   **Storage Object Admin** on the bucket (Part A, step 3).

The setup cell prints the commit it is using, e.g. `code: /content/coms4705-lora-vs-full-ft @ 3f2a9c1`;
the commit is also saved in every run's `config.json`, so each result can be traced to the exact code.

## Part E. Changing code

* **`lora_project.py`:** edit it on GitHub (pencil icon) or locally and push. Then rerun a notebook's
  first cell: it pulls the latest commit and reloads the module.
* **A notebook:** in regular Colab use **File > Save a copy in GitHub** (choose the repo and branch, write a
  commit message). In Colab Enterprise, **download** the `.ipynb` and upload it to the repo.
  Saving a notebook overwrites the version on GitHub without merging, so agree who edits which notebook,
  and save executed copies under their own names (e.g. `2_train_run_full_s1.ipynb`).
* **Test without a GPU:** set `TINY_TEST = True` and `STORAGE = "local"`. It uses a tiny random model and
  synthetic data and finishes in a few minutes. Every notebook was run end to end this way before delivery;
  the real Pythia runs have not been run yet.

---

## Running order

1. **Notebook 1, once.** Every check prints `PASS`; an assertion stops the notebook if something is wrong.
   It saves the shared SST-2 dev split and `baselines.json` to the bucket.
2. **Notebook 2, three sessions in parallel:** `RUN = "full"`, `"lora8"`, `"lora64"`, all with `SEED = 1`.
   Every 200 steps each run logs dev accuracy, test accuracy and full WikiText-103 perplexity, saves a
   checkpoint, and copies everything to the bucket.
3. **Notebook 3** once all three runs are done. It writes `results_table.csv`, a LaTeX table for the
   milestone, `figures/training_curves.png`, `figures/learning_vs_forgetting.png` and the backup-rule decision.

After the milestone, rerun notebook 2 with `SEED = 2` and `SEED = 3`; notebook 3 then reports means and
standard deviations automatically.

## Settings used (state these in the milestone)

* Models: `EleutherAI/pythia-160m` (pilot) and `EleutherAI/pythia-410m`, revision `step143000`.
* Prompt: `Review: {sentence}\nSentiment:`; target ` positive` / ` negative` (one token each);
  loss only on the label token; accuracy = higher logit of the two label tokens.
* LoRA: our own module on the four linear layers of every block (`attention.query_key_value`,
  `attention.dense`, `mlp.dense_h_to_4h`, `mlp.dense_4h_to_h`); A Kaiming-uniform, B zero;
  alpha = 2r (16 at r=8, 128 at r=64). Everything else frozen. Full fine-tuning updates all weights.
* Training: AdamW (0.9, 0.999), weight decay 0, batch 32, max 128 tokens, 1 epoch (~2,040 steps),
  100 warmup steps then linear decay, bf16 autocast, gradient clipping 1.0, seed 1.
  Learning rates: 2e-5 (full), 2e-4 (LoRA); not tuned yet.
* Data: SST-2 train minus 2,000 held-out dev sentences (seed 0); the official 872-sentence validation
  set is our test set.
* Perplexity: WikiText-103 test set, 1,024-token windows, stride 512, each token scored once;
  `ppl_subset` = first 50,000 tokens (for frequent monitoring).
* Matching: target T = lowest of the methods' best dev accuracies; per run, the earliest checkpoint with
  dev accuracy within 1 point of T.

## What we wrote vs. what we used (for the milestone's Approach section)

Written for this project (AI-assisted, which the course allows): the LoRA module and merging, the training
loop, prompt formatting and label-token scoring, sliding-window perplexity, baselines, matched-checkpoint
selection and plots. Libraries used: PyTorch, Hugging Face `transformers` (model and tokenizer loading
only), `datasets`, scikit-learn (logistic regression for the frozen-feature probe), pandas, matplotlib.
We do not use `peft`.

## If something goes wrong

* **`git clone` fails with "Authentication failed" or "not found":** the token is missing, expired or not
  scoped to this repo (Part C), or `REPO_URL` has a typo. A private repo always looks "not found" without a token.
* **"Label word ... is 2 tokens":** change `LABEL_WORDS` in `lora_project.py` (e.g. to ` good` / ` bad`)
  and say so in the write-up.
* **Dataset not found:** the code tries `nyu-mll/glue` then `glue`, and `Salesforce/wikitext` then `wikitext`.
* **Out of GPU memory:** use a bigger GPU, or set `batch_size=16` in the `RunConfig` cell (and report it).
* **Runtime disconnected mid-run:** rerun notebook 2 from the top; the run restarts from step 0.
* **Overfit test fails:** a method that cannot learn 64 examples in 100 steps means a training bug;
  do not start the 410M runs until it passes.
