# LoRA vs. full fine-tuning on Pythia: milestone code (E0 to E4)

| File | What it does | Who runs it | GPU time on an L4 |
|---|---|---|---|
| `lora_project.py` | All shared code: our LoRA module, training loop, evaluation, baselines, analysis | imported by every notebook | – |
| `1_sanity_baselines_pilot.ipynb` | E0 sanity checks, E1 baselines, E2 pilot on Pythia-160M | one person, once | about 30–45 min |
| `2_train_run.ipynb` | E3: one Pythia-410M run (set `RUN` to `full`, `lora8` or `lora64`) | each teammate, one run each, in parallel | about 30–60 min per run |
| `3_analysis.ipynb` | E4: matched checkpoints, results table, figures, backup-rule decision | anyone, after all runs finish | none (CPU is fine) |
| `train_cli.py` | E3 from the command line, for a GCP VM (Part F) | instead of notebook 2 on a VM | same as notebook 2 |
| `requirements.txt` | Python packages besides PyTorch | – | – |

GPU times are estimates; notebook 1 prints the real time per step.

**Where to run what (GPUs are scarce, credits are $100):**

| Work | Where | Why |
|---|---|---|
| Debugging, `TINY_TEST`, `DEBUG_SUBSET` | free Colab GPU, or your own computer (a Mac's GPU is used automatically) | costs nothing |
| Notebook 1 (sanity checks, baselines, pilot) | free Colab T4 is enough | small models, short runs |
| E3 runs on Pythia-410M | **GCP Spot VM** with an L4 (Part F; set up and tested) | fastest (~15 min per LoRA run), cheap, and runs resume after a shutdown |
| Notebook 3 (analysis) | anywhere, no GPU | reads metrics only |

**Interrupted runs resume.** Every 200 steps a run saves its full training state to the bucket. If the
machine stops (Spot shutdown, disconnect), rerun the same notebook or command: it continues from the last
saved step and gives exactly the same results as an uninterrupted run (tested). A finished run is skipped.

**Where things live:** code and notebooks in **GitHub**; outputs and checkpoints in a **Cloud Storage bucket**
(checkpoints are about 0.8 GB each for full fine-tuning, far too big for GitHub). Each notebook's first
cell clones the repo to get `lora_project.py`, and copies outputs to and from the bucket.

---

## Part A. Create the bucket (one person, once)

Our bucket is **`gs://coms4705-lora-vs-full-ft`** (already filled in everywhere). For reference, it was created
with these settings; a replacement bucket should use the same ones.

1. Open the [Google Cloud console](https://console.cloud.google.com) and select the project that has your
   course credits (project picker at the top).
2. Go to **Cloud Storage > Buckets > Create**.
   * **Location type:** **Multi-region, US**, so any US GPU region (or free Colab) reaches it equally well.
   * **Storage class:** Standard. **Access control:** Uniform. Keep **public access prevention** on.
   * **Protect object data:** soft delete **off**, object versioning **off**, no retention policy (a
     retention policy would stop runs from overwriting their resume file), Google-managed encryption.
   * No cross-bucket replication.
3. **Give teammates access** (skip if they are already Owners or Editors of the project): open the bucket >
   **Permissions > Grant access**, add each teammate's Google account email, role **Storage Object Admin**.
4. **Set a budget alert:** **Billing > Budgets & alerts > Create budget** for the credit amount, so nobody
   is surprised. Stop or delete Colab runtimes when they are not training.

The notebooks create this layout inside the bucket automatically:
```
gs://coms4705-lora-vs-full-ft/outputs/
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
     git remote add origin https://github.com/alinazhao4/coms4705-lora-vs-full-ft.git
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

## Part F. Run the 410M runs on a GCP Spot VM (what worked for seed 1)

**Why the setup looks like this.** Our project sits under Columbia's Google Cloud organization, whose policy
`compute.vmExternalIpAccess` is `denyAll`: no VM (and no Colab Enterprise runtime) may have an external IP.
That is why the first VM attempt failed (no public IP, so no normal SSH and no internet). The workaround:

| Without an external IP, a VM can't... | Fix (already set up) |
|---|---|
| reach GitHub, PyPI, Hugging Face | **Cloud NAT** routers in us-central1, us-west1, us-east1, us-west4, us-east4 (outgoing traffic only) |
| reach the bucket | **Private Google Access** on the `default` subnet in those regions |
| be reached by SSH | **IAP tunnel**: firewall rule `allow-iap-ssh` (35.235.240.0/20, tcp:22) + role **IAP-secured Tunnel User** for each of us (granted by the project owner) |

**Quota:** the project allows **1 GPU at a time** (GPUs all regions = 1; 1 preemptible L4 and 1 preemptible
T4 per region). So one VM, and runs go one after another on it. To run on three VMs in parallel, see F4
(needs a quota increase first).

**Speed (seed 1, Spot L4 in us-central1-a):** a LoRA run took about 15 minutes (~0.3 s/step). Full fine-tuning is
slower per step. A Spot L4 costs roughly $0.20-0.45/hour.

All commands below run in **Cloud Shell** (console, `>_` icon top right), unless marked *on the VM*.
`PROJECT=nlp-group-project-515518` throughout.

### F1. Seeds 2 and 3: restart the existing VM (the usual case)

The VM `lora-vm` (zone **us-central1-a**, L4) is **stopped**, with the repo, packages and fixes still installed.

1. **Start it** (if it says there is no capacity, see F3):
   ```bash
   gcloud compute instances start lora-vm --zone=us-central1-a --project=nlp-group-project-515518
   ```
2. **Connect** (wait a minute after starting). Either click **SSH** next to `lora-vm` in **Compute Engine >
   VM instances**, or from Cloud Shell:
   ```bash
   gcloud compute ssh lora-vm --zone=us-central1-a --project=nlp-group-project-515518 --tunnel-through-iap
   ```
3. *On the VM:* **get the latest code.** Enter the token in a hidden prompt (paste with **Ctrl+Shift+V** or
   right-click > Paste; the length printed should be about 93):
   ```bash
   cd ~/coms4705-lora-vs-full-ft
   read -s -p "GitHub token: " GHT; echo; echo "length: ${#GHT}"
   git pull https://x-access-token:$GHT@github.com/alinazhao4/coms4705-lora-vs-full-ft.git main
   unset GHT
   ```
4. *On the VM:* **start the runs inside tmux.** With 1 GPU they go one after another, all six in one loop:
   ```bash
   tmux new -s seeds
   for s in 2 3; do for r in full lora8 lora64; do
     python3 train_cli.py --run $r --seed $s --bucket gs://coms4705-lora-vs-full-ft
   done; done
   ```
   * **Agree with the team first** that nobody runs seeds 2/3 on Colab at the same time.
   * Wait until you see the `step 0` and `step 100` lines of the first run, then leave tmux (see F2).
   * `train_cli.py` does not print `bucket access OK` (only the notebooks do). To check that uploads work, look
     for `outputs/runs/410m_full_s2/` in the bucket after its step 200.
5. **Check progress from Cloud Shell** (no SSH needed); the latest step out of 2042:
   ```bash
   gcloud storage cat gs://coms4705-lora-vs-full-ft/outputs/runs/410m_full_s2/metrics.csv | cut -d, -f7 | tail -1
   ```
   A run is finished when its folder has `summary.json` (and no `resume/` folder).
6. **If Google stops the Spot VM mid-run** (the step count stops moving and `gcloud compute instances list`
   shows `TERMINATED`): start it again (step 1), connect, and rerun the same loop in a new tmux session.
   Finished runs are skipped and the interrupted one resumes from its last checkpoint.
7. **When all six runs have `summary.json`:** stop the VM (*on the VM* `sudo shutdown -h now`, or
   `gcloud compute instances stop lora-vm --zone=us-central1-a --project=nlp-group-project-515518`), then run
   notebook 3. `gcloud compute ...` commands fail *on the VM* (it may only use the bucket); run them in Cloud Shell.

### F2. tmux in one minute

tmux keeps the training running on the VM after you disconnect.
* **Leave without stopping it:** just close the SSH tab. That is always safe.
  (Detaching with **Ctrl-b** then **d** works in the console's SSH window. In Cloud Shell, which runs its own
  tmux, press **Ctrl-b** twice, then **d**; a single Ctrl-b detaches Cloud Shell instead and shows "Your
  session was transferred to another browser tab", which is harmless.)
* **Look at it again:** connect, then `tmux attach -t seeds`. If you get "sessions should be nested with care",
  you are already inside it.
* **Never** press Ctrl-c or type `exit` inside the tmux window: that stops the training.

### F3. Create a new VM (if `lora-vm` was deleted, or its zone has no capacity)

1. **Delete the old one** if it exists (quota is 1 GPU):
   `gcloud compute instances delete lora-vm --zone=us-central1-a --project=nlp-group-project-515518`
2. **Create a Spot VM, trying zones until one has an L4 (or a T4):**
   ```bash
   PROJECT=nlp-group-project-515518
   FAMILY=pytorch-2-9-cu129-ubuntu-2204-nvidia-580
   COMMON="--project=$PROJECT --provisioning-model=SPOT --instance-termination-action=STOP --no-address \
     --image-project=deeplearning-platform-release --image-family=$FAMILY --boot-disk-size=100GB --scopes=storage-rw"
   for ZONE in us-central1-a us-central1-b us-central1-c us-west1-a us-west1-b us-east1-c us-east1-d us-west4-a us-east4-a us-east4-c; do
     gcloud compute instances create lora-vm --zone=$ZONE --machine-type=g2-standard-4 $COMMON \
       && echo "CREATED L4 IN $ZONE" && break
     gcloud compute instances create lora-vm --zone=$ZONE --machine-type=n1-standard-4 \
       --accelerator=type=nvidia-tesla-t4,count=1 $COMMON \
       && echo "CREATED T4 IN $ZONE" && break
   done
   ```
   * "not enough resources": no stock in that zone; the loop moves on. If every zone fails, try later.
   * "image family not found": list current ones with
     `gcloud compute images list --project=deeplearning-platform-release --no-standard-images --filter="family~pytorch AND family~cu" --format="value(family)" | sort -u`
     and use the `ubuntu-2204` one.
   * Note the zone it prints, and use it instead of `us-central1-a` everywhere in F1.
   * Only these 5 regions have NAT. For another region, first run (with `REGION=` set):
     `gcloud compute networks subnets update default --project=$PROJECT --region=$REGION --enable-private-ip-google-access`,
     `gcloud compute routers create nat-router-$REGION --project=$PROJECT --network=default --region=$REGION`, and
     `gcloud compute routers nats create nat-config --project=$PROJECT --router=nat-router-$REGION --region=$REGION --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges`.
3. **Connect** (F1 step 2, with the new zone).
4. *On the VM:* **one-time setup:**
   ```bash
   nvidia-smi                                    # lists the GPU
   read -s -p "GitHub token: " GHT; echo; echo "length: ${#GHT}"
   git clone https://x-access-token:$GHT@github.com/alinazhao4/coms4705-lora-vs-full-ft.git
   cd coms4705-lora-vs-full-ft
   git remote set-url origin https://github.com/alinazhao4/coms4705-lora-vs-full-ft.git   # removes the token
   unset GHT
   pip install -r requirements.txt
   sudo python3 -m pip uninstall -y torchaudio   # the image's torchaudio is broken and crashes transformers
   python3 -c "import torch; from transformers import GPTNeoXForCausalLM; print(torch.__version__, torch.cuda.is_available())"
   ```
   The last line must end in `True`. Then continue with F1 step 4.

### F4. Three VMs in parallel (ONLY if the GPU quota is raised to 3)

Right now the project allows **one GPU at a time**, so this section does not work yet. Use it only after a
quota increase is approved. Otherwise use F1 (one VM, all six runs, about 2 hours).

1. **Request the quota** (one person): **IAM & Admin > Quotas & system limits**, search `GPUs (all regions)`,
   tick it, **Edit quotas**, new value **3**, reason e.g. "course project, 3 parallel fine-tuning runs".
   Check that it was approved (the limit should read 3.0):
   ```bash
   gcloud compute project-info describe --project=nlp-group-project-515518 --flatten=quotas \
     --format="value(quotas.metric,quotas.limit,quotas.usage)" | grep GPUS_ALL_REGIONS
   ```
2. **Make sure all three of us have the SSH role.** The project owner runs this once (or grants
   **IAP-secured Tunnel User** in **IAM & Admin > IAM**):
   ```bash
   for U in lz3153@columbia.edu qw2502@columbia.edu sx2449@columbia.edu; do
     gcloud projects add-iam-policy-binding nlp-group-project-515518 \
       --member=user:$U --role=roles/iap.tunnelResourceAccessor --condition=None
   done
   ```
3. **Split by run, one VM per person, each in a DIFFERENT region** (each region allows only 1 Spot L4/T4).
   Each person runs only their own run, for both seeds, so no run is ever started in two places:

   | Person | VM name | Region (has NAT) | Runs |
   |---|---|---|---|
   | Lejia | `lora-vm` (the existing one) | us-central1 | `full` seeds 2, 3 (the slowest, on the VM that is already set up) |
   | Qi | `lora-vm-qw` | us-west1 | `lora8` seeds 2, 3 |
   | Shiyuan | `lora-vm-sx` | us-east1 | `lora64` seeds 2, 3 |

   If a region has no stock, use us-west4 or us-east4 instead, as long as no two VMs share a region.
4. **Lejia:** follow F1 steps 1-3, then run only the full runs:
   ```bash
   tmux new -s seeds
   for s in 2 3; do python3 train_cli.py --run full --seed $s --bucket gs://coms4705-lora-vs-full-ft; done
   ```
5. **Qi and Shiyuan: create your own VM** in Cloud Shell. Set your name and region first:
   ```bash
   PROJECT=nlp-group-project-515518
   NAME=lora-vm-qw                                         # or lora-vm-sx
   ZONES="us-west1-a us-west1-b us-west1-c"                # Shiyuan: "us-east1-b us-east1-c us-east1-d"
   FAMILY=pytorch-2-9-cu129-ubuntu-2204-nvidia-580
   COMMON="--project=$PROJECT --provisioning-model=SPOT --instance-termination-action=STOP --no-address \
     --image-project=deeplearning-platform-release --image-family=$FAMILY --boot-disk-size=100GB --scopes=storage-rw"
   for ZONE in $ZONES; do
     gcloud compute instances create $NAME --zone=$ZONE --machine-type=g2-standard-4 $COMMON \
       && echo "CREATED L4 IN $ZONE" && break
     gcloud compute instances create $NAME --zone=$ZONE --machine-type=n1-standard-4 \
       --accelerator=type=nvidia-tesla-t4,count=1 $COMMON \
       && echo "CREATED T4 IN $ZONE" && break
   done
   ```
   Then connect (`gcloud compute ssh $NAME --zone=YOUR_ZONE --project=$PROJECT --tunnel-through-iap`, or the
   **SSH** button), do the one-time setup in F3 step 4, and run only your own run:
   ```bash
   tmux new -s seeds
   for s in 2 3; do python3 train_cli.py --run lora8 --seed $s --bucket gs://coms4705-lora-vs-full-ft; done   # Shiyuan: --run lora64
   ```
6. **Everything else is as in F1:** check progress in the bucket (F1 step 5), rerun the same loop if Google stops
   your VM (finished runs are skipped, the interrupted one resumes), and **stop your own VM when your two runs
   have `summary.json`**. In every command, use your VM's name and zone instead of `lora-vm` / `us-central1-a`.
7. **When all six runs are done**, one person runs notebook 3.

### F5. Cleaning up at the end of the project

Delete every VM (`gcloud compute instances list --project=nlp-group-project-515518` shows them all; with
F4 there are three), then the NAT routers:
```bash
gcloud compute instances delete lora-vm --zone=us-central1-a --project=nlp-group-project-515518
for R in us-central1 us-west1 us-east1 us-west4; do
  gcloud compute routers delete nat-router-$R --region=$R --project=nlp-group-project-515518 --quiet
done
gcloud compute routers delete nat-router --region=us-east4 --project=nlp-group-project-515518 --quiet
```
A stopped VM still pays for its 100 GB disk (about $0.30/day); the NAT routers cost almost nothing while idle.

**Debugging before spending credits:** on your own computer (Mac GPUs work automatically) or a free Colab GPU:
```bash
pip install torch -r requirements.txt
python train_cli.py --run lora8 --model EleutherAI/pythia-160m --debug-subset 512 --max-steps 50 --out ./debug_out
```
In a notebook, set `DEBUG_SUBSET = 512` in notebook 2 instead. Debug runs are saved under `outputs/debug/`
with `_debug512` added to their name, so they never block or mix with the real runs in `outputs/runs/`.
You only need a debug run before your first real run on a new setup (new Colab session or VM), after
changing code, or after a crash; notebook 1's pilot already tested the training code on a real model.

---

## Running order

1. **Notebook 1, once.** Every check prints `PASS`; an assertion stops the notebook if something is wrong.
   It saves the shared SST-2 dev split and `baselines.json` to the bucket.
2. **The three 410M runs:** on the Spot VM with `train_cli.py` (Part F), or with notebook 2 in three
   sessions: `RUN = "full"`, `"lora8"`, `"lora64"`, all with `SEED = 1`.
   **Agree who runs which `RUN`/`SEED` first:** each run writes only to its own folder in the bucket, so
   different runs never interfere, but two sessions running the *same* run at once would.
   Every 200 steps each run logs dev accuracy, test accuracy and full WikiText-103 perplexity, saves a
   checkpoint, and copies everything to the bucket.
3. **Notebook 3** once all three runs are done (running it earlier is safe: it only uploads its own figures and tables). It writes `results_table.csv`, a LaTeX table for the
   milestone, `figures/training_curves.png`, `figures/learning_vs_forgetting.png` and the backup-rule decision.

Without a notebook runtime, `nb3_analysis_cloudshell.py` does the same as notebook 3 with pandas and
matplotlib only (no torch), e.g. in Cloud Shell, on local copies of `outputs/runs/` and `baselines.json`.

After the milestone, run seeds 2 and 3: on the VM with the loop in Part F1 (all six runs, about 2 hours), or with
notebook 2 and `SEED = 2` / `SEED = 3`. Notebook 3 then reports means and standard deviations automatically.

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
* **`CANNOT WRITE TO gs://...` at setup, or an upload `FAILED` later:** do not close the runtime; outputs are
  still in `lora_work/outputs` on it. Read the error: `403`/`AccessDenied` = grant your account Storage
  Object Admin on the bucket; a sign-in error = run `from google.colab import auth; auth.authenticate_user()`;
  `404` = typo in `BUCKET`. Then retry: `lp.push_outputs(OUT, OUT_BUCKET, [...the files...])` (notebooks 1, 3)
  or `lp.sync_to_bucket(run_dir, cfg.bucket)` (notebook 2), and check with
  `!gcloud storage ls -r gs://coms4705-lora-vs-full-ft/outputs`. Last resort before the runtime stops: zip
  the outputs (`!cd /content/lora_work && zip -r outputs.zip outputs -x "*.pt"`) and download them, or copy
  them to Google Drive, then upload to the bucket in the console.
* **"nothing in gs://... yet":** normal on a first run; the folder appears once something is uploaded.
* **"Label word ... is 2 tokens":** change `LABEL_WORDS` in `lora_project.py` (e.g. to ` good` / ` bad`)
  and say so in the write-up.
* **Dataset not found:** the code tries `nyu-mll/glue` then `glue`, and `Salesforce/wikitext` then `wikitext`.
* **Out of GPU memory:** use a bigger GPU, or set `batch_size=16` in the `RunConfig` cell (and report it).
* **Runtime disconnected or Spot VM stopped mid-run:** rerun the same notebook or command; it resumes from
  the last checkpoint step. Look for `RESUMING from step ...` in the output.
* **A run says "already finished":** it completed earlier. Use `--overwrite` (or `overwrite=True`) only
  if you really want to redo it.
* **Overfit test fails:** a method that cannot learn 64 examples in 100 steps means a training bug;
  do not start the 410M runs until it passes.

---

## After the milestone: learning-rate sweep, forgetting decomposition and RQ2

New files: `lr_sweep_analysis.py`, `rq2.py`. Changed: `train_cli.py` (`--sweep`), `lora_project.py`
(run names can carry the lr; matching can group by method + lr). Main runs and notebook 3 are unchanged.

**1. Learning-rate sweep (seed 1, on the VM, in tmux).** `--sweep` puts the lr in the run name
(e.g. `410m_lora64_lr2e-05_s1`) and saves under `outputs/lr_sweep/`, so it never touches the main runs.
Full fine-tuning sweep runs save no checkpoints (only metrics are needed); LoRA ones do.
```bash
for c in "lora64 2e-5" "lora64 5e-5" "lora64 1e-4" "lora8 2e-5" "lora8 1e-4" "full 1e-5" "full 5e-6"; do
  set -- $c
  python3 train_cli.py --run $1 --lr $2 --sweep --seed 1 --bucket gs://coms4705-lora-vs-full-ft
done
```
Then (CPU is enough, e.g. Cloud Shell or the VM): `python3 lr_sweep_analysis.py --bucket gs://coms4705-lora-vs-full-ft`.
It combines the sweep with the seed-1 main runs (lr 2e-5 full, 2e-4 LoRA) and reports forgetting at
matched accuracy for every (method, lr): at the main experiment's T and at a common T over the sweep.
Configurations that never reach T are listed as unmatched. Output: `outputs/lr_sweep_analysis/`.

**2. Forgetting decomposition and RQ2 (GPU, no training).** `python3 rq2.py --bucket gs://coms4705-lora-vs-full-ft`
runs every step on the base model, a random-init Pythia-410M (probe baseline) and each main run's
matched checkpoint (same rule as notebook 3). Rerun the same command after an interruption: finished
models are skipped. Useful options: `--steps decomp` (one step only), `--layers all` (probe all 24
layers instead of 1, 6, 12, 18, 24), `--which final` (final checkpoints, saved to `outputs/rq2_final/`),
`--reg l1`. Output: `outputs/rq2/`:

| File | Content |
|---|---|
| `decomposition_summary.csv` | ppl, mean probability on the two label tokens, share of positions where a label token is the top prediction, ppl with the label tokens removed and renormalised, and the share of the loss increase that comes from the label tokens |
| `pos_probe.csv`, `pos_probe_per_tag.csv` | UD EWT UPOS probe and control-task accuracy per layer (selectivity = difference), per-tag accuracy |
| `cka.csv` | linear CKA with the base model at every layer (512 WikiText-103 validation passages x 128 tokens) |
| `weights.csv` | per matrix: ||W - W0||_F, relative norm, stable rank of the update, intruder counts (top 10 singular vectors, eps 0.5-0.9, left and right) |
| `per_layer.csv`, `correlations_*.csv` | Spearman correlations across layers (per run, then mean over seeds) |
| `figures/rq2_layers.png` | per-layer plots |

Notes for the write-up: hidden_states index 24 is after the final layer norm; full fine-tuning
checkpoints are bf16, so their update is measured against bf16(W0) (`bf16_noise_fro` is the rounding
floor); with 5 probed layers a Spearman correlation with the probe drop has only 5 points.
Test offline: `python3 train_cli.py --tiny --run lora8 --out ./t` (etc.), then `python3 rq2.py --tiny --out ./t`.

**3. Layer reversion (GPU, no training).** `python3 reversion.py --bucket gs://coms4705-lora-vs-full-ft`
is a causal test of where the forgetting lives. For each main run's matched checkpoint (seed 1 by
default, `--seeds 1,2,3` for all), it copies the pretrained weights back into one part of the model and
measures WikiText-103 ppl (with the decomposition above) and SST-2 dev/test accuracy again. Variants:
`final_ln`, `last_block`, `last_block_ln`, `last2_ln`, `last4_ln`, `last8_ln`, `last12_ln`, `embed_out` (only full FT changes it),
`keep_last_ln` (revert everything except the last block and final LN), and with `--per-block` every
single block. Each (run, variant) pair is saved as soon as it is done, so rerun the same command after an
interruption. One evaluation is a full WikiText-103 test pass, so seed 1 with the default variants is
about 3 x 8 passes. Output: `outputs/reversion/`: `reversion.csv` (raw), `reversion_per_run.csv`, and
`reversion_summary.csv` (mean over seeds: `delta_nll` vs. base, `recovered_share` = share of the run's
forgetting removed by the reversion, accuracy and accuracy drop vs. the unreverted model).
The report's numbers (3 seeds, every block, LoRA merged):
`python3 reversion.py --bucket gs://coms4705-lora-vs-full-ft --seeds 1,2,3 --per-block`.
With `--no-merge` LoRA stays unmerged, so the `ft` rows match `metrics.csv`; those results go to
`outputs/reversion_nomerge/` (never mixed with the merged ones) and need every evaluation again.
If `outputs/rq2/weights.csv` exists, it also writes `dW_vs_recovery_summary.csv`: the Spearman
correlation, across blocks, between a block's relative weight change and the forgetting that reverting
that block alone removes.
Test offline: `python3 reversion.py --tiny --out ./t` after the tiny training runs.

**4. Label-only loss ablation (GPU, training).** `--loss label2` trains with a 2-way softmax over the
' negative' / ' positive' logits instead of cross-entropy over the whole vocabulary (accuracy is
measured exactly as before; default learning rates). Runs are saved under `outputs/ablations/` with a
`_label2` suffix, so they never touch the main runs. Does the "label words everywhere" bias go away?

    for r in full lora64 lora8; do
      python3 train_cli.py --run $r --loss label2 --seed 1 --bucket gs://coms4705-lora-vs-full-ft
    done
    python3 ablation_analysis.py --bucket gs://coms4705-lora-vs-full-ft --decomp

`ablation_analysis.py` matches every ablation run at the main experiment's T and writes
`outputs/ablation_analysis/` (`matched_summary.csv`, and with `--decomp` the label-token decomposition).

**5. CKA without the first token (GPU, no training, about 15 min on the L4).** Pythia puts massive
activations on the first position of every input (an attention sink), and linear CKA is dominated by the
largest-variance directions, so the first token of each passage could push CKA toward 1. This reruns only
the CKA step with position 0 of every passage left out, and records the base model's hidden-state norms at
the first vs. the other positions. It writes `outputs/rq2/cka_nofirst.csv` and
`settings_cka_nofirst.json` and never touches `cka.csv` or any other RQ2 file:

    python3 rq2.py --bucket gs://coms4705-lora-vs-full-ft --steps cka --cka-skip-first
    python3 compare_cka.py --bucket gs://coms4705-lora-vs-full-ft

`compare_cka.py` (CPU, seconds) writes `outputs/rq2/cka_compare/`: CKA with and without the first token
per method and layer (`cka_compare_per_layer.csv`, `cka_compare_summary.csv`, `cka_compare.png`) and the
base model's first-token vs. other-token norms (`base_norms.csv`).

## Report scripts (no GPU, no retraining)

Two small scripts behind numbers and a figure in the final report. Both only read CSVs already in the
bucket, so they run in Cloud Shell on local copies (`gcloud storage cp -r gs://coms4705-lora-vs-full-ft/outputs/... .`).

**`matched_neighbors.py`: how sensitive is Delta L to the matched-checkpoint choice?** For each main run
(`410m_{full,lora64,lora8}_s{1,2,3}`) it finds the matched checkpoint (earliest with dev_acc >= T-1, as in
`lora_project.py`) and prints Delta L at the checkpoints just before and after it, plus the min-max of
Delta L over every checkpoint with dev_acc >= T-1. Writes `matched_neighbors.csv` into the given folder.

    python3 matched_neighbors.py <local copy of outputs/runs/> [T]      # T defaults to 95.40

**`plot_rq2_layers.py`: Figure 2 of the report.** The same six panels as `rq2.py`'s layer plot (POS probe,
selectivity, CKA, intruder dimensions left/right, relative update), but the CKA panel is read from
`cka_nofirst.csv` (CKA with the first position of each passage left out). That file comes from
`rq2.py --cka-skip-first`, which is on the `cka-nofirst` branch and not on main yet.

    python3 plot_rq2_layers.py <local copy of outputs/rq2/> fig_rq2_layers.png
