# Training a Policy on NSF ACCESS (DeltaAI)

End-to-end: collected episodes on the lab PC → trained ACT policy from DeltaAI → loaded
and deployed on the arm. No Claude required.

*Merged in rollout step 3 from the step-by-step tutorial (`NSF_TUTORIAL.md`) and the terse
V0 runbook (`NSF_TRAINING.md`); both originals are in `deleted/`. Format: every step = one
goal, one command block, then a table decoding the command where it helps.
`[SCREENSHOT]` marks where a screen capture goes. Placeholders in `<ANGLE_BRACKETS>` are
where you substitute your own values; everything else is the lab's real setup.*

**Key facts**

| thing | value |
|---|---|
| Cluster | NCSA **DeltaAI** (GH200 nodes: ARM CPU + H100-class GPU) |
| Login host | `dtai-login.delta.ncsa.illinois.edu` |
| Username | `aabid` (yours comes from your ACCESS account mapping) |
| Partition | `ghx4` |
| Account string | run `accounts` on DeltaAI (looks like `abcd-dtai-gh`; ours: `bgcd-dtai-gh`) |
| Dataset (local) | `~/magpie_control/data/lerobot_v0` for V0 (LeRobot v0.4.4 format; V1: `lerobot_v1`) |
| lerobot version | **must be `0.4.4` on the cluster**: the same version that wrote the dataset |
| Scripts in this repo | `cluster/nsf_push.sh <v0|v1>`, `cluster/nsf_train.slurm <tag> <steps>`, `cluster/auto_train_cycle.sh` |

---

## Step 0 — Understand the machine you're about to use

| Term | What it actually means |
|---|---|
| **NSF ACCESS** | An NSF program that gives US researchers free time on national supercomputers. You apply with a short proposal and receive **credits** on a specific machine. |
| **DeltaAI** | The machine we use, at NCSA (Illinois). It is a *cluster*: many computers ("nodes") connected together, shared by hundreds of users. |
| **Login node** | The one computer you SSH into. It is for editing files and submitting jobs — **never for heavy compute** (everyone shares it). |
| **Compute node** | Where jobs actually run. You never SSH there; a scheduler assigns them. |
| **GH200** | The node type on DeltaAI: an NVIDIA "superchip" = a **72-core ARM CPU + an H100-class GPU** glued together. The GPU is why we're here. |
| **ARM (aarch64)** | The CPU architecture. Most Python packages are pre-built for Intel/AMD (`x86_64`). On ARM, `pip install torch` silently gives you a **CPU-only** build — this single fact causes most first-day failures (Step 5 fixes it). |
| **Slurm** | The job scheduler. You write a small script describing what you need (1 GPU, 2 hours), submit it, and Slurm runs it on a compute node when one is free. |

[SCREENSHOT: ACCESS allocations dashboard showing the DeltaAI allocation]

---

## Step 1 — Sanity-check the dataset before pushing (lab PC)

Never debug a broken dataset through a job queue. The dataset is created by the collection
notebook.

```bash
python3 -c "
import json
info = json.load(open('/home/user/magpie_control/data/lerobot_v0/meta/info.json'))
print('episodes:', info['total_episodes'], '| frames:', info['total_frames'])"
```

You want ≥50 episodes. If this errors, the dataset is broken — don't bother pushing.

---

## Step 2 — Log in

```bash
ssh <username>@dtai-login.delta.ncsa.illinois.edu
```

| Component | Meaning |
|---|---|
| `ssh` | Opens an encrypted terminal session on a remote machine. |
| `<username>` | Your DeltaAI username — comes from your ACCESS account mapping (not necessarily your university ID). |
| `dtai-login.delta...` | The **login-node** hostname. It is NOT guessable — copy it from the DeltaAI user guide. (`deltaai.ncsa...` does not resolve.) |
| Password + Duo | The cluster uses two-factor auth: your password, then approve a Duo push. Every new connection asks again — Step 3 removes that pain. |

First connection: answer `yes` to the host-key prompt. Then run these two and write down
the answers:

```bash
accounts        # -> your Slurm account string, e.g. bgcd-dtai-gh
uname -m        # -> aarch64  (confirms: this machine is ARM)
```

| Component | Meaning |
|---|---|
| `accounts` | DeltaAI command that prints which **allocation account** your jobs must be charged to. You need this string in Step 7. |
| `uname -m` | Prints the CPU architecture. `aarch64` = ARM (see Step 0 — it changes how Python is installed). |

[SCREENSHOT: terminal after first login showing the accounts output]

---

## Step 3 — Log in ONCE per day (ControlMaster)

Add this to `~/.ssh/config` **on your lab machine**:

```
Host deltaai
  HostName dtai-login.delta.ncsa.illinois.edu
  User <username>
  ControlMaster auto
  ControlPath ~/.ssh/cm-%r@%h-%p
  ControlPersist 12h
```

| Component | Meaning |
|---|---|
| `Host deltaai` | Creates a nickname: from now on `ssh deltaai` works everywhere. |
| `ControlMaster auto` | The first connection opens a tunnel that later connections **reuse**. |
| `ControlPath` | Where the reusable tunnel's socket file lives (`%r`=user, `%h`=host, `%p`=port — just makes the filename unique). |
| `ControlPersist 12h` | Keep the tunnel alive 12 hours after the last use. **This is the trick**: password + Duo ONCE in the morning, then every `ssh`/`rsync`/`scp` that day reuses the tunnel with no re-authentication. Scripted/overnight workflows depend on this. |

Then each morning: `ssh deltaai exit` (authenticate once; the `exit` just closes the visible
session — the tunnel stays).

---

## Step 4 — Push the dataset (lab PC, normal terminal)

Always transfer from the machine that owns the data. The repo's push script takes the dataset
version (`v0` or `v1`):

```bash
bash ~/magpie_control/cluster/nsf_push.sh v0
```

- First time: answer `yes` to the host-key prompt, then password + Duo.
- Re-running is safe — rsync only sends what changed (so you can push more episodes later).

The general form, for any dataset:

```bash
rsync -avz --progress ~/my_project/data/my_dataset/  deltaai:~/my_dataset/
```

| Component | Meaning |
|---|---|
| `rsync` | File-copy tool that only transfers what changed — re-running it later sends just the new files. |
| `-a` | "Archive": keep permissions, timestamps, subfolders. |
| `-v` | Verbose: print each file. |
| `-z` | Compress during transfer (faster over the internet). |
| `--progress` | Show a progress bar per file. |
| trailing `/` on the source | Means "the *contents* of this folder" — without it you get an extra nested folder on the other side. |
| `deltaai:` | The Step-3 nickname; rsync rides the existing tunnel (no Duo). |

Verify it landed:

```bash
ssh aabid@dtai-login.delta.ncsa.illinois.edu 'head -5 ~/lerobot_v0/meta/info.json'
```

---

## Step 5 — Build the Python environment (once, on the login node)

**This is the recipe that actually works (validated 2026-07-06).** DeltaAI is ARM (GH200):
plain `pip install` gives a CPU-only torch, and the newest pytorch modules (2.10+) ship a
torchvision with `VideoReader` REMOVED (breaks lerobot video decode; torchcodec is unusable
there — no FFmpeg shared libs on the system). The 2.7.0 module has both CUDA torch and a
torchvision with VideoReader.

```bash
ssh aabid@dtai-login.delta.ncsa.illinois.edu
module avail python pytorch                    # see what the site provides
module purge                                   # start from a clean slate
module load python/miniforge3_pytorch/2.7.0   # CUDA torch 2.7 + torchvision 0.22 (has VideoReader)
module load cuda                               # provides libcufile.so.0 that torch needs
python -m venv --system-site-packages ~/lerobot_env   # --system-site-packages = reuse module torch
source ~/lerobot_env/bin/activate
pip install --upgrade pip
pip install lerobot==0.4.4
pip uninstall -y torch torchvision torchcodec  # remove any CPU torch pip may have added
python -c "import torch, torchvision; print(torch.version.cuda, hasattr(torchvision.io,'VideoReader'))"
# must print: 12.6 True
```

| Component | Meaning |
|---|---|
| **module system** | Clusters don't let you `apt install`. Instead, admins pre-build software as loadable "modules". `module load X` puts X on your path. |
| `module avail` | Lists what exists. **Always look first** — the site's PyTorch is compiled correctly for this ARM+GPU hardware; yours from pip is not. |
| `module purge` | Unloads everything — protects you from leftover modules from a previous session interfering. |
| `python/miniforge3_pytorch/2.7.0` | A module containing Python + a **GPU-enabled torch built for ARM**. We use 2.7.0 specifically: the newest one removed a video-decoding API our data loader needs. Lesson: **newest ≠ best**. |
| `module load cuda` | Torch needs NVIDIA's CUDA libraries at run time; this puts them on the path. Forgetting it = `libcufile.so not found`. |
| `venv` | A private Python environment so your packages don't fight other users' or the system's. |
| `--system-site-packages` | **The key flag.** Your venv can *see through* to the module's packages — so you keep the site's GPU torch and add only your own packages on top. Without it, pip would install its own (CPU-only, ARM-broken) torch. |
| `pip install lerobot==0.4.4` | `==` **pins** the exact version. Pin anything that reads your data format: the library that READS the dataset must match the one that WROTE it. |
| `pip uninstall -y torch torchvision torchcodec` | Removes any CPU torch pip pulled in as a lerobot dependency, so the module's GPU torch takes over. |
| `torch.version.cuda` check | If it prints `None`, torch can't see the GPU — you have a CPU build; redo this step. It must print `12.6 True` (CUDA version, and VideoReader present). |

[SCREENSHOT: the verification line printing 12.6 True]

---

## Step 6 — The 5-second test that saves the night

On the login node, BEFORE submitting anything:

```bash
python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('magpie/v0', root='$HOME/lerobot_v0')
s = ds[0]; print('sample OK')"
# must print: sample OK   (this catches video-decode failures BEFORE the job runs)
```

| Component | Meaning |
|---|---|
| Loading **one sample** | Forces the full real code path — file access, video decode, format parsing. This is exactly what your job will do at minute 0. |
| Why on the login node | It takes 5 seconds and needs no GPU. If it fails here, it would have failed at 2 a.m. inside the queue instead. Catches ~90% of first-job failures. |
| Adapt to your framework | LLM person: `AutoModel.from_pretrained(...)`. Vision person: pull one batch from your DataLoader. Same idea: *touch your data through your library once*. |

---

## Step 7 — Write the job script

Copy `~/magpie_control/cluster/nsf_train.slurm` from the lab PC to DeltaAI as
`~/nsf_train.slurm` (`scp` it, or nano + paste) and edit its `#SBATCH --account=` line with
your string from Step 2. It takes the dataset tag and the number of steps as arguments.

The **exact job that worked** (2026-07-07, job 2621694 — 100k steps in ~62 min on one GH200,
loss converged to ~0.043) is `nsf_train.slurm` with tag `v0` and 100000 steps. Spelled out,
it ran:

```bash
#!/usr/bin/env bash
#SBATCH --account=bgcd-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --gpus-per-node=1
#SBATCH --job-name=act_v0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=act_v0_%j.log
set -euo pipefail
module purge
module load python/miniforge3_pytorch/2.7.0
module load cuda
source ~/lerobot_env/bin/activate
python -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=magpie/v0 \
  --dataset.root=$HOME/lerobot_v0 \
  --policy.type=act \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --output_dir=$HOME/act_v0_run \
  --batch_size=8 \
  --steps=100000 \
  --save_freq=10000 \
  --log_freq=200 \
  --wandb.enable=false
```

A shorter generic template (1 GPU, 4 h, 150k steps):

```bash
#!/usr/bin/env bash
#SBATCH --account=bgcd-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --gpus-per-node=1
#SBATCH --time=04:00:00
#SBATCH --output=train_%j.log
set -euo pipefail
module purge
module load python/miniforge3_pytorch/2.7.0
module load cuda
source ~/myproj_env/bin/activate
python -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=myproj/v1 --dataset.root=$HOME/my_dataset \
  --policy.type=act --policy.push_to_hub=false --policy.device=cuda \
  --output_dir=$HOME/run1 --batch_size=8 --steps=150000 --save_freq=10000
```

| Component | Meaning |
|---|---|
| `#SBATCH` lines | Instructions **to Slurm**, not to bash — they describe what resources you're requesting. |
| `--account` | Who pays (in credits): the string from Step 2's `accounts`. Wrong string = instant "Invalid account" rejection. |
| `--partition=ghx4` | Which *group of nodes* to use. `ghx4` = DeltaAI's GH200 GPU nodes. (Clusters also have CPU partitions — those don't burn GPU credits.) |
| `--gpus-per-node=1` | Request exactly one GPU. Ask for what you use — bigger requests queue longer AND cost more. |
| `--time=...` | Maximum run time (hh:mm:ss). Generous but honest: too short = job killed mid-training; too long = queues slower. |
| `--output=..._%j.log` | Where stdout goes. `%j` = the job number, so runs never overwrite each other. |
| `set -euo pipefail` | Bash safety: die immediately on any error instead of continuing blind. |
| `module purge` + loads **inside the script** | Jobs start from a **clean shell** — nothing from your login session carries over. The script must rebuild the environment itself, with the SAME modules as Step 5 (2.7.0 + cuda). |
| `--policy.push_to_hub=false` | **REQUIRED.** lerobot tries to upload your model to HuggingFace by default; without this the job dies in 33 s with `ValueError: 'policy.repo_id' argument missing`. Every framework has a default like this — read yours. |
| `--save_freq=10000` | Write a checkpoint every 10k steps. **A killed job with checkpoints is still a result.** |

Timing and cost: ~0.037 s/step on one GH200 → 100k steps ≈ 1 h (~33 epochs over 60
episodes), 150k ≈ 1.5 h. The V0 run cost ~1 GPU-hour of the 100-hour allocation.

---

## Step 8 — Submit, then babysit for exactly 2 minutes

```bash
sbatch --job-name=act_v0 --output=act_v0_%j.log nsf_train.slurm v0 100000
squeue -u $USER               # want state "R" (running). "PD" = queued.
tail -f act_v0_*.log          # healthy = loss lines every 200 steps
```

| Component | Meaning |
|---|---|
| `sbatch` | Hands the script to Slurm. Prints `Submitted batch job 2631116` — that number is `%j`. |
| `squeue -u $USER` | Shows *your* jobs. State `PD` = pending (waiting for a node), `R` = running. Small 1-GPU jobs usually start within minutes. |
| `tail -f` | Live-follows the log file. **Watch until you see real training lines** (loss values ticking). An instant Python traceback = fix it NOW, not tomorrow. |
| Then log out | Slurm jobs do not need your SSH session. Close the laptop; the job runs. |

**Do not walk away on a 10-second crash log.** If the tail shows a traceback, fix before bed
(most common: wrong account string, dataset path typo, torch without CUDA — see Step 5).

If stuck `PD` for >1 h: lower `--time=` to `06:00:00` (shorter jobs schedule sooner) and
resubmit.

[SCREENSHOT: squeue showing the job in R state + first loss lines in the log]

---

## Step 9 — Next morning: check, pull the policy back, verify it

On DeltaAI:

```bash
tail -3 act_v0_*.log                  # last loss / "DONE"
ls ~/act_v0_run/checkpoints/          # e.g. 010000 ... 100000
```

On the lab PC:

```bash
mkdir -p ~/magpie_control/models
rsync -avz aabid@dtai-login.delta.ncsa.illinois.edu:'act_v0_run/checkpoints/last/pretrained_model/' \
      ~/magpie_control/models/act_v0/
```

Generic form: `rsync -avz deltaai:~/run1/checkpoints/last/pretrained_model/  ~/models/my_policy/`

| Component | Meaning |
|---|---|
| `checkpoints/last/` | `last` is a symlink to the newest checkpoint — you don't need to know the step number. |
| `pretrained_model/` | The loadable artifact: weights + config + **normalization statistics**. The stats files MUST travel with the weights — they are part of the model. |

Expected files: `config.json`, `model.safetensors`, `policy_preprocessor*`,
`policy_postprocessor*`, `train_config.json` (~200 MB total).

**Smoke-test that the checkpoint loads (lab PC).** Prove the checkpoint opens on YOUR
machine before anything depends on it. A plain `from lerobot.policies... import ACTPolicy`
CRASHES on the lab PC (`TypeError: non-default argument 'backbone_cfg' ...`) — lerobot's
package init imports EVERY policy and the unrelated `groot` policy is broken under this
Python. Stub it first:

```bash
python3 - <<'EOF'
import sys, types
for m in ['lerobot.policies.groot', 'lerobot.policies.groot.configuration_groot',
          'lerobot.policies.groot.modeling_groot']:
    sys.modules[m] = types.ModuleType(m)
sys.modules['lerobot.policies.groot.configuration_groot'].GrootConfig = type('GrootConfig', (), {})
sys.modules['lerobot.policies.groot.modeling_groot'].GrootPolicy = type('GrootPolicy', (), {})
from lerobot.policies.act.modeling_act import ACTPolicy
p = ACTPolicy.from_pretrained('/home/user/magpie_control/models/act_v0')
print('policy loaded OK:', sum(x.numel() for x in p.parameters())/1e6, 'M params')
EOF
```

Expected: `policy loaded OK: 51.6M params`. The same stub is baked into the deploy notebook.
Ours also replays held-out data through the model (measured 1.9 mm error) before the robot
ever moves.

---

## Step 10 — Deploy on the arm

`notebooks/v0_test.ipynb` — standalone (no SAM3/GraspGenX; the policy is end-to-end).
Run its 3 setup cells, place the block centrally, arm at the overhead start pose, run the
DEPLOY cell **with a hand on the e-stop**. Safety envelope: XY boxed ±10 cm around the start
pose, TCP z floored at table + GRIPPER_LEN + 3 mm (fingertips can't hit the table), ≤3 cm
motion/tick, orientation within 35° of start, gripper edge-triggered. Interrupt (■) stops it.

*(`v0_test.ipynb` is not on the current branch; it was removed in commit `12b84fe`
("remove 18 superseded/one-off notebooks"). Recover it with
`git show 12b84fe^:notebooks/v0_test.ipynb > v0_test.ipynb` if you need it.)*

---

## Step 11 — The end state: one command, overnight

```bash
ssh deltaai exit          # morning: Duo once (Step 3 tunnel now alive 12h)
nohup bash cluster/auto_train_cycle.sh v1 150000 > /tmp/train.log 2>&1 &
```

| Component | Meaning |
|---|---|
| `nohup ... &` | Run in the background, immune to the terminal closing. |
| The script chains | audit the dataset → rsync push → login-node smoke test (Step 6) → sbatch (Step 7) → poll squeue → rsync pull (Step 9) → local load test. |
| To adapt it | Replace exactly two things: the audit check (what makes YOUR data shippable) and the training command. Everything else is generic. |
| Bonus | Slurm loves **parallel jobs**: our script submits the main training AND an ablation simultaneously — a second experiment costs zero extra wall-clock. |

---

## Adding more data later

Collect more episodes locally (same notebook — they append to the dataset), re-run Step 4
(rsync sends only the new files), then resubmit the training job with a fresh
`--output_dir` (e.g. `~/act_v0_run2`) so runs don't overwrite each other.

---

## Troubleshooting — symptom → cause → fix

| Symptom | Cause | Fix |
|---|---|---|
| `Could not resolve hostname` | wrong host | use `dtai-login.delta.ncsa.illinois.edu` |
| `Host key verification failed` (often in a script) | first-ever connection | ssh once by hand, answer `yes` |
| `Invalid account` on sbatch | wrong account string | run `accounts`, copy exactly |
| job stuck `PD` (> 1 h) | queue busy, or asking for too much time/resources | lower `--time=`, ask for 1 GPU, resubmit; or try again in the morning |
| `torch.version.cuda` = None | pip installed a CPU wheel (ARM) | Step 5: `pip uninstall -y torch torchvision` → the module's torch takes over; keep `--system-site-packages` |
| `AttributeError: VideoReader` / API missing | pytorch module ≥2.10 (torchvision removed it) | load the **older** module: `python/miniforge3_pytorch/2.7.0` |
| `libcufile.so.0` / `libcufile.so not found` | CUDA toolkit module not loaded | `module load cuda` (in the JOB script too) |
| torchcodec `libavutil.so.*` errors | no FFmpeg shared libs on DeltaAI | don't use torchcodec; the pyav path works on the 2.7.0 module |
| train crashes on dataset load | lerobot version mismatch | cluster must run **0.4.4** exactly |
| out-of-memory in training | batch too big | halve `--batch_size` (8 → 4) in the slurm file |
| dies in ~30 s: `'policy.repo_id' argument missing` | lerobot defaults to hub upload | add `--policy.push_to_hub=false` (or your framework's equivalent) |
| lab-PC import crash: `non-default argument 'backbone_cfg'` | broken groot policy in lerobot init | use the groot stub (Step 9) |
