# Setup on Linux
 
> **On Windows?** Do the [Windows (WSL) setup](setup-windows.md) first. It gets you a Linux
> shell, and then you come back here and continue from step 1.
>
> Back to the [README](../README.md).
 
These steps use Ubuntu/Debian commands (`apt`). On other distributions, install the same
packages with your package manager.
 
## Contents
 
1. [Install prerequisites](#1-install-prerequisites)
2. [Get the code](#2-get-the-code)
3. [Create the environment and install dependencies](#3-create-the-environment-and-install-dependencies)
4. [Get the dataset](#4-get-the-dataset)
5. [Create your local config](#5-create-your-local-config)
6. [Check that everything works](#6-check-that-everything-works)
7. [Live demo (optional)](#7-live-demo-optional)
Also: [Troubleshooting](#troubleshooting) · [Next steps](#next-steps)
 
## 1. Install prerequisites
 
```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-dev build-essential
```
 
`build-essential` and `python3-dev` are needed because the `pesq` package compiles a small
C extension when you install it.
 
Check your Python version. **It must be 3.11 or newer**:
 
```bash
python3 --version
```
 
Ubuntu 24.04 ships Python 3.12, which is fine. Ubuntu 22.04 ships 3.10, which is too old: use a
newer Ubuntu release, or install a newer Python (for example with
[`uv`](https://docs.astral.sh/uv/) or the deadsnakes PPA). Then create the environment in step 3
with that Python, for example `python3.12 -m venv .venv`. From deadsnakes, also install
`python3.12-venv` and `python3.12-dev`.
 
## 2. Get the code
 
Cloning needs no login, because the repository is public:
 
```bash
git clone https://github.com/supersonic-lumina/ENM156.git
cd ENM156
```
 
To push branches and open pull requests you need to be signed in to GitHub. The easiest way is
the GitHub CLI:
 
```bash
sudo apt install -y gh
gh auth login
```
 
Recommended answers:
 
| Question | Answer |
|---|---|
| What account do you want to log into? | GitHub.com |
| Preferred protocol for Git operations? | HTTPS |
| Authenticate Git with your GitHub credentials? | Yes |
| How would you like to authenticate? | Login with a web browser |
 
You'll get a one-time code to enter at <https://github.com/login/device>.
 
Set the name and email that appear on your commits:
 
```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```
 
## 3. Create the environment and install dependencies
 
From the repository folder, create the environment:
 
```bash
python3 -m venv .venv
```
 
You don't need to "activate" it: the commands in this project call `.venv/bin/python` directly.
 
**GPU:** pip's default PyTorch build needs an NVIDIA card with compute capability 7.5 or higher
(GTX 16xx, RTX 20xx and later) and driver 580 or newer. To see yours:
 
```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
```
 
Update the driver if it's below 580. On a card below 7.5, the default build installs without
errors but can't use the GPU. For such a card, or without a GPU, install torch before the
dependencies:
 
- Compute capability 5.0 to 7.0, such as the GTX 900 and 1000 series: the CUDA 12.6 build
  ```bash
  .venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
  ```
- No GPU, or compute capability below 5.0: the CPU build, which is much smaller
  ```bash
  .venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  ```
 
Other builds, such as ROCm for AMD GPUs, are listed on
[pytorch.org](https://pytorch.org/get-started/locally/).
 
Then install the dependencies. pip keeps the torch you already installed:
 
```bash
.venv/bin/pip install -r requirements.txt
```
 
With a CUDA build of PyTorch this downloads several GB, so the first install takes a while.
 
## 4. Get the dataset
 
Training and evaluation use **VoiceBank-DEMAND-16k** as parquet files.
 
Where to download it, and the other datasets the mixtures need, is in [datasets.md](datasets.md).
 
The default location is `data/VoiceBank-DEMAND-16k/data` inside the repository (the path is
relative to `config.toml`). It should contain files named `train-*.parquet` and
`test-*.parquet`. If you keep the dataset elsewhere, you set the path in the next step.
 
## 5. Create your local config
 
```bash
cp config.local.example.toml config.local.toml
```
 
Open `config.local.toml` and set `data.voicebank_dir` to the folder from step 4. This file is
yours: it is git-ignored, so anything specific to your machine goes here, such as:
 
- a smaller `pesq.batch_size` or `pesq.crop_seconds` if training runs out of GPU memory; what a
  batch needs grows with both, and with the model's size (for a spiking model also with
  `snn.steps_per_frame`)
- with `data.audio_cache = ""` (each run then holds its own copy of the training audio),
  `train.train_every = 2` (every 2nd clip, all speakers) or a smaller `train.max_train` if that
  doesn't fit in RAM. With the cache, the default, too little RAM only makes training slower
- `data.device = "cpu"` to train without a GPU

The shared defaults live in `config.toml` and are documented inline. Don't put personal
settings there.
 
## 6. Check that everything works
 
Run the tests. They don't need the dataset:
 
```bash
for t in tests/test_*.py; do echo "== $t"; .venv/bin/python "$t" || break; done
```
 
Each script exits with an error if its check fails, and the loop stops at the first failure.
 
Check that PyTorch can run on your GPU (optional):
 
```bash
.venv/bin/python -c "import torch; print(torch.ones(1, device='cuda') + 1)"
```
 
It should print `tensor([2.], device='cuda:0')`. If the check fails, see
[Troubleshooting](#troubleshooting). Without a GPU, training runs on the CPU, which works but is
much slower.

## 7. Live demo (optional)

`src/live_demo.py` lets you listen to a trained model, live from the microphone or on a
recording: see [README → Listening to a model](../README.md#listening-to-a-model). Denoising a
recording to a file (`--input` with `--output`) needs nothing more. For the microphone and the
speakers, install PortAudio and the `sounddevice` package:

```bash
sudo apt install -y libportaudio2
```
```bash
.venv/bin/pip install sounddevice
```

The microphone for other programs (the `m` and `s` keys) also needs PipeWire, which most current
Linux desktops run, and its command-line tools:

```bash
sudo apt install -y pipewire-bin
```

> **On Windows?** The live demo isn't supported on Windows at the moment, also not in WSL.
> Denoising a recording to a file with `--input` and `--output` works there.
 
## Troubleshooting
 
| Problem | Likely fix |
|---|---|
| `pip` fails while building `pesq` | Install the build tools: `sudo apt install build-essential python3-dev` |
| `SyntaxError` or `No module named tomllib` | Your Python is older than 3.11. See step 1. |
| `OSError: sndfile library not found` | `sudo apt install libsndfile1` |
| `Found no NVIDIA driver` or `No CUDA GPUs are available` | Check the NVIDIA driver with `nvidia-smi`. On WSL, see the [Windows guide](setup-windows.md#5-gpu-support-optional). |
| `The NVIDIA driver on your system is too old` | Update the NVIDIA driver to 580 or newer. On WSL, update the Windows driver. |
| `... is not compatible with the current PyTorch installation` or `no kernel image is available for execution on the device` | The PyTorch build doesn't support your GPU. Delete the environment with `rm -rf .venv` and do [step 3](#3-create-the-environment-and-install-dependencies) again with the build for your card. |
| Out of memory while loading data or training | In `config.local.toml`: for GPU memory, lower `pesq.batch_size` or `pesq.crop_seconds`; for RAM (only with `data.audio_cache = ""`), set `train.train_every = 2`, lower `train.max_train`, or turn the cache back on |
| `No train-*.parquet files in ...` | `data.voicebank_dir` points at the wrong folder. See steps 4 and 5. |
| `live_demo.py`: `The microphone and the speakers need the sounddevice package` | Install it, see step 7. |
| `live_demo.py`: `The sounddevice package couldn't start the sound system` | Install PortAudio (`sudo apt install libportaudio2`) and check that a sound server (PipeWire or PulseAudio) is running. |
| `live_demo.py`: the sound crackles | Run it with `--latency high`. If it still does, the model is too slow for your computer: run it on a recording, which prints how much of real time it needs. |
| `live_demo.py`: `m` says `it needs PipeWire's tools` | `sudo apt install pipewire-bin`. Without PipeWire, use a virtual cable instead, see the README. |
| `Hash Sum mismatch` during `apt install` or `apt update` | The download is being corrupted on the way, which is common on WSL. Switch to HTTPS with the command below the table, then run `sudo apt clean`, `sudo apt update`, and install again. |

Switching `apt` to HTTPS:

```bash
sudo sed -i.bak 's|http://archive.ubuntu.com|https://archive.ubuntu.com|g; s|http://security.ubuntu.com|https://security.ubuntu.com|g' /etc/apt/sources.list.d/ubuntu.sources
```
 
## Next steps
 
- Train and evaluate: [README → Running](../README.md#running)
- Contribute a change: [CONTRIBUTING.md](../CONTRIBUTING.md)
 
