"""
Scores models on scenes neither they nor each other were trained on, against
the clean talker at microphone 0:

  error    mean squared difference of the log1p magnitudes, what training minimizes (lower is better)
  SI-SDR   dB of speech over everything else in the sound (higher is better)
  PESQ, STOI, as in evaluate.py (higher is better)

Models with one microphone, the project's own included, get the first one.

  .venv/bin/python -m twomic.evaluate --model twomic/models/two_mics_tcn.pt --model twomic/models/one_mic_tcn.pt \\
      --set twomic.scenes_dir=/path/to/scenes
"""
import argparse

import numpy as np
import torch

from denoiser.config import add_config_args, get_device
from denoiser.features import analysis
from evaluate import score_pair

from .inputs import enhance
from .model import describe, load_checkpoint
from .settings import load_settings
from .train import as_float, load_scenes


def snr(clean, est):
    return 10 * torch.log10((clean @ clean) / ((est - clean) @ (est - clean) + 1e-12)).item()


def si_sdr(clean, est):
    target = (est @ clean) / (clean @ clean) * clean
    return 10 * torch.log10((target @ target) / ((est - target) @ (est - target) + 1e-12)).item()


def score(clean, est, cfg):
    a, b = (torch.log1p(analysis(w, cfg["stft"]["n_fft"], cfg["stft"]).abs()) for w in (clean, est))
    perceived = score_pair(clean.numpy(), est.numpy())
    return {"error": (a - b).pow(2).mean().item(), "snr": snr(clean, est), "si_sdr": si_sdr(clean, est),
            "pesq": perceived["pesq"], "stoi": perceived["stoi"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="A model.pt (repeatable).")
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--num-scenes", type=int, default=0, help="0 = all.")
    add_config_args(ap)
    args = ap.parse_args(argv)
    cfg = load_settings(args.set)
    device = get_device(cfg)
    scenes = [tuple(torch.from_numpy(as_float(w)) for w in scene)
              for scene in load_scenes(cfg, args.split, args.num_scenes)]
    rows = {"noisy": [score(clean, noisy[:, 0].contiguous(), cfg) for noisy, clean in scenes]}
    for path in args.model:
        model, own = load_checkpoint(path, cfg, device)
        model.eval()
        print(f"{path}: {describe(own)}")
        mics = own["twomic"]["mics"]
        with torch.no_grad():
            rows[path] = [score(clean, enhance(model, noisy.T[:mics].to(device), own).cpu(), cfg)
                          for noisy, clean in scenes]
    means = {name: {m: float(np.nanmean([r[m] for r in rs])) for m in rs[0]} for name, rs in rows.items()}
    print(f"{len(scenes)} {args.split} scenes")
    width = max(len(name) for name in means) + 2
    print(f"{'':{width}s}{'error':>10s}{'SNR':>8s}{'SI-SDR':>9s}{'PESQ':>8s}{'STOI':>8s}")
    for name, m in means.items():
        print(f"{name:{width}s}{m['error']:10.5f}{m['snr']:8.2f}{m['si_sdr']:9.2f}{m['pesq']:8.3f}{m['stoi']:8.3f}")
    return means


if __name__ == "__main__":
    main()
