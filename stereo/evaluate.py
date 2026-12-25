"""
Scores stereo models on scenes they weren't trained on, against the clean
talker at each ear's front microphone. The first ones are the mean of both ears
(higher is better):

  ESTOI, ESTOI-p  0..1, how much of the speech is understood, against the clean
                  voice and against that voice compressed and de-essed ([target])
  SNR-p           dB, SNR against the compressed and de-essed voice, the one to
                  judge a model with stereo.target = "processed" by
  SNR, SI-SDR     dB, against the clean voice
  PESQ            as in src/evaluate.py

and the last two are errors in what tells a listener where the talker is
(lower is better), weighted by the talker's loudness in each frequency bin:

  ears dB         of the level difference between the ears
  ears us         of the time difference between them, from 200 to 1500 Hz

  .venv/bin/python -m stereo.evaluate --model runs/stereo/model.pt --set stereo.scenes_dir=/path/to/scenes
"""
import argparse
import json

import numpy as np
import torch

from denoiser.config import add_config_args, get_device
from denoiser.features import analysis
from evaluate import scorer
from twomic.evaluate import perceived, si_sdr, snr
from twomic.train import as_float

from .model import describe, enhance, heard, load_checkpoint
from .settings import load_settings
from .space import differences
from .target import processed
from .train import load_scenes

COLUMNS = {"estoi": ("ESTOI", 3), "estoi_p": ("ESTOI-p", 3), "snr_p": ("SNR-p", 2), "snr": ("SNR", 2),
           "si_sdr": ("SI-SDR", 2), "pesq": ("PESQ", 3), "ears_db": ("ears dB", 2), "ears_us": ("ears us", 0)}
FRAMES = {"n_fft": 512, "hop": 256, "long_factor": 0, "causal": True}  # the same for every model


def ear_errors(clean, est, sr):
    level, turn, weight = differences(analysis(est, FRAMES["n_fft"], FRAMES), analysis(clean, FRAMES["n_fft"], FRAMES))
    f = torch.arange(len(weight)) * sr / FRAMES["n_fft"]
    low = (f >= 200) & (f <= 1500)
    late = turn[low].angle().abs() / (2 * torch.pi * f[low, None]) * 1e6
    return {"ears_db": ((weight * level.abs()).sum() / weight.sum()).item(),
            "ears_us": ((weight[low] * late).sum() / weight[low].sum()).item()}


def score_all(outputs, scenes, goals, cfg, pool):
    """outputs: both ears per scene -> [scores]."""
    sr = cfg["data"]["sample_rate"]
    slow = [[pool.submit(perceived, c.numpy(), g.numpy(), e.numpy(), sr) for c, g, e in zip(clean, goal, est)]
            for (_, clean), goal, est in zip(scenes, goals, outputs)]
    rows = []
    for (_, clean), goal, est, waiting in zip(scenes, goals, outputs, slow):
        ears = [w.result() | {"snr": snr(c, e), "si_sdr": si_sdr(c, e), "snr_p": snr(g, e)}
                for w, c, g, e in zip(waiting, clean, goal, est)]
        rows.append({k: float(np.nanmean([ear[k] for ear in ears])) for k in ears[0]} | ear_errors(clean, est, sr))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="A model.pt (repeatable).")
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--num-scenes", type=int, default=0, help="0 = all.")
    ap.add_argument("--json", help="Also write every scene's scores to this file.")
    add_config_args(ap)
    args = ap.parse_args(argv)
    cfg = load_settings(args.set)
    device = get_device(cfg)
    loaded = {path: load_checkpoint(path, cfg, device) for path in args.model}
    scenes = [tuple(torch.from_numpy(as_float(w.copy())) for w in scene)
              for scene in load_scenes(cfg, args.split, args.num_scenes)]
    goals = [torch.from_numpy(processed(clean.numpy()[None], cfg)[0]) for _, clean in scenes]
    with scorer() as pool:
        rows = {"noisy": score_all([every[::len(every) // 2] for every, _ in scenes], scenes, goals, cfg, pool)}
        for path, (model, own) in loaded.items():
            model.eval()
            print(f"{path}: {describe(own)}")
            with torch.no_grad():
                outputs = [enhance(model, heard(every, own).to(device), own).cpu() for every, _ in scenes]
            rows[path] = score_all(outputs, scenes, goals, cfg, pool)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f)
    means = {name: {m: float(np.nanmean([r[m] for r in rs])) for m in COLUMNS} for name, rs in rows.items()}
    print(f"{len(scenes)} {args.split} scenes")
    width = max(len(name) for name in means) + 2
    print(" " * width + "".join(f"{title:>9s}" for title, _ in COLUMNS.values()))
    for name, mean in means.items():
        print(f"{name:{width}s}" + "".join(f"{mean[m]:9.{digits}f}" for m, (_, digits) in COLUMNS.items()))
    return means


if __name__ == "__main__":
    main()
