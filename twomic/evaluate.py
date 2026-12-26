"""
Scores models on scenes neither they nor each other were trained on, against
the clean talker at microphone 0 (higher is better, except for the error):

  ESTOI, STOI  0..1, how much of the speech is understood
  ESTOI-p      ESTOI against that voice compressed and de-essed ([target])
  SIG, OVRL    DNSMOS: how clear the voice and the whole sound are to a
               listener, 1..5, guessed by a network without the clean speech
               (only if the model of data.dnsmos_model is there, docs/datasets.md)
  SNR, SI-SDR  dB of clean speech over everything that differs from it, so a
               voice changed on purpose scores low
  SNR-p        SNR against the compressed and de-essed voice, the one to judge a
               model with twomic.target = "processed" by
  SNR-sp       SNR where there is speech: the mean over its frames, so quiet
               speech counts as much as loud. Silence scores 0
  pauses       dB the noise left between the words is below the speech, of the scenes
               with such pauses
  PESQ         as in src/evaluate.py
  error        mean squared difference of the log1p magnitudes

Models with one microphone, the project's own included, get the first one.

  .venv/bin/python -m twomic.evaluate --model twomic/models/two_mics_8ms.pt --model runs/default/model.pt \\
      --set twomic.scenes_dir=/path/to/scenes [--json scores.json]
"""
import argparse
import json

import numpy as np
import torch

from denoiser.config import add_config_args, get_device, resolve_path
from denoiser.dnsmos import DNSMOS
from denoiser.features import analysis
from evaluate import compute_stoi, score_pair, scorer

from .inputs import enhance
from .model import describe, load_checkpoint
from .settings import load_settings
from .target import processed
from .train import as_float, load_scenes, speech_and_pauses

COLUMNS = {"estoi": ("ESTOI", 3), "estoi_p": ("ESTOI-p", 3), "stoi": ("STOI", 3), "sig": ("SIG", 2),
           "ovrl": ("OVRL", 2), "snr_p": ("SNR-p", 2), "snr": ("SNR", 2), "si_sdr": ("SI-SDR", 2),
           "snr_speech": ("SNR-sp", 2), "pauses": ("pauses", 2),
           "pesq": ("PESQ", 3), "error": ("error", 5)}


def ratio_db(a, b):
    return 10 * torch.log10((a @ a) / (b @ b + 1e-12)).item()


def snr(clean, est):
    return ratio_db(clean, est - clean)


def si_sdr(clean, est):
    target = (est @ clean) / (clean @ clean) * clean
    return ratio_db(target, est - target)


def perceived(clean, goal, est, sr):
    """The slow scores, for a worker process."""
    s = score_pair(clean, est, sr)
    return {"estoi": s["estoi"], "estoi_p": compute_stoi(goal, est, sr, extended=True), "stoi": s["stoi"],
            "pesq": s["pesq"]}


def score(clean, est, cfg):
    """The quick ones."""
    a, b = (torch.log1p(analysis(w, cfg["stft"]["n_fft"], cfg["stft"]).abs()) for w in (clean, est))
    own = cfg["twomic"]
    speech, pauses = speech_and_pauses(est[None], clean[None], round(own["speech_frame"] * cfg["data"]["sample_rate"]),
                                       own["speech_range"], 60.0)
    return {"snr_speech": speech.item(), "pauses": pauses.item() or float("nan"), "error": (a - b).pow(2).mean().item(), "snr": snr(clean, est), "si_sdr": si_sdr(clean, est)}


def score_all(outputs, scenes, goals, cfg, dnsmos, pool):
    """outputs: the sound per scene -> [scores]."""
    sr = cfg["data"]["sample_rate"]
    slow = [pool.submit(perceived, clean.numpy(), goal, est.numpy(), sr)
            for (_, clean), goal, est in zip(scenes, goals, outputs)]
    rows = []
    for (_, clean), goal, est in zip(scenes, goals, outputs):
        rows.append(score(clean, est, cfg) | {"snr_p": snr(torch.from_numpy(goal), est)})
        if dnsmos:
            mos = dnsmos(est.numpy())
            rows[-1] |= {"sig": mos["SIG"], "ovrl": mos["OVRL"]}
    return [row | s.result() for row, s in zip(rows, slow)]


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
    cfg["twomic"]["mics"] = sorted({m for _, own in loaded.values() for m in own["twomic"]["mics"]})  # all that are needed
    scenes = [tuple(torch.from_numpy(as_float(w)) for w in scene)
              for scene in load_scenes(cfg, args.split, args.num_scenes)]
    goals = [processed(clean.numpy()[None], cfg)[0] for _, clean in scenes]
    model_file = resolve_path(cfg["data"]["dnsmos_model"])
    dnsmos = DNSMOS(model_file) if model_file.exists() else None
    with scorer() as pool:
        noisy = [n[:, 0].contiguous() for n, _ in scenes]
        rows = {"noisy": score_all(noisy, scenes, goals, cfg, dnsmos, pool)}
        for path, (model, own) in loaded.items():
            model.eval()
            print(f"{path}: {describe(own)}")
            outputs = []
            with torch.no_grad():
                for heard, _ in scenes:
                    wavs = heard.T[own["twomic"]["mics"]].contiguous().to(device)
                    outputs.append(enhance(model, wavs, own).cpu())
            rows[path] = score_all(outputs, scenes, goals, cfg, dnsmos, pool)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f)
    means = {name: {m: float(np.nanmean([r[m] for r in rs])) for m in rs[0]} for name, rs in rows.items()}
    print(f"{len(scenes)} {args.split} scenes")
    width = max(len(name) for name in means) + 2
    shown = {m: c for m, c in COLUMNS.items() if m in means["noisy"]}
    print(" " * width + "".join(f"{title:>9s}" for title, _ in shown.values()))
    for name, mean in means.items():
        print(f"{name:{width}s}" + "".join(f"{mean[m]:9.{digits}f}" for m, (_, digits) in shown.items()))
    return means


if __name__ == "__main__":
    main()
