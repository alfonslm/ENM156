"""
Denoises a WAV file recorded with several microphones, written as 16 kHz mono.
The channels must be the microphones the model listens to, in the order it
prints, the one nearest the talker first.

  .venv/bin/python -m twomic.denoise recording.wav denoised.wav --model twomic/models/two_mics_8ms.pt
"""
import argparse
from math import gcd

import soundfile as sf
import torch
from scipy.signal import resample_poly

from denoiser.config import add_config_args, get_device

from .inputs import enhance
from .model import describe, load_checkpoint
from .settings import load_settings


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--model", required=True)
    add_config_args(ap)
    args = ap.parse_args(argv)
    cfg = load_settings(args.set)
    device = get_device(cfg)
    model, cfg = load_checkpoint(args.model, cfg, device)
    print(describe(cfg))
    wav, file_sr = sf.read(args.input, dtype="float32", always_2d=True)
    mics, sr = len(cfg["twomic"]["mics"]), cfg["data"]["sample_rate"]
    if wav.shape[1] < mics:
        raise SystemExit(f"{args.input} has {wav.shape[1]} channel(s); the model needs {mics}, one per microphone")
    if file_sr != sr:
        common = gcd(sr, file_sr)
        wav = resample_poly(wav, sr // common, file_sr // common, axis=0).astype("float32")
    with torch.no_grad():
        out = enhance(model.eval(), torch.from_numpy(wav[:, :mics].T.copy()).to(device), cfg)
    sf.write(args.output, out.cpu().numpy(), sr)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
