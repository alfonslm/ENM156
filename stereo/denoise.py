"""
Denoises a WAV file recorded with microphones at both ears, written as a
16 kHz stereo file. Its channels must be the microphones the model listens to:
the left ear's, front to rear, and then the right ear's.

  .venv/bin/python -m stereo.denoise recording.wav denoised.wav --model stereo/models/MODEL.pt
"""
import argparse
from math import gcd

import soundfile as sf
import torch
from scipy.signal import resample_poly

from denoiser.config import add_config_args, get_device

from .model import describe, enhance, load_checkpoint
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
    sr = cfg["data"]["sample_rate"]
    needed = 2 * len(cfg["stereo"]["mics"])
    if wav.shape[1] != needed:
        raise SystemExit(f"{args.input} has {wav.shape[1]} channel(s); the model needs {needed}, {needed // 2} per ear")
    if file_sr != sr:
        common = gcd(sr, file_sr)
        wav = resample_poly(wav, sr // common, file_sr // common, axis=0).astype("float32")
    with torch.no_grad():
        out = enhance(model.eval(), torch.from_numpy(wav.T.copy()).to(device), cfg)
    sf.write(args.output, out.cpu().numpy().T, sr)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
