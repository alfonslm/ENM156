"""
What a model with more microphones sees: microphone 0's frames exactly as
denoiser/pipeline.py makes them for a normal model, then for each other
microphone

  its short log1p magnitudes (the levels differ a little), and
  the cosine and sine of its phase relative to microphone 0's, per bin: how
  much later the sound arrived, which is where the direction is

The output is the normal model's, for microphone 0, so the project's targets,
loss and synthesis are used unchanged. Waveforms are (..., mics, samples), with
the microphones of twomic.mics in that order.
"""
import torch

from denoiser import pipeline
from denoiser.features import analysis, synthesis


def n_inputs(cfg):
    return pipeline.io_sizes(cfg)[0] + 3 * pipeline.n_freq(cfg) * (len(cfg["twomic"]["mics"]) - 1)


def other_mic_frames(spec, reference):
    """Two (..., F, T) spectra -> (..., T, 3F). A bin with no sound gives zeros."""
    cross = spec * reference.conj()
    turn = cross / cross.abs().clamp(min=1e-12)
    return torch.cat([torch.log1p(spec.abs()), turn.real, turn.imag], dim=-2).transpose(-1, -2)


def features(wavs, cfg):
    """Microphone 0's short spectrum (..., F, T) and the input frames (..., T, n_inputs)."""
    spec, x = pipeline.features(wavs[..., 0, :], cfg)
    others = [other_mic_frames(analysis(wavs[..., m, :], cfg["stft"]["n_fft"], cfg["stft"]), spec)
              for m in range(1, len(cfg["twomic"]["mics"]))]
    return spec, torch.cat([x, *others], dim=-1)


def run_model(model, wavs, cfg):
    """Noisy (..., mics, samples) -> microphone 0 denoised (..., samples), and
    the model's output and input frames, for the frame loss."""
    spec, x = features(wavs, cfg)
    pred = model(x)
    return synthesis(pipeline.output_spec(pred, x, spec, cfg), cfg["stft"], wavs.shape[-1]), pred, x


def enhance(model, wavs, cfg):
    return run_model(model, wavs, cfg)[0]


def split_output(model, wavs, clean, cfg):
    """(speech, noise) in the output: what the model did to each frequency of
    microphone 0 at each moment, done to the talker and to the noise alone.
    The two add up to enhance()'s output."""
    stft = cfg["stft"]
    spec, x = features(wavs, cfg)
    out = pipeline.output_spec(model(x), x, spec, cfg)
    gain = out * spec.conj() / (spec.abs() ** 2).clamp(min=1e-12)
    parts = (clean, wavs[..., 0, :] - clean)
    return tuple(synthesis(gain * analysis(p, stft["n_fft"], stft), stft, wavs.shape[-1]) for p in parts)
