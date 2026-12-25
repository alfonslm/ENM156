"""
What a two-microphone model sees: microphone 0's frames exactly as
denoiser/pipeline.py makes them for a normal model, then for the second
microphone

  its short log1p magnitudes (the levels differ a little), and
  the cosine and sine of its phase relative to microphone 0's, per bin: how
  much later the sound arrived, which is where the direction is

The output is the normal model's, for microphone 0, so the project's targets,
loss and synthesis are used unchanged. Waveforms are (..., mics, samples).
"""
import torch

from denoiser import pipeline
from denoiser.features import analysis, frame_spectrum, front_padding, synthesis, widest_window


def n_inputs(cfg):
    return pipeline.io_sizes(cfg)[0] + 3 * pipeline.n_freq(cfg) * (cfg["twomic"]["mics"] - 1)


def second_mic_frames(spec, reference):
    """Two (..., F, T) spectra -> (..., T, 3F). A bin with no sound gives zeros."""
    cross = spec * reference.conj()
    turn = cross / cross.abs().clamp(min=1e-12)
    return torch.cat([torch.log1p(spec.abs()), turn.real, turn.imag], dim=-2).transpose(-1, -2)


def features(wavs, cfg):
    """Microphone 0's short spectrum (..., F, T) and the input frames (..., T, n_inputs)."""
    spec, x = pipeline.features(wavs[..., 0, :], cfg)
    if cfg["twomic"]["mics"] == 2:
        second = analysis(wavs[..., 1, :], cfg["stft"]["n_fft"], cfg["stft"])
        x = torch.cat([x, second_mic_frames(second, spec)], dim=-1)
    return spec, x


def segment_frames(noisy, clean, first, cfg):
    """pipeline.segment_frames for a list of each microphone's (B, samples) segments."""
    x, y = pipeline.segment_frames(noisy[0], clean, first, cfg)
    if cfg["twomic"]["mics"] == 2:
        stft = cfg["stft"]
        skip = front_padding(widest_window(stft), stft) - front_padding(stft["n_fft"], stft)
        used = slice(skip, skip + (x.shape[1] - 1) * stft["hop"] + stft["n_fft"])
        reference, second = (frame_spectrum(wav[:, used], stft["n_fft"], stft["hop"]) for wav in noisy)
        in_clip = first.to(x.device)[:, None] + torch.arange(x.shape[1], device=x.device) >= 0
        x = torch.cat([x, second_mic_frames(second, reference) * in_clip[..., None]], dim=-1)
    return x, y


def output_spec(model, wavs, cfg):
    """The denoised short spectrum (..., F, T) of microphone 0."""
    spec, x = features(wavs, cfg)
    return pipeline.output_spec(model(x), x, spec, cfg)


def enhance(model, wavs, cfg):
    """Noisy (..., mics, samples) -> microphone 0 denoised, (..., samples)."""
    return synthesis(output_spec(model, wavs, cfg), cfg["stft"], wavs.shape[-1])
