# Two-microphone denoiser

The denoiser of this repository with a second microphone. Besides what the
normal model sees, it gets the second microphone's levels and, per frequency
band, how much later the sound arrived there. That tells it which direction
each band's sound came from, which a single microphone can't.

Everything here is new code that uses `src/denoiser/` without changing it. The
second microphone is extra *input to the model*; nothing is subtracted or
combined before it.

## What is needed

- Two microphones of the same kind, **10.7 mm apart**, one nearer the talker
  than the other (the talker roughly in line with both), recorded at the same
  moment: two channels of one audio interface. Channel 1 is the near one.
- A model trained for that spacing. For another one, make new scenes with
  `--set scene.spacing=...` (in metres) and train again.

Staggering the samplers in time doesn't help: below 8 kHz the extra points
follow from their neighbours, and a trained network did no better with them.

## Results

Not measured yet: the models are still being trained.

## Running

From the repository's root, with the setup of the root `README.md`:

```bash
# denoise a two-channel WAV file (any sample rate; written as 16 kHz mono)
.venv/bin/python -m twomic.denoise recording.wav denoised.wav --model twomic/models/two_mics_tcn.pt

# make scenes: simulated two-microphone recordings from normal ones
.venv/bin/python -m twomic.make_scenes data/scenes train --count 4000 --speech speech/ --noise noise/
.venv/bin/python -m twomic.make_scenes data/scenes test --count 250 --speech other_speech/ --noise other_noise/
.venv/bin/python -m twomic.make_scenes data/scenes train --count 4000        # from VoiceBank-DEMAND

# train and score
.venv/bin/python -m twomic.train                                             # config.toml's settings
.venv/bin/python -m twomic.train --set model.type=tcn --set train.crop_frames=200 --set train.batch_size=1600
.venv/bin/python -m twomic.evaluate --model runs/twomic/model.pt --model twomic/models/two_mics_tcn.pt

# tests (no dataset)
.venv/bin/python twomic/tests/test_scene.py
.venv/bin/python twomic/tests/test_model.py
.venv/bin/python twomic/tests/test_tools.py
```

**Fewer inputs:** `--set twomic.bands=32` merges the levels the network sees
into about 32 bands, narrow at low frequencies and wide at high ones, and the
direction into `twomic.direction_bands` (8). With `model.output=mask` that is 48
inputs instead of 1028. A complex mask, the default output, also needs the
first microphone's full spectrum, so there it is 562 instead of 1542. The
output still has every frequency bin.

**Delay:** `config.toml`'s frames of 512 samples delay the sound by 32 ms. For
8 ms, train with `--set stft.n_fft=128 --set stft.hop=64`.

`evaluate.py` lists the error training minimizes, the SNR and SI-SDR of the
sound, PESQ and STOI. For another test, such as speech at -3 dB in two to four
mixed noises, make scenes with
`--set scene.snr=[-3,-3] --set scene.point_noises=[1,3]`.

Settings: `twomic/settings.toml`, plus `[stft]`, `[model]`, `[tcn]` and
`[train]` of `config.toml` (`train.output_dir` is replaced by
`twomic.output_dir`). `--set` works for both; a `--config` file can only hold
`config.toml`'s.

## The simulated sound

Each scene (`scene.py`) is a room of random size with a talker, up to three
noise sources and background noise from 24 directions around the
microphones:

- **Echoes**: the first 60 ms one by one (image method), then a tail that
  decays for 0.15–0.6 s and reaches the microphones from all sides.
- **Talker**: 0.3–1.5 m away, up to 20 degrees off the line through the
  microphones. The target is the talker *with* the room's echoes: the model
  is taught to remove noise, not the room.
- **Microphones**: the second one differs by about 1 dB and 3 degrees, and
  both have their own hiss. With two perfect microphones a model would rely
  on differences too small for real ones.

## Files

| | |
|---|---|
| `settings.toml`, `settings.py` | microphones, scenes |
| `scene.py` | the simulated rooms, noise and microphones |
| `make_scenes.py` | writes scenes as parquet files, from WAV folders or VoiceBank-DEMAND |
| `inputs.py` | what the model sees |
| `model.py` | the project's MLP and TCN with a wider first layer, checkpoints |
| `train.py`, `evaluate.py`, `denoise.py` | the commands above |
| `models/` | trained models (see "Results") |

## Limits

- **Never tried with real microphones.** All results are on simulated rooms.
- Not in the plugin: it treats a stereo track as two separate recordings, and
  `plugin/tools/export.py` doesn't know this input. The one-microphone models
  are normal checkpoints.
- `denoise.py` handles whole files. The frames are causal, so live use is
  possible, but there is no streaming version yet.
- `mlp` and `tcn` only (no spiking network, no learned filterbank), and
  `train.clean_share` isn't used.
- Trained on the error of the spectrum only, like the deprecated
  `src/train.py`: `src/train_pesq.py`'s PESQ and STOI losses aren't used.
