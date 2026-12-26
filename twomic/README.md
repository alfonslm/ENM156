# Denoiser with more than one microphone

The denoiser of this repository with a second or a third microphone. Besides
what the normal model sees, it gets each other microphone's levels and, per
frequency band, how much later the sound arrived there. That tells it which
direction each band's sound came from, which a single microphone can't.

Everything here is new code that uses `src/denoiser/` without changing it. The
other microphones are extra *input to the model*; nothing is subtracted or
combined before it.

## What is needed

- Microphones of the same kind, normally in a line pointing at the talker, recorded at
  the same moment: the channels of one audio interface. The nearest to the
  talker is number 0.
- A model trained for their places. The simulated recordings have four, and a
  model listens to some of them (`twomic.mics`):

  | `twomic.mics` | behind the first |
  |---|---|
  | `[0]` | one microphone |
  | `[0, 2]` (default) | 10.7 mm |
  | `[0, 2, 3]` | 10.7 and 21.4 mm |
  | `[0, 1, 2]` | 5.35 mm (the centre) and 10.7 mm |

  For other places, make new scenes with `--set scene.places=...` (in metres)
  and train again. A microphone outside the line is `[behind, up, out from the
  head]` instead of a number.

Staggering the samplers in time doesn't help: below 8 kHz the extra points
follow from their neighbours, and a trained network did no better with them.

## Results

**More microphones help, but no model here is good yet**: speech is a little
clearer than in the untouched sound, and a speech recognizer understands no
more of it.

Three trained models are in `models/`. All are the TCN of `src/denoiser/`
(1.7 million weights) at 8 ms of delay, trained the same way on 4,000 simulated
recordings:

| | `twomic.mics` | places |
|---|---|---|
| `one_mic_8ms.pt` | `[0]` | |
| `two_mics_8ms.pt` | `[0, 2]` | 10.7 mm apart |
| `three_mics_8ms.pt` | `[0, 2, 3]` | in a line, 10.7 mm apart |

Scores on 200 simulated recordings with speech and noise recordings that
training didn't use, all at -3 dB (the noise louder than the speech). The scores
are explained under "Running":

| | ESTOI | SNR | SI-SDR | SNR-sp | pauses | PESQ | words right |
|---|---|---|---|---|---|---|---|
| untouched | 0.370 | -3.3 | -3.3 | -5.6 | -1.4 | 1.08 | **32.0 %** |
| `config.toml`'s defaults, 1 microphone, 32 ms | 0.355 | 3.1 | 0.5 | 1.0 | 12.3 | 1.17 | not counted |
| one microphone | 0.390 | 2.7 | -0.4 | 0.6 | 12.5 | 1.14 | 18.3 % |
| two microphones | 0.449 | 3.2 | 0.5 | 1.0 | 13.5 | 1.19 | 27.9 % |
| three microphones | **0.462** | **3.3** | **0.7** | **1.1** | **14.1** | **1.20** | 31.1 % |

- **The second microphone gives most**: +0.06 ESTOI, against +0.01 for the third.
  Untouched sound reaches 0.462 at 0 dB, so three microphones are worth
  about 3 dB of less noise by that score.
- **Words right** is what Whisper (small.en) wrote down correctly of 2,487 words.
  Three microphones and the untouched sound can't be told apart there; one and
  two are worse than doing nothing. Whisper was trained on noisy speech, so
  people may judge differently, and nobody has been asked.
- **6 ms instead of 8** costs about 0.003 ESTOI and 0.15 dB SNR.
- **A third microphone in the centre** of the first two adds almost nothing
  (0.452).
- **A triangle**, 10.7 mm on each side and upright along the head, does slightly
  worse than the 21.4 mm line: 0.443 and 0.444 ESTOI against 0.455 twice, and
  0.12 dB less SNR (models trained twice each on 3,000 other recordings that hold
  both layouts, so these don't compare with the table).
- **In rooms with hard stone walls all of them fail**: untouched sound scores 0.360
  and the three models 0.315, 0.322 and 0.321. No such room was in the training.

## Running

From the repository's root, with the setup of the root `README.md`:

```bash
# denoise a WAV file with a channel per microphone (any sample rate; written as 16 kHz mono)
.venv/bin/python -m twomic.denoise recording.wav denoised.wav --model twomic/models/two_mics_8ms.pt

# make scenes: simulated recordings from normal ones
.venv/bin/python -m twomic.make_scenes data/scenes train --count 4000 --speech speech/ --noise noise/
.venv/bin/python -m twomic.make_scenes data/scenes test --count 200 --speech other_speech/ --noise other_noise/
.venv/bin/python -m twomic.make_scenes data/scenes train --count 4000        # from VoiceBank-DEMAND

# or from a small part of DNS-4 (6 GB to download, about 4 GB kept)
.venv/bin/python -m twomic.get_dns4 data/dns4
.venv/bin/python -m twomic.make_scenes data/scenes train --count 8000 --speech data/dns4/speech --noise data/dns4/noise

# train and score
.venv/bin/python -m twomic.train --set stft.n_fft=128 --set stft.hop=64
.venv/bin/python -m twomic.evaluate --model runs/twomic/model.pt --model runs/default/model.pt

# tests (no dataset)
for t in twomic/tests/test_*.py; do .venv/bin/python "$t" || break; done
```

**Without a GPU of your own:** open
[`train_on_colab.ipynb` in Colab](https://colab.research.google.com/github/alfonslm/ENM156-fork/blob/main/twomic/train_on_colab.ipynb)
and choose Runtime > Run all. Its first cell lists the models to train.

**Training** works on pieces of audio, like `src/train_pesq.py`. Its loss is
how much of the speech is understood (ESTOI, `twomic.clarity_weight`) plus a
smaller share of the frames' distance to the target (`twomic.frame_weight`).
`--set twomic.snr_weight=1` adds the SNR against the target, which those two
hardly see. `--set twomic.speech_weight=1 --set twomic.pause_weight=0.05` instead
judges speech and pauses apart: the SNR of every 32 ms with speech in it, and
how quiet the noise left between the words is. With
`--set twomic.clarity_weight=0 --set twomic.frame_weight=0` too, a model is
trained on that alone, so it can't learn to please the clarity score it is
later judged by. Keep the pauses' weight that low: in short trials 0.1 and more
made models turn everything down, speech too. `--set twomic.words_weight=1` adds a penalty for wrong speech: a
trained speech recognizer (wav2vec 2.0, 360 MB, downloaded by torchaudio)
writes down the target, and the output costs more the worse it fits those
letters, most where it clearly says something else. It is used in training only
and hears English only. All of these are off by default.
`--set twomic.loop=true` gives the model its own last output frame as one more
input, which adds no delay. Training imitates that loop with a few passes over
the whole clip (`twomic.loop_passes`); validation, scoring and denoising run it
frame by frame, as it would live.
The target (`twomic.target`) is the talker's voice made easier to follow, by a
gentle compressor per frequency band and a de-esser (`[target]`), or the voice
as recorded (`"clean"`).

**Scores:** `evaluate.py` lists ESTOI, against the clean voice and against the
processed one, STOI, PESQ, and DNSMOS if its model is downloaded
(`docs/datasets.md`). *SNR-p* is the SNR against the processed voice, for models
trained towards it: the plain SNR and SI-SDR count that change to the voice as
an error. `model.mask_bound` limits both: 1.0, `config.toml`'s, never turns any
frequency up, so that at 6 and 8 ms even a perfect model stays at about 16 dB SNR
in scenes at -3 dB; with 1.5 it would reach about 30.

`words.py` counts the words that come out right, wrong, invented and missing,
as heard by another recognizer (Whisper, `pip install openai-whisper`): judge a
model trained with `words_weight` by this, not by the loss it was trained on.

**Delay:** a frame delays the sound by its own length. `config.toml`'s 512
samples are 32 ms; `stft.n_fft=128` with `stft.hop=64` is 8 ms and 96 with 48 is
6 ms, both before any computing time.

**Fewer inputs:** `--set twomic.bands=32` merges the levels the network sees
into about 32 bands, narrow at low frequencies and wide at high ones, and the
direction into `twomic.direction_bands` (8). The output still has every
frequency bin.

For a hard test, such as speech at -3 dB in two to four mixed noises, make
scenes with `--set scene.snr=[-3,-3] --set scene.point_noises=[1,3]`.

Settings: `twomic/settings.toml`, plus `[stft]`, `[model]`, `[tcn]`, `[train]`
and `[pesq]`'s batch size and piece length of `config.toml`
(`train.output_dir` is replaced by `twomic.output_dir`). `--set` works for
both; a `--config` file can only hold `config.toml`'s.

**Distinct sounds:** `make_scenes --events FOLDER` puts one, such as something falling, into half of the
scenes (`scene.event_share`), as part of what a model should give. `curriculum/` uses it.

## The simulated sound

Each scene (`scene.py`) is a room of random size with a talker, up to three
noise sources and background noise from 24 directions around the
microphones:

- **Echoes**: the first 60 ms one by one (image method), then a tail that
  decays for 0.15–0.6 s and reaches the microphones from all sides.
- **Talker**: 0.3–1.5 m away, up to 20 degrees off the line through the
  microphones. The target is the talker *with* the room's echoes: the model
  is taught to remove noise, not the room.
- **Microphones**: the others differ from the first by about 1 dB and 3 degrees,
  and all have their own hiss. With perfect microphones a model would rely
  on differences too small for real ones.

## Files

| | |
|---|---|
| `settings.toml`, `settings.py` | microphones, scenes |
| `scene.py` | the simulated rooms, noise and microphones |
| `get_dns4.py` | fetches a small part of the DNS-4 speech and noise, for `make_scenes.py` |
| `make_scenes.py` | writes scenes as parquet files, from WAV folders or VoiceBank-DEMAND |
| `target.py` | the compressor and de-esser of the training target |
| `inputs.py` | what the model sees |
| `model.py` | the project's MLP and TCN with a wider first layer, checkpoints |
| `train.py`, `evaluate.py`, `denoise.py`, `words.py` | the commands above, and the word count |
| `train_on_colab.ipynb` | makes scenes and trains on a free Google Colab GPU; models go to Google Drive |
| `models/` | trained models (see "Results") |

## Limits

- **Never tried with real microphones.** All results are on simulated rooms,
  with the microphones in free air: no head, ear or shell.
- **One training run per model** in the results table. Two runs of the same three
  microphones differed by 0.001 ESTOI and 0.04 dB SNR at most.
- **Speech and noise come from MS-SNSD**, a small set. Its test recordings are not
  its training recordings, but the *kinds* of noise overlap (typing, air
  conditioning and so on), so a new kind of noise may do worse. The scores can't be
  compared with those published for N-DNS or VoiceBank-DEMAND.
- **Far from the goals**: 20 dB SNR would need an ESTOI of about 0.92 on these recordings.
- Not in the plugin: it treats a stereo track as two separate recordings, and
  `plugin/tools/export.py` doesn't know this input. The one-microphone models
  are normal checkpoints.
- `denoise.py` handles whole files. The frames are causal, so live use is
  possible, but there is no streaming version yet.
- `mlp` and `tcn` only (no spiking network, no learned filterbank), and
  `config.toml`'s PESQ and STOI losses aren't used.
