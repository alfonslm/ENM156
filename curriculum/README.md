# Training from easy sounds to hard ones

Trains one small model (`twomic/`'s TCN, 1.8 M weights, 7.5 ms frames, three microphones in
a 10.7 mm triangle) in stages, each from the model of the one before:

| Stage | Voices | Noise |
|---|---|---|
| `1_white` | made up (text to speech), no echoes | white |
| `2_coloured` | the same | white, pink, brown |
| `3_steady` | recorded, and as many made-up ones, in rooms | and recordings that are mostly noise |
| `4_all` | the same | all noise, and in half the scenes a distinct sound to keep |
| `5_leftovers` | the same | the same, and a third more like what stage 4's model leaves behind, per frequency band (`leftovers.py`) |

In one of 20 recordings of stage 4 nobody talks, and the target is silence (or the
distinct sound alone). Of a distinct sound, such as a falling kettle, the splash
counts as noise: `split.py` makes the part to keep. No sound is faded in or out, so
a model has no fade to learn.

Every stage has speech from 8 dB below the noise to 20 dB above it. In the
first two the target is the dry voice that went in.

## What counts as noise

`noisiness.py` measures it: the share of a recording's energy that the steady
background of the second before and after explains. On ESC-50's labels it ranks
steady kinds (rain, wind, engines, ...) above distinct ones (knocks, glass, a
dog, ...) in 93 % of all pairs. The middle values are 1.00 for a vacuum cleaner, 0.99 for
an engine, 0.18 for a knock, 0.05 for breaking glass and 0.00 for opening a can.

- At most 0.3: a distinct sound. It is part of the target, so the model learns to keep it.
- Everything else is noise and is turned down, traffic included. What can't be
  told apart from noise is the wearer's to bring back, with the wet/dry mixer.
- Other people talking is noise at any score.

It measures steadiness only: a constant horn or siren counts as noise.

## Running

```bash
.venv/bin/pip install "piper-tts>=1.9" kokoro-onnx
.venv/bin/python -m curriculum.run data/from_easy runs/from_easy --name triangle
.venv/bin/python curriculum/tests/test_curriculum.py      # no dataset
```

Or [`train_on_colab.ipynb` in Colab](https://colab.research.google.com/github/alfonslm/ENM156-fork/blob/main/curriculum/train_on_colab.ipynb).
The microphones' places are one setting (`--places`, `PLACES` in the notebook); the
recordings are made for them. The test scenes hold the triangle and the 21.4 mm row
of the older models at once, so both are scored on the same scenes.

## Scores

`score.py` lists what it measures and on which scenes. Two things to know:

- **What counts is the improvement.** Every record holds the scores of the untouched
  sound, the model's, and the difference.
- **Learning by heart.** The *fresh* scenes are made-up voices no stage has, reading random
  lorem ipsum in newly made noise; *seen* are sounds the model trained on. If *seen*
  improves and *fresh* doesn't, the model is memorising. `get_sounds.py --fresh-seed 1`
  makes other sentences and noise.

Any one-ear model can be scored: `python -m curriculum.score SOUNDS --model NAME=model.pt --records records/`.
The table shows clarity, SNR and SI-SDR before and after the model. `--samples samples/`
also saves a few scenes as separate `-dry.wav`, `-before.wav` and `-after.wav` files.

## A second output 4 ms later, against rumble

`twomic.late_channels=256` adds a second network that hears the same sound; its output plays
`late_frames` hops (4 ms each) after the 8 ms one and is added to it. All numbers: one microphone, 8 ms
frames, 60 scenes at -3 dB, one training run each.

**As a mask on the frame it was made from** it gave nothing (0.2 to 0.4 dB below 600 Hz, for twice the
network), and stayed silent when rewarded for low sound: 8 ms is too short to continue a slow tone.

**As a make-up output** it helps at the very bottom. With `late_only=true` the trained 8 ms model is locked, so
muting the late output gives exactly that model. With `late_taps=10` the late output is mixed from the last
40 ms below 500 Hz. `late_reward=1` pays it for the sum's SNR below 200 Hz. Gain over the locked model:

| | after 10 rounds with the reward | after 10 more without | 20 rounds, never rewarded | as the second, but no extra delay |
|---|---|---|---|---|
| noise removed 30-80 Hz: brown | 2.0 dB | 1.2 dB | 1.2 dB | 3.3 dB |
| 50 Hz hums | 2.9 dB | 2.0 dB | 2.5 dB | 5.2 dB |
| real noises (not trained on) | 1.2 dB | 0.3 dB | 0.4 dB | 2.5 dB |
| below 600 Hz: brown | 0.1 dB | 0.2 dB | 0.1 dB | 1.2 dB |
| real noises | -0.1 dB | -0.1 dB | -0.1 dB | 0.3 dB |
| clarity: brown | +0.007 | +0.015 | +0.016 | +0.030 |
| real noises | +0.001 | +0.005 | +0.006 | +0.011 |

So the reward helps only while it is on, and the 4 ms cost more than half of the gain: the past frames are what
helps. Training the 8 ms model alone for as long changed clarity by -0.015 to +0.002.
`rumble.py` makes this comparison, `late_level.py` measures how loud the late output is.

## Goals

| | Goal | Measured by |
|---|---|---|
| noise | at least 20 dB of what is noise-like removed, in every test | `noise` |
| delay | at most 8 ms in total | frame length plus computing time. The N-DNS challenge counts the same way: the STFT window, the encoder and decoder's computing time, and any lag of the network |

`si_sdr` is there to compare with other models. These scenes aren't the N-DNS challenge's, so it
can't be compared with published numbers.

8 ms frames would be just over the limit, so `stages.toml` has 7.5 ms ones.

## Limits

- All scenes are simulated; no real hearing aid recordings.
- ESC-50 is for non-commercial use (CC BY-NC 3.0), so models trained on stage 3 or 4 are too.
- ESC-50 has no falling pan. The closest are breaking glass, opening a can and knocks.
