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
| `6_distinct` | the same | those of `4_all`, with distinct sounds louder and in 8 of 10 scenes |
| `7_hums` | the same | the same, and more hums |
| `8_gate` | the same | the same, with distinct sounds down to 15 dB below the voice. Where the voice is 8 dB louder they leave the target (`scene.voice_gate`, a first value that may change). In 1 of 5 recordings nobody talks, and a distinct sound is above the noise there. Bringing out a sound's body (`twomic/body.py`) comes after the model: as part of the target (`scene.body_ratio`) it made the model turn distinct sounds down 2 to 4 dB more |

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
- Crying babies, sirens, alarms, car horns and church bells are kept at any score, unless the split
  leaves almost nothing of them.
- Everything else is noise and is turned down, traffic included. What can't be
  told apart from noise is the wearer's to bring back, with the wet/dry mixer.
- Other people talking is noise at any score.

It measures steadiness only. A kind such as a dog has recordings on both sides of 0.3, so
the training would have to keep one bark and remove the next. Recordings up to 0.8 of a kind that
also has distinct sounds are therefore left out of the training's noise, but not of the test's.

## Running

```bash
.venv/bin/pip install "piper-tts>=1.9" kokoro-onnx
.venv/bin/python -m curriculum.run data/from_easy runs/from_easy --name triangle
.venv/bin/python curriculum/tests/test_curriculum.py      # no dataset
.venv/bin/python curriculum/tests/test_loudness.py        # no dataset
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

Each record also gives the hours of recordings behind the model (`training_hours`): `real` is all of them, `counted`
is the newest stage's plus 80 % of all earlier ones', because those mostly make it learn faster, or
45 % of those from before the target changed (stage 8's gate, `target` in `stages.toml`). Rounds over the same
recordings aren't counted again.

How loud a clip sounds is a separate report: `python -m curriculum.loudness before.wav after.wav` prints the plain dB,
LUFS and a speech-tilted LUFS side by side. The tilt is ours, not a standard; the file explains it. None of the three is
used in training.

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
