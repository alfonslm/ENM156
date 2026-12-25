# Stereo denoiser: two microphones at each ear

A denoiser for a pair of hearing aids joined by a cord. Each ear has two
microphones 10.7 mm apart, as in [`twomic/`](../twomic/README.md). One network
hears all four and cleans the front microphone of each ear, so the wearer gets
a separate sound for the left and the right ear.

Everything here is new code that uses `twomic/` and `src/denoiser/` without
changing them.

## Results

200 simulated test scenes at -3 dB, with talkers and noises that no model was
trained on; mean of both ears. ESTOI is the speech clarity the models are judged by. One
training run each, so small differences between models could be chance.

| | ESTOI, 8 ms | ESTOI, 6 ms | SNR, 8 ms | level error between the ears, 8 ms | time error, 8 ms |
|---|---|---|---|---|---|
| untouched | 0.381 | 0.381 | -3.4 dB | 4.1 dB | 186 us |
| `twomic`'s TCN on each ear | 0.440 | 0.436 | 3.2 dB | 5.2 dB | 197 us |
| connected, 2+2 microphones | 0.455 | 0.452 | 3.2 dB | 3.9 dB | 187 us |
| connected, 3+3 microphones | 0.464 | 0.462 | 3.4 dB | 3.9 dB | 187 us |

- Connecting the ears helps a little, and a third microphone per ear about half as much
  again. `twomic`'s models (`tcn_2mic_*_louder`) had never heard a head, see "Comparison".
- The level difference between the ears is kept about as well as in the noisy
  sound, not better, and so is the time difference.
- **The goal is far away:** 0.92, the ESTOI of untouched sound at 20 dB SNR on these scenes.
- One likely reason: a mask on one microphone can't cancel noise, which several
  microphones together can. The best fixed mix of the microphones per scene, worked out
  with the clean speech at hand and without a network, reaches 0.431 with an ear's own two,
  0.466 with 2+2 and 0.494 with 3+3. `stereo.mix=true` lets the network add up the
  microphones itself. It is off by default and no model has been trained with it.

## How it works

- **Input:** what the two-microphone model sees, for each ear, plus the phase
  of the right front microphone against the left front one. Across a head
  that difference is large enough to tell directions apart at low frequencies,
  where microphones 1 cm apart hear nearly the same.
- **Output:** a complex mask per ear, applied to that ear's own front microphone.
  No sound is moved from one ear to the other, unless `stereo.mix` is on.
- **Training:** the two-microphone model's loss, averaged over the ears, plus the
  error in the level and phase difference between the ears
  (`stereo.space_weight`). Those tell a listener where the talker is.
  The compressor of the target turns both ears by the same amount, for the same reason.

There is no delay between the ears, as with a cord. A wireless link would make
the other ear's sound arrive late, which isn't simulated.

## Comparison

The notebook trains the connected network with two and with three microphones per
ear, at 8 and 6 ms, and scores `twomic`'s two-microphone TCNs on the same test
scenes, each ear by itself.

| at 8 ms | hears | weights |
|---|---|---|
| connected, `tcn.channels=354` | 2+2 microphones | 3.43 M |
| the same, `stereo.mics=[0,1,2]` | 3+3 microphones | 3.57 M |
| `twomic`'s TCN, once per ear | an ear's own 2 | 1.71 M |

The connected ones are twice the size because they do the work of two one-ear
models. `twomic`'s were trained without a head, on open-air scenes, and without the
loss for the differences between the ears, so part of a gain over them can come from
that. `stereo.connected=false` trains a one-ear model on the scenes with a head, which
would tell the two apart.

## Running

From the repository's root, with the setup of the root `README.md`:

```bash
# scenes: simulated recordings from normal ones (16 kHz WAV files)
.venv/bin/python -m stereo.make_scenes data/stereo train --count 4000 --speech speech/ --noise noise/
.venv/bin/python -m stereo.make_scenes data/stereo test --count 200 --speech other_speech/ --noise other_noise/ \
    --set scene.snr=[-3,-3] --set scene.point_noises=[1,3] --set scene.clean_share=0.0

# train at 8 ms (6 ms: n_fft=96, hop=48) and score
.venv/bin/python -m stereo.train --set model.type=tcn --set model.mask_bound=1.5 \
    --set stft.n_fft=128 --set stft.hop=64 --set stft.long_factor=0
.venv/bin/python -m stereo.evaluate --model runs/stereo/model.pt

# denoise a WAV file: the left ear's microphones, front to rear, then the right ear's -> stereo, 16 kHz
.venv/bin/python -m stereo.denoise recording.wav denoised.wav --model runs/stereo/model.pt

# tests (no dataset)
for t in stereo/tests/test_*.py; do .venv/bin/python "$t" || break; done
```

`train_on_colab.ipynb` does all of it on a free Google Colab GPU: scenes, the
models of the comparison, and their scores.

`model.mask_bound` is 1.5 because `config.toml`'s 1.0 never turns a frequency up,
which keeps even a perfect model at about 16 dB SNR at these delays
(`twomic/README.md`).

## The simulated sound

`twomic`'s rooms with a head in them (`head.py`, `scene.py`):

- **Head:** a hard sphere of 8.75 cm radius, for which the exact answer is known
  (Duda & Martens 1998). The far ear hears sounds later, by up to about 0.7–0.8 ms, and
  with less of the high tones. Every echo and all noise goes around the head too.
- **Microphones:** on the sphere, an ear's first two centred 100 degrees from the nose.
  The recordings have a third one 21.4 mm behind the first (`scene.places`); a model listens to those of `stereo.mics`.
  They differ by about 1 dB and 3 degrees and have their own hiss.
- **Talker:** 0.5–1.5 m away, up to 45 degrees to either side.
- **Level of the noise:** the SNR is that of both front microphones' mean power, so with a talker
  or a noise to one side the two ears differ.
- 5% of the scenes have almost no noise, so a model learns to leave clean speech alone.

## Limits

- **Never tried with real microphones or a real head.** A sphere has no outer
  ears, hair or shoulders, and the simulated head doesn't move during a scene.
- `denoise.py` handles whole files. The frames are causal, so live use is
  possible, but there is no streaming version, and the plugin doesn't know this input.
- `mlp` and `tcn` with a complex mask only.

## Files

| | |
|---|---|
| `settings.toml`, `settings.py` | the settings of `[stereo]`, `[scene]` and `[target]` |
| `head.py` | how a head changes the sound at a microphone on it |
| `scene.py`, `make_scenes.py` | the simulated recordings |
| `model.py` | what the network sees, its first and last layers, checkpoints |
| `target.py`, `space.py` | the training target for two ears; the errors between the ears |
| `train.py`, `evaluate.py`, `denoise.py` | the commands above |
| `train_on_colab.ipynb` | trains and scores the comparison on Google Colab |
