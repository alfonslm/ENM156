# Training over night on Colab

[Open the notebook in Colab](https://colab.research.google.com/github/alfonslm/ENM156-fork/blob/claude/project-thread-ju2zyh/overnight/train_overnight.ipynb),
choose **Runtime > Run all**, sign in and allow Google Drive. It then trains the models in
[`queue.toml`](queue.toml) from top to bottom, for at most `HOURS` (10), and gives the GPU back.

| File | |
|---|---|
| `train_overnight.ipynb` | the notebook: Drive, the code, and the call to the worker |
| `queue.toml` | what to train; add a `[[job]]` for a new model, under a new name; `on_hold = true` keeps one there without training it |
| `worker.py` | makes the recordings, trains, saves and carries on |
| `tests/test_worker.py` | tiny trainings on made-up sound, with cuts in them |

Making 8000 recordings takes about 40 minutes on Colab's two processor cores (0.28 s each, measured on a machine
without a GPU). Only the first model waits for them: later ones are made while a model trains, if 5 GB of
memory are free, and given up if it runs short.
Recordings are made from MS-SNSD, or from a part of DNS-4 with `sound = "dns4"` (`twomic/get_dns4.py`).

## What is on Drive

In `denoiser-models`, where the other notebooks save too:

- `NAME/`: `model.pt`, `best.pt` and `log.txt` of a finished model. A name that has a `model.pt` is skipped.
- `NAME/words.json`: which words of the 200 test recordings a finished one-ear model gets right (`twomic/words.py`).
  Counted after the last training of the night, for the models that don't have it. If Colab ends the session
  before that, a later one does it.
- `unfinished/NAME/`: the model it is working on. Every ten minutes the training's state is written to one of
  two files in turn, so one is whole if the session ends in between. Deleted when the model is finished.
- `overnight-report.txt`: the state of the whole list, written as often.

## After a cut

Run the notebook again. The recordings are made anew (the same arguments give the same ones), and the unfinished
training goes on with the code it began with, from its last saved round. `twomic.resume` and `stereo.resume` do that in the
trainers; on the CPU the result is exactly that of a training without a cut (`tests/test_worker.py`). A job
whose settings changed in the meantime starts over. A job that fails is tried once more, then the next one runs.

## Limits

- Google promises the free tier no GPU and no length of time: a session lasts
  [at most 12 hours](https://research.google.com/colaboratory/faq.html), depending on availability and on what
  you used before. The worker doesn't try to get around that.
- The list is read once, at the start. What is added during the night is trained the next time.
- Don't run another training notebook at the same time: a model that both train is trained twice (the one that
  finishes first is kept).
- Not run on Colab's GPU yet.
