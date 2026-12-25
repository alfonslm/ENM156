"""
Counts the words models get right, wrong and invent: a speech recognizer
(OpenAI's Whisper, `pip install openai-whisper`; not the one that
twomic.words_weight trains with, which a model can learn to please) writes down
the clean voice and each model's output, and the two texts are compared.

  right     share of the clean voice's words that are in the output
  wrong     words replaced by another one, per word of the clean voice
  invented  words added where there were none, likewise
  missing   words left out, likewise

What it hears in the clean voice counts as the truth, its own mistakes
included. "noisy" is microphone 0 without any model.

  .venv/bin/python -m twomic.words --model runs/twomic/model.pt \\
      --set twomic.scenes_dir=/path/to/scenes [--json words.json]
"""
import argparse
import json
import re

import numpy as np
import torch

from denoiser.config import add_config_args, get_device

from .inputs import enhance
from .model import load_checkpoint
from .settings import load_settings
from .train import as_float, load_scenes

COUNTS = ("right", "wrong", "invented", "missing")


def words_of(text):
    return re.sub(r"[^\w' ]", " ", text.lower()).split()


def compare(truth, heard):
    """Fewest changes from one list of words to the other, counted as COUNTS."""
    # best[j]: (changes, right, wrong, invented, missing) from the truth so far to heard[:j]
    best = [(j, 0, 0, j, 0) for j in range(len(heard) + 1)]
    for word in truth:
        last, best = best, [tuple(np.add(best[0], (1, 0, 0, 0, 1)))]
        for j, other in enumerate(heard):
            same = word == other
            best.append(min((tuple(int(v) for v in np.add(before, step)) for before, step in (
                (last[j], (0, 1, 0, 0, 0) if same else (1, 0, 1, 0, 0)),
                (best[j], (1, 0, 0, 1, 0)), (last[j + 1], (1, 0, 0, 0, 1)))), key=lambda c: (c[0], -c[1])))
    return dict(zip(COUNTS, map(int, best[-1][1:])))


def whisper(name, device):
    """wav (samples,) at 16 kHz -> its text"""
    try:
        from whisper import load_model
    except ImportError:
        raise SystemExit("Counting words needs Whisper: pip install openai-whisper") from None
    model = load_model(name, device=device)
    return lambda wav: model.transcribe(wav, language="en", temperature=0.0, condition_on_previous_text=False,
                                        fp16=device.type == "cuda")["text"]


def main(argv=None, recognizer=whisper):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], help="A model.pt (repeatable).")
    ap.add_argument("--num-scenes", type=int, default=0, help="0 = all.")
    ap.add_argument("--recognizer", default="small.en", help="Which of Whisper's English models.")
    ap.add_argument("--json", help="Also write every scene's texts and counts to this file.")
    add_config_args(ap)
    args = ap.parse_args(argv)
    cfg = load_settings(args.set)
    if cfg["data"]["sample_rate"] != 16000:
        raise SystemExit("Whisper listens at 16 kHz only")
    device = get_device(cfg)
    loaded = {path: load_checkpoint(path, cfg, device) for path in args.model}
    cfg["twomic"]["mics"] = sorted({0, *(m for _, own in loaded.values() for m in own["twomic"]["mics"])})
    scenes = [(torch.from_numpy(as_float(noisy)), as_float(clean))
              for noisy, clean in load_scenes(cfg, "test", args.num_scenes)]
    hear = recognizer(args.recognizer, device)
    truths = [hear(clean) for _, clean in scenes]
    total = sum(len(words_of(t)) for t in truths)
    if not total:
        raise SystemExit("The recognizer heard no words in the clean voices")
    rows, shares = {}, {}
    width = max(len(name) for name in ("noisy", *loaded)) + 2
    print(f"{len(scenes)} test scenes, {total} words\n" + " " * width + "".join(f"{c:>10s}" for c in COUNTS))
    for name in ("noisy", *loaded):
        texts = []
        for noisy, _ in scenes:
            if name == "noisy":
                wav = noisy[:, 0]
            else:
                model, own = loaded[name]
                with torch.no_grad():
                    wav = enhance(model.eval(), noisy.T[own["twomic"]["mics"]].contiguous().to(device), own).cpu()
            texts.append(hear(wav.contiguous().numpy()))
        rows[name] = [{"clean": t, "heard": h} | compare(words_of(t), words_of(h)) for t, h in zip(truths, texts)]
        shares[name] = {c: sum(r[c] for r in rows[name]) / total for c in COUNTS}
        print(f"{name:{width}s}" + "".join(f"{shares[name][c]:10.1%}" for c in COUNTS), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f)
    return shares


if __name__ == "__main__":
    main()
