"""
Checks the checkpoints a training run leaves (denoiser.model.CheckpointSaver),
with made-up validation scores and a model whose weights say which epoch
they are from:
  - best.pt / best_epoch_NNN.pt hold the best epochs, epoch_NNN.pt every one
  - a score that isn't a number (nan) is never the best, even in epoch 1
  - when the last epoch is also kept, model.pt is the same file, not a copy,
    and saving over one of the two names later leaves the other as it was
  - every checkpoint says which epoch and score it holds, and loads as before
  - test scores (evaluate.py --save-scores) are stored and read back with
    checkpoint_info, and the rest of the checkpoint stays as it was; an old
    checkpoint that holds only weights has no info and is refused
  - a checkpoint saved again during the evaluation is kept, not replaced, also
    when it's saved while the scores are being stored; a
    failed save leaves the file as it was and no temporary file; scores stored
    through a symlink go into the file it points to

  .venv/bin/python tests/test_checkpoints.py
"""
import contextlib
import io
import math
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import denoiser.model  # noqa: E402
from denoiser.config import load_config  # noqa: E402
from denoiser.model import (CheckpointSaver, checkpoint_info, load_checkpoint, load_for_scores,  # noqa: E402
                            make_model, save_checkpoint, save_test_scores, write_checkpoint)

failures = []


def save_while_training_saves(module, name, read, test, model, cfg, path, epoch):
    """save_test_scores(read, test), with a training run saving `epoch` to
    `path` right after save_test_scores first calls module.<name>, to put that
    save at one moment of the storing. Returns what save_test_scores returned."""
    real = getattr(module, name)
    fired = False

    def then_training_saves(*args, **kwargs):
        nonlocal fired
        result = real(*args, **kwargs)
        if not fired:
            fired = True
            save_checkpoint(model, cfg, path, epoch=epoch)
        return result

    setattr(module, name, then_training_saves)
    try:
        return save_test_scores(read, test)
    finally:
        setattr(module, name, real)


class Unwritable:
    """Fails while it is being saved, like a full disk."""
    def __reduce__(self):
        raise OSError("disk full")


def check(ok, what):
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def run(cfg, model, mode, scores, higher=True):
    """Trains for len(scores) made-up epochs; returns the folder and {file: epoch it holds}."""
    out = Path(tempfile.mkdtemp())
    saver = CheckpointSaver(mode, out, higher, metric="val")
    with contextlib.redirect_stdout(io.StringIO()):
        for epoch, score in enumerate(scores, 1):
            with torch.no_grad():
                for p in model.parameters():
                    p.fill_(epoch)
            saver.epoch_done(model, cfg, epoch, score)
        saver.finish(model, cfg, out / "model.pt", len(scores), scores[-1])
    held = {}
    for f in sorted(out.glob("*.pt")):
        state = torch.load(f, map_location="cpu", weights_only=False)
        held[f.name] = int(next(iter(state["state_dict"].values())).flatten()[0])
    return out, held


def main():
    cfg = load_config([])
    model = make_model(cfg)

    _, held = run(cfg, model, 2, [3.0, 3.2, 3.1])
    check(held == {"best.pt": 2, "model.pt": 3}, f"best.pt is the best epoch, model.pt the last: {held}")

    _, held = run(cfg, model, 2, [math.nan, 3.0, 3.1])
    check(held["best.pt"] == 3, f"a nan score in epoch 1 doesn't stay the best: {held}")
    _, held = run(cfg, model, 2, [math.nan, 0.5, 0.4], higher=False)
    check(held["best.pt"] == 3, f"... also when lower is better: {held}")

    _, held = run(cfg, model, 3, [3.0, math.nan, 3.1, 3.2, 2.9])
    check(held == {"best_epoch_001.pt": 1, "best_epoch_003.pt": 3, "best_epoch_004.pt": 4, "model.pt": 5},
          f"the 3 best are kept, never a nan epoch: {held}")

    out, held = run(cfg, model, 2, [3.0, 3.1, 3.2])
    best, final = out / "best.pt", out / "model.pt"
    check(held == {"best.pt": 3, "model.pt": 3} and best.samefile(final),
          "last epoch the best: model.pt is the same file as best.pt, not a second copy")
    info = torch.load(best, map_location="cpu", weights_only=False)["info"]
    check(info == {"epoch": 3, "val": 3.2}, f"a checkpoint says which epoch and score it holds: {info}")
    loaded, _ = load_checkpoint(best, cfg, torch.device("cpu"))
    check(int(next(iter(loaded.state_dict().values())).flatten()[0]) == 3, "a checkpoint with info loads as before")
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(9)
    save_checkpoint(model, cfg, best)
    _, after = None, torch.load(final, map_location="cpu", weights_only=False)["state_dict"]
    check(int(next(iter(after.values())).flatten()[0]) == 3,
          "saving over best.pt later leaves model.pt as it was")

    out, _ = run(cfg, model, 2, [3.0, 3.1])
    final = out / "model.pt"
    check("test" not in checkpoint_info(final), "a checkpoint without test scores has no test entry")
    before = torch.load(final, map_location="cpu", weights_only=True)
    read = load_for_scores(final)
    load_checkpoint(final, cfg, torch.device("cpu"), checkpoint=read.checkpoint)  # as evaluate.py does
    test = {"scores": {"denoised": {"pesq": 2.5}}, "split": "test", "num_clips": 2}
    saved = save_test_scores(read, test)
    after = torch.load(final, map_location="cpu", weights_only=True)
    check(saved and checkpoint_info(final) == {**before["info"], "test": test},
          f"test scores are saved and read back, the other info is kept: {checkpoint_info(final)}")
    same_weights = after["state_dict"].keys() == before["state_dict"].keys() and all(
        torch.equal(after["state_dict"][name], w) for name, w in before["state_dict"].items())
    check(same_weights and after["config"] == before["config"], "... and the weights and settings stay as they were")
    loaded, _ = load_checkpoint(final, cfg, torch.device("cpu"))
    check(int(next(iter(loaded.state_dict().values())).flatten()[0]) == 2, "... and it loads as before")
    check(not list(out.glob("*.tmp")), "... and no temporary file is left")

    read = load_for_scores(final)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(7)
    save_checkpoint(model, cfg, final, epoch=7)
    check(not save_test_scores(read, test) and checkpoint_info(final) == {"epoch": 7},
          "a checkpoint saved again during the evaluation is kept, and the scores aren't stored in it")
    try:
        write_checkpoint({"info": Unwritable()}, final)
        failed = False
    except OSError:
        failed = True
    check(failed and checkpoint_info(final) == {"epoch": 7} and not list(out.glob("*.tmp")),
          "a failed save leaves the checkpoint as it was, and no temporary file")
    link = out / "link.pt"
    try:
        link.symlink_to(final)
    except OSError:  # Windows without the right to make symlinks
        print("skipped: scores stored through a symlink (can't make one here)")
    else:
        check(save_test_scores(load_for_scores(link), test) and link.is_symlink()
              and checkpoint_info(final) == {"epoch": 7, "test": test},
              "scores stored through a symlink go into the file it points to, and the link stays")
    for epoch, (module, name, when) in enumerate(((torch, "save", "while the scores are written"),
                                                  (denoiser.model, "file_stamp", "after it was moved aside")), 50):
        saved = save_while_training_saves(module, name, load_for_scores(final), test, model, cfg, final, epoch)
        left = [f.name for f in out.iterdir() if f.suffix in (".tmp", ".aside")]
        check(not saved and checkpoint_info(final) == {"epoch": epoch} and not left,
              f"a checkpoint saved {when} is kept, and nothing is left: {checkpoint_info(final)}, {left}")
    legacy = out / "legacy.pt"
    torch.save(model.state_dict(), legacy)
    check(checkpoint_info(legacy) == {}, "an old checkpoint with only weights has no info")
    try:
        load_for_scores(legacy)
        refused = False
    except SystemExit:
        refused = True
    check(refused, "... and test scores aren't saved into it")

    _, held = run(cfg, model, 1, [3.0, 3.1])
    check(held == {"epoch_001.pt": 1, "epoch_002.pt": 2, "model.pt": 2}, f"every epoch kept: {held}")

    out = Path(tempfile.mkdtemp())
    (out / "best_epoch_050.pt").write_bytes(b"")
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        CheckpointSaver(3, out, True)
    check("best_epoch_050.pt" in text.getvalue(), "checkpoints left from an earlier run in the folder are pointed out")

    print("\nall passed" if not failures else f"\n{len(failures)} failed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
