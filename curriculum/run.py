"""
Trains a denoiser from easy sounds to hard ones: makes the sounds and the
recordings, trains the stages of stages.toml that aren't on hold one after the other, each from the
model of the one before, and scores every stage's model against the untouched sound.

  RESULTS/voices/               the made-up voices, saved every few minutes, so they are made only once
  RESULTS/NAME/STAGE/model.pt   the model after a stage; resume.pt while it trains
  RESULTS/NAME/records/         a record per stage (score.py)
  RESULTS/NAME/samples/         sounds before and after each stage's model

Run it again after a cut: finished stages are skipped, and the unfinished one
carries on after its last round. The recordings go to WORK; the same ones are
made again if they are gone.

  .venv/bin/python -m curriculum.run WORK RESULTS --name triangle

--direct skips the first stages and trains as many steps on the last one, to
see what the stages are good for.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
from pathlib import Path

from .split import VERSION

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TRIANGLE = "[0, [9.27, 5.35, 0], [9.27, -5.35, 0]]"  # 10.7 mm sides, upright along the head, the first one in front
VOICES = ("1_white/speech", "test/speech_fresh")
SAVE_EVERY = 180  # s
EARLIER, OLD_TARGET = 0.8, 0.45  # what an hour of a stage before the newest counts, when training hours are compared: with
# the newest one's kind of target (`target` in stages.toml), and with another


def command(module, *args):
    env = os.environ | {"PYTHONPATH": str(REPO / "src"), "PYTHONUNBUFFERED": "1",
                        "OPENBLAS_NUM_THREADS": "1"}  # the hum filter's many tiny steps are up to 300 times slower with more
    return subprocess.Popen([sys.executable, "-m", module, *map(str, args)], cwd=REPO, env=env)


def finish(process):
    if process.wait():
        raise SystemExit(f"{' '.join(process.args[2:4])} stopped with exit code {process.returncode}, see above")


def sets(settings):
    return [part for s in settings for part in ("--set", s)]


def keep_voices(sounds, kept, saved):
    """Puts the voices made since the last time in a tar file of their own, so little is lost in a cut."""
    before = time.time() - 5  # younger files may be half written
    new = [path for folder in VOICES for path in sorted((sounds / folder).glob("*.wav"))
           if path not in saved and path.stat().st_mtime < before]
    if not new:
        return
    kept.mkdir(exist_ok=True)
    number = len(list(kept.glob("*.tar")))
    part = kept / f"{number:03d}.part"
    with tarfile.open(part, "w") as tar:
        for path in new:
            tar.add(path, path.relative_to(sounds))
    part.rename(part.with_suffix(".tar"))
    saved.update(new)
    print(f"  saved {len(saved)} voice recordings", flush=True)


def make_sounds(work, results):
    sounds, kept = work / "sounds", results / "voices"
    if (sounds / "noisiness.json").exists():
        if (sounds / "split.txt").exists() and (sounds / "split.txt").read_text() == VERSION:
            return sounds
        print("The split of distinct sounds has changed: cutting them anew", flush=True)
        for name in ("4_all", "6_distinct", "7_hums", "8_gate"):
            shutil.rmtree(work / "scenes" / name, ignore_errors=True)
    saved = set()
    for path in sorted(kept.glob("*.tar")):
        with tarfile.open(path) as tar:
            saved.update(sounds / name for name in tar.getnames())
            tar.extractall(sounds, filter="data")
    print(f"{len(saved)} voice recordings are there from before", flush=True)
    making = command("curriculum.get_sounds", sounds)
    while making.poll() is None:
        try:
            making.wait(SAVE_EVERY)
        except subprocess.TimeoutExpired:
            keep_voices(sounds, kept, saved)
    finish(making)
    time.sleep(6)
    keep_voices(sounds, kept, saved)
    return sounds


def scene_maker(work, sounds, name, stage, places):
    """Starts making a stage's recordings, or None if they are there. Half-made ones are made anew."""
    folder = work / "scenes" / name
    if (folder / "done").exists():
        return None
    shutil.rmtree(folder, ignore_errors=True)
    like = stage.get("sounds", name)
    events = ("--events", sounds / like / "events") if (sounds / like / "events").exists() else ()
    return command("twomic.make_scenes", folder, "train", "--count", stage["scenes"], "--val-count", 100,
                   "--speech", sounds / like / "speech", "--noise", sounds / like / "noise", *events,
                   *sets([f"scene.places={places}", *stage["recordings"]]))


def hours(stages):
    """(real, counted) hours of recordings a model was trained on. stages: those of stages.toml it went through, the
    newest last. In the second, those before it count less, since they mostly make it learn faster."""
    seconds = tomllib.loads((REPO / "twomic" / "settings.toml").read_text())["scene"]["seconds"]
    *earlier, newest = [(stage["scenes"] * seconds / 3600, stage.get("target", 1)) for stage in stages]
    return (newest[0] + sum(h for h, _ in earlier),
            newest[0] + sum(h * (EARLIER if target == newest[1] else OLD_TARGET) for h, target in earlier))


def direct(stages):
    """The last stage alone, for as many steps as all of them take."""
    stages = {name: stage for name, stage in stages.items() if not stage.get("leftovers")}
    name, last = list(stages.items())[-1]
    steps = sum(s["scenes"] * s["epochs"] for s in stages.values())
    return {name: {**last, "epochs": round(steps / last["scenes"])}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path, help="Folder for the sounds and the recordings (12 GB).")
    ap.add_argument("results", type=Path, help="Folder for what is worth keeping.")
    ap.add_argument("--name", default="triangle", help="This training's folder in RESULTS.")
    ap.add_argument("--places", default=TRIANGLE, help="mm from the first microphone, one per microphone: how far "
                    "behind it (away from the talker), or [behind, up, out from the head].")
    ap.add_argument("--mics", help="Numbers of the microphones to listen to, if not all.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--only-sounds", action="store_true", help="Stop when the made-up voices are in RESULTS.")
    ap.add_argument("--test-scenes", type=int, default=25, help="Per kind of noise and level.")
    ap.add_argument("--quick", action="store_true", help="A few recordings and rounds per stage, to see that all of it works.")
    ap.add_argument("--set", action="append", default=[], help="More settings of twomic.train.")
    args = ap.parse_args()
    work, results = args.work.resolve(), args.results.resolve()
    out = results / args.name
    out.mkdir(parents=True, exist_ok=True)
    places = [[mm / 1000 for mm in p] if isinstance(p, list) else p / 1000 for p in json.loads(args.places)]
    mics = [int(m) for m in args.mics.split(",")] if args.mics else list(range(len(places)))
    plan = tomllib.loads((HERE / "stages.toml").read_text())
    ready = {name: stage for name, stage in plan["stage"].items() if not stage.get("on_hold")}
    stages = direct(ready) if args.direct else ready

    if args.quick:
        args.test_scenes = 1
        stages = {name: {**stage, "scenes": 40, "epochs": 2} for name, stage in stages.items()}

    sounds = make_sounds(work, results)
    if args.only_sounds:
        return
    left = [name for name in stages if not (out / name / "model.pt").exists()]
    before, making = "", {}
    for name, stage in stages.items():
        model = out / name / "model.pt"
        if name in left:
            for soon in left[left.index(name):][:2]:  # the next stage's are made while this one trains
                if soon != name and stages[soon].get("leftovers"):
                    continue  # its sounds depend on the model trained now
                if soon not in making:
                    if stages[soon].get("leftovers") and not (work / "scenes" / soon / "done").exists():
                        finish(command("curriculum.leftovers", sounds, before, soon))
                    making[soon] = scene_maker(work, sounds, soon, stages[soon], places)
            if making[name]:
                finish(making[name])
                (work / "scenes" / name / "done").touch()
            print(f"\n===== {args.name}: {name}", flush=True)
            finish(command("twomic.train", *sets([
                f"twomic.scenes_dir={work / 'scenes' / name}", f"twomic.output_dir={out / name}", f"twomic.mics={mics}",
                f"scene.places={places}", "twomic.resume=true", f"train.init_from={before}",
                f"train.epochs={stage['epochs']}", f"train.seed={args.seed}", *plan["model"]["settings"], *stage.get("training", ()),
                *args.set])))
        so_far = list(stages)[:list(stages).index(name) + 1]
        trained = [f"{h:.2f}" for h in hours([stages[s] for s in so_far])]
        if not (out / "records" / f"{args.name}_{name}.json").exists():
            finish(command("curriculum.score", sounds, "--model", f"{args.name}_{name}={model}", "--records", out / "records",
                           "--samples", out / "samples",
                           "--count", args.test_scenes, "--hours", *trained))
        before = model
    for name in plan["stage"].keys() - ready.keys():
        print(f"\n{name} is on hold (curriculum/stages.toml). Run this again once it isn't.")


if __name__ == "__main__":
    main()
