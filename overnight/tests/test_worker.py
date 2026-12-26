"""
Trains tiny models on made-up recordings: a training that is cut off and
carried on must end exactly as an uncut one, and the worker must survive a
short night, a damaged file and a job that fails. No dataset is needed.

  .venv/bin/python overnight/tests/test_worker.py
"""
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest.mock
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import stereo.settings  # noqa: E402
import stereo.train  # noqa: E402
import twomic.settings  # noqa: E402
import twomic.train  # noqa: E402
from overnight.worker import State, Worker, read_queue  # noqa: E402
from twomic.resume import Progress  # noqa: E402

SR = 16000
KINDS = {"twomic": twomic, "stereo": stereo}
SCENES = ["--count", "8", "--val-count", "2", "--val-speakers", "1", "--set", "scene.seconds=1.0"]
TINY = ["model.type='tcn'", "tcn.channels=8", "tcn.dilations=[1,2]", "stft.n_fft=128", "stft.hop=64", "stft.long_factor=0",
        "pesq.batch_size=2", "pesq.crop_seconds=0.9", "train.warmup_steps=4", "train.lr=0.01", "data.device='cpu'"]


class CutOff(Exception):
    pass


def quietly(f, *args, **options):
    out, err, shown = sys.stdout, sys.stderr, io.StringIO()
    try:
        with contextlib.redirect_stdout(shown):
            f(*args, **options)
    finally:
        sys.stdout, sys.stderr = out, err  # train() copies them to its log
    return shown.getvalue()


def sounds(tmp, rng):
    t = np.arange(int(1.5 * SR)) / SR
    for folder in ("clean_train", "noise_train"):
        (tmp / "sound" / folder).mkdir(parents=True)
    for speaker in ("p1", "p2", "p3", "p4"):
        for n in range(3):
            tone = sum(np.sin(2 * np.pi * rng.uniform(100, 250) * k * t) / k for k in range(1, 12))
            sf.write(tmp / "sound/clean_train" / f"{speaker}_{n}.wav", 0.1 * tone * (np.sin(6 * np.pi * t) > -0.3), SR)
    for n in range(2):
        sf.write(tmp / "sound/noise_train" / f"fan_{n}.wav", 0.05 * rng.normal(size=20 * SR), SR)


def worker(tmp, out, jobs, hours=1.0, work="work", **options):
    """A worker on `jobs`, {name: (trainer, settings)}; it uses the code as it is here, committed or not."""
    lines = [f"[recordings.{kind}]\ntrainer = '{kind}'\narguments = {json.dumps(SCENES)}" for kind in KINDS]
    lines += [f"[[job]]\nname = '{name}'\nrecordings = '{kind}'\nsettings = {json.dumps(TINY + sets)}"
              for name, (kind, sets) in jobs.items()]
    (tmp / "queue.toml").write_text("\n".join(lines))
    w = Worker(tmp / out, tmp / work, hours, sound=tmp / "sound", queue=tmp / "queue.toml", **options)
    w.code = lambda commit: ROOT
    w.count_words = lambda: None  # needs Whisper; words_counted() tests it
    return w


def same_after_a_cut(tmp, rng):
    """The same weights, best epoch and lr with and without a cut, for both trainers and twomic.loop."""
    ok, save = True, Progress.save
    w = worker(tmp, "none", {})

    def save_and_die(self, *args):
        save(self, *args)
        if args[-1] == 3:
            raise CutOff

    for label, kind, extra in (("one", "twomic", []), ("loop", "twomic", ["twomic.loop=true"]), ("both", "stereo", [])):
        package, folder = KINDS[kind], []
        quietly(lambda: folder.append(w.recordings(kind, {"sound": "ms-snsd", "arguments": SCENES}, ROOT)))
        cfg = {name: package.settings.load_settings([*TINY, *extra, "train.epochs=6", f"{kind}.scenes_dir={folder[0]}",
                                                     f"{kind}.output_dir={tmp / label / name}", f"{kind}.resume=true"])
               for name in ("whole", "cut")}
        quietly(package.train.train, cfg["whole"])
        Progress.save = save_and_die
        try:
            quietly(package.train.train, cfg["cut"])
            ok = False
        except CutOff:
            pass
        finally:
            Progress.save = save
        said = quietly(package.train.train, cfg["cut"])
        whole, cut = ({f: torch.load(tmp / label / n / f, weights_only=True) for f in ("model.pt", "best.pt")}
                      for n in ("whole", "cut"))
        log = (tmp / label / "cut" / "log.txt").read_text()
        ok &= "Carrying on after epoch 3" in said and "epoch   3" not in said
        ok &= all(whole[f]["info"] == cut[f]["info"] and all(torch.equal(v, cut[f]["state_dict"][k])
                                                             for k, v in whole[f]["state_dict"].items()) for f in whole)
        ok &= [log.count(f"\nepoch   {n} ") for n in range(1, 7)] == [1] * 6
        ok &= not (tmp / label / "cut" / "resume.pt").exists()
    return ok


def other_settings_refused(tmp, rng):
    """resume.pt of a training with other settings isn't carried on."""
    (tmp / "other").mkdir()
    a, b = (twomic.settings.load_settings([*TINY, f"train.epochs={n}"]) for n in (6, 7))
    Progress(True, tmp / "other", a).path.write_bytes(b"")
    net = torch.nn.Linear(1, 1)
    opt, saver = torch.optim.Adam(net.parameters()), type("Saver", (), {"best": [], "out_dir": tmp})()
    quietly(Progress(True, tmp / "other", a).save, net, opt, saver, [0, 1], 1)
    try:
        Progress(True, tmp / "other", b).load(net, opt, saver, [0, 1])
    except SystemExit as e:
        return "train.epochs" in str(e)
    return False


def two_nights(tmp, rng):
    """The first night ends after one round, the second carries on and finishes the list, the third has nothing to do."""
    jobs = {"one": ("twomic", ["train.epochs=4"]), "two": ("stereo", ["train.epochs=2"])}
    first = worker(tmp, "nights", jobs, work="nights-work")
    train = first.train

    def nearly_morning(*args):
        first.ends = time.time() + 1  # over before the first round is
        return train(*args)

    first.train = nearly_morning
    quietly(first.run)
    kept = State(tmp / "nights/unfinished/one")
    ok = 1 <= kept.epoch(kept.best()) < 4 and "stopped, time was up" in first.status["one"] and first.status["two"] == "waiting"
    ok &= not (tmp / "nights/one/model.pt").exists()
    ok &= first.ahead is not None  # the second job's recordings were begun beside the first's training
    second = worker(tmp, "nights", jobs, work="nights-work")
    said = quietly(second.run)
    ok &= "rounds were done before" in said and all(s.startswith("finished: epoch") for s in second.status.values())
    ok &= all((tmp / "nights" / n / f).exists() for n in jobs for f in ("model.pt", "best.pt", "log.txt"))
    ok &= not list((tmp / "nights/unfinished").iterdir())
    ok &= (tmp / "nights/one/log.txt").read_text().count("\nepoch") == 4
    third = worker(tmp, "nights", jobs, work="nights-work")
    return ok and quietly(third.run).count("already trained") == 2


def a_job_that_fails(tmp, rng):
    """It is tried twice and the next job still runs; the report says so."""
    w = worker(tmp, "fails", {"bad": ("twomic", ["twomic.mics=[0,9]"]), "good": ("twomic", ["train.epochs=1"])})
    said = quietly(w.run)
    report = (tmp / "fails/overnight-report.txt").read_text()
    return (said.count("===== model 1 of 2") == 2 and "bad: failed: the training stopped" in report
            and "good: finished: epoch" in report and (tmp / "fails/good/model.pt").exists())


def stopped_by_hand(tmp, rng):
    """The stop button keeps the rounds that are done."""
    w = worker(tmp, "hand", {"job": ("twomic", ["train.epochs=50"])})

    def stop(number, times):
        if len(times) == 3:
            raise KeyboardInterrupt

    w.say_time = stop
    try:
        quietly(w.run)
    except KeyboardInterrupt:
        state = State(tmp / "hand/unfinished/job")
        return state.epoch(state.best()) in (2, 3) and w.status["job"] == "stopped by hand"
    return False


def code_of_a_commit(tmp, rng):
    """The project as it was at a commit, also after the folder was deleted."""
    repo = tmp / "repo"
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=repo,  # noqa: E731
                                    check=True, capture_output=True, text=True).stdout.strip()
    repo.mkdir()
    git("init", "-q")
    for text in ("old", "new"):
        (repo / "file").write_text(text)
        git("add", "file")
        git("commit", "-q", "-m", text)
    w = worker(tmp, "code", {}, repo=repo)
    del w.code  # the real one again
    ok = []
    for _ in range(2):
        quietly(lambda: ok.append((w.code(git("rev-parse", "HEAD~1")) / "file").read_text() == "old"))
        shutil.rmtree(tmp / "work" / f"code-{git('rev-parse', 'HEAD~1')[:12]}")
    return ok == [True, True]


def damaged_state(tmp, rng):
    """If the newest state wasn't written to the end, the one before it is used."""
    here, state = tmp / "here", State(tmp / "damaged")
    here.mkdir()
    for epoch in (1, 2, 3):
        (here / "resume.pt").write_bytes(bytes([epoch]) * 5000)
        state.save(here, epoch)
    whole = state.best()
    ok = state.epoch(whole) == 3
    data = whole.read_bytes()
    whole.write_bytes(data[:3000])
    ok &= state.restore(here) == 2 and (here / "resume.pt").read_bytes() == bytes([2]) * 5000
    whole.write_bytes(data[:100] + b"x" + data[101:])  # the right length, but not what was written
    return ok and state.restore(here) == 2


def finished_elsewhere(tmp, rng):
    """A model another session finished in the meantime isn't replaced."""
    w = worker(tmp, "elsewhere", {"job": ("twomic", [])})
    (tmp / "elsewhere/job").mkdir()
    (tmp / "elsewhere/job/model.pt").write_text("theirs")
    (tmp / "mine").mkdir()
    (tmp / "mine/model.pt").write_text("mine")
    quietly(w.keep, "job", tmp / "mine")
    return (tmp / "elsewhere/job/model.pt").read_text() == "theirs"


def other_sound(tmp, rng):
    """DNS-4's sounds are fetched once, and the recordings are made from them."""
    w, ran = worker(tmp, "sound", {}), []
    with unittest.mock.patch("overnight.worker.command", lambda *a, cwd, running: ran.append([str(x) for x in a[2:]])):
        folders = [w.recordings("twomic", {"sound": "dns4", "arguments": ["--count", n]}, ROOT) for n in ("1", "2", "1")]
    dns4 = str(tmp / "work" / "dns4")
    return ([a[0] for a in ran] == ["twomic.get_dns4", "twomic.make_scenes", "twomic.make_scenes"] and ran[0][1] == dns4
            and ran[1][-4:] == ["--speech", dns4 + "/speech", "--noise", dns4 + "/noise"]
            and folders[0] == folders[2] != folders[1])


def short_of_memory(tmp, rng):
    """Recordings made beside a training are given up, workers and all, before the training runs out of memory."""
    jobs = {"now": ("twomic", []), "next": ("stereo", [])}
    w = worker(tmp, "memory", jobs, work="memory-work")
    w.jobs[1][2]["arguments"][1] = "100000"
    free = {"bytes": 9e9}
    with unittest.mock.patch("overnight.worker.free_memory", lambda: free["bytes"]):
        def run():
            w.make_ahead(1)
            while not any("stereo.make_scenes" in p.args for p in w.processes):
                time.sleep(0.05)
            time.sleep(4)  # its workers are at it
            free["bytes"] = 1e9
            w.ahead.join(20)
        said = quietly(run)
        first = w.ahead
        free["bytes"] = 9e9
        w.make_ahead(1)
    group = subprocess.run(["pgrep", "-g", str(w.processes[0].pid), "-r", "R,S,D"], capture_output=True, text=True).stdout
    return not first.is_alive() and w.ahead is first and "Too little memory" in said and not group.strip()


def words_counted(tmp, rng):
    """After the trainings, for finished one-ear models without a count; an error there loses nothing."""
    jobs = {n: (k, []) for n, k in (("new", "twomic"), ("old", "twomic"), ("ears", "stereo"), ("undone", "twomic"))}
    w, ran = worker(tmp, "words", jobs), []
    for name in ("new", "old", "ears"):
        (tmp / "words" / name).mkdir()
        (tmp / "words" / name / "model.pt").touch()
    (tmp / "words/old/words.json").write_text("kept")

    def fake(*args, cwd=None, running=None):
        args = [str(a) for a in args]
        ran.append(args)
        if "twomic.words" in args:
            models = [b for a, b in zip(args, args[1:]) if a == "--model"]
            Path(args[args.index("--json") + 1]).write_text(json.dumps({"noisy": [1]} | {m: [2] for m in models}))

    with unittest.mock.patch("overnight.worker.command", side_effect=RuntimeError("no network")):
        ok = "no network" in quietly(Worker.count_words, w) and not (tmp / "words/new/words.json").exists()
    with unittest.mock.patch("overnight.worker.command", fake):
        quietly(Worker.count_words, w)
        calls = len(ran)
        quietly(Worker.count_words, w)  # nothing left
    ok &= json.loads((tmp / "words/new/words.json").read_text()) == {"noisy": [1], "new": [2]}
    return (ok and calls and len(ran) == calls
            and (tmp / "words/old/words.json").read_text() == "kept" and not (tmp / "words/ears/words.json").exists()
            and not (tmp / "words/undone").exists())


def fewer_of_more(tmp, rng):
    """The first scenes of a longer set are those of a shorter one, so the queue can share it."""
    w, same = worker(tmp, "prefix", {}), []
    for kind in KINDS:
        rows = []
        for n in ("4", "9"):
            made_from = {"sound": "ms-snsd", "arguments": ["--count", n, *SCENES[2:]]}
            quietly(lambda: rows.append(w.recordings(kind, made_from, ROOT)))
        short, long = ([r for f in sorted(folder.glob("train-*.parquet")) for r in pq.read_table(f).to_pylist()] for folder in rows)
        vals = [[r for f in sorted(folder.glob("val-*.parquet")) for r in pq.read_table(f).to_pylist()] for folder in rows]
        same.append(len(short) == 4 and short == long[:4] and vals[0] == vals[1])
    return all(same)


def the_queue(tmp, rng):
    """queue.toml's jobs are well formed and their settings exist; those on hold are left out."""
    jobs = read_queue(ROOT / "overnight" / "queue.toml")
    for _, trainer, _, settings in jobs:
        cfg = KINDS[trainer].settings.load_settings(settings)
        KINDS[trainer].train.make_model(cfg)
    held = tmp / "held.toml"
    held.write_text((ROOT / "overnight" / "queue.toml").read_text().replace(
        'name = "tcn_2mic_8ms_loop"', 'on_hold = true\nname = "tcn_2mic_8ms_loop"'))
    return len(jobs) > 0 and len(read_queue(held)) == len(jobs) - 1


CHECKS = {
    "a training that was cut off ends the same": same_after_a_cut,
    "other settings aren't carried on": other_settings_refused,
    "two nights": two_nights,
    "a job that fails": a_job_that_fails,
    "stopped by hand": stopped_by_hand,
    "the code of a commit": code_of_a_commit,
    "a damaged state": damaged_state,
    "finished by another session": finished_elsewhere,
    "other sound": other_sound,
    "short of memory": short_of_memory,
    "words counted last": words_counted,
    "a part of more recordings": fewer_of_more,
    "queue.toml": the_queue,
}


def main():
    torch.set_num_threads(1)
    rng, failed = np.random.default_rng(0), False
    with tempfile.TemporaryDirectory() as tmp:
        sounds(Path(tmp), rng)
        for name, check in CHECKS.items():
            started = time.time()
            ok = bool(check(Path(tmp), rng))
            failed |= not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name} ({time.time() - started:.0f} s)", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
