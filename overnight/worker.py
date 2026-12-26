"""
Works through queue.toml: makes the recordings, trains each model that isn't
in the results folder yet, and keeps the unfinished one's state there, so the
next session carries on where this one was cut off. Only needs Python itself;
the training runs as a command of its own. train_overnight.ipynb calls run().

  results/NAME/model.pt, best.pt, log.txt   a finished model
  results/NAME/words.json                   the words a one-ear model gets right, once counted
  results/unfinished/NAME/                  the one being trained (see State)
  results/overnight-report.txt              how far everything is
"""
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOUND = "https://github.com/microsoft/MS-SNSD"
COPY_EVERY = 10 * 60  # seconds between copies of the unfinished training's state
# Bytes of memory that must be free to make recordings beside a training (they take 2 GB from MS-SNSD), and what must
# stay free meanwhile: a training that saves its state or scores needs more for a while, and must not be the one to go
ROOM, SPARE = {"ms-snsd": 5e9, "dns4": 8e9}, 1.5e9
# The test recordings every model so far was scored on
TEST = ("--count", 200, "--seed", 7, "--set", "scene.snr=[-3,-3]", "--set", "scene.point_noises=[1,3]")
KEPT = ("resume.pt", "best.pt", "log.txt")


def read_queue(path):
    """[(name, trainer, recordings, settings)], checked; recordings has the
    make_scenes arguments and which speech and noise they are made from.
    Jobs with on_hold = true are checked and left out."""
    queue, jobs = tomllib.loads(Path(path).read_text()), []
    for job in queue.get("job", []):
        on_hold = job.pop("on_hold", False)
        if job.keys() != {"name", "recordings", "settings"} or not re.fullmatch(r"\w+", str(job["name"])):
            raise SystemExit(f"{path}: a job needs a name of letters, digits and _, recordings and settings: {job}")
        made = queue.get("recordings", {}).get(job["recordings"])
        if made is None or made["trainer"] not in ("twomic", "stereo"):
            raise SystemExit(f"{path}: {job['name']} wants recordings that aren't described: {job['recordings']}")
        made = {"sound": "ms-snsd", **made}
        if made["sound"] not in ("ms-snsd", "dns4"):
            raise SystemExit(f"{path}: {job['recordings']}: sound must be ms-snsd or dns4")
        if not on_hold:
            jobs.append((job["name"], made.pop("trainer"), made, job["settings"]))
    names = [name for name, *_ in jobs]
    if len(set(names)) < len(names):
        raise SystemExit(f"{path}: two jobs have the same name")
    return jobs


class State:
    """An unfinished training in the results folder. Two zip files take turns,
    so one is whole even if the session ends while the other is written."""

    def __init__(self, folder):
        self.folder, self.about = folder, folder / "job.json"
        self.slots, self.turn = [folder / "state-a.zip", folder / "state-b.zip"], None

    @staticmethod
    def epoch(path):
        """How many epochs the state in `path` has done; 0 if it's missing or damaged."""
        try:
            with zipfile.ZipFile(path) as z:
                return int(z.comment) if z.testzip() is None else 0
        except (OSError, ValueError, zipfile.BadZipFile):
            return 0

    def best(self):
        return max(self.slots, key=self.epoch)

    def save(self, here, epoch):
        self.folder.mkdir(parents=True, exist_ok=True)
        if self.turn is None:  # looked up once: a large model's files take a while to read back
            self.turn = min(self.slots, key=self.epoch)
        with zipfile.ZipFile(self.turn, "w") as z:  # stored as it is: weights don't get smaller
            for name in KEPT:
                if (here / name).exists():
                    z.write(here / name, name)
            z.comment = str(epoch).encode()
        self.turn = next(slot for slot in self.slots if slot != self.turn)

    def restore(self, here):
        """Unpacks the newest whole state into `here`; returns its epoch."""
        epoch = self.epoch(self.best())
        if epoch:
            with zipfile.ZipFile(self.best()) as z:
                for name in KEPT:
                    if name in z.namelist():
                        z.extract(name, here)
        return epoch

    def clear(self):
        for path in (*self.slots, self.about):
            if path.exists():
                path.write_bytes(b"")  # Drive keeps deleted files in its bin for 30 days: leave empty ones there
                path.unlink()
        if self.folder.exists():
            self.folder.rmdir()


def free_memory():
    """Bytes, or 0 where the system doesn't say."""
    try:
        return next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return 0


def end(p):
    """Kills a command() and the processes it started."""
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGKILL)


def command(*args, cwd=None, running=None):
    """Runs a command to its end and shows what it says. It is in the list
    `running` meanwhile."""
    args = [str(a) for a in args]
    with subprocess.Popen(args, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          start_new_session=True) as p:  # a group of its own, so its own workers end with it
        if running is not None:
            running.append(p)
        try:
            for line in p.stdout:
                print(line, end="", flush=True)
        except BaseException:
            end(p)
            raise
    if p.returncode:
        raise RuntimeError(f"{' '.join(args[:4])} ... stopped with exit code {p.returncode}")


class Worker:
    def __init__(self, out, work, hours, sound=None, queue=HERE / "queue.toml", repo=HERE.parent, copy_every=COPY_EVERY):
        self.out, self.work, self.repo, self.copy_every = Path(out), Path(work), Path(repo), copy_every
        self.jobs, self.sound = read_queue(queue), Path(sound) if sound else None
        self.fetched, self.making, self.processes, self.ahead, self.gave_up = set(), threading.Lock(), [], None, False
        self.started, self.ends = time.time(), time.time() + hours * 3600
        self.status = {name: "finished before" if self.finished(name) else "waiting" for name, *_ in self.jobs}
        self.work.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)

    def finished(self, name):
        return (self.out / name / "model.pt").exists()

    def report(self, name=None, text=None):
        if name:
            self.status[name] = text
        at = lambda t: f"{datetime.datetime.fromtimestamp(t, datetime.timezone.utc):%Y-%m-%d %H:%M} UTC"  # noqa: E731
        lines = [f"Started {at(self.started)}, stops by {at(self.ends)}, written {at(time.time())}", ""]
        lines += [f"{name}: {status}" for name, status in self.status.items()]
        (self.out / "overnight-report.txt").write_text("\n".join(lines) + "\n")

    def code(self, commit):
        """A folder with the project as it was at `commit`."""
        folder = self.work / f"code-{commit[:12]}"
        if not folder.exists():
            known = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=self.repo, capture_output=True)
            if known.returncode:
                command("git", "fetch", "-q", "origin", commit, cwd=self.repo)
            # --force: also when git remembers a folder there that has been deleted
            command("git", "worktree", "add", "-q", "--force", "--detach", folder, commit, cwd=self.repo)
        return folder

    def speech_and_noise(self, sound, code):
        """The folders with the speech and the noise, fetched if this session hasn't yet."""
        if sound == "dns4":
            folder = self.work / "dns4"
            if sound not in self.fetched:
                shutil.rmtree(folder, ignore_errors=True)  # a download that was cut off
                command(sys.executable, "-m", "twomic.get_dns4", folder, cwd=code, running=self.processes)
                self.fetched.add(sound)
            return folder / "speech", folder / "noise"
        if self.sound is None:
            folder = self.work / "ms-snsd"
            shutil.rmtree(folder, ignore_errors=True)
            command("git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", SOUND, folder)
            command("git", "sparse-checkout", "set", "clean_train", "noise_train", cwd=folder)
            self.sound = folder
        return self.sound / "clean_train", self.sound / "noise_train"

    def head(self):
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo, text=True, capture_output=True,
                              check=True).stdout.strip()

    def make_ahead(self, number):
        """While model `number` trains, makes the next recordings the list
        needs, if there is memory for it: they need no GPU, whose time is short.
        Once it failed, they are made when it's their turn."""
        if self.gave_up or self.ahead and self.ahead.is_alive():
            return
        listed = self.work / "recordings.json"
        made, code = json.loads(listed.read_text()) if listed.exists() else [], self.code(self.head())
        for name, trainer, made_from, _ in self.jobs[number:]:
            if self.finished(name) or [trainer, made_from, code.name] in made:
                continue
            if free_memory() >= ROOM[made_from["sound"]]:
                self.ahead = threading.Thread(target=self.try_recordings, args=(trainer, made_from, code), daemon=True)
                self.ahead.start()
                threading.Thread(target=self.watch_memory, args=(self.ahead,), daemon=True).start()
            return

    def watch_memory(self, ahead):
        while ahead.is_alive():
            if free_memory() < SPARE:
                print("Too little memory to make recordings beside this training", flush=True)
                self.gave_up = True
                self.end_processes()
            time.sleep(0.5)

    def end_processes(self):
        for p in self.processes:
            end(p)

    def try_recordings(self, *args):
        try:
            self.recordings(*args)
        except (RuntimeError, OSError) as e:
            self.gave_up = True
            print(f"Making recordings ahead: {e}. They are made again when it's their turn.", flush=True)

    def recordings(self, trainer, made_from, code):
        """The folder with the recordings, made if this session hasn't yet."""
        listed, key = self.work / "recordings.json", [trainer, made_from, code.name]
        made = json.loads(listed.read_text()) if listed.exists() else []
        if key in made:
            return self.work / f"recordings-{made.index(key)}"
        with self.making:  # waits for those being made ahead
            return self.make_recordings(trainer, made_from, code)

    def make_recordings(self, trainer, made_from, code):
        listed = self.work / "recordings.json"
        made = json.loads(listed.read_text()) if listed.exists() else []
        key = [trainer, made_from, code.name]
        if key not in made:
            folder = self.work / f"recordings-{len(made)}"
            speech, noise = self.speech_and_noise(made_from["sound"], code)
            shutil.rmtree(folder, ignore_errors=True)
            command(sys.executable, "-m", f"{trainer}.make_scenes", folder, "train", *made_from["arguments"],
                    "--speech", speech, "--noise", noise, cwd=code, running=self.processes)
            made.append(key)
            part = listed.with_suffix(".part")
            part.write_text(json.dumps(made))
            part.replace(listed)  # whole at once: it is read without waiting for the lock
        return self.work / f"recordings-{made.index(key)}"

    def train(self, number, name, trainer, made_from, settings):
        """Trains one model, from its kept state if there is one. Returns
        whether it is finished; False means the time was up."""
        state, here = State(self.out / "unfinished" / name), self.work / "training" / name
        about = {"trainer": trainer, "recordings": made_from, "settings": settings}
        before = json.loads(state.about.read_text() or "{}") if state.about.exists() else {}
        commit = before.pop("commit", None)
        if before != about or not state.epoch(state.best()):
            if before and before != about:
                print(f"{name}: its settings changed, so it starts over")
            state.clear()
            commit = self.head()
            state.folder.mkdir(parents=True, exist_ok=True)
            state.about.write_text(json.dumps(about | {"commit": commit}))
        self.report(name, "making its recordings")
        code = self.code(commit)  # an unfinished training goes on with the code it began with
        data = self.recordings(trainer, made_from, code)
        shutil.rmtree(here, ignore_errors=True)
        here.mkdir(parents=True)
        if done := state.restore(here):
            print(f"{name}: {done} rounds were done before")
        self.report(name, f"training, {done} rounds done")
        sets = [f"{trainer}.scenes_dir={data}", f"{trainer}.output_dir={here}", f"{trainer}.resume=true", *settings]
        args = [sys.executable, "-u", "-m", f"{trainer}.train", *(part for s in sets for part in ("--set", s))]
        epoch, last, copied, times, said = done, "", time.time(), [], ""
        p = subprocess.Popen(args, cwd=code, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for line in p.stdout:
                print(line, end="", flush=True)
                said = line.strip() or said
                if line.startswith("epoch"):
                    epoch, last = int(line.split()[1]), line.strip()
                    times.append(time.time())
                    self.say_time(number, times)
                    self.make_ahead(number)
                elif line.strip() == "saved resume.pt":
                    up = time.time() >= self.ends
                    if up or time.time() - copied >= self.copy_every:
                        state.save(here, epoch)
                        copied = time.time()
                        self.report(name, f"{'stopped, time was up' if up else 'training'}, {epoch} rounds done: {last}")
                    if up:
                        return False
            if p.wait():
                raise RuntimeError(f"the training stopped with exit code {p.returncode}: {said}")
        except BaseException:  # an error, or the stop button: keep what there is
            if epoch > done and (here / "resume.pt").exists():
                state.save(here, self.saved_epoch(here, epoch))
            raise
        finally:
            p.kill()
            p.wait()
            p.stdout.close()
        self.keep(name, here)
        state.clear()
        self.report(name, f"finished: {last}")
        return True

    @staticmethod
    def saved_epoch(here, epoch):
        """The epoch of resume.pt: the log's last one, unless it was cut off before that was saved."""
        log = (here / "log.txt").read_text()
        return epoch if "saved resume.pt" in log[log.rfind("\nepoch"):] else max(1, epoch - 1)

    def say_time(self, number, times):
        night = max(0.0, self.ends - time.time()) / 3600
        pace = f"{(times[-1] - times[0]) / (len(times) - 1) / 60:.1f} minutes per round, " if len(times) > 1 else ""
        print(f"  [model {number} of {len(self.jobs)}, {pace}{night:.1f} hours left tonight]", flush=True)

    def keep(self, name, here):
        """Puts a finished model where the others are; model.pt last, since it marks the model as finished."""
        if self.finished(name):
            print(f"{name}: another session finished it meanwhile; its model is kept")
            return
        folder = self.out / name
        folder.mkdir(exist_ok=True)
        for file in ("log.txt", "best.pt"):
            if (here / file).exists():
                shutil.copy(here / file, folder)
        shutil.copy(here / "model.pt", folder / "unfinished.pt")
        (folder / "unfinished.pt").rename(folder / "model.pt")

    def count_words(self):
        """Counts the words the finished one-ear models get right, for those
        not counted yet. Comes last, so that it takes no time from training."""
        names = [name for name, trainer, *_ in self.jobs
                 if trainer == "twomic" and self.finished(name) and not (self.out / name / "words.json").exists()]
        if not names:
            return
        print(f"\n===== counting the words of {len(names)} models", flush=True)
        self.end_processes()  # recordings made ahead aren't needed any more
        try:
            with self.making:
                code, test, counted = self.code(self.head()), self.work / "recordings-test", self.work / "words.json"
                sound = self.speech_and_noise("ms-snsd", code)[0].parent
                if not (sound / "clean_test").exists():
                    command("git", "sparse-checkout", "add", "clean_test", "noise_test", cwd=sound)
                command(sys.executable, "-m", "pip", "install", "-q", "openai-whisper")
                shutil.rmtree(test, ignore_errors=True)
                command(sys.executable, "-m", "twomic.make_scenes", test, "test", *TEST, "--speech", sound / "clean_test",
                        "--noise", sound / "noise_test", cwd=code)
                models = {name: str(self.out / name / "model.pt") for name in names}
                command(sys.executable, "-m", "twomic.words", "--set", f"twomic.scenes_dir={test}", "--json", counted,
                        *(part for path in models.values() for part in ("--model", path)), cwd=code)
            rows = json.loads(counted.read_text())
            for name, path in models.items():
                (self.out / name / "words.json").write_text(json.dumps({"noisy": rows["noisy"], name: rows[path]}))
        except (RuntimeError, OSError) as e:  # the models are safe; the next session tries again
            print(f"Counting words: {e}", flush=True)

    def run(self):
        try:
            self.run_all()
            self.count_words()
        finally:
            self.end_processes()

    def run_all(self):
        self.report()
        for number, (name, *job) in enumerate(self.jobs, 1):
            if self.finished(name):
                print(f"{name}: already trained")
                continue
            for attempt in (1, 2):
                if time.time() >= self.ends:
                    print("\nThe time is up. Run the notebook again to carry on.")
                    self.report()
                    return
                print(f"\n===== model {number} of {len(self.jobs)}: {name}", flush=True)
                try:
                    self.train(number, name, *job)
                    break
                except (RuntimeError, OSError) as e:  # one bad job must not cost the night
                    print(f"\n{name}: {e}", flush=True)
                    self.report(name, f"failed: {e}" + (", trying once more" if attempt == 1 else ""))
                except KeyboardInterrupt:
                    self.report(name, "stopped by hand")
                    raise
        self.report()
        print(f"\nEnd of the list. The models are in {self.out}")


def run(out, work, hours, **options):
    worker = Worker(out, work, hours, **options)
    worker.run()
    return worker.status
