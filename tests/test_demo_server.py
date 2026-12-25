"""
Checks demos/web/server.py with a stand-in session that has #114's interface,
without a browser:
  - the checkpoint list from two folders: each checkpoint's folder, settings
    and info, its test scores or none, why it can't run live; other files left out
  - checkpoints are named after their folder's own name, unique also when two
    folders have the same name, and the page never sees the server's paths
  - a client sends blocks of any length and gets each back with its streams
    lined up and as long as it, in order, with the session's stats
  - without added noise there is no voice and no noise stream
  - blocks queue behind a slow model and all come back; another page is
    answered meanwhile; a session runs in the thread that made it
  - a preview of a mix, a new mix while running, an empty link for no noise,
    and errors for a block before start, an unknown checkpoint, a wrong sample
    rate and a noise link that is refused
  - each error says which message it answers, and which block; a block that
    fails still counts, so the next one has the index the page expects
  - the page is served from static/, and the server listens on 127.0.0.1 unless told otherwise

  .venv/bin/python tests/test_demo_server.py
"""
import asyncio
import copy
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demos" / "web"))
import server  # noqa: E402
from denoiser.config import load_config, merge  # noqa: E402
from denoiser.model import make_model, save_checkpoint  # noqa: E402

SMALL = {"stft": {"n_fft": 128, "hop": 64, "long_factor": 0, "causal": True},
         "model": {"type": "mlp", "hidden": [16], "output": "mask", "filterbank": ""}}
LATENCY = 100  # samples the stand-in session delays everything by
FAILING = 13  # the stand-in session fails on a block this long
PLAIN = SCORED = ""  # checkpoint names as the list gives them, set in check_server
failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


class StandInNoise:
    """NoiseMix.from_link(link, sample_rate): a constant level read from a link like hum=0.25."""

    def __init__(self, link: str, sample_rate: int) -> None:
        name, _, level = link.partition("=")
        if name != "hum":
            raise ValueError(f"there is no noise source {name!r}")
        self.level = float(level)

    def read(self, n: int) -> np.ndarray:
        return np.full(n, self.level, dtype=np.float32)


class StandInSession:
    """#114's Session: voice is the mic, noise comes from the mix, model A
    halves the noisy sound and B negates it; all delayed by LATENCY."""
    slow_seconds = 0.0
    last: "StandInSession | None" = None  # the session made last, to see its threads

    def __init__(self, models: list[Path], sample_rate: int, noise: Any) -> None:
        for path in models:
            if path.name == "centred.pt":  # as load_checkpoint refuses one, with its path
                raise SystemExit(f"{path} can't run live: it was trained with stft.causal = false")
        self.models = models
        self.made_in, self.run_in = threading.get_ident(), set()
        StandInSession.last = self
        self.noise = noise
        self.history = torch.zeros(LATENCY)
        self.frames = 0

    def set_noise(self, noise: Any) -> None:
        self.noise = noise

    def process(self, block: torch.Tensor) -> dict[str, Any]:
        self.run_in.add(threading.get_ident())
        if len(block) == FAILING:
            raise ValueError(f"a block of {FAILING} samples")
        time.sleep(self.slow_seconds)
        delayed = torch.cat([self.history, block])
        voice, self.history = delayed[:len(block)], delayed[len(block):]
        noise = torch.zeros(len(block)) if self.noise is None else torch.from_numpy(self.noise.read(len(block)))
        noisy = voice + noise
        self.frames += 1
        return {"voice": None if self.noise is None else voice, "noise": None if self.noise is None else noise,
                "noisy": noisy, "models": [noisy / 2, -noisy],
                "stats": {"frames": self.frames, "pj": [1.5, 2.5], "snr": None}}


def write_checkpoints(folder: Path, other: Path) -> None:
    cfg = merge(copy.deepcopy(load_config()), copy.deepcopy(SMALL))
    model = make_model(cfg)
    save_checkpoint(model, cfg, folder / "plain.pt", epoch=3)
    save_checkpoint(model, cfg, other / "plain.pt", epoch=4)
    (folder / "scored").mkdir()
    test = {"scores": {"noisy": {"PESQ": 1.5}, "denoised": {"PESQ": 2.5, "STOI": 0.9}}, "split": "test"}
    save_checkpoint(model, cfg, folder / "scored" / "best.pt", epoch=5, test=test)
    cfg["stft"]["causal"] = False
    save_checkpoint(model, cfg, folder / "centred.pt", epoch=1)
    (folder / "broken.pt").write_bytes(b"not a checkpoint")
    torch.save({"weights": torch.zeros(2)}, folder / "bare.pt")


async def receive_json(ws: Any) -> dict[str, Any]:
    return json.loads((await ws.receive(timeout=10)).data)


async def receive_block(ws: Any) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    header = await receive_json(ws)
    data = np.frombuffer((await ws.receive(timeout=10)).data, dtype="<f4")
    n = header["samples"]
    return header, {name: data[i * n:(i + 1) * n] for i, name in enumerate(header["streams"])}


async def check_checkpoint_list(client: TestClient, folder: Path, other: Path) -> None:
    ws = await client.ws_connect("/ws")
    text = (await ws.receive(timeout=10)).data
    hello = json.loads(text)
    models = {entry["name"]: entry for entry in hello["models"]}
    names = [f"models/{name}" for name in ["centred.pt", "plain.pt", "scored/best.pt"]]
    check(list(models) == [*names, "other/plain.pt"],
          f"the list has the checkpoints of both folders, named with their folder, and leaves out other files: "
          f"{list(models)}")
    plain, scored, centred = (models[name] for name in names[1:] + names[:1])
    check(plain["config"]["model"]["hidden"] == [16] and plain["info"] == {"epoch": 3},
          "each checkpoint comes with its stored settings and info")
    check(scored["test"] == {"PESQ": 2.5, "STOI": 0.9} and plain["test"] is None,
          "the denoised test scores are shown where the checkpoint has them, none otherwise")
    check(plain["live"] is None and "causal" in (centred["live"] or ""), "a checkpoint that can't run live says why")
    check(hello["sources"] == [{"name": "hum", "levels": [0, 100]}], "the noise sources come with the list")
    check(str(folder.parent) not in text, "the list doesn't show the server's paths")
    await ws.close()


async def check_blocks(client: TestClient) -> None:
    ws = await client.ws_connect("/ws")
    await receive_json(ws)
    await ws.send_json({"type": "start", "models": [PLAIN, SCORED], "sample_rate": 48000,
                        "noise": "hum=0.25"})
    started = await receive_json(ws)
    check(started == {"type": "started", "models": [PLAIN, SCORED]}, f"start answers: {started}")
    mic = torch.linspace(-1, 1, 1000)
    sizes = [300, 1, 450, 249]
    for block in mic.split(sizes):
        await ws.send_bytes(block.numpy().astype("<f4").tobytes())
    got = [await receive_block(ws) for _ in sizes]
    headers = [header for header, _ in got]
    check([h["index"] for h in headers] == [0, 1, 2, 3] and [h["samples"] for h in headers] == sizes,
          "each block comes back once, in order, as long as it was sent")
    check(all(h["streams"] == ["voice", "noise", "noisy", "A", "B"] for h in headers),
          "the streams are voice, noise, noisy and the models in the order of start")
    joined = {name: np.concatenate([streams[name] for _, streams in got]) for name in headers[0]["streams"]}
    expected_voice = np.concatenate([np.zeros(LATENCY), mic.numpy()[:-LATENCY]])
    check(np.allclose(joined["voice"], expected_voice) and np.allclose(joined["noise"], 0.25)
          and np.allclose(joined["A"], joined["noisy"] / 2) and np.allclose(joined["B"], -joined["noisy"]),
          "the streams arrive as the session lined them up")
    check([h["stats"]["frames"] for h in headers] == [1, 2, 3, 4] and headers[0]["stats"]["pj"] == [1.5, 2.5],
          "each block carries the session's stats as they are")

    await ws.send_json({"type": "noise", "noise": "hum=0.5"})
    await ws.send_bytes(np.zeros(10, dtype="<f4").tobytes())
    _, streams = await receive_block(ws)
    check(np.allclose(streams["noise"], 0.5), "a new mix applies to the blocks after it")
    await ws.send_json({"type": "noise", "noise": ""})
    await ws.send_bytes(np.zeros(10, dtype="<f4").tobytes())
    header, _ = await receive_block(ws)
    check(header["streams"] == ["noisy", "A", "B"], "an empty link takes the noise away while running")

    await ws.send_json({"type": "start", "models": [PLAIN, PLAIN], "sample_rate": 44100, "noise": ""})
    await receive_json(ws)
    await ws.send_bytes(np.ones(64, dtype="<f4").tobytes())
    header, _ = await receive_block(ws)
    check(header["streams"] == ["noisy", "A", "B"] and header["index"] == 0,
          "starting with an empty link gives no voice and no noise, and a new start counts from 0")

    await ws.send_json({"type": "preview", "noise": "hum=0.125", "sample_rate": 16000, "seconds": 2})
    preview = await receive_json(ws)
    audio = np.frombuffer((await ws.receive(timeout=10)).data, dtype="<f4")
    check(preview == {"type": "preview", "samples": 32000} and len(audio) == 32000 and np.allclose(audio, 0.125),
          "a preview gives the seconds of the mix asked for")
    await ws.close()


async def check_errors(client: TestClient) -> None:
    ws = await client.ws_connect("/ws")
    await receive_json(ws)
    await ws.send_bytes(np.zeros(10, dtype="<f4").tobytes())
    early = await receive_json(ws)
    await ws.send_json({"type": "start", "models": [PLAIN, "../plain.pt"], "sample_rate": 48000, "noise": None})
    unknown = await receive_json(ws)
    await ws.send_json({"type": "start", "models": [PLAIN, PLAIN], "sample_rate": 0, "noise": None})
    rate = await receive_json(ws)
    await ws.send_json({"type": "start", "models": [PLAIN, PLAIN], "sample_rate": 48000, "noise": "rain=x"})
    refused = await receive_json(ws)
    await ws.send_json({"type": "preview", "noise": "", "sample_rate": 48000})
    empty_preview = await receive_json(ws)
    await ws.send_json({"type": "start", "models": ["models/centred.pt", PLAIN], "sample_rate": 48000, "noise": None})
    refused_model = await receive_json(ws)
    check(early["type"] == "error" and "start" in early["message"], f"a block before start is an error: {early}")
    check(unknown["type"] == "error" and "../plain.pt" in unknown["message"],
          f"a checkpoint that isn't in the list is refused: {unknown}")
    check(rate["type"] == "error" and "sample rate" in rate["message"], f"a wrong sample rate is refused: {rate}")
    check(refused["type"] == "error" and "'rain'" in refused["message"],
          f"a noise link the mix refuses comes back as an error: {refused}")
    check(empty_preview["type"] == "error", f"an empty link has nothing to preview: {empty_preview}")
    check(refused_model["type"] == "error" and refused_model["message"].startswith("models/centred.pt can't"),
          f"a checkpoint the session refuses is named in the error, not shown by its path: {refused_model}")
    await ws.send_json({"type": "start", "models": [PLAIN, PLAIN], "sample_rate": 48000, "noise": None})
    check((await receive_json(ws))["type"] == "started", "the connection goes on after an error")
    await ws.send_json({"type": "noise", "noise": "rain=x"})
    noise = await receive_json(ws)
    await ws.send_json({"type": "nonsense"})
    nonsense = await receive_json(ws)
    await ws.send_str("not json")
    not_json = await receive_json(ws)
    for size in (10, FAILING, 10):
        await ws.send_bytes(np.zeros(size, dtype="<f4").tobytes())
    first, _ = await receive_block(ws)
    failed = await receive_json(ws)
    after, _ = await receive_block(ws)
    answers = {"start": [unknown, rate, refused, refused_model], "preview": [empty_preview], "noise": [noise],
               "nonsense": [nonsense], None: [not_json]}
    check(all(error["type"] == "error" and error["to"] == to and "index" not in error
              for to, errors in answers.items() for error in errors),
          f"an error says which message it answers: {[e.get('to') for errors in answers.values() for e in errors]}")
    check(early["to"] == "block" and early["index"] == 0, f"an error about a block says which one: {early}")
    got = (first["index"], failed["type"], failed["to"], failed.get("index"), after["index"])
    check(got == (0, "error", "block", 1, 2),
          f"a block that fails still counts, so the next block's index is the page's count: {got}")
    await ws.close()


async def check_queue(client: TestClient) -> None:
    ws = await client.ws_connect("/ws")
    await receive_json(ws)
    await ws.send_json({"type": "start", "models": [PLAIN, PLAIN], "sample_rate": 48000, "noise": None})
    await receive_json(ws)
    StandInSession.slow_seconds = 0.05
    for _ in range(10):
        await ws.send_bytes(np.ones(100, dtype="<f4").tobytes())
    started = time.monotonic()
    other = await client.ws_connect("/ws")
    hello = await receive_json(other)
    answered = time.monotonic() - started
    check(hello["type"] == "hello" and answered < 0.25,
          f"another page is answered while a slow model runs ({answered:.2f} s)")
    got = [await receive_block(ws) for _ in range(10)]
    StandInSession.slow_seconds = 0.0
    session = StandInSession.last
    check(session is not None and session.run_in == {session.made_in},
          "every block runs in the thread that made the session (for_small_blocks holds only there)")
    check([h["index"] for h, _ in got] == list(range(10)), "no block is dropped when the model falls behind")
    check(got[0][0]["queued"] > 0 and got[-1][0]["queued"] == 0, "each block says how many still wait")
    await other.close()
    await ws.close()


async def check_server(folder: Path, other: Path, static: Path) -> None:
    global PLAIN, SCORED
    PLAIN, SCORED = "models/plain.pt", "models/scored/best.pt"
    server.STATIC = static
    app = server.make_app([folder, other, folder], StandInSession, StandInNoise, [{"name": "hum", "levels": [0, 100]}])
    async with TestClient(TestServer(app)) as client:
        page = await client.get("/")
        check(page.status == 200 and "demo page" in await page.text(), "the page is served at /")
        script = await client.get("/app.js")
        check(script.status == 200, "the page's other files are served too")
        await check_checkpoint_list(client, folder, other)
        await check_blocks(client)
        await check_errors(client)
        await check_queue(client)


def check_folder_names(tmp: Path) -> None:
    """The folders the Docker image passes, then one with the same name, then one named like that one's label."""
    folders = [tmp / "app" / "default-models", tmp / "models", tmp / "mine" / "models", tmp / "x" / "models-2"]
    cfg = merge(copy.deepcopy(load_config()), copy.deepcopy(SMALL))
    model = make_model(cfg)
    for folder in folders:
        folder.mkdir(parents=True)
        save_checkpoint(model, cfg, folder / "snn.pt", epoch=1)
    names = [entry["name"] for entry in server.list_checkpoints(folders)]
    check(names == ["default-models/snn.pt", "models/snn.pt", "models-2/snn.pt", "models-2-2/snn.pt"],
          f"each folder's own name comes first, and a name already used gets the next free number: {names}")


def check_arguments() -> None:
    args = server.parse_args(["--models", "runs"])
    check(args.host == "127.0.0.1" and args.port == 8000, "it listens on 127.0.0.1:8000 by default")
    check(server.parse_args(["--host", "0.0.0.0"]).host == "0.0.0.0", "--host changes where it listens")
    folders = server.parse_args(["--models", "/app/default-models", "/models"]).models
    check(folders == [Path("/app/default-models"), Path("/models")], "--models takes more than one folder")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder, other, static = Path(tmp) / "models", Path(tmp) / "other", Path(tmp) / "static"
        for made in (folder, other, static):
            made.mkdir()
        (static / "index.html").write_text("<p>demo page</p>")
        (static / "app.js").write_text("")
        write_checkpoints(folder, other)
        asyncio.run(check_server(folder, other, static))
        check_folder_names(Path(tmp) / "names")
    check_arguments()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
