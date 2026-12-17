"""Serves the demo page and gives each page a WebSocket with its own session.
The messages are described in README.md.

  PYTHONPATH=src .venv/bin/python demos/web/server.py --models runs
"""
import argparse
import asyncio
import json
import pickle
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from aiohttp import WSMsgType, web

STATIC = Path(__file__).resolve().parent / "static"
MAX_SAMPLE_RATE = 192_000
MAX_PREVIEW_SECONDS = 10.0
MakeSession = Callable[[list[Path], int, Any], Any]  # Session(models, sample_rate, noise) from session.py
MakeNoise = Callable[[str, int], Any]  # NoiseMix.from_link from noise.py


def why_not_live(cfg: dict[str, Any]) -> str | None:
    from live_demo import why_not_live as reason  # imported late: it pulls in torchaudio
    return reason(cfg)


def test_scores(info: dict[str, Any]) -> dict[str, float] | None:
    """The denoised output's score per metric that evaluate.py --save-scores stored (#110), or None."""
    return info.get("test", {}).get("scores", {}).get("denoised")


def list_checkpoints(folders: list[Path]) -> list[dict[str, Any]]:
    """Every checkpoint under `folders` with its stored settings and info, read
    without building the model. Files that aren't checkpoints with settings
    are left out with a warning.

    A checkpoint is named by its path in its folder, with the folder's own name
    in front: "models/snn/best.pt". A folder whose name another one already has
    gets -2, -3, ... after it, so names stay unique and the page never sees the
    server's own paths."""
    found: list[dict[str, Any]] = []
    labels: set[str] = set()
    for folder in dict.fromkeys(folder.resolve() for folder in folders):
        paths = sorted(folder.rglob("*.pt"))
        base = folder.name or "models"
        label, n = base, 1
        while label in labels:
            n += 1
            label = f"{base}-{n}"
        labels.add(label)
        found += read_checkpoints(paths, [f"{label}/{path.relative_to(folder).as_posix()}" for path in paths])
    return found


def read_checkpoints(paths: list[Path], names: list[str]) -> list[dict[str, Any]]:
    found = []
    for path, name in zip(paths, names):
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
            print(f"Warning, {path} left out: {error}", file=sys.stderr)
            continue
        if not isinstance(checkpoint, dict) or "config" not in checkpoint:
            print(f"Warning, {path} left out: it stores no settings", file=sys.stderr)
            continue
        cfg, info = checkpoint["config"], checkpoint.get("info", {})
        found.append({"name": name, "path": path, "config": cfg, "info": info,
                      "test": test_scores(info), "live": why_not_live(cfg)})
    return found


def to_json(message: dict[str, Any]) -> str:
    return json.dumps(message, default=str)  # default: tensors or paths in a checkpoint's info


class Connection:
    """One page: its messages are handled one at a time, in order, and the
    models run in a thread so the socket keeps receiving meanwhile."""

    def __init__(self, ws: web.WebSocketResponse, checkpoints: dict[str, Path],
                 make_session: MakeSession, make_noise: MakeNoise) -> None:
        self.ws = ws
        self.checkpoints = checkpoints
        self.make_session = make_session
        self.make_noise = make_noise
        self.session: Any = None
        self.rate = 0
        self.blocks = 0
        self.queue: asyncio.Queue[tuple[WSMsgType, Any]] = asyncio.Queue()
        self.thread = ThreadPoolExecutor(max_workers=1)  # makes the session and runs it

    async def handle_queue(self) -> None:
        while True:
            kind, data = await self.queue.get()
            answer: dict[str, Any] = {"to": None}  # which message an error answers
            try:
                if kind == WSMsgType.BINARY:
                    answer = {"to": "block", "index": self.blocks}
                    self.blocks += 1  # also when it fails, so the page's count and the index agree
                    await self.block(data, answer["index"])
                else:
                    message = json.loads(data)
                    if not isinstance(message, dict):
                        raise ValueError("a message is a JSON object")
                    if isinstance(message.get("type"), str):
                        answer = {"to": message["type"]}
                    await self.command(message)
            except (ValueError, KeyError, TypeError, OSError, SystemExit) as error:
                # SystemExit: load_checkpoint's way to refuse a checkpoint
                await self.ws.send_str(to_json({"type": "error", **answer, "message": self.hide_paths(str(error))}))

    def hide_paths(self, text: str) -> str:
        """The checkpoints' names in place of the server's paths to them."""
        for name, path in self.checkpoints.items():
            text = text.replace(str(path), name)
        return text

    async def run(self, work: Callable[..., Any], *args: Any) -> Any:
        """In this page's own thread: session.py's for_small_blocks() holds only in the
        thread that made the session, and process() is up to 2x slower elsewhere."""
        return await asyncio.get_running_loop().run_in_executor(self.thread, work, *args)

    def noise(self, link: str | None, sample_rate: int) -> Any:
        return self.make_noise(str(link), sample_rate) if link else None

    async def command(self, message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "start":
            names = list(message["models"])
            unknown = [name for name in names if name not in self.checkpoints]
            if unknown:
                raise ValueError(f"no such checkpoint: {', '.join(unknown)}")
            rate = sample_rate(message["sample_rate"])
            noise = self.noise(message.get("noise"), rate)
            self.session = await self.run(self.make_session, [self.checkpoints[n] for n in names], rate, noise)
            self.rate = rate
            self.blocks = 0
            await self.ws.send_str(to_json({"type": "started", "models": names}))
        elif kind == "noise":
            if self.session is None:
                raise ValueError("send start first")
            self.session.set_noise(self.noise(message.get("noise"), self.rate))
        elif kind == "preview":
            rate = sample_rate(message["sample_rate"])
            seconds = min(float(message.get("seconds", 3)), MAX_PREVIEW_SECONDS)
            noise = self.noise(message.get("noise"), rate)
            if noise is None:
                raise ValueError("an empty noise link has nothing to preview")
            samples = await self.run(noise.read, round(seconds * rate))
            audio = np.asarray(samples, dtype="<f4")
            await self.ws.send_str(to_json({"type": "preview", "samples": len(audio)}))
            await self.ws.send_bytes(audio.tobytes())
        else:
            raise ValueError(f"unknown message type: {kind!r}")

    async def block(self, data: bytes, index: int) -> None:
        if self.session is None:
            raise ValueError("send start before the first block")
        mic = torch.from_numpy(np.frombuffer(data, dtype="<f4").astype(np.float32))
        out = await self.run(self.session.process, mic)
        streams = {"voice": out.get("voice"), "noise": out.get("noise"), "noisy": out["noisy"]}
        streams |= {chr(ord("A") + i): audio for i, audio in enumerate(out["models"])}
        streams = {name: np.asarray(audio, dtype="<f4") for name, audio in streams.items() if audio is not None}
        await self.ws.send_str(to_json({"type": "block", "index": index, "samples": len(mic),
                                        "streams": list(streams), "stats": out["stats"],
                                        "queued": self.queue.qsize()}))
        await self.ws.send_bytes(b"".join(audio.tobytes() for audio in streams.values()))


def sample_rate(value: Any) -> int:
    rate = int(value)
    if not 0 < rate <= MAX_SAMPLE_RATE:
        raise ValueError(f"sample rate {rate} Hz is outside 1 to {MAX_SAMPLE_RATE} Hz")
    return rate


def make_app(models: list[Path], make_session: MakeSession, make_noise: MakeNoise, sources: Any) -> web.Application:
    """The page from static/, the checkpoints under the `models` folders, and a WebSocket at /ws."""
    listed = list_checkpoints(models)
    paths = {entry["name"]: entry["path"] for entry in listed}
    hello = to_json({"type": "hello", "sources": sources,
                     "models": [{k: v for k, v in entry.items() if k != "path"} for entry in listed]})

    async def socket(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=16 * 2**20)
        await ws.prepare(request)
        await ws.send_str(hello)
        connection = Connection(ws, paths, make_session, make_noise)
        worker = asyncio.create_task(connection.handle_queue())
        try:
            async for message in ws:
                if message.type in (WSMsgType.TEXT, WSMsgType.BINARY):
                    connection.queue.put_nowait((message.type, message.data))
        finally:
            worker.cancel()
            connection.thread.shutdown(wait=False, cancel_futures=True)
        return ws

    async def index(request: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC / "index.html")

    app = web.Application()
    app.router.add_get("/ws", socket)
    app.router.add_get("/", index)
    if STATIC.is_dir():
        app.router.add_static("/", STATIC)
    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, nargs="+", default=[Path("runs")],
                        help="one or more folders with the checkpoints to offer")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to be reachable from outside (Docker)")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if missing := [str(folder) for folder in args.models if not folder.is_dir()]:
        raise SystemExit(f"not a folder: {', '.join(missing)}")
    from noise import SOURCES, NoiseMix
    from session import Session
    web.run_app(make_app(args.models, Session, NoiseMix.from_link, SOURCES), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
