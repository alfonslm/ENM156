# Browser demo

The page records the microphone, the server runs two models on it and sends
back what the page plays and draws (#107).

Without Docker, from the repository's root, with Python 3.11 or newer
(Linux or macOS; on Windows use Docker, below):

```
python3 -m venv .venv
.venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
.venv/bin/python demos/web/fetch_defaults.py https://github.com/supersonic-lumina/ENM156/releases/download/demo-models default-models
PYTHONPATH=src .venv/bin/python demos/web/server.py --models default-models
```

then open http://localhost:8000. `requirements.txt` is the repository's, and
has aiohttp for the server. `fetch_defaults.py` downloads the checkpoints
listed in `default-models.sha256` and checks their SHA-256; your own
checkpoints, such as `runs` after training, can be given instead or as well.
`--models` takes one or more folders. It
listens on 127.0.0.1, port 8000; `--host 0.0.0.0` makes it reachable from
outside the machine, which Docker needs, and `--port` changes the port.

With Docker, the image passes `--models /app/default-models /models --host 0.0.0.0`:

```
docker run -p 127.0.0.1:8000:8000 -v ./models:/models ghcr.io/supersonic-lumina/enm156-demo
```

`./models` is a folder of your own checkpoints, and can be left out.

## Messages

The page opens a WebSocket at `/ws`; each page gets its own session. Text
messages are JSON objects with a `type`. Audio goes as binary messages of
float32 samples, little-endian, mono, at the page's sample rate.

The server handles the page's messages one at a time, in the order they came.
Blocks queue instead of being dropped: a slow model only delays its output,
and the server catches up after the recording stops.

### Server to page

`hello`, right after connecting:

```json
{"type": "hello",
 "models": [{"name": "runs/snn/best.pt", "config": {...}, "info": {...}, "test": {"PESQ": 2.5, ...}, "live": null}],
 "sources": {"rain": [0, 100], ...}}
```

- `name`: the checkpoint's path in its `--models` folder, with the folder's own
  name in front: `--models /app/default-models /models` gives
  `default-models/x.pt` and `models/x.pt`. A folder whose name another one
  already has gets `-2`, `-3`, … after it, so names are unique. The server's own
  paths aren't shown, also not in errors
- `config`, `info`: as stored in the checkpoint
- `test`: one number per metric for the denoised output
  (`info["test"]["scores"]["denoised"]`, stored by `evaluate.py --save-scores`),
  or `null` if it has none
- `live`: why it can't run live, or `null` if it can
- `sources`: `SOURCES` from `noise.py`, the noise sources with their level ranges

`block`, for each microphone block, followed by one binary message:

```json
{"type": "block", "index": 0, "samples": 2048, "streams": ["voice", "noise", "noisy", "A", "B"],
 "stats": {...}, "queued": 0}
```

- `index`: which microphone block since `start`, counting from 0. A block that
  gives an `error` counts too
- `streams`: the order of the streams in the binary message, each `samples`
  long and lined up. `A` and `B` are the models in the order of `start`.
  Without added noise there is no `voice` and no `noise`
- `stats`: the session's statistics (spikes, pJ per frame, real-time load,
  SNR), as #114 gives them
- `queued`: how many blocks still wait behind this one

`preview`, the answer to `preview`, followed by one binary message of
`samples` samples:

```json
{"type": "preview", "samples": 144000}
```

`started`, once the models of `start` are loaded:

```json
{"type": "started", "models": ["runs/snn/best.pt", "runs/tcn/best.pt"]}
```

`error`, when a message can't be done; the session goes on as before:

```json
{"type": "error", "to": "start", "message": "runs/snn/x.pt can't run live: it was trained with stft.causal = false, ..."}
{"type": "error", "to": "block", "index": 3, "message": "send start before the first block"}
```

- `to`: the `type` of the message it answers (`start`, `noise`, `preview`),
  `block` for a microphone block, or `null` for a message without a type
- `index`: only with `block`, the block's `index` as in `block`

### Page to server

`start` starts a new session. Blocks before the first `start` give an error.

```json
{"type": "start", "models": ["runs/snn/best.pt", "runs/tcn/best.pt"], "sample_rate": 48000, "noise": "rain=40&fan=20&seed=8f3a"}
```

`noise` is a link from `noise.py`. An empty link (or `null`) adds no noise:
the microphone is used as it is. A link `noise.py` refuses gives an `error`.

`noise` changes the mix while the models keep running (empty for none):

```json
{"type": "noise", "noise": "rain=60&seed=8f3a"}
```

`preview` asks for a few seconds of a mix, at the page's sample rate:

```json
{"type": "preview", "noise": "rain=40&seed=8f3a", "sample_rate": 48000, "seconds": 3}
```

A binary message is a microphone block, of any length. Each gives one `block`
back, as long as it.
