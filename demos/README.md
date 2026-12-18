# Demos

| Demo | What it shows | Needs |
|-|-|-|
| [Live demo](../src/live_demo.py) | One model denoises your microphone, heard through headphones, or a recording | Linux with the repository set up ([README](../README.md)) |
| [Web demo](web/) | An SNN and a conventional model side by side in the browser, with noise you mix in and each model's estimated energy | Docker |

## Live demo

```
.venv/bin/python src/live_demo.py runs/default/model.pt
```

`--help` lists the options, and the docstring at the top of `src/live_demo.py` explains the keys.

## Web demo

```
docker run -p 127.0.0.1:8000:8000 -v ./models:/models ghcr.io/supersonic-lumina/enm156-demo
```

`./models` is a folder of your own checkpoints, and can be left out. Then open http://localhost:8000. [web/README.md](web/README.md) explains the page and the options.

The image has two default checkpoints, from the `demo-models` release:

| | Checkpoint | Model | Trained on | VoiceBank PESQ, STOI |
|-|-|-|-|-|
| A | `snn-4x256-real-noise.pt` | spiking, 4 layers of 256 | DNS-4 | 2.64, 0.929 |
| B | `tcn-6x256.pt` | causal TCN, 6 layers of 256 | VCTK + DEMAND | 3.01, 0.937 |

They were trained on different data, so they compare energy, not quality.

To change them, upload the checkpoints to that release, and put the lines `sha256sum <file>` prints for them in [web/default-models.sha256](web/default-models.sha256). The image downloads them when it's built and checks each against its SHA-256: a mismatch stops the build.
