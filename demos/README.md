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

The image also has two default checkpoints. To set them once they're picked (#110):

1. Upload both checkpoints to a GitHub release with the tag `demo-models`.
2. Run `sha256sum <file>` for each, and put the two lines it prints in [web/default-models.sha256](web/default-models.sha256).

The image downloads them when it's built and checks each against its SHA-256. A mismatch stops the build. Until the list has a line, the image has no defaults.
