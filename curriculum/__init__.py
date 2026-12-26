"""Training from easy sounds to hard ones. Its scripts use the project's code in src/
(denoiser, evaluate), which is found from here without setting PYTHONPATH."""
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parent.parent / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
