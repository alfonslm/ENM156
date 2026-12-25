"""
Checks gradient clipping (train.grad_clip, denoiser.model.clip_gradients and
describe_grad_norms): 0 only measures and leaves the gradients alone, a limit above 0
scales them down to it without turning them, gradients already below the limit are left
alone, and an inf gradient is reported as non-finite instead of becoming nan.

  .venv/bin/python tests/test_grad_clip.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from denoiser.model import clip_gradients, describe_grad_norms  # noqa: E402

failures: list[str] = []


def check(ok: bool, description: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {description}")
    if not ok:
        failures.append(description)


def model_with(*grads: torch.Tensor) -> torch.nn.Module:
    """A model whose parameters have exactly these gradients."""
    model = torch.nn.Module()
    model.params = torch.nn.ParameterList(torch.nn.Parameter(torch.zeros_like(g)) for g in grads)
    for p, g in zip(model.params, grads):
        p.grad = g.clone()
    return model


def gradients(model: torch.nn.Module) -> list[torch.Tensor]:
    return [p.grad.clone() for p in model.parameters()]


def main() -> None:
    # Total norm 5: sqrt(3² + 4²) across two parameters.
    a, b = torch.tensor([3.0, 0.0]), torch.tensor([[0.0], [4.0]])

    model = model_with(a, b)
    norm = clip_gradients(model, 0)
    check(torch.isclose(norm, torch.tensor(5.0)), "0 measures the total norm over all parameters")
    check(all(torch.equal(g, h) for g, h in zip(gradients(model), [a, b])),
          "0 leaves the gradients exactly as they were")

    model = model_with(a, b)
    norm = clip_gradients(model, 1.0)
    clipped = gradients(model)
    after = torch.linalg.vector_norm(torch.cat([g.flatten() for g in clipped]))
    check(torch.isclose(norm, torch.tensor(5.0)), "the norm returned is the one before clipping")
    check(torch.isclose(after, torch.tensor(1.0), atol=1e-4), "clipping scales the total norm down to the limit")
    check(torch.allclose(clipped[0] * 5, a, atol=1e-3) and torch.allclose(clipped[1] * 5, b, atol=1e-3),
          "clipping keeps the direction (every gradient is scaled by the same factor)")

    model = model_with(a, b)
    clip_gradients(model, 10.0)
    check(all(torch.allclose(g, h) for g, h in zip(gradients(model), [a, b])),
          "gradients below the limit are left alone")

    # An inf gradient: clipping would turn it into nan (max_norm / inf = 0, inf * 0 = nan),
    # so the norm must come back non-finite for the training loop to skip the step.
    broken = torch.tensor([float("inf"), 1.0])
    model = model_with(broken)
    check(not torch.isfinite(clip_gradients(model, 1.0)),
          "an inf gradient gives a non-finite norm with clipping on (the training loop skips the step)")
    model = model_with(broken)
    norm = clip_gradients(model, 0)
    check(not torch.isfinite(norm) and torch.equal(gradients(model)[0], broken),
          "with 0 an inf gradient is reported and left as it was, as without clipping")

    model = torch.nn.Linear(2, 2)  # no backward pass yet: no gradients at all
    check(clip_gradients(model, 0).item() == 0.0, "no gradients at all give a norm of 0")

    check(describe_grad_norms([], 1.0) == "", "no batches: nothing to describe")
    norms = [torch.tensor(0.5), torch.tensor(1.5), torch.tensor(2.0), torch.tensor(4.0)]
    check(describe_grad_norms(norms, 0) == "  grad_norm=2", "0: the mean norm only, without a clipped share")
    check(describe_grad_norms(norms, 1.0) == "  grad_norm=2 (clipped 75%)",
          "on: the mean norm and the share of batches above the limit")

    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
