"""
Checks the spiking neurons on hand-made inputs: leak, threshold, reset, the
stand-in gradient of a spike (every surrogate shape), that a learnable decay
gets a gradient, and that run() gives what step() in a loop gives, gradients
included, for every surrogate shape.

  .venv/bin/python tests/test_snn_neurons.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from denoiser.snn.neurons import LIF, SURROGATES, Leaky, spike, surrogate_grad  # noqa: E402


def run(neuron, currents):
    v, out = torch.zeros(1), []
    for c in currents:
        y, v = neuron.step(torch.tensor([c]), v)
        out.append(round(y.item(), 4))
    return out


def main():
    checks = {}

    # decay 0.5, input 1 then nothing: the potential halves every step
    checks["leak"] = run(Leaky(1, 0.5), [1, 0, 0]) == [1.0, 0.5, 0.25]

    # decay 0.5, threshold 1, constant input 0.6: v = 0.6, 0.9, 1.05 -> spike, back to 0.05, ...
    checks["threshold and reset"] = run(LIF(1, 0.5), [0.6] * 5) == [0, 0, 1, 0, 0]

    # a big input leaves the rest above the threshold on the membrane: 2.5 -> spike, 1.5 stays
    lif = LIF(1, 0.5)
    _, v = lif.step(torch.tensor([2.5]), torch.zeros(1))
    checks["reset by subtraction"] = abs(v.item() - 1.5) < 1e-6

    # spikes are exactly 0 or 1; the gradient is 1 at the threshold and smaller away from it
    x = torch.tensor([-1.0, 0.0, 1.0], requires_grad=True)
    s = spike(x, 25.0)
    s.sum().backward()
    checks["spike values"] = s.tolist() == [0.0, 0.0, 1.0]
    checks["surrogate gradient"] = (abs(x.grad[1].item() - 1) < 1e-6
                                    and 0 < x.grad[0].item() < 0.01 and x.grad[0] == x.grad[2])

    # every surrogate shape: 1 at the threshold, the same on both sides, and smaller the further away;
    # triangle is zero beyond 1 / slope
    x = torch.arange(-100, 101, dtype=torch.float64) / 100  # x[100] = 0 exactly: the threshold
    for shape in SURROGATES:
        g = surrogate_grad(x, 5.0, shape)
        right = g[100:]
        checks[f"{shape}: largest at the threshold"] = g[100].item() == 1 and int(g.argmax()) == 100
        checks[f"{shape}: symmetric, falling off"] = (torch.equal(g, g.flip(0)) and (g >= 0).all().item()
                                                      and (right[1:] <= right[:-1]).all().item())
        xs = torch.tensor([-1.0, 0.0, 0.5], requires_grad=True)
        spike(xs, 5.0, shape).sum().backward()
        checks[f"{shape}: spike() backward = surrogate_grad()"] = torch.equal(
            xs.grad, surrogate_grad(xs.detach(), 5.0, shape))
    checks["triangle: zero beyond 1 / slope"] = surrogate_grad(torch.tensor([0.25]), 5.0, "triangle").item() == 0
    try:
        LIF(4, 0.9, surrogate="sigmoid")
        checks["unknown surrogate refused"] = False
    except SystemExit:
        checks["unknown surrogate refused"] = True

    # the decay is trained through time
    lif = LIF(4, 0.9)
    v, total = torch.zeros(4), 0
    for _ in range(5):
        s, v = lif.step(torch.full((4,), 0.4), v)
        total = total + s.sum()
    total.backward()
    checks["decay gets a gradient"] = lif.raw_decay.grad.abs().sum().item() > 0
    checks["fixed decay"] = not LIF(4, 0.9, learn_decay=False).raw_decay.requires_grad

    # run() (hand-written backward pass) gives what step() in a loop gives, gradients included;
    # also on the GPU when there is one (float32 there, so gradients to float32 rounding)
    devices = [("cpu", torch.float64)] + ([("cuda", torch.float32)] if torch.cuda.is_available() else [])
    for device, dtype in devices:
        torch.manual_seed(0)
        cases = [("leaky", Leaky(16, 0.7), None)]
        for shape in SURROGATES:
            cases += [(f"LIF {shape}", LIF(16, 0.8, slope=5.0, surrogate=shape), None),
                      (f"recurrent LIF {shape}", LIF(16, 0.8, slope=5.0, surrogate=shape),
                       torch.nn.Linear(16, 16, bias=False))]
        for name, neuron, feedback in cases:
            neuron = neuron.to(device, dtype)
            currents = torch.randn(3, 40, 16, dtype=dtype).to(device)
            weights = torch.randn(3, 40, 16, dtype=dtype).to(device)
            params = [neuron.raw_decay] + ([feedback.to(device, dtype).weight] if feedback is not None else [])
            results = []
            for how in (neuron.run, neuron.run_steps):
                c = currents.clone().requires_grad_()
                out = how(c, feedback)
                results.append((out.detach(), torch.autograd.grad((out * weights).sum(), [c, *params])))
            (out_run, g_run), (out_steps, g_steps) = results
            tol = 1e-8 if dtype == torch.float64 else 1e-5
            checks[f"{name} on {device}: run() = step() loop"] = (
                torch.equal(out_run, out_steps)
                and all(torch.allclose(a, b, rtol=tol, atol=tol) for a, b in zip(g_run, g_steps)))

    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
