"""How well the differences between the ears are kept: what a listener hears a talker's place by."""
import torch


def differences(est, target):
    """Two (..., 2, F, T) spectra of both ears -> per bin: the error of the level
    difference in dB, a number whose angle is the error of the phase difference, and how
    much the bin counts: by the target's size there, so silence doesn't."""
    (el, er), (tl, tr) = est.unbind(-3), target.unbind(-3)
    tiny = 1e-2  # about the size of the microphones' own hiss, so silence has no level difference

    def level(left, right):
        return 20 * (torch.log10(left.abs() + tiny) - torch.log10(right.abs() + tiny))

    wanted = tr * tl.conj()
    turn = er * el.conj() * (wanted / wanted.abs().clamp(min=1e-12)).conj()
    return level(el, er) - level(tl, tr), turn, torch.sqrt(tl.abs() * tr.abs())


def space_errors(est, target):
    """Mean level error (dB) and mean 1 - cos of the phase error, for the loss."""
    level, turn, weight = differences(est, target)
    total = weight.sum().clamp(min=1e-6)
    # over a small constant and not the size itself: the gradient stays finite where the output is silent
    same = turn.real / (turn.abs() + 1e-5)
    return (weight * level.abs()).sum() / total, (weight * (1 - same)).sum() / total
