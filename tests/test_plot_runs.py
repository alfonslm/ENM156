"""
Checks plot_runs.py without matplotlib: only the latest session of a log.txt is
read, and runs with the same folder name are kept apart.

  .venv/bin/python tests/test_plot_runs.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from plot_runs import load_runs, parse_log  # noqa: E402

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        log = tmp / "log.txt"
        log.write_text("===== started at 2026-12-03 10:00 =====\n"
                       "epoch   1  train_loss=0.02778  val_loss=0.02946  lr=1.0e-03\n"
                       "epoch   2  train_loss=0.02123  val_loss=0.02553  lr=7.5e-04\n"
                       "===== continued from model.pt at 2026-12-03 22:50 =====\n"
                       "epoch   1  train_loss=0.01811  val_loss=0.02729  lr=1.0e-05\n")
        check(parse_log(log) == {1: {"train_loss": 0.01811, "val_loss": 0.02729, "lr": 1.0e-05}},
              "only the latest session is read")

        for name, (first, last) in (("experiment_a", (0.9, 0.4)), ("experiment_b", (0.5, 0.2))):
            run = tmp / "runs" / name / "run_01"
            run.mkdir(parents=True)
            (run / "log.txt").write_text("===== started at 2026-12-03 10:00 =====\n"
                                         f"epoch 1 train_loss={first}\n"
                                         "===== continued from model.pt at 2026-12-03 22:00 =====\n"
                                         f"epoch 1 train_loss={last}\n")
        runs = load_runs([tmp / "runs"])
        check(len(runs) == 2 and {epochs[1]["train_loss"] for epochs in runs.values()} == {0.4, 0.2},
              "runs with the same folder name are kept apart")

    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
