"""
Checks demos/web/fetch_defaults.py with file:// URLs instead of a release:
  - a checkpoint whose SHA-256 matches gets its name
  - a wrong SHA-256 or a missing file stops with a message and leaves no file
  - no checkpoint listed does nothing; a line that isn't a hash and a name is refused
  - the repository's list reads as two checkpoints, each with a SHA-256

  .venv/bin/python tests/test_demo_defaults.py
"""
import hashlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demos" / "web"))
import fetch_defaults  # noqa: E402

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


def stops(*args: object) -> str:
    """The message main() stops with, or "" if it doesn't."""
    try:
        fetch_defaults.main(*args)
    except SystemExit as e:
        return str(e)
    return ""


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        release, out = Path(tmp) / "release", Path(tmp) / "models"
        release.mkdir()
        data = b"weights" * 1000
        (release / "snn.pt").write_bytes(data)
        good = hashlib.sha256(data).hexdigest()
        url = release.as_uri()

        fetch_defaults.main(url, str(out), f"# comment\n{good}  snn.pt\n")
        check((out / "snn.pt").read_bytes() == data and not list(out.glob("*.part")),
              "a checkpoint whose SHA-256 matches gets its name")
        (out / "snn.pt").unlink()

        message = stops(url, str(out), f"{'0' * 64}  snn.pt\n")
        check("SHA-256" in message and not list(out.iterdir()), f"a wrong SHA-256 stops and leaves no file: {message}")

        message = stops(url, str(out), f"{good}  missing.pt\n")
        check("missing.pt" in message and not list(out.iterdir()), f"a missing file stops and leaves no file: {message}")

        fetch_defaults.main(url, str(out), "# only a comment\n")
        check(not list(out.iterdir()), "with no checkpoint listed nothing is downloaded")

        listed = fetch_defaults.listed(fetch_defaults.LIST.read_text())
        check(len(listed) == 2 and all(len(digest) == 64 and int(digest, 16) >= 0 for digest, _ in listed),
              f"the repository's list has the two defaults, each with a SHA-256: {[name for _, name in listed]}")

        for line in ["snn.pt", f"{good[:10]}  snn.pt", f"{good}  ../snn.pt"]:
            check("isn't" in stops(url, str(out), line + "\n"), f"the line {line[:30]!r} is refused")

    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
