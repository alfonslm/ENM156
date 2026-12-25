"""
Downloads the demo's default checkpoints when the image is built, and checks
each against its SHA-256 in default-models.sha256.

  python demos/web/fetch_defaults.py <release URL> <folder>

Each file goes to <name>.part first and gets its own name only once its
SHA-256 matches, so a cut-off or wrong download is never used. A mismatch or a
failed download stops the build. With no checkpoint listed nothing happens.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

LIST = Path(__file__).resolve().parent / "default-models.sha256"


def listed(text: str) -> list[tuple[str, str]]:
    """(sha256, name) for each line "<sha256>  <name>", as sha256sum writes it; # starts a comment."""
    pairs = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        digest, _, name = line.partition(" ")
        name = name.strip().lstrip("*")
        if len(digest) != 64 or not name or "/" in name or name.startswith("."):
            raise SystemExit(f"{LIST.name}: {line!r} isn't '<sha256>  <file name>'")
        pairs.append((digest.lower(), name))
    return pairs


def fetch(url: str, digest: str, path: Path) -> None:
    part = path.with_name(path.name + ".part")
    sha = hashlib.sha256()
    try:
        with urllib.request.urlopen(url) as response, open(part, "wb") as out:
            while chunk := response.read(1 << 20):
                sha.update(chunk)
                out.write(chunk)
    except OSError as e:
        part.unlink(missing_ok=True)
        raise SystemExit(f"downloading {url} failed: {e}")
    if sha.hexdigest() != digest:
        part.unlink()
        raise SystemExit(f"{url} has SHA-256 {sha.hexdigest()}, but {LIST.name} says {digest}")
    part.rename(path)
    print(f"{path.name}: SHA-256 matches")


def main(release: str, folder: str, text: str | None = None) -> None:
    pairs = listed(LIST.read_text() if text is None else text)
    if not pairs:
        print(f"{LIST.name} lists no checkpoint, so the image has no defaults")
    Path(folder).mkdir(parents=True, exist_ok=True)
    for digest, name in pairs:
        fetch(f"{release.rstrip('/')}/{name}", digest, Path(folder) / name)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
