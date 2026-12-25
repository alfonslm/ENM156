"""
Checks .github/scripts/github_api.py: running gh, reading a list from GitHub, which
comment is a script's own, and the calls that post, update and delete it. gh is replaced
by a mock, or by a Python one-liner, so nothing reaches GitHub.

  .venv/bin/python tests/test_github_api.py
"""
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".github" / "scripts"))
from github_api import fetch_all, find_comment, gh, sync_comment  # noqa: E402

RUN = subprocess.run  # the real one, which main() replaces
# Prints its arguments like gh prints what it fetched, and fails if the first is "fail"
FAKE_GH = "import sys; print(' '.join(sys.argv[1:])); sys.exit(sys.argv[1] == 'fail')"
MARKER = "<!-- a check -->"
OLD = f"{MARKER}\nAn older list."
NEW = f"{MARKER}\nThe new list."

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def test_gh() -> None:
    def run_fake(command: list[str], **options) -> subprocess.CompletedProcess:
        """Runs FAKE_GH instead of gh, with the same arguments and options."""
        return RUN([sys.executable, "-c", FAKE_GH, *command[1:]], **options)

    with mock.patch("subprocess.run", side_effect=run_fake):
        output = gh("api", "user")
        try:
            gh("fail")
            error = None
        except subprocess.CalledProcessError as raised:
            error = raised
    check(output == "api user\n", "gh runs the GitHub CLI and returns what it prints")
    check(error is not None and error.stderr is None,
          "a call that fails raises, and gh's error message isn't captured, so it shows")


def test_fetch_all() -> None:
    listed = [{"number": 1, "body": "pasted\x85text"}, {"number": 2, "body": "more"}]
    # Like gh: one item per line, with U+0085 as it is (ensure_ascii=False)
    output = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in listed)
    with mock.patch("github_api.gh", return_value=output) as gh:
        found = fetch_all("repos/{owner}/{repo}/issues")
    check(found == listed and gh.call_args == mock.call(
              "api", "--paginate", "repos/{owner}/{repo}/issues", "--jq", ".[]"),
          "every item of a list is read whole, also one with U+0085 in a text")
    with mock.patch("github_api.gh", return_value=""):
        check(fetch_all("repos/{owner}/{repo}/issues") == [], "an empty list is read as one")


def test_find_comment() -> None:
    ours = {"id": 2, "body": NEW}
    listed = [{"id": 1, "body": f"Quoting the check: {MARKER}"}, ours, {"id": 3, "body": "Thanks"}]
    with mock.patch("github_api.gh", return_value="\n".join(map(json.dumps, listed))) as gh:
        found = find_comment(7, 3, MARKER)
    check(found == ours and gh.call_args == mock.call(
              "api", "--paginate", "repos/{owner}/{repo}/issues/7/comments", "--jq", ".[]"),
          "the script's comment is the one that starts with its marker, not one quoting it")
    with mock.patch("github_api.gh", side_effect=AssertionError("gh was called")):
        check(find_comment(7, 0, MARKER) is None,
              "an issue or PR without comments isn't asked for them")
    with mock.patch("github_api.gh", return_value=json.dumps(ours)):
        check(find_comment(7, 1, MARKER) == ours, "one with a single comment is")


def test_sync_comment() -> None:
    def run(existing: str | None, wanted: str | None,
            dry_run: bool = False) -> tuple[str | None, list]:
        """What sync_comment says it does on #7, and the gh calls it makes, if the script's
        comment there says `existing`, or there is none if that's None."""
        found = None if existing is None else {"id": 1, "body": existing}
        with (mock.patch("github_api.find_comment", return_value=found),
              mock.patch("github_api.gh") as gh):
            action = sync_comment(7, 1, MARKER, wanted, dry_run)
        return action, gh.call_args_list

    post = mock.call("api", "repos/{owner}/{repo}/issues/7/comments", "-f", f"body={NEW}")
    comment = "repos/{owner}/{repo}/issues/comments/1"
    check(run(None, NEW) == ("post comment", [post]), "the comment is posted if there's none")
    check(run(OLD, NEW) == ("update comment",
                            [mock.call("api", "--method", "PATCH", comment, "-f", f"body={NEW}")]),
          "it's updated if it says something else")
    check(run(NEW, NEW) == (None, []) and run(NEW.replace("\n", "\r\n"), NEW) == (None, []),
          "it isn't updated if it says the same, also not for Windows line breaks")
    check(run(OLD, None) == ("delete comment", [mock.call("api", "--method", "DELETE", comment)]),
          "it's deleted if there should be none")
    check(run(None, None) == (None, []), "nothing happens if there's none and should be none")
    check([run(None, NEW, True), run(OLD, NEW, True), run(OLD, None, True)]
          == [("post comment", []), ("update comment", []), ("delete comment", [])],
          "a dry run says what it would do, without calling gh")

    with (mock.patch("github_api.find_comment", return_value=None) as find,
          mock.patch("github_api.gh")):
        sync_comment(7, 4, MARKER, NEW, dry_run=False)
    check(find.call_args == mock.call(7, 4, MARKER),
          "it looks for the comment by the marker it's given")


def main() -> None:
    # Each test replaces gh where it needs to. Any other command fails, so a test that
    # forgets can't reach GitHub as you.
    with mock.patch("subprocess.run", side_effect=AssertionError("a test ran a command")):
        test_gh()
        test_fetch_all()
        test_find_comment()
        test_sync_comment()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
