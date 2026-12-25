"""
What check_issues.py and check_prs.py both need from GitHub: running the GitHub CLI
(gh), reading a list from the REST API, and keeping the script's comment on an issue or
PR up to date. Each script starts its comments with its own marker, an HTML comment that
GitHub doesn't show, so it can find them again. To GitHub's REST API a PR is an issue, so
the same calls work for both.
"""
import json
import subprocess

REPO = "repos/{owner}/{repo}"  # gh fills in the repository of the current folder, or of GH_REPO


def gh(*args: str) -> str:
    """Run the GitHub CLI and return what it prints. Its errors go straight to the terminal."""
    result = subprocess.run(["gh", *args], check=True, stdout=subprocess.PIPE, encoding="utf-8")
    return result.stdout


def fetch_all(path: str) -> list[dict]:
    """Every item the REST API lists at `path`, from all its pages."""
    output = gh("api", "--paginate", path, "--jq", ".[]")  # one item per line
    # Split at \n only: gh doesn't escape U+0085 in a text, and str.splitlines() splits there too
    return [json.loads(line) for line in output.split("\n") if line]


def find_comment(number: int, count: int, marker: str) -> dict | None:
    """The comment on issue or PR `number` that starts with `marker`, if there is one.
    `count` is how many comments it has: if it has none, GitHub isn't asked."""
    if count == 0:
        return None
    comments = fetch_all(f"{REPO}/issues/{number}/comments")
    return next((comment for comment in comments if comment["body"].startswith(marker)), None)


def sync_comment(number: int, count: int, marker: str, wanted: str | None,
                 dry_run: bool) -> str | None:
    """Make the comment that starts with `marker` on issue or PR `number` say `wanted`: post
    it, update it, or delete it if `wanted` is None. `count` is as for find_comment.
    Returns what was done, like "post comment", or None if nothing had to change. With
    `dry_run`, nothing is changed, but what would be done is still returned. `wanted` has
    to start with `marker`, or the comment isn't found the next time."""
    existing = find_comment(number, count, marker)
    if existing is None:
        if wanted is None:
            return None
        call = ["api", f"{REPO}/issues/{number}/comments", "-f", f"body={wanted}"]
        action = "post comment"
    elif wanted is None:
        call = ["api", "--method", "DELETE", f"{REPO}/issues/comments/{existing['id']}"]
        action = "delete comment"
    elif existing["body"].replace("\r\n", "\n") != wanted:
        call = ["api", "--method", "PATCH", f"{REPO}/issues/comments/{existing['id']}",
                "-f", f"body={wanted}"]
        action = "update comment"
    else:
        return None
    if not dry_run:
        gh(*call)
    return action
