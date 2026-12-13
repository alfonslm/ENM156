"""
Checks that an issue's description has the sections its issue type needs. The
issue forms in .github/ISSUE_TEMPLATE/ define them: each form sets a type (Bug,
Feature or Task), and each required field in it is a section that issues of that
type must have, at least min_length characters long. How the forms are read and the
sections found is in descriptions.py.

An open issue that misses a section gets the "bad description" label and a comment
listing what's wrong, which is kept up to date as the issue is edited. Both go away
once it's fixed. Issues with no type, or a type without a form, are not checked, and
lose the label and comment if they have them.

.github/workflows/check-issues.yml runs this when an issue changes. To run it yourself
you need the GitHub CLI (gh), logged in. Without --dry-run, changes are made as you.

  .venv/bin/python .github/scripts/check_issues.py 63 64           check these issues
  .venv/bin/python .github/scripts/check_issues.py --all --dry-run  every open issue, change nothing
"""
import argparse
import functools
import json
import re
import subprocess
import sys
from urllib.parse import quote

from descriptions import (TEMPLATE_PATH, Template, Templates, find_problems, load_templates,
                          normalize)
from github_api import REPO, fetch_all, gh, sync_comment

LABEL = "bad description"
LABEL_COLOR = "ff0000"
LABEL_DESCRIPTION = ("The description lacks sections its issue type needs. "
                     "Goes away by itself once fixed.")
MARKER = "<!-- check_issues.py -->"  # starts this script's comments, so it can find them again


def review(issue: dict, templates: Templates) -> tuple[str | None, str]:
    """The comment an issue from GitHub's API should have, or None if it needs neither
    a comment nor the label, and a line for the log."""
    issue_type = (issue.get("type") or {}).get("name")
    template = templates.get(normalize(issue_type)) if issue_type else None
    if template is None:
        return None, f"({issue_type or 'no type'}) not checked"
    problems = find_problems(template.fields, issue.get("body") or "")
    if not problems:
        return None, f"({issue_type}) ok"
    repo_url = issue["html_url"].rsplit("/issues/", 1)[0]
    details = "; ".join(f"{label}: {why}" for label, why in problems)
    return comment_text(template, problems, repo_url), f"({issue_type}) {details}"


def comment_text(template: Template, problems: list[tuple[str, str]], repo_url: str) -> str:
    link = f"{repo_url}/blob/HEAD/{TEMPLATE_PATH}/{template.file}"
    items = "\n".join(f"- **{label}**: {why}" for label, why in problems)
    return (f"{MARKER}\n"
            f"Some sections from the [{template.name} template]({link}) are missing or too "
            f"short:\n\n"
            f"{items}\n\n"
            f"Each section needs a heading with its name, like `### {problems[0][0]}`, and text "
            f"under it. This comment and the `{LABEL}` label go away by themselves once that's "
            f"fixed.")


def fetch_issue(number: int) -> dict | None:
    """The issue, or None if it was deleted (HTTP 410). An issue can be deleted between
    the event that starts the workflow and this run, which isn't an error. Any other
    error, like 404 for a wrong number or repository, still stops the run."""
    result = subprocess.run(["gh", "api", f"{REPO}/issues/{number}"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
    if result.returncode == 0:
        return json.loads(result.stdout)
    # gh prints "gh: <message> (HTTP 410)", or "gh: HTTP 410" if the response has no message
    if re.search(r"\bHTTP 410\b", result.stderr):
        print(f"#{number} skipped: deleted")
        return None
    print(result.stderr, end="", file=sys.stderr)
    raise subprocess.CalledProcessError(result.returncode, result.args)


def fetch_open_issues() -> list[dict]:
    """Every open issue. The API lists pull requests as issues too, so they're left out."""
    issues = fetch_all(f"{REPO}/issues?state=open&per_page=100")
    return [issue for issue in issues if "pull_request" not in issue]


@functools.cache  # runs once, however many issues get the label
def create_label_if_missing() -> None:
    names = gh("api", "--paginate", f"{REPO}/labels", "--jq", ".[].name").splitlines()
    if LABEL not in names:
        # --force: no error if another run created the label in the meantime
        gh("label", "create", LABEL, "--color", LABEL_COLOR, "--description", LABEL_DESCRIPTION,
           "--force")


def sync_label(issue: dict, wanted: bool, dry_run: bool) -> str | None:
    """Add or remove the label if needed, and say which."""
    if wanted == any(label["name"] == LABEL for label in issue["labels"]):
        return None
    labels = f"{REPO}/issues/{issue['number']}/labels"
    if not dry_run:
        if wanted:
            create_label_if_missing()
            gh("api", labels, "-f", f"labels[]={LABEL}")
        else:
            gh("api", "--method", "DELETE", f"{labels}/{quote(LABEL)}")
    return "add label" if wanted else "remove label"


def check_issue(issue: dict, templates: Templates, dry_run: bool) -> bool:
    """Bring an issue's label and comment in line with its description, and print a line
    about it. Returns whether anything changed, or would have in a dry run."""
    if "pull_request" in issue or issue["state"] != "open":
        print(f"#{issue['number']} skipped: not an open issue")
        return False
    comment, why = review(issue, templates)
    actions = [action for action in (
        sync_label(issue, comment is not None, dry_run),
        sync_comment(issue["number"], issue["comments"], MARKER, comment, dry_run)) if action]
    print(f"#{issue['number']} {why}" + (f" -> {', '.join(actions)}" if actions else ""))
    return bool(actions)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f'Adds or removes the "{LABEL}" label and a comment saying what\'s wrong.')
    parser.add_argument("numbers", nargs="*", type=int, help="the issues to check")
    parser.add_argument("--all", action="store_true", help="check every open issue")
    parser.add_argument("--dry-run", action="store_true", help="only print what would change")
    args = parser.parse_args()
    if bool(args.numbers) == args.all:
        parser.error("give either issue numbers or --all")

    templates = load_templates()
    if args.all:
        issues = fetch_open_issues()
    else:
        issues = [issue for number in args.numbers if (issue := fetch_issue(number)) is not None]
    changed = sum(check_issue(issue, templates, args.dry_run) for issue in issues)
    if args.dry_run:
        print(f"\nDry run, nothing changed. Would change {changed} of {len(issues)} issues.")
    else:
        print(f"\nChanged {changed} of {len(issues)} issues.")


if __name__ == "__main__":
    main()
