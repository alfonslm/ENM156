"""
Checks a PR for what it needs before it can be merged, and fails if something is
missing. A PR has to:
- close an issue, if it's into the default branch: `Closes #N` in its description, or
  an issue linked under Development
- close only open issues, none labeled wontfix, duplicate or invalid, and none with open
  sub-issues it doesn't close too
- close only issues that have a type and pass the issue check
- have the title `type(scope): summary (#N)`, with a type from CONTRIBUTING.md and #N
  an issue it closes
- have the required sections of the PR template in its description, none too short
- not wait for a PR or issue that isn't finished: the PR whose branch it's into, one
  listed under Depends on, or one that blocks an issue it closes

A blocked PR gets a comment that lists what blocks it and how to fix each. The
comment is kept up to date and deleted once nothing blocks the PR. Only open PRs that
are ready for review are checked: a draft loses the comment, and a closed or merged PR
is left alone.

.github/workflows/check-prs.yml runs this when a PR changes. To run it yourself you need
the GitHub CLI (gh), logged in. Without --dry-run, the comments are changed as you, but not
the PRs' checks: those only change when the workflow runs.

  .venv/bin/python .github/scripts/check_prs.py 88 94              check these PRs
  .venv/bin/python .github/scripts/check_prs.py --all --dry-run    every open PR, change nothing
"""
import argparse
import json
import re
import sys
from dataclasses import dataclass

from descriptions import (HEADING, HTML_COMMENT, PR_MIN_LENGTH, PR_TEMPLATE_PATH, TEMPLATE_PATH,
                          Field, Template, Templates, find_problems, load_pr_template,
                          load_templates, normalize, update_fence)
from github_api import REPO, fetch_all, gh, sync_comment

TYPES = ("feat", "fix", "refactor", "test", "docs", "chore", "perf", "ci")  # as in CONTRIBUTING.md
# The scope may be left out here, so a title without one gets its own message. [0-9], not \d:
# \d also matches other digits, like ５, which GitHub doesn't take as a number.
TITLE = re.compile(r"(?P<type>\w+)(?:\((?P<scope>[^()]*[^\s()][^()]*)\))?: "
                   r"(?P<summary>.*\S.*) \(#(?P<issue>[0-9]+)\)")
DEPENDS_ON = "Depends on"  # the PR template's section for what has to be finished first
# A line that lists dependencies: "Depends on #93", "- [ ] Depends on #93", "**Depends on:**
# #93" or a heading
DEPENDS_LINE = re.compile(rf" {{0,3}}(?:(?:[-*+]|[0-9]{{1,9}}[.)]) +(?:\[[ xX]\] +)?)?"
                          rf"(?:#{{1,6}} +)?(?:\*\*|__)?{DEPENDS_ON}\b.*", re.IGNORECASE)
THEMATIC_BREAK = re.compile(r" {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*")  # ---, *** or ___
CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)")  # `code`, ``code``: as many ` each side
# GitHub's closing keywords, right before a reference, like "Closes #5"
CLOSES = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?):?\s*$", re.IGNORECASE)
WONT_DO = ("wontfix", "duplicate", "invalid")  # labels of an issue that won't be worked on
MARKER = "<!-- check_prs.py -->"  # starts this script's comments, so it can find them again
# The states (see state_of) of a PR or issue that won't be finished, and how to say so
UNFINISHED = {"unmerged": "was closed without being merged",
              "not_planned": "was closed as not planned",
              "duplicate": "was closed as a duplicate",
              "missing": "isn't an issue or PR in this repository"}

QUERY = """
query($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      number
      title
      body
      state
      isDraft
      comments { totalCount }
      baseRefName
      baseRef {  # the newest PR from the branch this PR is into, open, merged or closed
        associatedPullRequests(last: 1) { nodes { number } }  # oldest first: orderBy is ignored
      }
      baseRepository { nameWithOwner url defaultBranchRef { name } }
      closingIssuesReferences(first: 50) {
        nodes {
          number state issueType { name } body labels(first: 20) { nodes { name } }
          blockedBy(first: 50) { nodes { number repository { nameWithOwner } } }
          subIssues(first: 50) { nodes { number state labels(first: 20) { nodes { name } } } }
        }
      }
    }
  }
}
"""


@dataclass(frozen=True, slots=True)
class Blocker:
    problem: str  # what's wrong, as a short phrase for the log
    fix: str  # how to fix it


@dataclass(frozen=True, slots=True)
class Dependency:
    why: str  # why the PR waits for it, like "listed under Depends on"
    unlink: str  # how to stop waiting for it, like "take it out of Depends on"


def review(pr: dict, templates: Templates, pr_template: tuple[Field, ...],
           states: dict[int, str]) -> list[Blocker]:
    """What keeps a PR, as fetch_pr returns it, from being merged. states are those of the
    repository's issues and PRs, as fetch_states returns them."""
    blockers = []
    issues = pr["closingIssuesReferences"]["nodes"]
    into_default = pr["baseRefName"] == pr["baseRepository"]["defaultBranchRef"]["name"]
    if into_default and not issues:
        blockers.append(Blocker(
            "closes no issue",
            "Add `Closes #N` to the description, where #N is the issue this PR resolves. "
            "If there's no issue for it yet, create one."))
    linked = {issue["number"] for issue in issues}
    url = pr["baseRepository"]["url"]
    for issue in issues:
        blocker = closing_blocker(issue, linked) or issue_blocker(issue, templates, url)
        if blocker:
            blockers.append(blocker)
    # Closes #N doesn't link a PR into another branch, so its title may name any issue
    closes = [issue["number"] for issue in issues] if into_default else []
    blockers += title_blockers(pr["title"], closes, pr["number"])
    blocker = description_blocker(pr["body"], pr_template, url)
    if blocker:
        blockers.append(blocker)
    for number, dependency in waits_for(pr, into_default).items():
        blocker = dependency_blocker(number, dependency, states.get(number, "missing"))
        if blocker:
            blockers.append(blocker)
    return blockers


def closing_blocker(issue: dict, linked: set[int]) -> Blocker | None:
    """Why the PR can't close this issue, if it can't: the issue is closed already, is
    labeled as one that won't be worked on, or has open sub-issues the PR doesn't close too.
    linked are all the issues the PR closes."""
    number = issue["number"]
    if issue["state"] == "CLOSED":
        return Blocker(f"closes #{number}, which is already closed",
                       f"Reopen #{number} if it isn't done. {link_instead(number)}")
    label = wont_do_label(issue)
    if label:
        return Blocker(f"closes #{number}, which is labeled {label}",
                       f"Remove the {label} label from #{number} if it should be done after "
                       f"all. {link_instead(number)}")
    left = [f"#{sub['number']}" for sub in issue["subIssues"]["nodes"]
            if sub["state"] == "OPEN" and not wont_do_label(sub) and sub["number"] not in linked]
    if left:
        return Blocker(f"closes #{number}, which still has open sub-issues: {', '.join(left)}",
                       f"Close the sub-issues that are done, and add `Closes #N` to the "
                       f"description for each one this PR resolves too. {link_instead(number)}")
    return None


def link_instead(number: int) -> str:
    """How to make the PR close another issue than #number."""
    return (f"If this PR resolves another issue, link that one instead: change `Closes #{number}` "
            f"in the description, or #{number} under Development in the sidebar.")


def either(names: list[str]) -> str:
    """The names as a choice, like "Bug, Feature or Task"."""
    return " or ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else "".join(names)


def wont_do_label(issue: dict) -> str | None:
    """The label that says the issue won't be worked on, if it has one."""
    names = (label["name"] for label in issue["labels"]["nodes"])
    return next((name for name in names if name in WONT_DO), None)


def issue_blocker(issue: dict, templates: Templates, url: str) -> Blocker | None:
    """What's wrong with an issue the PR closes, if anything. Like the issue check, this
    doesn't check an issue whose type has no form. url is the repository's, for links to
    the forms."""
    number = issue["number"]
    issue_type = (issue["issueType"] or {}).get("name")
    if not issue_type:
        forms = sorted(templates.values(), key=lambda form: form.issue_type)
        kinds = either([f"[{form.issue_type}]({form_url(url, form)})" for form in forms])
        return Blocker(f"closes #{number}, which has no type",
                       f"In the sidebar of #{number}, set Type to the one whose form its "
                       f"description follows: {kinds}.")
    template = templates.get(normalize(issue_type))
    problems = find_problems(template.fields, issue["body"]) if template else []
    if not problems:
        return None
    return Blocker(f"closes #{number}, which fails the issue check: {summarize(problems)}",
                   f"Add what's missing to the description of #{number}, under the headings "
                   f"of the [{template.name} form]({form_url(url, template)}).")


def form_url(url: str, template: Template) -> str:
    """Where the issue form's file is in the repository at url."""
    return f"{url}/blob/HEAD/{TEMPLATE_PATH}/{template.file}"


def title_blockers(title: str, closes: list[int], own: int) -> list[Blocker]:
    """What's wrong with the title of PR #own. Its #N has to be one of closes, unless that's
    empty, and can't be own."""
    match = TITLE.fullmatch(title)
    if not match:
        return [Blocker("title isn't `type(scope): summary (#N)`",
                        f"Change the title to `type(scope): summary (#N)`, like "
                        f"`feat(train): add optional gradient clipping (#16)`. The type is one of: "
                        f"{', '.join(TYPES)}. The scope is the part of the project it changes, "
                        f"and #N is the issue it closes.")]
    blockers = []
    kind, number = match["type"], int(match["issue"])
    if not match["scope"]:
        blockers.append(Blocker("title has no scope",
                                f"Add the part of the project this PR changes after the type, "
                                f"like `{kind}(scope): {match['summary']} (#{number})`."))
    if kind not in TYPES:
        blockers.append(Blocker(f"title's type `{kind}` isn't one CONTRIBUTING lists",
                                f"Change `{kind}` to one of: {', '.join(TYPES)}."))
    instead = either([f"(#{issue})" for issue in closes])
    if number == own:
        blockers.append(Blocker(f"title ends with this PR's own number, #{number}",
                                f"End the title with {instead} instead." if closes else
                                "End the title with the number of the issue this PR closes "
                                "instead."))
    elif closes and number not in closes:
        blockers.append(Blocker(f"title ends with #{number}, which the PR doesn't close",
                                f"End the title with {instead} instead, or add "
                                f"`Closes #{number}` to the description."))
    return blockers


def description_blocker(body: str, pr_template: tuple[Field, ...], url: str) -> Blocker | None:
    """What's missing from the PR's description, if anything. url is the repository's, for
    a link to the PR template."""
    problems = find_problems(pr_template, body)
    if not problems:
        return None
    # ?plain=1 shows the hints, which are HTML comments
    link = f"{url}/blob/HEAD/{PR_TEMPLATE_PATH}?plain=1"
    return Blocker(f"description doesn't follow the PR template: {summarize(problems)}",
                   f"Each of these sections needs a heading with its name, like "
                   f"`### {problems[0][0]}`, and at least {PR_MIN_LENGTH} characters under it. "
                   f"The hints in the [PR template]({link}) say what goes in each.")


def waits_for(pr: dict, into_default: bool) -> dict[int, Dependency]:
    """The PRs and issues that have to be finished before this PR is merged: the PR whose
    branch it's into, the ones listed under Depends on, and the ones that block an issue it
    closes. The PR itself and the issues it closes are left out."""
    dependencies: dict[int, Dependency] = {}  # the first reason found for each number
    if not into_default and pr["baseRef"]:  # a PR from main isn't one to wait for
        for base in pr["baseRef"]["associatedPullRequests"]["nodes"]:
            dependencies.setdefault(base["number"], Dependency(
                "its branch is this PR's base", "change this PR's base branch"))
    # Into the default branch, `Closes #5` links issue #5, which is left out below, and a PR
    # after a keyword is still one to wait for: keywords only close issues. Into another
    # branch it links nothing yet, so #5 is an issue this PR closes later, not a dependency.
    repo = pr["baseRepository"]["nameWithOwner"]
    listed = listed_dependencies(pr["body"], repo, after_keywords=into_default)
    for number in listed:
        if number != pr["number"]:
            dependencies.setdefault(number, Dependency(
                "listed under Depends on", "take it out of Depends on"))
    issues = pr["closingIssuesReferences"]["nodes"]
    for issue in issues:
        blocked = issue["number"]
        # Like under Depends on, only this repository's issues count: states has no others
        for blocking in issue["blockedBy"]["nodes"]:
            if blocking["repository"]["nameWithOwner"] != repo:
                continue
            dependencies.setdefault(blocking["number"], Dependency(
                f"it blocks #{blocked}, which this PR closes",
                f"remove it from Blocked by, under Relationships in the sidebar of #{blocked}"))
    for issue in issues:
        dependencies.pop(issue["number"], None)
    return dependencies


def listed_dependencies(body: str, repo: str, after_keywords: bool) -> list[int]:
    """The issues and PRs a description lists as ones to wait for, in order: those under its
    Depends on heading, up to the next heading at its level or above or a --- line, and
    those on any line that
    starts with "Depends on". Code blocks and HTML comments don't count. after_keywords:
    whether one right after a closing keyword like `Closes` counts."""
    numbers: dict[int, None] = {}  # a dict keeps the order and drops repeats
    level = 0  # of the Depends on heading whose section this line is in, or 0
    fence = ""
    for line in HTML_COMMENT.sub("", body).splitlines():
        in_code = bool(fence)
        fence = update_fence(fence, line)
        if in_code or fence:
            continue
        listed = DEPENDS_LINE.fullmatch(line)
        if THEMATIC_BREAK.fullmatch(line):
            level = 0
        elif HEADING.fullmatch(line):
            depth = len(line.lstrip(" ")) - len(line.lstrip(" ").lstrip("#"))
            if listed:
                level = depth  # its own heading starts the section
            elif depth <= level:  # a deeper heading, like #### under ###, doesn't end it
                level = 0
        if level or listed:
            numbers |= dict.fromkeys(references(line, repo, after_keywords))
    return list(numbers)


def references(text: str, repo: str, after_keywords: bool = True) -> list[int]:
    """The issues and PRs of repo ("owner/name") that the text refers to the ways GitHub
    links them: #N, GH-N, owner/name#N, or a link to the issue or PR. One in a code span
    doesn't count, and one right after a closing keyword like `Closes` only if
    after_keywords."""
    own = re.escape(repo)
    reference = re.compile(
        rf"(?:https?://)?(?:www\.)?github\.com/{own}/(?:issues|pull)/([0-9]+)(?!\d)\S*"
        rf"|(?:https?://|www\.)\S+"  # any other link: a #N in it is an anchor, not a reference
        rf"|(?<![^\W_]|&)#([0-9]+)(?![^\W_])"  # _ may be around it, for italics
        rf"|(?<![^\W_])(?-i:GH)-([0-9]+)(?![^\W_])|{own}#([0-9]+)(?![^\W_])", re.IGNORECASE)
    text = CODE_SPAN.sub("", text)
    return [int(next(group for group in match.groups() if group))
            for match in reference.finditer(text) if any(match.groups())
            and (after_keywords or not CLOSES.search(text, 0, match.start()))]


def dependency_blocker(number: int, dependency: Dependency, state: str) -> Blocker | None:
    """What's wrong with waiting for #number, given its state, if anything."""
    if state == "done":
        return None
    if state == "open":
        return Blocker(f"waits for #{number}, which is still open ({dependency.why})",
                       f"Convert this PR to a draft until #{number} is finished, or if this PR "
                       f"doesn't need it, {dependency.unlink}.")
    fix = (f"Check the number, or {dependency.unlink}." if state == "missing" else
           f"Once this PR works without #{number}, {dependency.unlink}.")
    return Blocker(f"waits for #{number}, which {UNFINISHED[state]} ({dependency.why})", fix)


def summarize(problems: list[tuple[str, str]]) -> str:
    """Sections and what's wrong with them, like "Steps (missing), Done when (empty)"."""
    return ", ".join(f"{label} ({why})" for label, why in problems)


def comment_text(blockers: list[Blocker]) -> str:
    """The comment for a PR that something blocks: each blocker, with how to fix it."""
    items = "\n".join(f"- **{blocker.problem[0].upper()}{blocker.problem[1:]}.** {blocker.fix}"
                      for blocker in blockers)
    return (f"{MARKER}\n"
            f"This PR isn't ready to be merged:\n\n"
            f"{items}\n\n"
            f"The check updates this comment each time it runs, and deletes it once nothing "
            f"blocks the PR. It runs by itself when the PR's title, description, base branch or "
            f"commits change. After any other fix, like editing an issue the PR closes, linking "
            f"one under Development or merging a PR it waits for, re-run it from the Checks tab. "
            f"If you can't, turn the PR into a draft and back.")


def fetch_pr(number: int) -> dict:
    """The PR, with the fields QUERY asks for. A number that isn't a PR stops the run."""
    # gh fills in {owner} and {repo}: the repository of the current folder, or of GH_REPO
    output = gh("api", "graphql", "-f", f"query={QUERY}", "-F", "owner={owner}",
                "-F", "repo={repo}", "-F", f"number={number}")
    return json.loads(output)["data"]["repository"]["pullRequest"]


def state_of(item: dict) -> str:
    """An issue's or PR's state, as GitHub's REST API lists it: open, done or one of
    UNFINISHED. An issue closed without a reason is done, like one closed as completed."""
    if item["state"] == "open":
        return "open"
    if "pull_request" in item:
        return "done" if item["pull_request"]["merged_at"] else "unmerged"
    return item["state_reason"] if item["state_reason"] in UNFINISHED else "done"


def fetch_states() -> dict[int, str]:
    """The state_of each issue and PR in the repository, by number."""
    items = fetch_all(f"{REPO}/issues?state=all&per_page=100")
    return {item["number"]: state_of(item) for item in items}


def fetch_open_prs() -> list[int]:
    """The numbers of the open PRs."""
    output = gh("api", "--paginate", f"{REPO}/pulls?state=open&per_page=100", "--jq", ".[].number")
    return sorted(int(number) for number in output.split())


def check_pr(pr: dict, templates: Templates, pr_template: tuple[Field, ...],
             states: dict[int, str], dry_run: bool) -> bool:
    """Bring the PR's comment in line with what blocks it, and print a line about it.
    Returns whether anything blocks it."""
    if pr["state"] != "OPEN":
        print(f"#{pr['number']} skipped: {pr['state'].lower()}")
        return False
    blockers = [] if pr["isDraft"] else review(pr, templates, pr_template, states)
    wanted = comment_text(blockers) if blockers else None
    action = sync_comment(pr["number"], pr["comments"]["totalCount"], MARKER, wanted, dry_run)
    why = "skipped: draft" if pr["isDraft"] else "; ".join(b.problem for b in blockers) or "ok"
    print(f"#{pr['number']} {why}" + (f" -> {action}" if action else ""))
    return bool(blockers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fails if a PR isn't ready to be merged, and "
                                                 "keeps a comment on it saying why.")
    parser.add_argument("numbers", nargs="*", type=int, help="the PRs to check")
    parser.add_argument("--all", action="store_true", help="check every open PR")
    parser.add_argument("--dry-run", action="store_true", help="only print what would change")
    args = parser.parse_args()
    if bool(args.numbers) == args.all:
        parser.error("give either PR numbers or --all")

    templates, pr_template = load_templates(), load_pr_template()
    states = fetch_states()
    numbers = fetch_open_prs() if args.all else args.numbers
    blocked = sum(check_pr(fetch_pr(number), templates, pr_template, states, args.dry_run)
                  for number in numbers)
    print(f"\n{blocked} of {len(numbers)} PRs are blocked."
          + (" Dry run, nothing changed." if args.dry_run else ""))
    sys.exit(1 if blocked else 0)


if __name__ == "__main__":
    main()
