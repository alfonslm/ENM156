"""
Checks .github/scripts/check_prs.py: what blocks a PR from being merged, the comment
that says so, which PRs it skips, and that a blocked PR fails the run.

- Each PR into main has to have a linked issue
- Each issue it closes has to be open, not labeled wontfix, duplicate or invalid, and
  without open sub-issues the PR doesn't close too
- Each issue it closes has to have a type and pass the issue check
- Its title has to be `type(scope): summary (#N)`, with a type CONTRIBUTING lists and #N
  an issue it closes
- Its description has to have the required sections of the PR template, none too short
- It can't be ready for review while it waits for a PR or issue that isn't finished: the PR
  whose branch it's into, one listed under Depends on, or one that blocks an issue it closes

  .venv/bin/python tests/test_check_prs.py
"""
import contextlib
import io
import json
import re
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".github" / "scripts"))
from check_prs import (DEPENDS_ON, MARKER, QUERY, TYPES, Blocker, check_pr,  # noqa: E402
                       comment_text, fetch_open_prs, fetch_pr, fetch_states, review, state_of)
from check_prs import main as check_prs_main  # noqa: E402
from descriptions import PR_MIN_LENGTH, ROOT, Field, Template, load_pr_template  # noqa: E402
# tests/ is on the path: this file's folder
from fake_issues import FILLED, TASK, form_body  # noqa: E402

TEMPLATES = {"task": Template("Task", "Task", "task.yml", TASK)}
PR_TEMPLATE = (Field("Changes", True, PR_MIN_LENGTH),
               Field("How it was checked", True, PR_MIN_LENGTH), Field("Depends on", False, 1))
DESCRIPTION = {"Changes": "Checks each PR's description.",
               "How it was checked": "Ran tests/test_check_prs.py."}
REPOSITORY = "supersonic-lumina/ENM156"
URL = f"https://github.com/{REPOSITORY}"
FORMS = f"{URL}/blob/HEAD/.github/ISSUE_TEMPLATE"

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def fake_issue(number: int = 5, issue_type: str | None = "Task",
               body: str = form_body(FILLED), blocked_by: tuple[int, ...] = (),
               state: str = "OPEN", labels: tuple[str, ...] = (),
               sub_issues: tuple[dict, ...] = ()) -> dict:
    """An issue a PR closes, as fetch_pr returns it: an open, filled-in Task unless the
    arguments say otherwise. GitHub gives null for no type."""
    return {"number": number, "state": state, "issueType": issue_type and {"name": issue_type},
            "body": body, "labels": {"nodes": [{"name": name} for name in labels]},
            "blockedBy": {"nodes": [{"number": other, "repository": {"nameWithOwner": REPOSITORY}}
                                    for other in blocked_by]},
            "subIssues": {"nodes": list(sub_issues)}}


def fake_sub_issue(number: int, state: str = "OPEN", labels: tuple[str, ...] = ()) -> dict:
    """A sub-issue of an issue a PR closes, with the fields fetch_pr asks for."""
    return {"number": number, "state": state,
            "labels": {"nodes": [{"name": name} for name in labels]}}


def fake_pr(closes: tuple[dict, ...] | None = None, **fields) -> dict:
    """A PR as fetch_pr returns it: open, ready for review, into main, closing a filled-in
    Task, #5, and with the PR template filled in, unless the arguments say otherwise. Its
    title ends with the first issue it closes."""
    issues = [fake_issue()] if closes is None else list(closes)
    title = f"ci(PRs): check each PR (#{issues[0]['number'] if issues else 5})"
    return {"number": 7, "title": title, "body": form_body(DESCRIPTION), "state": "OPEN",
            "isDraft": False, "comments": {"totalCount": 0}, "baseRefName": "main",
            "baseRef": {"associatedPullRequests": {"nodes": []}},
            "baseRepository": {"nameWithOwner": REPOSITORY, "url": URL,
                               "defaultBranchRef": {"name": "main"}},
            "closingIssuesReferences": {"nodes": issues}, **fields}


def stacked_on(number: int) -> dict:
    """The fields of a PR into the branch of PR #number."""
    return {"baseRefName": "refactor/90-shared-description-parser",
            "baseRef": {"associatedPullRequests": {"nodes": [{"number": number}]}}}


def requested(query: str) -> dict:
    """The fields a GraphQL query asks for, nested as in the answer, like
    {"number": {}, "baseRef": {"associatedPullRequests": {"nodes": {"number": {}}}}}."""
    text = re.sub(r"\([^)]*\)", "", re.sub(r"#.*", "", query))  # without comments or arguments
    fields: dict = {}
    path, last = [fields], ""
    for token in re.findall(r"[{}]|\w+", text):
        if token == "{":
            path.append(path[-1][last])
        elif token == "}":
            path.pop()
        else:
            path[-1][token] = {}
            last = token
    return fields


def answered(value: object) -> dict:
    """The fields in a fake answer, nested like those of requested: a list as its first item."""
    if isinstance(value, list):
        return answered(value[0]) if value else {}
    return {key: answered(item) for key, item in value.items()} if isinstance(value, dict) else {}


def blockers_for(pr: dict, states: dict[int, str] | None = None) -> list[Blocker]:
    """What blocks the PR, if the issues and PRs have these states (see state_of)."""
    return review(pr, TEMPLATES, PR_TEMPLATE, states or {})


def problems(pr: dict, states: dict[int, str] | None = None) -> list[str]:
    return [blocker.problem for blocker in blockers_for(pr, states)]


def test_issue_links() -> None:
    check(blockers_for(fake_pr()) == [], "a PR into main that closes an issue passes")
    blockers = blockers_for(fake_pr(closes=()))
    check([blocker.problem for blocker in blockers] == ["closes no issue"]
          and blockers[0].fix == "Add `Closes #N` to the description, where #N is the issue this "
                                 "PR resolves. If there's no issue for it yet, create one.",
          "a PR into main that closes no issue is blocked, and told to add `Closes #N`")
    check(problems(fake_pr(closes=(), baseRefName="refactor/90-shared-description-parser")) == [],
          "a PR into another branch isn't asked to close an issue, as `Closes #N` doesn't "
          "link there")
    develop = {"baseRepository": {"nameWithOwner": REPOSITORY, "url": URL,
                                  "defaultBranchRef": {"name": "develop"}}}
    check(len(problems(fake_pr(closes=(), baseRefName="develop", **develop))) == 1
          and problems(fake_pr(closes=(), **develop)) == [],
          "the default branch is the repository's, not always main")


def test_closed_issues() -> None:
    blockers = blockers_for(fake_pr(closes=(fake_issue(62, issue_type=None),)))
    check([blocker.problem for blocker in blockers] == ["closes #62, which has no type"]
          and blockers[0].fix == "In the sidebar of #62, set Type to the one whose form its "
                                 f"description follows: [Task]({FORMS}/task.yml).",
          "an issue without a type blocks the PR, and the fix says where to set one")
    forms = {kind.casefold(): Template(kind, kind, f"{kind.casefold()}.yml", TASK)
             for kind in ("Task", "Bug", "Feature")}
    blockers = review(fake_pr(closes=(fake_issue(62, issue_type=None),)), forms, PR_TEMPLATE, {})
    check(blockers[0].fix.endswith(f": [Bug]({FORMS}/bug.yml), [Feature]({FORMS}/feature.yml) "
                                   f"or [Task]({FORMS}/task.yml)."),
          "the fix lists the types that have a form, with links to the forms")

    short = fake_issue(62, body=form_body(FILLED | {"Context": "Too short"}))
    blockers = blockers_for(fake_pr(closes=(short,)))
    check([blocker.problem for blocker in blockers]
          == ["closes #62, which fails the issue check: Context (9 characters, needs at least 10)"]
          and f"under the headings of the [Task form]({FORMS}/task.yml)." in blockers[0].fix,
          "an issue that fails the issue check blocks the PR, with what's wrong and which form "
          "to follow")
    check(problems(fake_pr(closes=(fake_issue(62, body=""),)))
          == ["closes #62, which fails the issue check: Context (missing), Steps (missing), "
              "Done when (missing)"],
          "an issue without a description misses every section")
    check(problems(fake_pr(closes=(fake_issue(62, issue_type="Epic", body=""),))) == [],
          "an issue whose type has no form passes, as the issue check skips it too")

    two = (fake_issue(5), fake_issue(62, issue_type=None))
    check(problems(fake_pr(closes=two)) == ["closes #62, which has no type"],
          "every issue the PR closes is checked, and only the one with a problem is named")
    stacked = fake_pr(closes=(fake_issue(62, issue_type=None),),
                      baseRefName="refactor/90-shared-description-parser")
    check(problems(stacked) == ["closes #62, which has no type"],
          "an issue linked by hand to a PR into another branch is checked too")


def test_issue_state() -> None:
    found = blockers_for(fake_pr(closes=(fake_issue(62, state="CLOSED", issue_type=None),)))
    link_instead = ("If this PR resolves another issue, link that one instead: change "
                    "`Closes #62` in the description, or #62 under Development in the sidebar.")
    check([blocker.problem for blocker in found] == ["closes #62, which is already closed"]
          and found[0].fix == f"Reopen #62 if it isn't done. {link_instead}",
          "an issue that's already closed blocks the PR, whatever else is wrong with it, and "
          "the fix says to reopen it or change the link, as adding one doesn't remove it")
    found = blockers_for(fake_pr(closes=(fake_issue(62, labels=("wontfix",)),)))
    check(found[0].fix == "Remove the wontfix label from #62 if it should be done after all. "
                          + link_instead,
          "the fix for a wontfix issue says which label to remove")
    found = blockers_for(fake_pr(closes=(fake_issue(62, labels=("duplicate",)),)))
    check(found[0].fix.startswith("Remove the duplicate label from #62 "),
          "and so does the one for a duplicate")
    check(all(problems(fake_pr(closes=(fake_issue(62, labels=("bug", label)),)))
              == [f"closes #62, which is labeled {label}"]
              for label in ("wontfix", "duplicate", "invalid"))
          and problems(fake_pr(closes=(fake_issue(62, labels=("bug", "question")),))) == [],
          "so does one labeled wontfix, duplicate or invalid, but other labels are fine")

    parent = fake_issue(52, sub_issues=(fake_sub_issue(96), fake_sub_issue(97)))
    found = blockers_for(fake_pr(closes=(parent,)))
    check([blocker.problem for blocker in found]
          == ["closes #52, which still has open sub-issues: #96, #97"]
          and found[0].fix == "Close the sub-issues that are done, and add `Closes #N` to the "
                              "description for each one this PR resolves too. "
                              + link_instead.replace("62", "52"),
          "an issue with open sub-issues blocks the PR, and the fix says to close them, close "
          "them in this PR too, or close another issue instead")
    finished = fake_issue(52, sub_issues=(fake_sub_issue(96, state="CLOSED"),
                                          fake_sub_issue(97, labels=("wontfix",)),
                                          fake_sub_issue(98)))
    check(problems(fake_pr(closes=(finished, fake_issue(98)))) == [],
          "sub-issues that are closed, labeled wontfix or closed by the PR too don't count")


def test_title() -> None:
    wrong_format = "title isn't `type(scope): summary (#N)`"
    titles = ("Ci/5 pr template and check", "ci(PRs): (#5)", "ci(PRs): check each PR",
              "ci(PRs): check each PR (#5), WIP", "ci(PRs):check each PR (#5)",
              "ci(PRs): check each PR(#5)")
    check(all(problems(fake_pr(title=title)) == [wrong_format] for title in titles),
          "a title without a type, summary or (#N) at the end, or the spaces between them, is "
          "blocked")
    found = blockers_for(fake_pr(title="feat: live demo (#5)"))
    check([blocker.problem for blocker in found] == ["title has no scope"]
          and "`feat(scope): live demo (#5)`" in found[0].fix,
          "so is one without a scope, and the fix shows the title with one")
    check(problems(fake_pr(title="Feat: live demo (#6)"))
          == ["title has no scope", "title's type `Feat` isn't one CONTRIBUTING lists",
              "title ends with #6, which the PR doesn't close"],
          "a title without a scope is checked for the rest too")
    odd = ("ci( ): check each PR (#5)", "ci(PRs):    (#5)", "ci(PRs): check each PR (#５)")
    check(all(problems(fake_pr(title=title)) == [wrong_format] for title in odd),
          "so is one with a blank scope or summary, or #N in other digits than 0-9")
    fix = blockers_for(fake_pr(title=titles[0]))[0].fix
    check(all(kind in fix for kind in TYPES), "the fix for the format lists the types")

    check(problems(fake_pr(title="style(PRs): check each PR (#5)"))
          == ["title's type `style` isn't one CONTRIBUTING lists"]
          and problems(fake_pr(title="Ci(PRs): check each PR (#5)"))
          == ["title's type `Ci` isn't one CONTRIBUTING lists"],
          "a type CONTRIBUTING doesn't list is blocked, and so is a listed one in capitals")
    check(blockers_for(fake_pr(title="style(PRs): check each PR (#5)"))[0].fix
          == f"Change `style` to one of: {', '.join(TYPES)}.",
          "the fix names the types it may be")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    listed = re.findall(r"^\| \*\*(\w+)\*\* \|", contributing, re.MULTILINE)
    check(set(listed) == set(TYPES),
          f"the types are the ones CONTRIBUTING lists: {', '.join(listed)}")

    blockers = blockers_for(fake_pr(title="ci(PRs): check each PR (#6)"))
    check([blocker.problem for blocker in blockers]
          == ["title ends with #6, which the PR doesn't close"]
          and blockers[0].fix == "End the title with (#5) instead, or add `Closes #6` to the "
                                 "description.",
          "a title that ends with an issue the PR doesn't close is blocked, and the fix names "
          "the one it does, or says to close the one it names")
    check(problems(fake_pr(closes=(fake_issue(5), fake_issue(62)))) == []
          and problems(fake_pr(closes=(fake_issue(5), fake_issue(62)),
                               title="ci(PRs): check each PR (#62)")) == [],
          "a PR that closes several issues may end its title with any of them")
    blockers = blockers_for(fake_pr(closes=(fake_issue(5), fake_issue(62), fake_issue(70)),
                                    title="ci(PRs): check each PR (#6)"))
    check(blockers[0].fix.startswith("End the title with (#5), (#62) or (#70) instead"),
          "and is told which ones")
    check(problems(fake_pr(closes=(), title="ci(PRs): check each PR (#6)")) == ["closes no issue"],
          "a PR that closes no issue isn't told its title names the wrong one too")
    own = "title ends with this PR's own number, #7"
    blockers = blockers_for(fake_pr(title="ci(PRs): check each PR (#7)"))
    check([blocker.problem for blocker in blockers] == [own]
          and blockers[0].fix == "End the title with (#5) instead.",
          "a title that ends with the PR's own number is blocked, and the fix names the issue")

    stacked = {"baseRefName": "refactor/90-shared-description-parser"}
    check(problems(fake_pr(title="ci(PRs): check each PR (#6)", **stacked)) == [],
          "a PR into another branch may end its title with an issue it doesn't link yet")
    check(problems(fake_pr(title=titles[0], **stacked)) == [wrong_format],
          "a PR into another branch needs the format too, as its title reaches main in the end")
    blockers = blockers_for(fake_pr(title="ci(PRs): check each PR (#7)", **stacked))
    check([blocker.problem for blocker in blockers] == [own]
          and "the number of the issue this PR closes" in blockers[0].fix,
          "and can't end with its own number either")


def test_description() -> None:
    check(problems(fake_pr()) == [],
          "a description with the required sections passes, and optional ones can be left out")
    found = blockers_for(fake_pr(body=form_body({"Changes": "Too short"})))
    check([blocker.problem for blocker in found]
          == ["description doesn't follow the PR template: Changes (9 characters, needs at least "
              f"{PR_MIN_LENGTH}), How it was checked (missing)"]
          and found[0].fix == "Each of these sections needs a heading with its name, like "
                              f"`### Changes`, and at least {PR_MIN_LENGTH} characters under it. "
                              f"The hints in the [PR template]({URL}/blob/HEAD/.github/"
                              "pull_request_template.md?plain=1) say what goes in each.",
          "a description with a section missing or too short is blocked, and the fix shows the "
          "heading to use and links the template's source, where the hints show")
    found = blockers_for(fake_pr(body=form_body({"Changes": DESCRIPTION["Changes"]})))
    check([blocker.problem for blocker in found]
          == ["description doesn't follow the PR template: How it was checked (missing)"]
          and "like `### How it was checked`," in found[0].fix,
          "the heading in the fix is that of the first section with a problem")
    check(problems(fake_pr(body="", baseRefName="refactor/90-shared-description-parser"))
          == ["description doesn't follow the PR template: Changes (missing), How it was checked "
              "(missing)"],
          "a PR into another branch needs a description too")


def test_dependencies() -> None:
    listed = fake_pr(body=form_body(DESCRIPTION | {"Depends on": "#93, which moves the parser"}))
    found = blockers_for(listed, {93: "open"})
    check([blocker.problem for blocker in found]
          == ["waits for #93, which is still open (listed under Depends on)"]
          and found[0].fix == "Convert this PR to a draft until #93 is finished, or if this PR "
                              "doesn't need it, take it out of Depends on.",
          "an open PR or issue listed under Depends on blocks the PR, and the fix says to make it "
          "a draft, or to unlist it")
    check(problems(listed, {93: "done"}) == [], "once that one is finished, the PR passes")
    found = blockers_for(listed, {93: "unmerged"})
    check([blocker.problem for blocker in found]
          == ["waits for #93, which was closed without being merged (listed under Depends on)"]
          and found[0].fix == "Once this PR works without #93, take it out of Depends on.",
          "one closed without being merged blocks it too, and the fix says how to stop waiting "
          "for it")
    found = blockers_for(listed)
    check([blocker.problem for blocker in found]
          == ["waits for #93, which isn't an issue or PR in this repository (listed under "
              "Depends on)"]
          and found[0].fix == "Check the number, or take it out of Depends on.",
          "so does a number that isn't an issue or PR in the repository, and the fix says to "
          "check it")
    body = form_body({"Depends on": "#93, not supersonic-lumina/other#94",
                      "Changes": "Like #60, but for PRs.",
                      "How it was checked": DESCRIPTION["How it was checked"]})
    check(problems(fake_pr(body=body), {60: "open", 93: "open", 94: "open"})
          == ["waits for #93, which is still open (listed under Depends on)"],
          "#N in the next section and another repository's owner/repo#N don't count")
    listed_body = form_body(DESCRIPTION | {"Depends on": "#93"})
    check(all(problems(fake_pr(body=listed_body + after), {4: "open", 93: "open"})
              == ["waits for #93, which is still open (listed under Depends on)"]
              for after in ("\n### Related\n\nThe same for issues: #4\n", "\n## Related\n\n#4\n",
                            "\n\n---\nPart of #4.\n", "\n\n***\n#4\n", "\n\n___\n#4\n")),
          "Depends on ends at the next heading at its level or above, or a ---, *** or ___ line, "
          "so text after it doesn't count")
    nested = form_body(DESCRIPTION | {"Depends on": "#### Merge first\n\n- #93"})
    check(problems(fake_pr(body=nested + "\n### Notes\n\nAlso #4\n"), {4: "open", 93: "open"})
          == ["waits for #93, which is still open (listed under Depends on)"],
          "a deeper heading inside Depends on doesn't end it")
    plain = f"Depends on #93.\n#60 is only related.\n\n{form_body(DESCRIPTION)}"
    check(problems(fake_pr(body=plain), {60: "open", 93: "open"})
          == ["waits for #93, which is still open (listed under Depends on)"],
          "a Depends on line that isn't a heading counts only its own line")
    lines = ("Depends on #93;", "**Depends on:** #93", "### Depends On: #93", "- Depends on #93",
             "- [ ] Depends on #93", "1. Depends on #93", "   depends on #93")
    check(all(problems(fake_pr(body=f"{line}\n\n{form_body(DESCRIPTION)}"), {93: "open"})
              == ["waits for #93, which is still open (listed under Depends on)"]
              for line in lines),
          "a line that starts with Depends on counts too, in any case, in bold, as a heading or "
          "as an item of a list or task list")
    links = ("https://github.com/supersonic-lumina/ENM156/pull/93, "
             "https://github.com/supersonic-lumina/ENM156/issues/92, Supersonic-Lumina/ENM156#94, "
             "not https://github.com/other/repo/pull/95 or other/repo#96")
    check(problems(fake_pr(body=form_body(DESCRIPTION | {"Depends on": links})),
                   {92: "open", 93: "open", 94: "open", 95: "open", 96: "open"})
          == ["waits for #93, which is still open (listed under Depends on)",
              "waits for #92, which is still open (listed under Depends on)",
              "waits for #94, which is still open (listed under Depends on)"],
          "a link to an issue or PR of this repository counts, and so does owner/repo#N, but "
          "not another repository's")
    not_listed = ("`#93` in code, https://example.com/docs/#94, #95a and a &#8594; b\n"
                  "<!-- not #96 -->\n```\n#97\n```\n#９８, supersonic-lumina/ENM156#９９ and "
                  "https://github.com/supersonic-lumina/ENM156/pull/１００")
    check(problems(fake_pr(body=form_body(DESCRIPTION | {"Depends on": not_listed})),
                   {93: "open", 94: "open", 95: "open", 96: "open", 97: "open", 98: "open",
                    99: "open", 100: "open", 8594: "open"})
          == [],
          "#N in code, a comment, a link's anchor, an HTML entity, before a letter or in other "
          "digits than 0-9 doesn't count")
    like_github = form_body(DESCRIPTION | {"Depends on": "#88/#89, _#90_, __#91__ and GH-92, "
                                                         "not ``#93`` or www.example.com/#94"})
    check(problems(fake_pr(body=like_github), dict.fromkeys(range(88, 95), "open"))
          == [f"waits for #{n}, which is still open (listed under Depends on)"
              for n in range(88, 93)],
          "#N counts after a slash or in italics, and so does GH-N, but not in double backticks "
          "or a link's anchor, as on GitHub")
    itself = form_body(DESCRIPTION
                       | {"Depends on": "#93 goes in before this PR (#7).\n\nCloses #5"})
    check(problems(fake_pr(closes=(), body=itself, **stacked_on(93)),
                   {5: "open", 7: "open", 93: "done"}) == [],
          "the PR doesn't wait for itself, or for an issue after a closing keyword like Closes")
    fixed_by = form_body(DESCRIPTION | {"Depends on": "Fix #93 has to be merged first. Closes #5"})
    check(problems(fake_pr(body=fixed_by), {5: "open", 93: "open"})
          == ["waits for #93, which is still open (listed under Depends on)"],
          "into main, a PR after a closing keyword is still waited for, as keywords only close "
          "issues, and the issue it links isn't")
    keywords = form_body(DESCRIPTION | {"Depends on": "Fixes #5, resolves #6 and Closes: #8"})
    check(problems(fake_pr(closes=(), body=keywords, **stacked_on(93)),
                   {5: "open", 6: "open", 8: "open", 93: "done"}) == [],
          "into another branch, the issues after Fixes, Resolves or Closes: are ones it closes "
          "later")

    check(problems(fake_pr(**stacked_on(93)), {93: "open"})
          == ["waits for #93, which is still open (its branch is this PR's base)"],
          "a PR into the branch of an open PR waits for it")
    found = blockers_for(fake_pr(**stacked_on(93)), {93: "unmerged"})
    check([blocker.problem for blocker in found]
          == ["waits for #93, which was closed without being merged (its branch is this "
              "PR's base)"]
          and found[0].fix == "Once this PR works without #93, change this PR's base branch.",
          "so does a PR into the branch of a PR closed without merging, until its base changes")
    from_main = {"baseRef": {"associatedPullRequests": {"nodes": [{"number": 93}]}}}
    check(problems(fake_pr(**from_main), {93: "open"}) == [],
          "a PR into main doesn't wait for an open PR from main")
    gone = {"baseRefName": "refactor/90-shared-description-parser", "baseRef": None}
    check(problems(fake_pr(**gone)) == [],
          "a PR into a branch that no longer exists doesn't wait for a PR from it")
    listed_too = fake_pr(body=form_body(DESCRIPTION | {"Depends on": "Stacked on #93"}),
                         **stacked_on(93))
    check(problems(listed_too, {93: "open"})
          == ["waits for #93, which is still open (its branch is this PR's base)"],
          "a PR that is both its base and listed under Depends on blocks once")

    blocked = fake_pr(closes=(fake_issue(87, blocked_by=(62,)),))
    check(problems(blocked, {62: "open"})
          == ["waits for #62, which is still open (it blocks #87, which this PR closes)"],
          "an open issue that blocks one the PR closes is waited for")
    found = blockers_for(blocked, {62: "not_planned"})
    check([blocker.problem for blocker in found]
          == ["waits for #62, which was closed as not planned (it blocks #87, which this PR "
              "closes)"]
          and found[0].fix == "Once this PR works without #62, remove it from Blocked by, "
                              "under Relationships in the sidebar of #87.",
          "a blocking issue closed as not planned blocks the PR until it's removed from the "
          "issue's Blocked by")
    both = (fake_issue(61, blocked_by=(64,)), fake_issue(64))
    check(problems(fake_pr(closes=both), {61: "open", 64: "open"}) == [],
          "an issue the PR closes itself isn't waited for")
    several = (fake_issue(87, blocked_by=(62, 63)), fake_issue(88, blocked_by=(65, 62)))
    check(problems(fake_pr(closes=several), {62: "open", 63: "open", 65: "open"})
          == ["waits for #62, which is still open (it blocks #87, which this PR closes)",
              "waits for #63, which is still open (it blocks #87, which this PR closes)",
              "waits for #65, which is still open (it blocks #88, which this PR closes)"],
          "every issue that blocks one the PR closes is waited for, once each")
    elsewhere = fake_issue(87)
    elsewhere["blockedBy"]["nodes"].append(
        {"number": 62, "repository": {"nameWithOwner": "supersonic-lumina/other"}})
    check(problems(fake_pr(closes=(elsewhere,)), {62: "open"}) == [],
          "an issue from another repository in Blocked by isn't taken for this repository's #62")

    check(DEPENDS_ON in [field.label for field in load_pr_template()],
          f"the real PR template has the {DEPENDS_ON} section this reads")


def test_state_of() -> None:
    def item(state: str, reason: str | None = None, merged: bool | None = None) -> dict:
        """An issue as GitHub's REST API lists it, or a PR if merged is given."""
        fields: dict = {"state": state, "state_reason": reason}
        if merged is not None:
            fields["pull_request"] = {"merged_at": "2026-12-06T16:04:58Z" if merged else None}
        return fields

    expected = [(item("open"), "open"), (item("open", merged=False), "open"),
                (item("closed", merged=True), "done"), (item("closed", merged=False), "unmerged"),
                (item("closed", "completed"), "done"), (item("closed"), "done"),
                (item("closed", "not_planned"), "not_planned"),
                (item("closed", "duplicate"), "duplicate")]
    check(all(state_of(fields) == state for fields, state in expected),
          "issues and PRs are open, done, unmerged, not planned or duplicate as GitHub says, and "
          "an issue closed without a reason is done")

    listed = [{"number": 5, "state": "open", "state_reason": None},
              {"number": 93, "state": "closed", "state_reason": None,
               "pull_request": {"merged_at": None}}]
    output = "".join(json.dumps(item) + "\n" for item in listed)
    with mock.patch("github_api.gh", return_value=output) as gh:
        states = fetch_states()
    check(states == {5: "open", 93: "unmerged"}
          and gh.call_args.args[2] == "repos/{owner}/{repo}/issues?state=all&per_page=100",
          "the state of every issue and PR, open or closed, is fetched by its number")


def test_comment() -> None:
    text = comment_text([Blocker("closes no issue", "Add `Closes #N` to the description."),
                         Blocker("title isn't `type(scope): summary (#N)`", "Change the title.")])
    check(text.startswith(MARKER + "\nThis PR isn't ready to be merged:\n\n- **")
          and "\n- **Closes no issue.** Add `Closes #N` to the description.\n" in text
          and "\n- **Title isn't `type(scope): summary (#N)`.** Change the title.\n" in text,
          "the comment lists each blocker with its fix")
    check("runs by itself when the PR's title, description, base branch or commits change" in text
          and "re-run it from the Checks tab. If you can't, turn the PR into a draft and back."
          in text,
          "it says what starts the check again, and how to start it after any other change")


def test_check_pr() -> None:
    def run(pr: dict, comment: str | None = None) -> tuple[bool, str]:
        """What a dry run of check_pr returns for the PR, and what it prints, if the PR
        has this script's comment saying comment. A dry run mustn't call gh at all."""
        existing = None if comment is None else {"id": 1, "body": comment}
        out = io.StringIO()
        with (mock.patch("github_api.find_comment", return_value=existing),
              mock.patch("github_api.gh", side_effect=AssertionError("a dry run called gh")),
              contextlib.redirect_stdout(out)):
            blocked = check_pr(pr, TEMPLATES, PR_TEMPLATE, {}, dry_run=True)
        return blocked, out.getvalue()

    check(run(fake_pr()) == (False, "#7 ok\n"), "a PR with no blockers passes")
    blocked = fake_pr(closes=())
    check(run(blocked) == (True, "#7 closes no issue -> post comment\n"),
          "a blocked PR fails, the log says why, and it gets a comment")
    untyped = (fake_issue(62, issue_type=None), fake_issue(63, issue_type=None))
    check(run(fake_pr(closes=untyped))
          == (True, "#7 closes #62, which has no type; closes #63, which has no type "
                    "-> post comment\n"),
          "the log line names every blocker")
    current = comment_text(blockers_for(blocked))
    check(run(blocked, current) == (True, "#7 closes no issue\n")
          and run(blocked, f"{MARKER}\nAn older list.")
          == (True, "#7 closes no issue -> update comment\n"),
          "the comment is only updated when what blocks the PR changes")
    check(run(fake_pr(), current) == (False, "#7 ok -> delete comment\n"),
          "once nothing blocks the PR, the comment is deleted")
    with (mock.patch("github_api.find_comment", return_value=None) as find,
          mock.patch("github_api.gh") as gh, contextlib.redirect_stdout(io.StringIO())):
        check_pr(fake_pr(closes=(), comments={"totalCount": 2}), TEMPLATES, PR_TEMPLATE, {},
                 dry_run=False)
    check(find.call_args == mock.call(7, 2, MARKER),
          "the PR's comment is looked for by this script's marker")
    check(gh.call_args_list
          == [mock.call("api", "repos/{owner}/{repo}/issues/7/comments", "-f", f"body={current}")],
          "without --dry-run, the comment is posted on the PR")
    check(run(fake_pr(closes=(), isDraft=True), current)
          == (False, "#7 skipped: draft -> delete comment\n")
          and run(fake_pr(closes=(), isDraft=True)) == (False, "#7 skipped: draft\n"),
          "a draft isn't checked, and loses the comment")
    check(run(fake_pr(closes=(), state="MERGED"), current) == (False, "#7 skipped: merged\n")
          and run(fake_pr(closes=(), state="CLOSED"), current) == (False, "#7 skipped: closed\n"),
          "merged and closed PRs aren't checked, and keep their comment")
    calls = []
    for state in ("MERGED", "CLOSED"):
        with (mock.patch("github_api.find_comment", return_value={"id": 1, "body": current}),
              mock.patch("github_api.gh") as gh, contextlib.redirect_stdout(io.StringIO())):
            check_pr(fake_pr(closes=(), state=state), TEMPLATES, PR_TEMPLATE, {}, dry_run=False)
        calls += gh.call_args_list
    check(calls == [], "also without --dry-run, nothing on them is changed")


def test_fetch_pr() -> None:
    answer = json.dumps({"data": {"repository": {"pullRequest": {"number": 94}}}})
    with mock.patch("check_prs.gh", return_value=answer) as gh:
        pr = fetch_pr(94)
    check(pr == {"number": 94}
          and gh.call_args.args == ("api", "graphql", "-f", f"query={QUERY}",
                                    "-F", "owner={owner}", "-F", "repo={repo}", "-F", "number=94"),
          "the PR is fetched by number, with -F so gh fills in the repository and sends a number")
    full = fake_pr(closes=(fake_issue(labels=("bug",), blocked_by=(62,),
                                      sub_issues=(fake_sub_issue(96, labels=("bug",)),)),),
                   **stacked_on(93))
    check(answered(full) == requested(QUERY)["query"]["repository"]["pullRequest"],
          "the fake PRs have the fields QUERY asks for, so no test passes with one it doesn't")


def test_fetch_open_prs() -> None:
    with mock.patch("check_prs.gh", return_value="94\n7\n93\n") as gh:
        numbers = fetch_open_prs()
    check(numbers == [7, 93, 94]
          and gh.call_args == mock.call("api", "--paginate",
                                        "repos/{owner}/{repo}/pulls?state=open&per_page=100",
                                        "--jq", ".[].number"),
          "the open PRs are fetched from every page, and checked in order of number")


def test_main() -> None:
    def run(*args: str, blocked: tuple[int, ...] = ()) -> tuple[int | str | None, list]:
        """main() with these arguments, if the open PRs are #88 and #94 and the ones in
        blocked are blocked: its exit status, and each PR it checked with its dry_run."""
        checked = []

        def check_one(pr: dict, templates, pr_template, states, dry_run: bool) -> bool:
            checked.append((pr["number"], dry_run))
            return pr["number"] in blocked

        with (mock.patch.object(sys, "argv", ["check_prs.py", *args]),
              mock.patch("check_prs.load_templates", return_value=TEMPLATES),
              mock.patch("check_prs.load_pr_template", return_value=PR_TEMPLATE),
              mock.patch("check_prs.fetch_states", return_value={}),
              mock.patch("check_prs.fetch_open_prs", return_value=[88, 94]),
              mock.patch("check_prs.fetch_pr", side_effect=lambda number: {"number": number}),
              mock.patch("check_prs.check_pr", side_effect=check_one),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            try:
                check_prs_main()
                status = None
            except SystemExit as stop:
                status = stop.code
        return status, checked

    check(run("94") == (0, [(94, False)]) and run("94", blocked=(94,)) == (1, [(94, False)]),
          "the run fails if the PR is blocked, so its check fails too")
    check(run("--all", "--dry-run", blocked=(88,)) == (1, [(88, True), (94, True)]),
          "--all checks every open PR, and fails if one is blocked; --dry-run is passed on")
    check(run()[0] == 2 and run("94", "--all")[0] == 2, "it needs either PR numbers or --all")


def main() -> None:
    # Each test replaces gh where it needs to. Any other command fails, so a test that
    # forgets can't reach GitHub as you.
    with mock.patch("subprocess.run", side_effect=AssertionError("a test ran a command")):
        test_issue_links()
        test_closed_issues()
        test_issue_state()
        test_title()
        test_description()
        test_dependencies()
        test_state_of()
        test_comment()
        test_check_pr()
        test_fetch_pr()
        test_fetch_open_prs()
        test_main()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
