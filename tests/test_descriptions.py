"""
Checks .github/scripts/descriptions.py: reading the required sections from the
issue forms and the PR template, and finding them in a description.

  .venv/bin/python tests/test_descriptions.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".github" / "scripts"))
from descriptions import (  # noqa: E402
    PR_MIN_LENGTH, PR_TEMPLATE_FILE, Field, Template, find_problems, load_pr_template,
    load_templates)
# tests/ is on the path: this file's folder
from fake_issues import CONTEXT, DONE, FILLED, STEPS, TASK, form_body  # noqa: E402

CHORE_FORM = """\
name: Chore
description: Only for this test.
type: Chore
body:
  - type: markdown
    attributes:
      value: Not a field.
  - type: textarea
    attributes:
      label: What
    validations:
      required: true
      min_length: 5
  - type: dropdown
    attributes:
      label: Where
      options: [Here, There]
    validations:
      required: true
  - type: input
    attributes:
      label: Notes
"""

PR_TEMPLATE = """\
Closes #

### What
<!-- What changed. Optional sections come later. -->

### Notes
<!-- Optional. Anything else. -->

### Plain
```md
### Not a section
```
"""

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def test_templates() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "config.yml").write_text("blank_issues_enabled: false\n")
        (folder / "question.yml").write_text(CHORE_FORM.replace("type: Chore\n", ""))
        (folder / "chore.yml").write_text(CHORE_FORM)
        fields = (Field("What", True, 5), Field("Where", True, 1), Field("Notes", False, 1))
        check(load_templates(folder) == {"chore": Template("Chore", "Chore", "chore.yml", fields)},
              "forms are read by type, skipping config.yml, forms without a type and markdown")

        (folder / "chore_copy.yml").write_text(CHORE_FORM)
        try:
            load_templates(folder)
            raised = False
        except ValueError:
            raised = True
        check(raised, "two forms with the same type are an error")

    templates = load_templates()
    check({"bug", "feature", "task"} <= templates.keys(),
          "the real forms cover Bug, Feature and Task")
    for issue_type, template in templates.items():
        fields = template.fields
        answers = {field.label: "x" * field.min_length for field in fields}
        check(find_problems(fields, form_body(answers)) == [],
              f"{issue_type}: answers exactly min_length long pass")
        required = [field.label for field in fields if field.required]
        caught = bool(required)
        for label in required:
            rest = {other: answer for other, answer in answers.items() if other != label}
            caught &= find_problems(fields, form_body(rest)) == [(label, "missing")]
        check(caught, f"{issue_type}: leaving out any required section is caught")


def test_pr_template() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pull_request_template.md"
        path.write_text(PR_TEMPLATE)
        expected = (Field("What", True, PR_MIN_LENGTH), Field("Notes", False, 1),
                    Field("Plain", True, PR_MIN_LENGTH))
        check(load_pr_template(path) == expected,
              "the PR template has a section per heading, optional only if its hint starts with "
              "Optional, and headings in code blocks don't count")

    fields = load_pr_template()
    required = [field.label for field in fields if field.required]
    check(required == ["Changes", "How it was checked"],
          "the real PR template's required sections are Changes and How it was checked, as "
          "CONTRIBUTING says")
    check(find_problems(fields, PR_TEMPLATE_FILE.read_text())
          == [(label, "empty") for label in required],
          "the real PR template, left untouched, has every required section empty")
    answers = {field.label: "x" * field.min_length for field in fields}
    check(find_problems(fields, form_body(answers)) == [],
          "the real PR template's sections filled to min_length pass")


def test_sections() -> None:
    body = form_body(FILLED)
    check(find_problems(TASK, body) == [], "a description written with the form passes")
    check(find_problems(TASK, body.replace("\n", "\r\n")) == [], "Windows line endings work")
    check(find_problems(TASK, "") == [("Context", "missing"), ("Steps", "missing"),
                                      ("Done when", "missing")],
          "an empty description misses every section")
    check(find_problems(TASK, form_body(FILLED | {"Context": "_No response_"}))
          == [("Context", "empty")],
          "_No response_ counts as empty")
    check(find_problems(TASK, form_body(FILLED | {"Context": "Too short"}))
          == [("Context", "9 characters, needs at least 10")],
          "a section shorter than min_length is caught")
    windows = form_body(FILLED | {"Context": "Too\nshort"}).replace("\n", "\r\n")
    check(find_problems(TASK, windows) == [("Context", "9 characters, needs at least 10")],
          "a Windows line break counts as one character")
    depends =FILLED | {"Done when": "", "Depends on": "#58, which changes how settings work"}
    check(find_problems(TASK, form_body(depends)) == [("Done when", "empty")],
          "a section ends at the heading of an optional field")

    any_style = f"Intro.\n# context:\n{CONTEXT}\n## STEPS\n{STEPS}\n#### Done When ####\n{DONE}"
    check(find_problems(TASK, any_style) == [], "headings can be any level and case, with a colon")
    check(find_problems(TASK, form_body(FILLED | {"Steps": f"### Part 1\n\n{STEPS}"})) == [],
          "headings people add inside a section don't end it")
    check(find_problems(TASK, "### Context\n\n" + body) == []
          and find_problems(TASK, body + "\n\n### Context\n") == [],
          "a heading used twice joins both texts")
    inline_code = FILLED | {"Steps": f"```grad_clip``` is 0.\n{STEPS}"}
    check(find_problems(TASK, form_body(inline_code)) == [],
          "inline ```code``` at the start of a line doesn't open a code block")

    hidden_ways = {
        "a ``` code block": f"```toml\n### Done when\n{DONE}\n```",
        "a ~~~ code block": f"~~~\n### Done when\n{DONE}\n~~~",
        "a code block with a shorter fence in it": f"````md\n```\n### Done when\n```\n{DONE}\n````",
        "a code block with ``` and text on a line": f"```\n``` text\n### Done when\n{DONE}\n```",
        "a code block that is never closed": f"```\n### Done when\n{DONE}",
        "an HTML comment": f"<!--\n### Done when\n{DONE}\n-->",
    }
    for way, hidden in hidden_ways.items():
        hiding = form_body({"Context": CONTEXT, "Steps": f"{STEPS}\n{hidden}"})
        check(find_problems(TASK, hiding) == [("Done when", "missing")],
              f"a heading in {way} doesn't count")
    check(find_problems(TASK, form_body(FILLED | {"Steps": "<!-- List the steps here -->"}))
          == [("Steps", "empty")], "a section with only an HTML comment is empty")
    shown_ways = {"a sentence": "Hints start with <!-- and say Optional.",
                  "a code span": "Write `<!--` to start a hint."}
    for way, text in shown_ways.items():
        body = form_body(FILLED | {"Steps": f"{STEPS}\n{text}",
                                   "Done when": f"<!-- What done means -->\n{DONE}"})
        check(find_problems(TASK, body) == [] and find_problems(TASK, body.replace("\n", "\r\n"))
              == [], f"a <!-- in {way} that isn't closed in its paragraph doesn't hide the "
                     f"headings after it, as GitHub shows it as text")


def main() -> None:
    test_templates()
    test_pr_template()
    test_sections()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
