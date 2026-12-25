# Contributing to ENM156

This guide explains the git workflow of this repo.

## Table of contents
- [Getting started](#getting-started)
- [Workflow overview](#workflow-overview)
- [Issues](#issues)
- [Branches](#branches)
- [Commits](#commits)
- [Pull requests](#pull-requests)
- [Code review](#code-review)
- [Coding standards](#coding-standards)
- [Testing](#testing)
- [Reporting bugs and security issues](#reporting-bugs-and-security-issues)
- [License](#license)

## Getting started

Clone the repo and follow the setup instructions in the [README](README.md).

## Workflow overview

1. **Find or create an issue.** Grab one from the [Planning Board](https://github.com/orgs/supersonic-lumina/projects/1) or create one with an [issue template](#issues).
2. **Assign it to yourself** and move the ticket to **In progress** on the [Planning Board](https://github.com/orgs/supersonic-lumina/projects/1).
3. **Create a branch from the issue** `gh issue develop [#] --name [name]` or `git checkout -b [name]` and manually link it. Check out [branch naming conventions](#branch-format).
4. **Open a draft PR early** if you want feedback, and mark it **Ready for review** when it's done.
5. **Move the ticket to In review** once the PR is ready.
6. **Address review feedback.** The ticket goes back to **In progress** if changes are requested.
7. **Merge** after approval. The issue closes automatically and moves to **Done**.

You are not required to assign an issue to yourself, finding and creating one is good work too.

Not sure where to start? Look for issues labeled `good first issue`.

Which parts of workflow do what:
* **Branch name** determines the type of work (feat, fix, chore, etc.). [Read more](#branch-format)
* **Issue** describes what needs to be done and potential proposals for doing that
* **Commit messages** describe individual changes made in that commit, freeform
* **PR title** follows [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) because it becomes the final commit on main through [squash merging](#commits)

## Issues

Create issues from a [template](https://github.com/supersonic-lumina/ENM156/issues/new/choose). The one you pick sets the issue's type:

- **Feature**: something new that should become possible, and why it matters. Once the steps are clear, split it into Task sub-issues.
- **Task**: a concrete piece of work with known steps, small enough for one PR.
- **Bug**: something that's broken. See [Reporting bugs](#reporting-bugs-and-security-issues).

An automatic check ([check-issues.yml](.github/workflows/check-issues.yml)) makes sure the description has the sections its type needs. If one is missing or too short, the issue gets the `bad description` label and a comment listing what to fix. Both go away by themselves once it's fixed.

## Branches

### Branch Types

| Type | Description |
|-:|:-|
| **feat** | New feature |
| **fix** | Bug fix |
| **refactor** | Code restructure without behavioural changes |
| **test** | Adding or improving tests |
| **docs** | Adding or improving things that are not active code |
| **chore** | Maintenance, fixing dependencies/tools |
| **perf** | Optimization, performance improvements |
| **ci** | CI/CD changes |


### Branch Format

```
[type]/[issue#]-[description]
```
where "-" replaces any spacebar.


Example:
```
feat/45-membrane-potential-visualization
```

### Other Branch Conventions

- Branch from `main` and keep branches short-lived. Merge within a few days where possible.
- Never push directly to `main`, all changes go through a PR.
- One issue per branch and one branch per PR. If you discover unrelated work, open a new issue.

## Commits

Each PR is squash-merged into one commit on `main`. Its title is the **PR title** plus the PR number, which is why PR titles follow [Conventional Commits](https://www.conventionalcommits.org/). Its body lists the messages of the commits in your branch. Those can be freeform, but keep them meaningful and to the point.

## Pull requests

PR titles use [Conventional Commits](https://www.conventionalcommits.org/) and end with the issue the PR closes:

```
<type>(<scope>): <short summary in imperative mood> (#<issue>)
```

The type is one of the [branch types](#branch-types), and the scope is the part of the project the PR changes. For example: `feat(train): add optional gradient clipping (#16)`.

- Fill in the [PR template](.github/pull_request_template.md). `Closes #<issue>` links the issue, and Changes and How it was checked are required. The hint under each heading says what goes there.
- Keep PRs small and focused for a meaningful review process. Aim for under about 400 changed lines. Split large work into smaller PRs.
- Open as **Draft** while work is in progress.
- Preferrably update tests and documentation with your code, not afterwards.
- Don't mix refactoring or formatting changes with functional changes.

### PR check

An automatic check ([check-prs.yml](.github/workflows/check-prs.yml)) runs when a PR is opened, reopened or marked ready, and when its title, description, base branch or commits change. A PR into main can't be merged until it passes. Drafts and PRs with merge conflicts aren't checked.

The check blocks a PR that:

- is into main and closes no issue
- closes an issue that's already closed, is labeled `wontfix`, `duplicate` or `invalid`, has open sub-issues the PR doesn't close too, has no type, or fails the [issue check](#issues)
- has a title that doesn't follow the format above
- is missing a required section of the template, or has one with fewer than 20 characters
- waits for a PR or issue that isn't finished. A PR waits for:
  - the PR whose branch it's into
  - the PRs and issues listed under Depends on
  - the issues listed as Blocked by under Relationships in the sidebar of an issue it closes

A PR is finished once it's merged. An issue is finished once it's closed, unless it was closed as not planned or as a duplicate.

A blocked PR gets a comment that lists what blocks it and how to fix each. The check updates the comment each time it runs, and deletes it once nothing blocks the PR. Other changes, like editing an issue the PR closes, linking one under Development or merging a PR it waits for, don't start the check, so re-run it from the PR's Checks tab. If you can't, turn the PR into a draft and back.

### Definition of done

Checklist for when a PR can be merged:
- [ ] At least 1 approving review
- [ ] All review feedback implemented
- [ ] All comments are reasonably responded to and/or resolved
- [ ] The [PR check](#pr-check) passes

Only **Squash and merge** is allowed to keep commit history clean. The branch is deleted automatically.

## Code review

**Writing code**
- Review your own diff first
- Respond to every comment. Resolve and leave a reaction when addressed, or explain why you disagree.
- Don't take feedback and rejections personally. Reviews are about code only.

**Reviewing code**
- Aim to respond whithin one working day. (excluding weekends I guess)
- Label optional suggestions (nitpicks) with `nit:` so authors know what is necessary and what is a recommendation
- Explain *why* behing each request. Suggest alternatives when able.
- Approve when it works as it should and not when its done exactly like you would've.
- Check not only for correctness, but also for readability, security and whether the work done is relevant to the issue at hand.
- If work, unrelated to the issue was done in a PR, reject and request for it to be split into a separate issue.

**Review stats**: the pinned *Review leaderboard* issue shows reviews, median time to review, comments and PRs opened per person, for the last 30 days and since the course started. [review-stats.yml](.github/workflows/review-stats.yml) updates it after every review and once a day; run it from the Actions tab to update it now.

## Coding standards

General conventions:
- **Naming:** Use `snake_case` for variables, functions, and modules; `PascalCase` for classes and types; and `UPPER_SNAKE_CASE` for constants. Prefer descriptive but longer names over abbreviations.
- **Type hints:** Add type annotations to function parameters and return values. Only use `Any` if absolutely necessary.
- **Error handling:** Never silently swallow exceptions, always specify the excpetion kind explicitly.
- **Dependencies:** Always notify the team before introducing new dependencies. Make sure that their license is compatible with `AGPL-3.0`
- **Comments and documentation:** Prefer self-documenting code and avoid unnecessary comments that restate the obvious.
- **Functions and classes:** Keep them small, focused on a single responsibility
- **Mutability:** Avoid mutable state when possible. Always prefer immutable data structures.
- **Imports:** Avoid wildcard imports when practical.
- **Configuration:** Keep your local configuration outside of the source code. If you add a local config, make sure its gitignored
- **New settings:** Add a new setting in two places: in `config.toml`, with its default and a comment saying what it does, and in `SETTINGS` in `src/denoiser/config.py`, with the values it may have (type, and choices or limits where they apply). `tests/test_config.py` fails if the two disagree.

## Testing

The tests are plain Python scripts in `tests/`, one per area, without a test framework. Each prints `ok` or `FAIL` for every check and exits non-zero if one failed. They need neither the dataset nor a GPU: they use made-up audio (`tests/fake_audio.py`) and small models. The [README](README.md#tests) lists them and shows how to run one or all.

The `tests` workflow ([tests.yml](.github/workflows/tests.yml)) runs on every PR: it checks that every file compiles and then runs every `tests/test_*.py`, on Python 3.11 with CPU PyTorch. Run the tests yourself before asking for review.

When you add tests:
- **A new test file** is named `tests/test_<area>.py`, so the workflow finds it. Start it with a docstring saying what it checks, like the others, and add it to the list in the README.
- **A new script** gets a test too. If it needs the dataset, add a run to `tests/test_scripts.py`, which runs the scripts on a tiny fake dataset. If it doesn't, give it a test file of its own, like `tests/test_plot_runs.py`.
- **A new setting** needs no test of its own for its allowed values: `tests/test_config.py` compares `SETTINGS` and `config.toml`.
- Keep them independent of the machine, like the existing ones: no dataset, no downloads, output only in a temporary folder.

## Reporting bugs and security issues

Report bugs with the [Bug report](https://github.com/supersonic-lumina/ENM156/issues/new?template=bug.yml) template. It asks for what someone else needs to see the bug for themselves: the steps, the commit you ran and your setup.

Security issues, like a leaked password or token, must not go in an issue, as this repository is public. Report them privately under [Security → Report a vulnerability](https://github.com/supersonic-lumina/ENM156/security/advisories/new) instead. If you leaked a secret yourself, revoke it first and then tell the team. Deleting it in a new commit doesn't help, since it stays in the git history.

## License

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE). By submitting a contribution, you agree that it is licensed under the same terms. Only submit code you wrote or have the right to submit under these terms.