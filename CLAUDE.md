# ENM156

A small causal speech denoiser (Python/PyTorch, 16 kHz mono), and under
`plugin/` a C++ port of it that runs as a VST3 effect (real time) and an ARA
plugin (whole recorded clips, offline). This is a fork of
`supersonic-lumina/ENM156`.

## Where the documentation is

Read these instead of rediscovering things; keep them up to date when
behaviour changes.

| | |
|---|---|
| `README.md` | the Python project (code in `src/`): setup, every command, layout |
| `CONTRIBUTING.md` | upstream's rules for issues, commits and pull requests; follow them for anything offered upstream |
| `docs/` | setup per system, the datasets and where to get them, how the spiking network works |
| `config.toml` | every setting, documented inline; personal overrides go in `config.local.toml` (git-ignored) |
| `twomic/README.md` | the denoiser with a second or third microphone: simulated recordings, training, scoring, limits |
| `stereo/README.md` | the stereo denoiser for two microphones at each ear: the simulated head, training, scores, limits |
| `overnight/README.md` | training a list of models over night on Colab, and carrying on after a cut |
| `curriculum/README.md` | training one model from easy sounds to hard ones, what counts as noise, scores against the untouched sound |
| `legacy/README.md` | how the old single-file scripts map to today's settings |
| `plugin/README.md` | the plugin: decisions and licences, build and test commands, core API, latency, the real-time and ARA sections, limits, and the checklists for testing in a DAW |
| `plugin/tools/README.md` | the exported model file format, the golden test vectors, and the exact semantics a port must reproduce |
| issue 1 on the fork | the plan and what is still open |

## Following upstream

While working on the fork, **look for upstream changes at least once a day**,
before the first piece of work of that day:

```bash
git fetch https://github.com/supersonic-lumina/ENM156.git main
git log --oneline origin/main..FETCH_HEAD   # what the fork doesn't have yet
```

- If there are any, tell the owner what changed and whether it affects the
  work at hand (settings, the input, the networks, checkpoints).
- Bring them in with a pull request of their own, never mixed with other
  work. Merge upstream's `main` and merge that pull request with a **merge
  commit**: squashed or rebased, the next update conflicts with all of it again.
- Then run every check below, `plugin/tools/`'s included: the exporter and
  the C++ port follow `src/denoiser/`, and a new option of a network must be
  ported or refused by the exporter, not left out silently.

## Keeping the fork close to upstream

- Plugin work is additive: new files under `plugin/` and
  `.github/workflows/plugin.yml`. Python additions for the plugin are new
  files in `plugin/tools/` that import `src/denoiser/` without changing it.
- Do not edit the existing Python project (`src/`, `config.toml`, `tests/`,
  `docs/`, the root `README.md`) in the fork. A fix or change there goes
  upstream first. The owner made one exception: the review fixes of pull
  request 14. Upstream has since made three of the five itself; what is left
  in the fork is `src/evaluate.py` scoring the saved samples when no `--model`
  is given, and `src/train.py` refusing `model.filterbank`, with their tests
  (`tests/test_evaluate_modes.py`, `tests/test_filterbank_model.py`).

## Checks

```bash
# Python: every script in tests/, no dataset needed
for t in tests/test_*.py; do .venv/bin/python "$t" || break; done

# The denoiser with more microphones, no dataset needed
for t in twomic/tests/test_*.py; do .venv/bin/python "$t" || break; done
for t in stereo/tests/test_*.py; do .venv/bin/python "$t" || break; done
.venv/bin/python overnight/tests/test_worker.py
.venv/bin/python curriculum/tests/test_curriculum.py
.venv/bin/python curriculum/tests/test_loudness.py

# The exporter and the golden vectors, against src/denoiser/
.venv/bin/python plugin/tools/check_roundtrip.py && .venv/bin/python plugin/tools/check_golden.py

# C++ core, command-line tool and tests (seconds)
cmake -S plugin -B plugin/build -G Ninja && cmake --build plugin/build && ctest --test-dir plugin/build --output-on-failure

# The plugin as well (minutes; fetches JUCE and the ARA SDK)
cmake -S plugin -B plugin/build-plugin -G Ninja -DDENOISER_BUILD_PLUGIN=ON && cmake --build plugin/build-plugin && ctest --test-dir plugin/build-plugin --output-on-failure

# The command-line tool against Python at full size
.venv/bin/python plugin/tools/check_cli.py plugin/build/cli/denoise --seconds 3
```

CI runs `tests/` on every pull request, and builds and tests the core and the plugin on
Linux, Windows and macOS for changes under `plugin/`.

## Pull requests and the owner

- Open a pull request as a **draft**, and keep it a draft while it is being
  worked on or reviewed by a session. A draft asks nothing of the owner.
- **Mark it ready for review when, and only when, the owner should look at
  it**: it waits for them to merge, or it needs a decision that is theirs.
  Say at the top of the description what they are being asked to do.
- A worker's pull request that the session merges itself (below) is marked
  ready only at the moment it is merged: the owner is not being asked to
  look at it.

## Working with workers

When work is split between several agents:

- Start workers **nested under the current session**, not as separate
  top-level sessions, so the session that started them hands over the brief,
  receives their report and stays responsible for the result.
- Each worker works on its own branch (in its own worktree) and opens **its
  own pull request**. Workers that depend on each other are started in
  dependency order, each from the branch it builds on.
- The session that started a worker reviews that worker's pull request:
  it rebuilds and re-runs the tests itself and reads the diff before
  approving, and says what it did not verify. Once its review passes and CI
  is green on Linux, Windows and macOS, that session **merges** the pull
  request; it does not wait for the owner. (GitHub does not accept a formal
  approval from the account that opened a pull request, so the approval is
  recorded as a review comment.)
- After its pull request is approved and merged, the worker **cleans up
  after itself**, so that a finished worker leaves nothing behind. In
  practice this takes three hands, because a worker cannot do all of it:
  - the worker removes its build folders and every scratch file it made;
  - the session that started it removes the worker's worktree and local
    branch from the main checkout, after checking the branch is fully merged
    (a worker's isolation does not let it touch anything outside its own
    worktree);
  - the remote branch is removed by GitHub's "Automatically delete head
    branches" setting, or by the owner. Cloud sessions are refused branch
    deletion (HTTP 403); do not work around that.

## Things that have already gone wrong once

- **Bit-exact comparisons across compilers.** Two compiled copies of the same
  float arithmetic can differ in the last bits (fused multiply-add; it broke
  a test on macOS arm64 only). Compare audio against a reference with a
  tolerance (1e-5 relative to `max(1, |ref|)`, as the golden tests do); keep
  exact equality for copied samples and integers. To reproduce an arm64
  failure on Linux, cross-compile with Clang for `aarch64-linux-gnu` and run
  the test under `qemu-aarch64`.
- **Nothing here has been checked with a trained model or in a DAW** unless a
  README says so explicitly. `*.pt` files are git-ignored and no dataset is
  in the repo; tests use untrained models and synthetic audio. Do not report
  a DAW or trained-model result that was not actually obtained.
- **GitHub only closes the first issue after a keyword.** "Resolves #2 and
  #3" closes #2 only: repeat the keyword for each issue.
