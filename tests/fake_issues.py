"""
Made-up issue descriptions for the tests. Shared by test_descriptions.py (finding
the sections) and test_check_issues.py (what the issue check makes of an issue).
Not a test itself: the CI runs tests/test_*.py only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".github" / "scripts"))
from descriptions import Field  # noqa: E402

TASK = (Field("Context", True, 10), Field("Steps", True, 20), Field("Done when", True, 20),
        Field("Depends on", False, 1))
CONTEXT = "One bad batch can wreck a training run."
STEPS = "- [ ] Clip the gradients in train.py"
DONE = "- [ ] grad_clip = 0 gives the same results"
FILLED = {"Context": CONTEXT, "Steps": STEPS, "Done when": DONE, "Depends on": "_No response_"}


def form_body(answers: dict[str, str]) -> str:
    """A description laid out the way GitHub writes it when an issue form is used."""
    return "\n\n".join(f"### {label}\n\n{answer}" for label, answer in answers.items())
