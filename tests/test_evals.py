"""Hard gates: known-answer cases and their controls."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
import run_evals as EV

MODEL = EV.load_model()


@pytest.mark.parametrize("case", EV.cases(), ids=lambda c: c["name"])
def test_known_answer(case):
    checks = EV.score(MODEL, case, case["expected"])
    assert EV.ok(checks), [c for c in checks if not c[1]]


def test_swapped_answers_fail():
    assert not [n for n, c in EV.run_swaps(MODEL) if EV.ok(c)]


def test_every_planted_bug_is_caught():
    missed = [m for m, cases in EV.run_mutants().items() if not cases]
    assert not missed, missed


def test_every_answer_is_sensitive_to_a_small_error():
    assert not EV.run_perturbations(MODEL)


def test_suite_is_deterministic():
    assert EV.fingerprint(EV.run_suite(MODEL)) == EV.fingerprint(EV.run_suite(MODEL))
